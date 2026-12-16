//! Stable GPU sorting within the existing opaque indirect batches.
pub(super) mod samples;

use crate::renderer::IndirectBatch;
use crate::{ComputeCommands, CreateFromInfo, MeshAlphaMode, Pipeline, VkBuffer, VulkanEngine, VulkanResult};
use ash::vk;
use bytemuck_derive::{Pod, Zeroable};
use glam::{Mat4, Vec4};
use inline_spirv::include_spirv;
use std::{slice, sync::Arc};

const BLOCK: u32 = 128;
const BINS: u32 = 32;
const MAX_GROUPS: u32 = 65535;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Params {
    clip: Mat4,
    depth_row: Vec4,
    eye: Vec4,
    base: u32,
    count: u32,
    scratch: u32,
    _pad: u32,
}

struct Batch {
    base: u32,
    count: u32,
    scratch: u32,
}

pub(super) struct SortPlan {
    batches: Vec<Batch>,
    samples: Arc<VkBuffer>,
    scratch_words: u32,
}

impl SortPlan {
    pub(super) fn new(
        engine: &VulkanEngine, batches: &[IndirectBatch], draws: usize, gather: impl FnOnce(usize) -> VulkanResult<Vec<samples::Samples>>,
    ) -> VulkanResult<Option<Self>> {
        let device = engine.device();
        let limit = device.dev_info().max_storage_buffer_range as usize;
        // Each batch owns disjoint scratch after the indirect commands. Never
        // split one state batch into independently sorted chunks.
        if draws > limit / size_of::<vk::DrawIndexedIndirectCommand>() {
            return Ok(None);
        }
        let start = draws as u32 * 5;
        let mut cursor = start;
        let mut ranges = Vec::new();
        for batch in batches {
            let range = batch.draw_range();
            if range.len() < 2
                || batch.pipeline.alpha_mode != MeshAlphaMode::Opaque
                || batch.pipeline.topology != vk::PrimitiveTopology::TRIANGLE_LIST
            {
                continue;
            }
            let count = range.len() as u32;
            let words = 1 + count + count.div_ceil(BLOCK) * BINS;
            if cursor + words > (limit / 4) as u32 {
                tracing::warn!("Skipping opaque sort because the scratch buffer exceeds the storage limit");
                return Ok(None);
            }
            ranges.push(Batch {
                base: range.start,
                count,
                scratch: cursor,
            });
            cursor += words;
        }
        if ranges.is_empty() {
            return Ok(None);
        }
        let mut points = gather(limit / size_of::<samples::Samples>())?;
        if points.is_empty() {
            // A valid binding is required even when all keys use box centers.
            points.push([[0; 2]; 32]);
        }
        let samples = Arc::new(device.create_buffer_from_data(&points, vk::BufferUsageFlags::STORAGE_BUFFER)?);
        Ok(Some(Self {
            batches: ranges,
            samples,
            scratch_words: cursor - start,
        }))
    }

    pub(super) fn scratch_bytes(&self) -> u64 {
        u64::from(self.scratch_words) * 4
    }
}

pub(super) struct SortPipelines {
    keys: Arc<Pipeline>,
    reduce: Arc<Pipeline>,
    histogram: Arc<Pipeline>,
    prefix: Arc<Pipeline>,
    scatter: Arc<Pipeline>,
}

impl SortPipelines {
    pub(super) fn new(engine: &VulkanEngine, layout: vk::DescriptorSetLayout) -> VulkanResult<Self> {
        let range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<Params>() as u32);
        let build = |code: &[u32]| -> VulkanResult<_> {
            // SAFETY: All stages use the four storage bindings of the cull pass and Params.
            unsafe {
                let shader = vk::ShaderModuleCreateInfo::default().code(code).create_owned(engine.device())?;
                let builder = Pipeline::builder_compute(*shader)
                    .descriptor_layouts(slice::from_ref(&layout))
                    .push_constants(slice::from_ref(&range));
                engine.compute_context().build_pipeline(builder).map(Arc::new)
            }
        };
        Ok(Self {
            keys: build(include_spirv!("src/shaders/sort_keys.comp.glsl", comp, glsl))?,
            reduce: build(include_spirv!("src/shaders/sort.comp.glsl",comp,glsl,D REDUCE))?,
            histogram: build(include_spirv!("src/shaders/sort.comp.glsl",comp,glsl,D HISTOGRAM))?,
            prefix: build(include_spirv!("src/shaders/sort.comp.glsl",comp,glsl,D PREFIX))?,
            scatter: build(include_spirv!("src/shaders/sort.comp.glsl",comp,glsl,D SCATTER))?,
        })
    }

    pub(super) fn record(
        &self, engine: &VulkanEngine, commands: &mut ComputeCommands<'_>, mut descriptors: [vk::DescriptorBufferInfo; 4], plan: &SortPlan,
    ) -> VulkanResult<()> {
        descriptors[3] = plan.samples.descriptor();
        commands.keep_alive(plan.samples.clone());
        let writes = std::array::from_fn::<_, 4, _>(|binding| {
            vk::WriteDescriptorSet::default()
                .dst_binding(binding as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(slice::from_ref(&descriptors[binding]))
        });
        let depth_row = -Mat4::from(engine.camera.get_view_transform()).row(2);
        let eye = if engine.projection.w_axis.w == 1.0 {
            -depth_row.truncate().extend(0.0)
        } else {
            engine.camera.position.extend(1.0)
        };
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .dst_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
            .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
            .dst_access_mask(vk::AccessFlags2::SHADER_READ | vk::AccessFlags2::SHADER_WRITE);
        // A zero divisor denotes one workgroup for the entire batch.
        for (pipeline, per_group) in [
            (&self.keys, 1),
            (&self.reduce, 0),
            (&self.histogram, BLOCK),
            (&self.prefix, 0),
            (&self.scatter, BLOCK),
        ] {
            // SAFETY: The caller retains the common layout and first three buffers.
            // Each dispatch accesses only its own batch. Synchronize across stages.
            unsafe {
                engine.device().cmd_pipeline_barrier2(
                    commands.command_buffer(),
                    &vk::DependencyInfo::default().memory_barriers(&[barrier]),
                );
                commands.bind_pipeline(pipeline)?;
                commands.push_descriptor_set(0, &writes)?;
                for batch in &plan.batches {
                    commands.push_constant_block(&Params {
                        clip: engine.view_proj,
                        depth_row,
                        eye,
                        base: batch.base,
                        count: batch.count,
                        scratch: batch.scratch,
                        _pad: 0,
                    })?;
                    let groups = if per_group == 0 { 1 } else { batch.count.div_ceil(per_group) };
                    let x = groups.min(MAX_GROUPS);
                    commands.dispatch([x, groups.div_ceil(x), 1])?;
                }
            }
        }
        Ok(())
    }
}
