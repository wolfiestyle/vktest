use super::sorting::{SortPipelines, SortPlan};
use crate::device::VkBuffer;
use crate::engine::{QUEUE_DEPTH, elapsed_timestamp_ticks};
use crate::model::Aabb;
use crate::{CmdBufferRing, ComputePayload, CreateFromInfo, MeshRenderData, Pipeline, VkError, VkOwned, VulkanEngine, VulkanResult};
use ash::vk;
use bytemuck_derive::{Pod, Zeroable};
use glam::Mat4;
use inline_spirv::include_spirv;
use std::slice;
use std::sync::{Arc, Mutex};
use std::time::Duration;

const WORKGROUP_SIZE: u32 = 64;
// Vulkan guarantees at least this many dispatch groups in each dimension.
const MAX_GROUPS_X: u32 = 65_535;

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
pub(super) struct CullCandidate {
    bounds_min: [f32; 3],
    bounds_tag: u32,
    bounds_max: [f32; 3],
    triangles: u32,
    transform_offset: u32,
    index_count: u32,
    first_index: u32,
    vertex_offset: i32,
}

impl CullCandidate {
    pub(super) fn new(draw: MeshRenderData, bounds: Option<Aabb>, transform_offset: u32) -> Self {
        let bounds = bounds.filter(Aabb::is_valid);
        Self {
            bounds_min: bounds.map_or([0.; 3], |b| b.min.to_array()),
            bounds_tag: u32::from(bounds.is_some()),
            bounds_max: bounds.map_or([0.; 3], |b| b.max.to_array()),
            triangles: draw.triangle_count(),
            transform_offset,
            index_count: draw.index_count,
            first_index: draw.index_offset,
            vertex_offset: draw.vertex_offset as i32,
        }
    }

    pub(super) fn set_samples(&mut self, slot: u32) {
        // 0 = unbounded, 1 = bounds only, 2 and above identify sample blocks.
        self.bounds_tag = 2 + slot;
    }

    pub(super) fn upload(engine: &VulkanEngine, candidates: &[Self]) -> VulkanResult<Arc<VkBuffer>> {
        let size = size_of_val(candidates) as u64;
        if size > u64::from(engine.device().dev_info().max_storage_buffer_range) {
            return Err(VkError::invalid_argument(
                "opaque culling",
                "candidates",
                "candidate records exceed the storage buffer range",
            ));
        }
        engine
            .device()
            .create_buffer_from_data(candidates, vk::BufferUsageFlags::STORAGE_BUFFER)
            .map(Arc::new)
    }
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct CullParams {
    world_to_clip: Mat4,
    candidate_count: u32,
    _padding: [u32; 3],
}

const _: () = {
    assert!(size_of::<CullCandidate>() == 48);
    assert!(std::mem::offset_of!(CullParams, candidate_count) == 64);
};

pub(super) struct SceneCulling {
    commands: CmdBufferRing,
    sort: Option<SortPipelines>,
    pipeline: Arc<Pipeline>,
    layout: Arc<VkOwned<vk::DescriptorSetLayout>>,
    outputs: [Option<CullOutput>; QUEUE_DEPTH + 1],
}

struct CullOutput {
    count_size: u64,
    indirect: Arc<VkBuffer>,
    counts: Arc<Mutex<VkBuffer>>,
    timing: Option<Arc<VkOwned<vk::QueryPool>>>,
}

pub(super) struct CulledDraws {
    pub(super) pass: ComputePayload,
    pub(super) indirect: Arc<VkBuffer>,
    pub(super) readback: CullReadback,
}

pub(super) struct CullReadback {
    counts: Arc<Mutex<VkBuffer>>,
    timing: Option<Arc<VkOwned<vk::QueryPool>>>,
    groups: u32,
}

impl CullReadback {
    // Called by a draw completion callback after the frame's timeline wait.
    pub(super) fn read(self) -> VulkanResult<(usize, u64, Option<Duration>)> {
        let mut counts = self.counts.lock().unwrap();
        let map = counts.map()?;
        let mut visible = 0;
        let mut triangles = 0;
        for group in 0..self.groups as usize {
            let mut count = [0u32; 4];
            // SAFETY: Every dispatched group wrote a count. The host barrier and frame
            // completion make the writes visible in this coherent mapped allocation.
            unsafe { map.read_bytes(bytemuck::bytes_of_mut(&mut count), group * size_of::<[u32; 4]>()) };
            visible += count[0] as usize;
            triangles += u64::from(count[1]) + (u64::from(count[2]) << 16);
        }
        let time = self.timing.and_then(|query| {
            let mut timestamps = [0u64; 2];
            // SAFETY: This frame completed the two writes to the retained query pool.
            unsafe { query.get_results(0, &mut timestamps, vk::QueryResultFlags::TYPE_64) }.ok()?;
            let info = query.device().dev_info();
            let ticks = elapsed_timestamp_ticks(timestamps, info.timestamp_valid_bits);
            Some(Duration::from_nanos((ticks as f64 * info.timestamp_period as f64) as u64))
        });
        Ok((visible, triangles, time))
    }
}

impl SceneCulling {
    pub(super) fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        let device = engine.device();
        let bindings = [0, 1, 2, 3].map(|binding| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        });
        let set_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        let shader_info = vk::ShaderModuleCreateInfo::default().code(include_spirv!("src/shaders/scene_cull.comp.glsl", comp, glsl));
        let range = vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .size(size_of::<CullParams>() as u32);
        // SAFETY: The descriptor layout and push constant range match the compute shader.
        let (pipeline, layout) = unsafe {
            let layout = set_info.create_owned(device)?;
            let shader = shader_info.create_owned(device)?;
            let layouts = [*layout];
            let builder = Pipeline::builder_compute(*shader)
                .descriptor_layouts(&layouts)
                .push_constants(slice::from_ref(&range));
            (engine.compute_context().build_pipeline(builder)?, layout)
        };
        Ok(Self {
            commands: CmdBufferRing::new(device)?,
            sort: None,
            pipeline: Arc::new(pipeline),
            layout: Arc::new(layout),
            outputs: std::array::from_fn(|_| None),
        })
    }

    pub(super) fn disable_sorting(&mut self) {
        self.sort = None;
        // Frame payloads retain in-flight buffers until execution finishes.
        self.outputs.fill_with(|| None);
    }

    pub(super) fn record(
        &mut self, engine: &VulkanEngine, candidates: &Arc<VkBuffer>, records: &Arc<VkBuffer>, candidate_count: u32,
        sort: Option<&SortPlan>,
    ) -> VulkanResult<CulledDraws> {
        let groups = candidate_count.div_ceil(WORKGROUP_SIZE);
        let groups_x = groups.min(MAX_GROUPS_X);
        let groups_y = groups.div_ceil(groups_x);
        let indirect_size = u64::from(candidate_count) * size_of::<vk::DrawIndexedIndirectCommand>() as u64;
        let buffer_size = indirect_size + sort.map_or(0, |s| s.scratch_bytes());
        if sort.is_some() && self.sort.is_none() {
            self.sort = Some(SortPipelines::new(engine, **self.layout)?);
        }
        let count_size = u64::from(groups) * size_of::<[u32; 4]>() as u64;
        let slot = &mut self.outputs[(engine.get_current_frame() % (QUEUE_DEPTH as u64 + 1)) as usize];
        let device = engine.device();
        if slot
            .as_ref()
            .is_none_or(|slot| slot.indirect.size() < buffer_size || slot.count_size < count_size)
        {
            let indirect = device.allocate_gpu_buffer(
                buffer_size,
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::INDIRECT_BUFFER,
            )?;
            let counts = device.allocate_cpu_buffer(count_size, vk::BufferUsageFlags::STORAGE_BUFFER)?;
            let timing = if device.dev_info().timestamp_valid_bits != 0 {
                let info = vk::QueryPoolCreateInfo::default()
                    .query_type(vk::QueryType::TIMESTAMP)
                    .query_count(2);
                // SAFETY: This queue supports timestamp queries.
                Some(Arc::new(unsafe { info.create_owned(device)? }))
            } else {
                None
            };
            *slot = Some(CullOutput {
                count_size,
                indirect: Arc::new(indirect),
                counts: Arc::new(Mutex::new(counts)),
                timing,
            });
        }
        let slot = slot.as_ref().unwrap();
        let descriptors = [
            candidates.descriptor(),
            records.descriptor(),
            slot.indirect.descriptor_slice(0, indirect_size),
            slot.counts.lock().unwrap().descriptor_slice(0, count_size),
        ];
        let writes = std::array::from_fn::<_, 4, _>(|binding| {
            vk::WriteDescriptorSet::default()
                .dst_binding(binding as u32)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(slice::from_ref(&descriptors[binding]))
        });
        let mut commands = engine.compute_context().begin_compute(&mut self.commands)?;
        let cmd = commands.command_buffer();
        let label = device.command_label(cmd, c"Opaque frustum culling", [0.3, 0.5, 0.8, 1.0]);
        commands.bind_pipeline(&self.pipeline)?;
        commands.push_constant_block(&CullParams {
            world_to_clip: engine.view_proj,
            candidate_count,
            _padding: [0; 3],
        })?;
        commands.keep_alive(self.layout.clone());
        commands.keep_alive(candidates.clone());
        commands.keep_alive(records.clone());
        commands.keep_alive(slot.indirect.clone());
        commands.keep_alive(slot.counts.clone());
        if let Some(timing) = &slot.timing {
            commands.keep_alive(timing.clone());
            // SAFETY: The frame ring reuses this query pool after its previous submission completes.
            unsafe {
                timing.cmd_reset(cmd, 0, 2);
                timing.cmd_write_timestamp(cmd, vk::PipelineStageFlags2::TOP_OF_PIPE, 0);
            }
        }
        // SAFETY: All descriptors match the shader, and the pass retains their buffers.
        // The engine synchronizes the compute writes with subsequent indirect reads.
        unsafe {
            commands.push_descriptor_set(0, &writes)?;
            commands.dispatch([groups_x, groups_y, 1])?;
            if let Some(plan) = sort {
                let mut bindings = descriptors;
                bindings[2] = slot.indirect.descriptor_slice(0, buffer_size);
                self.sort.as_ref().unwrap().record(engine, &mut commands, bindings, plan)?;
            }
            let host_barrier = vk::MemoryBarrier2::default()
                .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
                .dst_stage_mask(vk::PipelineStageFlags2::HOST)
                .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags2::HOST_READ);
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&[host_barrier]));
            if let Some(timing) = &slot.timing {
                timing.cmd_write_timestamp(cmd, vk::PipelineStageFlags2::COMPUTE_SHADER, 1);
            }
        }
        drop(label);
        Ok(CulledDraws {
            pass: commands.finish()?,
            indirect: slot.indirect.clone(),
            readback: CullReadback {
                counts: slot.counts.clone(),
                timing: slot.timing.clone(),
                groups,
            },
        })
    }
}

#[cfg(all(test, feature = "winit", any(target_os = "windows", target_os = "linux")))]
mod tests;
