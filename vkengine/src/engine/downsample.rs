use super::transmission::{PatchPipeline, dispatch_offset};
#[cfg(feature = "scene")]
use super::{SamplerOptions, VulkanEngine};
use crate::ImageState;
#[cfg(feature = "scene")]
use crate::create::CreateFromInfo;
use crate::create::VkOwned;
use crate::device::{ComputeRecording, VkBuffer, VkImage, VulkanDevice};
use crate::{Pipeline, VulkanResult};
use ash::vk;
#[cfg(feature = "scene")]
use inline_spirv::include_spirv;
use std::{slice, sync::Arc};

/// Compute pipelines shared by all frame slots with the same scene sample count.
pub(super) struct SnapshotPipelines {
    pub(super) samples: vk::SampleCountFlags,
    pub(super) patch: PatchPipeline,
    resolve: Pipeline,
    composite: Pipeline,
    downsample: Pipeline,
    _descriptor_layout: VkOwned<vk::DescriptorSetLayout>,
}

#[cfg(feature = "scene")]
impl SnapshotPipelines {
    pub(super) fn new(engine: &VulkanEngine, samples: vk::SampleCountFlags) -> VulkanResult<Self> {
        let device = engine.device();
        let sampler = engine.get_sampler(SamplerOptions::from(vk::SamplerAddressMode::CLAMP_TO_EDGE))?;
        let bindings = [
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .immutable_samplers(slice::from_ref(&sampler)),
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE),
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .immutable_samplers(slice::from_ref(&sampler)),
        ];
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        let shader_info = vk::ShaderModuleCreateInfo::default().code(include_spirv!("src/shaders/downsample.comp.glsl", comp, glsl));
        // SAFETY: The filter uses the first two bindings, and the sampler belongs to this device.
        let (pipeline, descriptor_layout) = unsafe {
            let layout = info.create_owned(device)?;
            let shader = shader_info.create_owned(device)?;
            let pipeline = Pipeline::builder_compute(*shader).descriptor_layout(&layout).build(engine)?;
            (pipeline, layout)
        };
        let code: &[u32] = if samples == vk::SampleCountFlags::TYPE_1 {
            include_spirv!("src/shaders/snapshot.comp.glsl", comp, glsl)
        } else {
            include_spirv!("src/shaders/snapshot.comp.glsl", comp, glsl, D MULTISAMPLED)
        };
        // SAFETY: The snapshot shader uses all three bindings. The sample count
        // and the layer switch are both 32-bit specialization constants.
        let shader = unsafe { vk::ShaderModuleCreateInfo::default().code(code).create_owned(device) }?;
        let entries = [0, 1].map(|id| vk::SpecializationMapEntry {
            constant_id: id,
            offset: id * 4,
            size: 4,
        });
        let build = |layer: bool| {
            let values = [samples.as_raw(), vk::Bool32::from(layer)];
            unsafe {
                Pipeline::builder_compute(*shader)
                    .descriptor_layout(&descriptor_layout)
                    .spec_constants(&entries, bytemuck::cast_slice(&values))
                    .build(engine)
            }
        };
        Ok(Self {
            samples,
            patch: PatchPipeline::new(engine)?,
            resolve: build(false)?,
            composite: build(true)?,
            downsample: pipeline,
            _descriptor_layout: descriptor_layout,
        })
    }
}

/// Per-image destination views for a reusable mip filter.
pub(super) struct FilteredMipChain {
    pub(super) filter: Arc<SnapshotPipelines>,
    views: Vec<VkOwned<vk::ImageView>>,
}

impl FilteredMipChain {
    /// The caller must retain the single-layer RGBA16F image until the views are
    /// dropped. It must support sampling and storage, with at least one level.
    #[cfg(feature = "scene")]
    pub(super) unsafe fn new(image: &VkImage, filter: Arc<SnapshotPipelines>) -> VulkanResult<Self> {
        let mut views = Vec::with_capacity((image.props().mip_levels - 1) as usize);
        for level in 1..image.props().mip_levels {
            // SAFETY: Each level is in range on this single-layer 2D image.
            views.push(unsafe { image.create_view_subresource(vk::ImageViewType::TYPE_2D, mip_range(level, 1)) }?);
        }
        Ok(Self { filter, views })
    }

    /// Both inputs must be shader-readable and the single-sample destination
    /// must be in GENERAL. The patch pass has published the indirect dispatch
    /// for level zero. The frame retains all inputs until completion.
    pub(super) unsafe fn write_base(
        &self, device: &VulkanDevice, cmd: vk::CommandBuffer, opaque: vk::ImageView, layer: Option<vk::ImageView>, dst: vk::ImageView,
        dispatch: &VkBuffer,
    ) -> VulkanResult<()> {
        let _label = device.command_label(cmd, c"Resolve transmission snapshot", [0.20, 0.55, 0.55, 1.0]);
        let input = |view| {
            vk::DescriptorImageInfo::default()
                .image_view(view)
                .image_layout(ImageState::COMPUTE_SAMPLED.layout)
        };
        let source = input(opaque);
        // Supply a valid descriptor even when the specialization removes the layer read.
        let blend = input(layer.unwrap_or(opaque));
        let target = vk::DescriptorImageInfo::default()
            .image_view(dst)
            .image_layout(ImageState::COMPUTE_STORAGE_WRITE.layout);
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(&source)),
            vk::WriteDescriptorSet::default()
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(slice::from_ref(&target)),
            vk::WriteDescriptorSet::default()
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(&blend)),
        ];
        let pipeline = if layer.is_some() {
            &self.filter.composite
        } else {
            &self.filter.resolve
        };
        unsafe {
            let mut compute = ComputeRecording::new(device, cmd);
            compute.bind_pipeline(pipeline)?;
            compute.push_descriptor_set(0, &writes)?;
            device.cmd_dispatch_indirect(cmd, dispatch.handle(), dispatch_offset(0));
            Ok(())
        }
    }

    /// The primary buffer is recording outside rendering. The single-layer RGBA16F
    /// image has been retained with this chain, and only its base level has live
    /// contents when visible. The patch pass has published an indirect dispatch
    /// for every mip. A hidden snapshot has no consumers in the late pass.
    pub(super) unsafe fn record(
        &self, device: &VulkanDevice, commands: vk::CommandBuffer, image: &VkImage, base_view: vk::ImageView, base: ImageState,
        dispatch: &VkBuffer,
    ) -> VulkanResult<()> {
        let _label = device.command_label(commands, c"Filter HDR mip chain", [0.24, 0.58, 0.48, 1.0]);
        let readable = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let writable = vk::ImageLayout::GENERAL;
        let sampled = ImageState {
            stages: vk::PipelineStageFlags2::COMPUTE_SHADER | vk::PipelineStageFlags2::FRAGMENT_SHADER,
            ..ImageState::FRAGMENT_SAMPLED
        };
        if self.views.is_empty() {
            // A 1x1 snapshot has no mip dispatches or remaining subresources.
            unsafe { image.cmd_transition_layout(commands, base, ImageState::FRAGMENT_SAMPLED) };
            return Ok(());
        }
        let initial = [
            base.barrier_to(sampled, image.handle(), mip_range(0, 1)),
            ImageState::UNDEFINED.barrier_to(
                ImageState::COMPUTE_STORAGE_WRITE,
                image.handle(),
                mip_range(1, self.views.len() as u32),
            ),
        ];
        // SAFETY: The first barrier publishes the snapshot to the filter and later sampling.
        // All other levels can be discarded because this frame will rewrite them.
        unsafe { device.cmd_pipeline_barrier2(commands, &vk::DependencyInfo::default().image_memory_barriers(&initial)) };
        let mut source_view = base_view;
        let mut compute = unsafe { ComputeRecording::new(device, commands) };
        unsafe { compute.bind_pipeline(&self.filter.downsample) }?;
        for (index, target_view) in self.views.iter().enumerate() {
            let source = vk::DescriptorImageInfo::default().image_view(source_view).image_layout(readable);
            let target = vk::DescriptorImageInfo::default().image_view(**target_view).image_layout(writable);
            let writes = [
                vk::WriteDescriptorSet::default()
                    .dst_binding(0)
                    .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .image_info(slice::from_ref(&source)),
                vk::WriteDescriptorSet::default()
                    .dst_binding(1)
                    .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                    .image_info(slice::from_ref(&target)),
            ];
            let written = ImageState::COMPUTE_STORAGE_WRITE.barrier_to(sampled, image.handle(), mip_range(index as u32 + 1, 1));
            // SAFETY: The views select disjoint levels. Publish this level before the next
            // dispatch reads it, and before the transmission fragment shader samples it.
            unsafe {
                compute.push_descriptor_set(0, &writes)?;
                device.cmd_dispatch_indirect(commands, dispatch.handle(), dispatch_offset(index as u32 + 1));
                device.cmd_pipeline_barrier2(
                    commands,
                    &vk::DependencyInfo::default().image_memory_barriers(slice::from_ref(&written)),
                );
            }
            source_view = **target_view;
        }
        Ok(())
    }
}

fn mip_range(base: u32, count: u32) -> vk::ImageSubresourceRange {
    vk::ImageSubresourceRange::default()
        .aspect_mask(vk::ImageAspectFlags::COLOR)
        .base_mip_level(base)
        .level_count(count)
        .layer_count(1)
}
