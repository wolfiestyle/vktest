use super::{SamplerOptions, VulkanEngine};
use crate::create::{CreateFromInfo, VkOwned};
use crate::device::{ComputeRecording, VkImage, VulkanDevice};
use crate::{Pipeline, VkError, VulkanResult};
use ash::vk;
use inline_spirv::include_spirv;
use std::{slice, sync::Arc};

/// A separable 4-tap binomial downsample, evaluated in one dispatch per RGBA16F mip.
pub(super) struct BlurMipDownsampler {
    pipeline: Pipeline,
    _descriptor_layout: VkOwned<vk::DescriptorSetLayout>,
}

impl BlurMipDownsampler {
    pub(super) fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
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
        ];
        let info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        let shader_info = vk::ShaderModuleCreateInfo::default().code(include_spirv!("src/shaders/downsample.comp.glsl", comp, glsl));
        // SAFETY: The shader and layout describe the two bindings above, and the sampler belongs to this device.
        let (pipeline, descriptor_layout) = unsafe {
            let layout = info.create_owned(device)?;
            let shader = shader_info.create_owned(device)?;
            let pipeline = Pipeline::builder_compute(*shader).descriptor_layout(&layout).build(engine)?;
            (pipeline, layout)
        };
        Ok(Self {
            pipeline,
            _descriptor_layout: descriptor_layout,
        })
    }
}

/// Per-image destination views for a reusable mip filter.
pub(super) struct FilteredMipChain {
    filter: Arc<BlurMipDownsampler>,
    views: Vec<VkOwned<vk::ImageView>>,
}

impl FilteredMipChain {
    /// The caller must retain the single-layer RGBA16F image until the views are
    /// dropped. It must support sampling and storage, with at least two levels.
    pub(super) unsafe fn new(image: &VkImage, filter: Arc<BlurMipDownsampler>) -> VulkanResult<Self> {
        let mut views = Vec::with_capacity((image.props().mip_levels - 1) as usize);
        for level in 1..image.props().mip_levels {
            // SAFETY: Each level is in range on this single-layer 2D image.
            views.push(unsafe { image.create_view_subresource(vk::ImageViewType::TYPE_2D, mip_range(level, 1)) }?);
        }
        Ok(Self { filter, views })
    }

    /// The primary buffer is recording outside rendering. The single-layer RGBA16F
    /// image has been retained with this chain, and only its base level has live
    /// contents. Base writes must come from a transfer or color attachment resolve.
    pub(super) unsafe fn record(
        &self, device: &VulkanDevice, commands: vk::CommandBuffer, image: &VkImage, base_view: vk::ImageView, base_layout: vk::ImageLayout,
    ) -> VulkanResult<()> {
        let (source_stage, source_access) = match base_layout {
            vk::ImageLayout::TRANSFER_DST_OPTIMAL => (vk::PipelineStageFlags::TRANSFER, vk::AccessFlags::TRANSFER_WRITE),
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
            ),
            _ => {
                return Err(VkError::invalid_argument(
                    "FilteredMipChain::record",
                    "base_layout",
                    "expected a copied or resolved image",
                ));
            }
        };
        let _label = device.command_label(commands, c"Filter HDR mip chain", [0.24, 0.58, 0.48, 1.0]);
        let readable = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        let writable = vk::ImageLayout::GENERAL;
        let readers = vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::FRAGMENT_SHADER;
        let barrier = vk::ImageMemoryBarrier::default()
            .image(image.handle())
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED);
        let initial = [
            barrier
                .old_layout(base_layout)
                .new_layout(readable)
                .src_access_mask(source_access)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .subresource_range(mip_range(0, 1)),
            barrier
                .old_layout(vk::ImageLayout::UNDEFINED)
                .new_layout(writable)
                .dst_access_mask(vk::AccessFlags::SHADER_WRITE)
                .subresource_range(mip_range(1, self.views.len() as u32)),
        ];
        // SAFETY: The first barrier publishes the opaque color to the filter and later sampling.
        // All other levels can be discarded because this frame will rewrite them.
        unsafe { device.cmd_pipeline_barrier(commands, source_stage, readers, vk::DependencyFlags::empty(), &[], &[], &initial) };
        let mut source_view = base_view;
        let mut size = image.props().size();
        let mut compute = unsafe { ComputeRecording::new(device, commands) };
        unsafe { compute.bind_pipeline(&self.filter.pipeline) }?;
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
            size = (size / 2).max(glam::UVec2::ONE);
            let written = barrier
                .old_layout(writable)
                .new_layout(readable)
                .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .subresource_range(mip_range(index as u32 + 1, 1));
            // SAFETY: The views select disjoint levels. Publish this level before the next
            // dispatch reads it, and before the transmission fragment shader samples it.
            unsafe {
                compute.push_descriptor_set(0, &writes)?;
                compute.dispatch([size.x.div_ceil(8), size.y.div_ceil(8), 1])?;
                device.cmd_pipeline_barrier(
                    commands,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    readers,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    slice::from_ref(&written),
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
