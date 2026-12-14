#[cfg(feature = "scene")]
use super::downsample::FilteredMipChain;
use super::{DrawPayload, VulkanEngine};
use crate::ImageState;
use crate::VulkanResult;
use crate::create::{CreateFromInfo, VkOwned};
use crate::device::{VkImage, VulkanDevice};
use crate::pipeline::GraphicsPipelineTarget;
use ash::vk;
use std::slice;
use std::sync::Arc;

struct Attachment {
    // Drop the view before its image.
    view: VkOwned<vk::ImageView>,
    image: VkImage,
}

pub(crate) struct HdrTarget {
    pub(crate) target: GraphicsPipelineTarget,
    extent: vk::Extent2D,
    color: Attachment,
    msaa: Option<Attachment>,
    depth: Attachment,
}

pub(crate) struct CompositeFrame {
    pub(crate) scene: Arc<HdrTarget>,
    pub(crate) draws: Vec<DrawPayload>,
    pub(crate) transmission: Option<TransmissionFrame>,
}

pub(crate) struct TransmissionFrame {
    pub(crate) snapshot: Arc<OpaqueSnapshot>,
    pub(crate) snapshot_blends: Option<DrawPayload>,
    pub(crate) late_draws: DrawPayload,
}

pub(crate) struct OpaqueSnapshot {
    // The pool and views must drop before the sampled image.
    #[cfg(feature = "scene")]
    _pool: VkOwned<vk::DescriptorPool>,
    pub(crate) descriptor: vk::DescriptorSet,
    #[cfg(feature = "scene")]
    _sampled_view: VkOwned<vk::ImageView>,
    base_view: VkOwned<vk::ImageView>,
    #[cfg(feature = "scene")]
    filtered_mips: Option<FilteredMipChain>,
    image: VkImage,
    blend_msaa: Option<Attachment>,
}

impl OpaqueSnapshot {
    #[cfg(feature = "scene")]
    pub(crate) fn mip_levels(&self) -> u32 {
        self.image.props().mip_levels
    }

    #[cfg(feature = "scene")]
    pub(crate) fn can_capture_blends(&self, samples: vk::SampleCountFlags) -> bool {
        if samples == vk::SampleCountFlags::TYPE_1 {
            self.image.usage().contains(vk::ImageUsageFlags::COLOR_ATTACHMENT)
        } else {
            self.blend_msaa_for_samples(samples).is_some()
        }
    }

    fn blend_msaa_for_samples(&self, samples: vk::SampleCountFlags) -> Option<&Attachment> {
        // The single-sample snapshot can survive an MSAA change with its old scratch attachment.
        self.blend_msaa.as_ref().filter(|msaa| msaa.image.props().samples == samples)
    }

    pub(super) fn blend_color_attachment(&self, samples: vk::SampleCountFlags) -> vk::RenderingAttachmentInfo<'_> {
        let msaa = self.blend_msaa_for_samples(samples).map(|msaa| *msaa.view);
        crate::swapchain::rendering_color_attachment(*self.base_view, msaa, None).load_op(vk::AttachmentLoadOp::LOAD)
    }

    pub(crate) fn lod_bias(&self) -> f32 {
        #[cfg(feature = "scene")]
        if self.filtered_mips.is_some() {
            // Use finer mips to compensate for the wider binomial footprint.
            return -0.75;
        }
        0.0
    }

    fn base_range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            level_count: 1,
            ..self.image.props().subresource_range()
        }
    }

    /// The base level contains the transmission background. The remaining mip levels may be discarded.
    pub(super) unsafe fn prepare_mips(&self, device: &VulkanDevice, commands: vk::CommandBuffer, base: ImageState) -> VulkanResult<()> {
        let _label = device.command_label(commands, c"Prepare transmission snapshot mips", [0.20, 0.55, 0.55, 1.0]);
        #[cfg(feature = "scene")]
        if let Some(filtered) = &self.filtered_mips {
            return unsafe { filtered.record(device, commands, &self.image, *self.base_view, base) };
        }

        let base_range = self.base_range();
        unsafe {
            if self.image.props().mip_levels > 1 {
                let remaining = vk::ImageSubresourceRange {
                    base_mip_level: 1,
                    level_count: self.image.props().mip_levels - 1,
                    ..base_range
                };
                device.transition_image_layout(
                    commands,
                    self.image.handle(),
                    remaining,
                    ImageState::UNDEFINED,
                    ImageState::BLIT_DST,
                );
            }
            self.image.cmd_generate_mipmaps(commands, base);
        }
        Ok(())
    }

    pub(super) fn create_layout(device: &Arc<VulkanDevice>) -> VulkanResult<VkOwned<vk::DescriptorSetLayout>> {
        let binding = vk::DescriptorSetLayoutBinding::default()
            .binding(0)
            .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
            .descriptor_count(1)
            .stage_flags(vk::ShaderStageFlags::FRAGMENT);
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(slice::from_ref(&binding));
        // SAFETY: The slice supplies one binding and no immutable samplers are referenced.
        unsafe { info.create_owned(device) }
    }
}

pub(crate) fn presentation_target(engine: &VulkanEngine) -> GraphicsPipelineTarget {
    GraphicsPipelineTarget::new(engine.swapchain.format, vk::Format::UNDEFINED, vk::SampleCountFlags::TYPE_1, false)
}

impl HdrTarget {
    pub(super) fn render_area(&self) -> vk::Rect2D {
        vk::Rect2D::default().extent(self.extent)
    }

    pub(super) fn color_attachment(&self, clear: Option<[f32; 4]>) -> vk::RenderingAttachmentInfo<'_> {
        let clear = clear.unwrap_or([0.0, 0.0, 0.0, 1.0]);
        crate::swapchain::rendering_color_attachment(*self.color.view, self.msaa.as_ref().map(|msaa| *msaa.view), Some(clear))
    }

    pub(super) fn depth_attachment(&self) -> vk::RenderingAttachmentInfo<'_> {
        crate::swapchain::rendering_depth_attachment(*self.depth.view, self.target.reverse_depth())
    }

    pub(super) fn opaque_color_attachment(&self, clear: Option<[f32; 4]>, snapshot: &OpaqueSnapshot) -> vk::RenderingAttachmentInfo<'_> {
        let mut color = self.color_attachment(clear).store_op(vk::AttachmentStoreOp::STORE);
        if self.msaa.is_some() {
            color = color.resolve_image_view(*snapshot.base_view);
        }
        color
    }

    /// Retain per-sample color for the copy to the snapshot blend pass.
    pub(super) fn stored_color_attachment(&self, clear: Option<[f32; 4]>) -> vk::RenderingAttachmentInfo<'_> {
        self.color_attachment(clear)
            .resolve_mode(vk::ResolveModeFlags::NONE)
            .resolve_image_view(vk::ImageView::null())
            .store_op(vk::AttachmentStoreOp::STORE)
    }

    /// Start from the opaque contents and resolve the completed scene to HDR color.
    pub(super) fn resume_color_attachment(&self) -> vk::RenderingAttachmentInfo<'_> {
        crate::swapchain::rendering_color_attachment(*self.color.view, self.msaa.as_ref().map(|msaa| *msaa.view), None)
            .load_op(vk::AttachmentLoadOp::LOAD)
    }

    /// After the opaque scope, capture level zero and make the snapshot sampleable.
    /// The scene attachments retain their opaque color and depth for the next scope.
    pub(super) unsafe fn capture_opaque(
        &self, device: &VulkanDevice, commands: vk::CommandBuffer, snapshot: &OpaqueSnapshot,
    ) -> VulkanResult<()> {
        let color_layout = ImageState::COLOR_ATTACHMENT;
        let transfer_dst = ImageState::COPY_DST;
        unsafe {
            let base_layout = if let Some(msaa) = &self.msaa {
                msaa.image.cmd_transition_layout(commands, color_layout, color_layout);
                color_layout
            } else {
                let _label = device.command_label(commands, c"Copy opaque scene to transmission snapshot", [0.20, 0.55, 0.55, 1.0]);
                Self::copy_scene_color(device, commands, &self.color.image, &snapshot.image, snapshot.base_range());
                transfer_dst
            };
            self.reuse_depth(commands);
            snapshot.prepare_mips(device, commands, base_layout)
        }
    }

    pub(super) unsafe fn prepare_snapshot_blends(&self, device: &VulkanDevice, commands: vk::CommandBuffer, snapshot: &OpaqueSnapshot) {
        let (source, destination) = if let Some(msaa) = &self.msaa {
            let blend_msaa = snapshot
                .blend_msaa_for_samples(self.target.samples())
                .expect("missing matching snapshot blend attachment");
            (&msaa.image, &blend_msaa.image)
        } else {
            (&self.color.image, &snapshot.image)
        };
        let range = vk::ImageSubresourceRange {
            level_count: 1,
            ..destination.props().subresource_range()
        };
        unsafe {
            Self::copy_scene_color(device, commands, source, destination, range);
            device.transition_image_layout(
                commands,
                destination.handle(),
                range,
                ImageState::COPY_DST,
                ImageState::COLOR_ATTACHMENT,
            );
            self.prepare_opaque_resolve(device, commands, snapshot);
            self.reuse_depth(commands);
        }
    }

    unsafe fn copy_scene_color(
        device: &VulkanDevice, commands: vk::CommandBuffer, source: &VkImage, destination: &VkImage, range: vk::ImageSubresourceRange,
    ) {
        let color = ImageState::COLOR_ATTACHMENT;
        let transfer_src = ImageState::COPY_SRC;
        let transfer_dst = ImageState::COPY_DST;
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let region = vk::ImageCopy::default()
            .src_subresource(layers)
            .dst_subresource(layers)
            .extent(source.props().extent());
        unsafe {
            source.cmd_transition_layout(commands, color, transfer_src);
            device.transition_image_layout(commands, destination.handle(), range, ImageState::UNDEFINED, transfer_dst);
            device.cmd_copy_image(
                commands,
                source.handle(),
                transfer_src.layout,
                destination.handle(),
                transfer_dst.layout,
                slice::from_ref(&region),
            );
            source.cmd_transition_layout(commands, transfer_src, color);
        }
    }

    pub(super) unsafe fn reuse_depth(&self, commands: vk::CommandBuffer) {
        let layout = ImageState::DEPTH_ATTACHMENT;
        unsafe { self.depth.image.cmd_transition_layout(commands, layout, layout) };
    }

    /// Prepare the snapshot's attachment view when the opaque scope resolves directly into it.
    pub(super) unsafe fn prepare_opaque_resolve(&self, device: &VulkanDevice, commands: vk::CommandBuffer, snapshot: &OpaqueSnapshot) {
        if self.msaa.is_some() {
            unsafe {
                device.transition_image_layout(
                    commands,
                    snapshot.image.handle(),
                    snapshot.base_range(),
                    ImageState::UNDEFINED,
                    ImageState::COLOR_ATTACHMENT,
                );
            }
        }
    }

    /// The submitting frame slot has completed, so all previous accesses to these images are finished.
    pub(super) unsafe fn begin_rendering(&self, commands: vk::CommandBuffer) {
        let color = ImageState::COLOR_ATTACHMENT;
        unsafe {
            self.color.image.cmd_transition_layout(commands, ImageState::UNDEFINED, color);
            if let Some(msaa) = &self.msaa {
                msaa.image.cmd_transition_layout(commands, ImageState::UNDEFINED, color);
            }
            self.depth
                .image
                .cmd_transition_layout(commands, ImageState::UNDEFINED, ImageState::DEPTH_ATTACHMENT);
        }
    }

    /// Publish the single-sampled color attachment after the HDR rendering scope ends.
    pub(super) unsafe fn finish_rendering(&self, commands: vk::CommandBuffer) {
        unsafe {
            self.color
                .image
                .cmd_transition_layout(commands, ImageState::COLOR_ATTACHMENT, ImageState::FRAGMENT_SAMPLED);
        }
    }
}

#[cfg(feature = "scene")]
pub(crate) use compositor::HdrCompositor;

#[cfg(feature = "scene")]
mod compositor {
    use super::*;
    use crate::create::CreateFromInfo;
    use crate::device::ImageParams;
    use crate::engine::downsample::BlurMipDownsampler;
    use crate::engine::{HDR_SCENE_FORMAT, QUEUE_DEPTH};
    use crate::tonemap::ToneMapParams;
    use crate::{CmdBufferRing, FormatInfo, Pipeline, PipelineMode, SamplerOptions, Shader, VkError, VulkanResult};
    use gpu_allocator::MemoryLocation;
    use inline_spirv::include_spirv;
    use std::slice;

    #[repr(C)]
    #[derive(Clone, Copy, bytemuck::Pod, bytemuck::Zeroable)]
    struct PresentationParams {
        tone_mapping: ToneMapParams,
        headroom: f32,
    }

    const HDR_OUTPUT_USAGE: vk::ImageUsageFlags =
        vk::ImageUsageFlags::from_raw(vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw() | vk::ImageUsageFlags::SAMPLED.as_raw());
    const HDR_COPY_USAGE: vk::ImageUsageFlags =
        vk::ImageUsageFlags::from_raw(HDR_OUTPUT_USAGE.as_raw() | vk::ImageUsageFlags::TRANSFER_SRC.as_raw());
    const SNAPSHOT_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
        vk::ImageUsageFlags::SAMPLED.as_raw() | vk::ImageUsageFlags::TRANSFER_DST.as_raw() | vk::ImageUsageFlags::TRANSFER_SRC.as_raw(),
    );
    const SNAPSHOT_BLEND_MSAA_USAGE: vk::ImageUsageFlags =
        vk::ImageUsageFlags::from_raw(vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw() | vk::ImageUsageFlags::TRANSFER_DST.as_raw());
    const SCENE_MSAA_COPY_USAGE: vk::ImageUsageFlags =
        vk::ImageUsageFlags::from_raw(vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw() | vk::ImageUsageFlags::TRANSFER_SRC.as_raw());

    fn snapshot_mip_levels(extent: vk::Extent2D) -> u32 {
        extent.width.max(extent.height).ilog2() + 1
    }

    fn sample_counts(engine: &VulkanEngine, usage: vk::ImageUsageFlags) -> VulkanResult<vk::SampleCountFlags> {
        match engine
            .device
            .image_format_limits(HDR_SCENE_FORMAT, usage, vk::ImageCreateFlags::empty())
        {
            Ok(limits) => Ok(limits.sample_counts),
            Err(VkError::InvalidArgument { .. }) => Ok(vk::SampleCountFlags::empty()),
            Err(error) => Err(error),
        }
    }

    impl Attachment {
        pub(super) fn new(
            engine: &VulkanEngine, extent: vk::Extent2D, format: vk::Format, samples: vk::SampleCountFlags, usage: vk::ImageUsageFlags,
        ) -> VulkanResult<Self> {
            let params = ImageParams {
                width: extent.width,
                height: extent.height,
                format,
                samples,
                ..Default::default()
            };
            let image = engine
                .device
                .allocate_image(params, vk::ImageCreateFlags::empty(), usage, MemoryLocation::GpuOnly)?;
            // SAFETY: These are single-layer 2D attachments. Attachment drops the view first.
            let view = unsafe { image.create_view(vk::ImageViewType::TYPE_2D) }?;
            Ok(Self { view, image })
        }
    }

    impl HdrTarget {
        fn new(
            engine: &VulkanEngine, target: GraphicsPipelineTarget, extent: vk::Extent2D, copyable_color: bool, copyable_msaa: bool,
        ) -> VulkanResult<Self> {
            let color = Attachment::new(
                engine,
                extent,
                target.color_format(),
                vk::SampleCountFlags::TYPE_1,
                if copyable_color && target.samples() == vk::SampleCountFlags::TYPE_1 {
                    HDR_COPY_USAGE
                } else {
                    HDR_OUTPUT_USAGE
                },
            )?;
            let msaa = (target.samples() != vk::SampleCountFlags::TYPE_1)
                .then(|| {
                    Attachment::new(
                        engine,
                        extent,
                        target.color_format(),
                        target.samples(),
                        if copyable_msaa {
                            SCENE_MSAA_COPY_USAGE
                        } else {
                            vk::ImageUsageFlags::COLOR_ATTACHMENT
                        },
                    )
                })
                .transpose()?;
            let depth = Attachment::new(
                engine,
                extent,
                target.depth_format(),
                target.samples(),
                vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            )?;
            Ok(Self {
                target,
                extent,
                color,
                msaa,
                depth,
            })
        }
    }

    impl OpaqueSnapshot {
        fn new(
            engine: &VulkanEngine, extent: vk::Extent2D, usage: vk::ImageUsageFlags, downsampler: Option<Arc<BlurMipDownsampler>>,
            blend_samples: Option<vk::SampleCountFlags>,
        ) -> VulkanResult<Self> {
            let width = extent.width;
            let height = extent.height;
            let mip_levels = if downsampler.is_some() || engine.device.supports_mipmap_blits(HDR_SCENE_FORMAT) {
                snapshot_mip_levels(extent)
            } else {
                1
            };
            let params = ImageParams {
                width,
                height,
                format: HDR_SCENE_FORMAT,
                mip_levels,
                ..Default::default()
            };
            let mut image = engine
                .device
                .allocate_image(params, vk::ImageCreateFlags::empty(), usage, MemoryLocation::GpuOnly)?;
            image.set_debug_name("HDR transmission snapshot");
            let base_range = vk::ImageSubresourceRange {
                level_count: 1,
                ..params.subresource_range()
            };
            // SAFETY: These 2D views reference the base mip for resolves and the full mip chain for sampling.
            let (base_view, sampled_view) = unsafe {
                (
                    image.create_view_subresource(vk::ImageViewType::TYPE_2D, base_range)?,
                    image.create_view(vk::ImageViewType::TYPE_2D)?,
                )
            };
            // SAFETY: The snapshot owns the image and drops the filtered mip views first.
            let filtered_mips = downsampler
                .map(|filter| unsafe { FilteredMipChain::new(&image, filter) })
                .transpose()?;
            let pool_size = vk::DescriptorPoolSize {
                ty: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 1,
            };
            let pool_info = vk::DescriptorPoolCreateInfo::default()
                .max_sets(1)
                .pool_sizes(slice::from_ref(&pool_size));
            // SAFETY: The pool is new and local, and the layout belongs to the device.
            let pool = unsafe { pool_info.create_owned(&engine.device) }?;
            let descriptor = unsafe { pool.allocate_sets(slice::from_ref(&*engine.transmission_desc_layout)) }?[0];
            let filter = if engine.device.supports_linear_sampling(HDR_SCENE_FORMAT) {
                vk::Filter::LINEAR
            } else {
                vk::Filter::NEAREST
            };
            let sampler = engine.get_sampler(SamplerOptions {
                mag_filter: filter,
                min_filter: filter,
                mipmapping: mip_levels > 1,
                wrap_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                wrap_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
                ..Default::default()
            })?;
            let info = vk::DescriptorImageInfo::default()
                .sampler(sampler)
                .image_view(*sampled_view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            let write = vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(&info));
            // SAFETY: The set is unused. Sampling happens after the primary populates and transitions the image.
            unsafe { engine.device.update_descriptor_sets(slice::from_ref(&write), &[]) };
            tracing::debug!(
                width,
                height,
                mip_levels,
                filtered = filtered_mips.is_some(),
                "Created HDR transmission snapshot"
            );
            let blend_msaa = blend_samples
                .filter(|&samples| samples != vk::SampleCountFlags::TYPE_1)
                .map(|samples| {
                    let mut color = Attachment::new(engine, extent, HDR_SCENE_FORMAT, samples, SNAPSHOT_BLEND_MSAA_USAGE)?;
                    color.image.set_debug_name("MSAA transmission snapshot blend color");
                    Ok::<_, VkError>(color)
                })
                .transpose()?;
            Ok(Self {
                _pool: pool,
                descriptor,
                _sampled_view: sampled_view,
                base_view,
                filtered_mips,
                image,
                blend_msaa,
            })
        }
    }

    pub(crate) struct HdrCompositor {
        targets: [Option<Arc<HdrTarget>>; QUEUE_DEPTH],
        snapshots: [Option<Arc<OpaqueSnapshot>>; QUEUE_DEPTH],
        downsampler: Option<Arc<BlurMipDownsampler>>,
        snapshot_copy: bool,
        snapshot_resolve: bool,
        snapshot_blend_samples: vk::SampleCountFlags,
        pub(crate) supported_samples: vk::SampleCountFlags,
        layout: VkOwned<vk::DescriptorSetLayout>,
        shader: Shader,
        pipeline: Option<(GraphicsPipelineTarget, Arc<Pipeline>)>,
        commands: CmdBufferRing,
    }

    impl HdrCompositor {
        pub(crate) fn new_if_supported(engine: &VulkanEngine, samples: vk::SampleCountFlags) -> VulkanResult<Option<Self>> {
            let format = engine.device.find_supported_format(
                &[HDR_SCENE_FORMAT],
                vk::ImageTiling::OPTIMAL,
                vk::FormatFeatureFlags::COLOR_ATTACHMENT
                    | vk::FormatFeatureFlags::COLOR_ATTACHMENT_BLEND
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE,
            );
            if matches!(&format, Err(VkError::NoSupportedFormat { .. })) {
                return Ok(None);
            }
            format?;
            let supported_samples = sample_counts(engine, vk::ImageUsageFlags::COLOR_ATTACHMENT)?;
            if !supported_samples.contains(samples) || !sample_counts(engine, HDR_OUTPUT_USAGE)?.contains(vk::SampleCountFlags::TYPE_1) {
                return Ok(None);
            }
            let snapshot_copy = sample_counts(engine, HDR_COPY_USAGE)?.contains(vk::SampleCountFlags::TYPE_1)
                && sample_counts(engine, SNAPSHOT_USAGE)?.contains(vk::SampleCountFlags::TYPE_1);
            let snapshot_resolve =
                sample_counts(engine, SNAPSHOT_USAGE | vk::ImageUsageFlags::COLOR_ATTACHMENT)?.contains(vk::SampleCountFlags::TYPE_1);
            let mut snapshot_blend_samples = vk::SampleCountFlags::empty();
            if snapshot_resolve {
                snapshot_blend_samples = sample_counts(engine, SCENE_MSAA_COPY_USAGE)?
                    & sample_counts(engine, SNAPSHOT_BLEND_MSAA_USAGE)?
                    & !vk::SampleCountFlags::TYPE_1;
                if snapshot_copy {
                    snapshot_blend_samples |= vk::SampleCountFlags::TYPE_1;
                }
            }
            let sampler = engine.get_sampler(SamplerOptions::from(vk::Filter::NEAREST))?;
            let bindings = [vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .immutable_samplers(slice::from_ref(&sampler))];
            let info = vk::DescriptorSetLayoutCreateInfo::default()
                .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
                .bindings(&bindings);
            // SAFETY: The bindings supply the count and the sampler belongs to the engine device.
            let layout = unsafe { info.create_owned(&engine.device) }?;
            // SAFETY: Both modules are compiled from the engine's fullscreen shaders.
            let shader = unsafe {
                Shader::new(
                    &engine.device,
                    include_spirv!("src/shaders/fullscreen.vert.glsl", vert, glsl),
                    include_spirv!("src/shaders/composite.frag.glsl", frag, glsl),
                )
            }?;
            Ok(Some(Self {
                targets: Default::default(),
                snapshots: Default::default(),
                downsampler: None,
                snapshot_copy,
                snapshot_resolve,
                snapshot_blend_samples,
                supported_samples,
                layout,
                shader,
                pipeline: None,
                commands: CmdBufferRing::new(&engine.device)?,
            }))
        }

        pub(crate) fn snapshot(&mut self, engine: &VulkanEngine, include_blends: bool) -> VulkanResult<Option<Arc<OpaqueSnapshot>>> {
            let samples = engine.swapchain.samples;
            let resolve = samples != vk::SampleCountFlags::TYPE_1;
            if (resolve && !self.snapshot_resolve) || (!resolve && !self.snapshot_copy) {
                return Ok(None);
            }
            let slot = &mut self.snapshots[(engine.get_current_frame() % QUEUE_DEPTH as u64) as usize];
            let extent = engine.swapchain.extent;
            let blend_samples = (include_blends && self.snapshot_blend_samples.contains(samples)).then_some(samples);
            let usage = if resolve || blend_samples.is_some() {
                SNAPSHOT_USAGE | vk::ImageUsageFlags::COLOR_ATTACHMENT
            } else {
                SNAPSHOT_USAGE
            };
            if slot.as_ref().is_none_or(|snapshot| {
                snapshot.image.props().width != extent.width
                    || snapshot.image.props().height != extent.height
                    || !snapshot.image.usage().contains(usage)
                    || blend_samples.is_some_and(|samples| !snapshot.can_capture_blends(samples))
            }) {
                let storage_usage = usage | vk::ImageUsageFlags::STORAGE;
                let levels = snapshot_mip_levels(extent);
                let use_filter = if levels > 1 && engine.device.supports_linear_sampling(HDR_SCENE_FORMAT) {
                    match engine
                        .device
                        .image_format_limits(HDR_SCENE_FORMAT, storage_usage, vk::ImageCreateFlags::empty())
                    {
                        Ok(limits) => {
                            levels <= limits.max_mip_levels
                                && extent.width <= limits.max_extent.width
                                && extent.height <= limits.max_extent.height
                                && limits.sample_counts.contains(vk::SampleCountFlags::TYPE_1)
                        }
                        Err(VkError::InvalidArgument { .. }) => false,
                        Err(error) => return Err(error),
                    }
                } else {
                    false
                };
                let snapshot = if use_filter {
                    let filter = match &self.downsampler {
                        Some(filter) => filter,
                        None => self.downsampler.insert(Arc::new(BlurMipDownsampler::new(engine)?)),
                    };
                    OpaqueSnapshot::new(engine, extent, storage_usage, Some(Arc::clone(filter)), blend_samples)?
                } else {
                    OpaqueSnapshot::new(engine, extent, usage, None, blend_samples)?
                };
                *slot = Some(Arc::new(snapshot));
            }
            Ok(slot.clone())
        }

        pub(crate) fn record(&mut self, engine: &VulkanEngine, hdr_headroom: f32) -> VulkanResult<CompositeFrame> {
            let slot = &mut self.targets[(engine.get_current_frame() % QUEUE_DEPTH as u64) as usize];
            let extent = engine.swapchain.extent;
            let scene_target = GraphicsPipelineTarget::new(
                HDR_SCENE_FORMAT,
                engine.swapchain.depth_format,
                engine.swapchain.samples,
                engine.reverse_depth,
            );
            if slot
                .as_ref()
                .is_none_or(|frame| frame.extent != extent || frame.target != scene_target)
            {
                *slot = Some(Arc::new(HdrTarget::new(
                    engine,
                    scene_target,
                    extent,
                    self.snapshot_copy,
                    self.snapshot_blend_samples.contains(scene_target.samples()),
                )?));
            }
            let scene = Arc::clone(slot.as_ref().unwrap());
            let target = presentation_target(engine);
            if self.pipeline.as_ref().is_none_or(|(cached, _)| *cached != target) {
                let entries = [vk::SpecializationMapEntry {
                    constant_id: 0,
                    offset: 0,
                    size: size_of::<vk::Bool32>(),
                }];
                let srgb = vk::Bool32::from(FormatInfo::is_srgb(target.color_format()));
                let push_constants = [vk::PushConstantRange {
                    stage_flags: vk::ShaderStageFlags::FRAGMENT,
                    offset: 0,
                    size: size_of::<PresentationParams>() as u32,
                }];
                let builder = Pipeline::builder_graphics(&self.shader)
                    .descriptor_layout(&self.layout)
                    .push_constants(&push_constants)
                    .spec_constants(&entries, bytemuck::bytes_of(&srgb))
                    .mode(PipelineMode::Fullscreen);
                // SAFETY: The shaders and layout are live on the device and match this color-only target.
                self.pipeline = Some((target, Arc::new(unsafe { builder.build_for_target(engine, target) }?)));
            }
            let mut draw = self.commands.begin_draw_for_target(engine, target)?;
            draw.bind_pipeline(&self.pipeline.as_ref().unwrap().1)?;
            draw.keep_alive(scene.clone());
            let cmd = draw.command_buffer();
            let image = vk::DescriptorImageInfo::default()
                .image_view(*scene.color.view)
                .image_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
            // SAFETY: The draw retains the image and pipeline. The primary transitions the
            // resolved color before executing this payload in the presentation rendering scope.
            unsafe {
                engine.device.cmd_set_viewport(cmd, 0, &[engine.swapchain.viewport()]);
                engine.device.cmd_set_scissor(cmd, 0, &[engine.swapchain.extent_rect()]);
                draw.push_descriptor_set(
                    0,
                    &[vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(slice::from_ref(&image))],
                )?;
                draw.push_constant_block(&PresentationParams {
                    tone_mapping: engine.output_tone_mapping(),
                    headroom: hdr_headroom,
                })?;
                engine.device.cmd_draw(cmd, 3, 1, 0, 0);
            }
            Ok(CompositeFrame {
                scene,
                draws: vec![draw.finish()?],
                transmission: None,
            })
        }
    }
}

// The scratch pair is reused serially across all faces and submissions.
#[cfg(feature = "scene")]
pub(crate) const PROBE_FORMAT: vk::Format = vk::Format::R32G32_UINT;
pub(crate) const PROBE_SIZE: u32 = 16;
pub(crate) const FACE_BYTES: u64 = PROBE_SIZE as u64 * PROBE_SIZE as u64 * 8;

pub(crate) struct ProbeTarget {
    pub(crate) target: GraphicsPipelineTarget,
    color: Attachment,
    depth: Attachment,
}

impl ProbeTarget {
    #[cfg(feature = "scene")]
    pub(crate) fn new(engine: &VulkanEngine) -> VulkanResult<Self> {
        let extent = vk::Extent2D {
            width: PROBE_SIZE,
            height: PROBE_SIZE,
        };
        let samples = vk::SampleCountFlags::TYPE_1;
        let depth = vk::Format::D16_UNORM;
        Ok(Self {
            target: GraphicsPipelineTarget::new(PROBE_FORMAT, depth, samples, false),
            color: Attachment::new(
                engine,
                extent,
                PROBE_FORMAT,
                samples,
                vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
            )?,
            depth: Attachment::new(engine, extent, depth, samples, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT)?,
        })
    }
}

pub(crate) struct ProbeCapture {
    pub(crate) target: Arc<ProbeTarget>,
    pub(crate) faces: Vec<DrawPayload>,
    pub(crate) samples: Arc<crate::device::VkBuffer>,
    pub(crate) probe: u32,
}

impl ProbeCapture {
    pub(super) unsafe fn record(&self, engine: &VulkanEngine, cmd: vk::CommandBuffer) {
        let target = &self.target;
        let device = engine.device();
        let area = vk::Rect2D::default().extent(vk::Extent2D {
            width: PROBE_SIZE,
            height: PROBE_SIZE,
        });
        let color = crate::swapchain::rendering_color_attachment(*target.color.view, None, Some([0.0; 4]));
        let depth = crate::swapchain::rendering_depth_attachment(*target.depth.view, false);
        let layers = vk::ImageSubresourceLayers::default()
            .aspect_mask(vk::ImageAspectFlags::COLOR)
            .layer_count(1);
        let extent = vk::Extent3D {
            width: PROBE_SIZE,
            height: PROBE_SIZE,
            depth: 1,
        };
        let reuse = vk::MemoryBarrier2::default()
            .src_stage_mask(
                vk::PipelineStageFlags2::COPY
                    | vk::PipelineStageFlags2::EARLY_FRAGMENT_TESTS
                    | vk::PipelineStageFlags2::LATE_FRAGMENT_TESTS,
            )
            .src_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::ALL_GRAPHICS)
            .dst_access_mask(vk::AccessFlags2::DEPTH_STENCIL_ATTACHMENT_WRITE | vk::AccessFlags2::COLOR_ATTACHMENT_WRITE);
        for (face, draw) in self.faces.iter().enumerate() {
            let offset = (6 * u64::from(self.probe) + face as u64) * FACE_BYTES;
            let region = vk::BufferImageCopy::default()
                .image_subresource(layers)
                .image_extent(extent)
                .buffer_offset(offset);
            // Discard both attachments after the previous copy and depth writes finish.
            unsafe {
                device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&[reuse]));
                target
                    .color
                    .image
                    .cmd_transition_layout(cmd, ImageState::UNDEFINED, ImageState::COLOR_ATTACHMENT);
                target
                    .depth
                    .image
                    .cmd_transition_layout(cmd, ImageState::UNDEFINED, ImageState::DEPTH_ATTACHMENT);
                engine.record_draw_scope(cmd, area, slice::from_ref(draw), &color, Some(&depth));
                target
                    .color
                    .image
                    .cmd_transition_layout(cmd, ImageState::COLOR_ATTACHMENT, ImageState::COPY_SRC);
                device.cmd_copy_image_to_buffer(
                    cmd,
                    target.color.image.handle(),
                    ImageState::COPY_SRC.layout,
                    self.samples.handle(),
                    &[region],
                );
            }
        }
    }
}
