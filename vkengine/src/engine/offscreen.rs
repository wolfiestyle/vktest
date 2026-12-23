use super::downsample::FilteredMipChain;
pub(crate) use super::transmission::TransmissionCommands;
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
    pub(crate) commands: TransmissionCommands,
}

impl TransmissionFrame {
    /// Record after opaque rendering, before any snapshot or late draw commands.
    pub(super) unsafe fn patch_commands(&self, device: &VulkanDevice, cmd: vk::CommandBuffer) -> VulkanResult<()> {
        let props = self.snapshot.image.props();
        let extent = vk::Extent2D {
            width: props.width,
            height: props.height,
        };
        // SAFETY: The detector and late draw payloads retain all buffers for this frame.
        unsafe {
            self.snapshot.filtered_mips.filter.patch.record(
                device,
                cmd,
                &self.snapshot.visibility_dispatch,
                &self.commands,
                extent,
                props.mip_levels,
            )
        }
    }
}

#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub(super) enum SnapshotResolve {
    Attachment,
    Compute,
    Composite,
}

impl SnapshotResolve {
    pub(super) fn select(samples: vk::SampleCountFlags, redraw: bool, prefer_attachment_resolve: bool) -> Self {
        if redraw {
            Self::Composite
        } else if prefer_attachment_resolve && samples != vk::SampleCountFlags::TYPE_1 {
            Self::Attachment
        } else {
            Self::Compute
        }
    }
}

#[test]
fn attachment_resolve_requires_preference_msaa_and_no_redraw() {
    use SnapshotResolve::*;
    for prefer_attachment_resolve in [false, true] {
        assert_eq!(
            SnapshotResolve::select(vk::SampleCountFlags::TYPE_1, false, prefer_attachment_resolve),
            Compute
        );
        assert_eq!(
            SnapshotResolve::select(vk::SampleCountFlags::TYPE_1, true, prefer_attachment_resolve),
            Composite
        );
        for samples in [
            vk::SampleCountFlags::TYPE_2,
            vk::SampleCountFlags::TYPE_4,
            vk::SampleCountFlags::TYPE_8,
        ] {
            assert_eq!(SnapshotResolve::select(samples, true, prefer_attachment_resolve), Composite);
            assert_eq!(
                SnapshotResolve::select(samples, false, prefer_attachment_resolve),
                if prefer_attachment_resolve { Attachment } else { Compute }
            );
        }
    }
}

pub(crate) struct OpaqueSnapshot {
    // The pool and views must drop before the sampled image.
    #[cfg(feature = "scene")]
    _pool: VkOwned<vk::DescriptorPool>,
    pub(crate) descriptor: vk::DescriptorSet,
    #[cfg(feature = "scene")]
    _sampled_view: VkOwned<vk::ImageView>,
    base_view: VkOwned<vk::ImageView>,
    filtered_mips: FilteredMipChain,
    image: VkImage,
    blend_layer: Option<Attachment>,
    // Each in-flight snapshot owns its visibility word and indirect dispatch records.
    visibility_dispatch: crate::device::VkBuffer,
}

impl OpaqueSnapshot {
    #[cfg(feature = "scene")]
    pub(crate) fn visibility_descriptor(&self) -> vk::DescriptorBufferInfo {
        self.visibility_dispatch.descriptor_slice(0, size_of::<u32>() as u64)
    }

    /// The frame slot has completed. Clear only the visibility word, leaving
    /// the following dispatch records for the compute pass.
    pub(super) unsafe fn clear_visibility(&self, device: &VulkanDevice, cmd: vk::CommandBuffer) {
        let barrier = vk::BufferMemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::ALL_TRANSFER)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::FRAGMENT_SHADER)
            .dst_access_mask(vk::AccessFlags2::SHADER_STORAGE_READ | vk::AccessFlags2::SHADER_STORAGE_WRITE)
            .buffer(self.visibility_dispatch.handle())
            .size(size_of::<u32>() as u64);
        unsafe {
            device.cmd_fill_buffer(cmd, barrier.buffer, 0, barrier.size, 0);
            device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().buffer_memory_barriers(&[barrier]));
        }
    }

    #[cfg(feature = "scene")]
    pub(crate) fn mip_levels(&self) -> u32 {
        self.image.props().mip_levels
    }

    #[cfg(feature = "scene")]
    pub(crate) fn can_capture_blends(&self, samples: vk::SampleCountFlags) -> bool {
        self.blend_layer.is_some() && self.filtered_mips.filter.samples == samples
    }

    pub(super) fn blend_color_attachment(&self) -> vk::RenderingAttachmentInfo<'_> {
        let layer = self.blend_layer.as_ref().expect("missing snapshot blend layer");
        crate::swapchain::rendering_color_attachment(*layer.view, None, Some([0.; 4]))
    }

    pub(crate) fn lod_bias(&self) -> f32 {
        // Use finer mips to compensate for the wider binomial footprint.
        if self.image.props().mip_levels > 1 { -0.75 } else { 0.0 }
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
        unsafe {
            self.filtered_mips
                .record(device, commands, &self.image, *self.base_view, base, &self.visibility_dispatch)
        }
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

    /// Preserve the scene for the final pass. On Apple, resolve directly into
    /// the snapshot when there is no layer to composite.
    pub(super) unsafe fn opaque_color_attachment(
        &self, device: &VulkanDevice, commands: vk::CommandBuffer, clear: Option<[f32; 4]>, snapshot: &OpaqueSnapshot,
        resolve: SnapshotResolve,
    ) -> vk::RenderingAttachmentInfo<'_> {
        let color = self.color_attachment(clear).store_op(vk::AttachmentStoreOp::STORE);
        if resolve == SnapshotResolve::Attachment {
            debug_assert!(self.msaa.is_some());
            unsafe {
                device.transition_image_layout(
                    commands,
                    snapshot.image.handle(),
                    snapshot.base_range(),
                    ImageState::UNDEFINED,
                    ImageState::COLOR_ATTACHMENT,
                );
            }
            color.resolve_image_view(*snapshot.base_view)
        } else {
            color
                .resolve_mode(vk::ResolveModeFlags::NONE)
                .resolve_image_view(vk::ImageView::null())
        }
    }

    /// Start from the opaque contents and resolve the completed scene to HDR color.
    pub(super) fn resume_color_attachment(&self) -> vk::RenderingAttachmentInfo<'_> {
        crate::swapchain::rendering_color_attachment(*self.color.view, self.msaa.as_ref().map(|msaa| *msaa.view), None)
            .load_op(vk::AttachmentLoadOp::LOAD)
    }

    pub(super) unsafe fn prepare_snapshot_blends(&self, commands: vk::CommandBuffer, snapshot: &OpaqueSnapshot) {
        let layer = snapshot.blend_layer.as_ref().expect("missing snapshot blend layer");
        unsafe {
            layer
                .image
                .cmd_transition_layout(commands, ImageState::UNDEFINED, ImageState::COLOR_ATTACHMENT);
            self.reuse_depth(commands);
        }
    }

    /// The opaque scope and any layer redraw have ended. Publish the snapshot
    /// and restore the original color and depth for the late transparent pass.
    pub(super) unsafe fn finish_snapshot(
        &self, device: &VulkanDevice, commands: vk::CommandBuffer, snapshot: &OpaqueSnapshot, resolve: SnapshotResolve,
    ) -> VulkanResult<()> {
        debug_assert_eq!(self.target.samples(), snapshot.filtered_mips.filter.samples);
        let scene = self.msaa.as_ref().unwrap_or(&self.color);
        let color = ImageState::COLOR_ATTACHMENT;
        let sampled = ImageState::COMPUTE_SAMPLED;
        let storage = ImageState::COMPUTE_STORAGE_WRITE;
        unsafe {
            self.reuse_depth(commands);
            if resolve == SnapshotResolve::Attachment {
                debug_assert!(self.msaa.is_some());
                scene.image.cmd_transition_layout(commands, color, color);
                return snapshot.prepare_mips(device, commands, color);
            }
            // A cached layer may be left over from an earlier frame without being redrawn.
            let layer =
                (resolve == SnapshotResolve::Composite).then(|| snapshot.blend_layer.as_ref().expect("missing snapshot blend layer"));
            scene.image.cmd_transition_layout(commands, color, sampled);
            if let Some(layer) = layer {
                layer.image.cmd_transition_layout(commands, color, sampled);
            }
            device.transition_image_layout(
                commands,
                snapshot.image.handle(),
                snapshot.base_range(),
                ImageState::UNDEFINED,
                storage,
            );
            snapshot.filtered_mips.write_base(
                device,
                commands,
                *scene.view,
                layer.map(|l| *l.view),
                *snapshot.base_view,
                &snapshot.visibility_dispatch,
            )?;
            scene.image.cmd_transition_layout(commands, sampled, color);
            snapshot.prepare_mips(device, commands, storage)
        }
    }

    pub(super) unsafe fn reuse_depth(&self, commands: vk::CommandBuffer) {
        let layout = ImageState::DEPTH_ATTACHMENT;
        unsafe { self.depth.image.cmd_transition_layout(commands, layout, layout) };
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
    use crate::engine::downsample::SnapshotPipelines;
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
    const SNAPSHOT_USAGE: vk::ImageUsageFlags =
        vk::ImageUsageFlags::from_raw(HDR_OUTPUT_USAGE.as_raw() | vk::ImageUsageFlags::STORAGE.as_raw());

    fn visibility_dispatch_bytes(levels: u32) -> vk::DeviceSize {
        // One uint followed by tightly packed dispatch commands, including the base resolve.
        crate::engine::transmission::dispatch_offset(levels)
    }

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

    #[test]
    fn visibility_buffer_includes_the_base_resolve_and_every_mip() {
        for (width, height, bytes) in [(1, 1, 16), (3840, 2160, 148), (1, 4096, 160)] {
            let levels = snapshot_mip_levels(vk::Extent2D { width, height });
            assert_eq!(visibility_dispatch_bytes(levels), bytes);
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
        fn new(engine: &VulkanEngine, target: GraphicsPipelineTarget, extent: vk::Extent2D) -> VulkanResult<Self> {
            let samples = target.samples();
            let color = Attachment::new(
                engine,
                extent,
                target.color_format(),
                vk::SampleCountFlags::TYPE_1,
                HDR_OUTPUT_USAGE,
            )?;
            let msaa = (samples != vk::SampleCountFlags::TYPE_1)
                .then(|| Attachment::new(engine, extent, target.color_format(), samples, HDR_OUTPUT_USAGE))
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
        fn new(engine: &VulkanEngine, extent: vk::Extent2D, filter: Arc<SnapshotPipelines>, include_blends: bool) -> VulkanResult<Self> {
            let width = extent.width;
            let height = extent.height;
            let samples = filter.samples;
            let mip_levels = snapshot_mip_levels(extent);
            // All lower mip grids are bounded by level zero. The patch shader
            // assigns one lane to each mip of a nonempty 32-bit extent.
            let limits = engine.device.dev_info().max_compute_work_group_count;
            if width.div_ceil(8) > limits[0] || height.div_ceil(8) > limits[1] {
                return Err(VkError::invalid_argument(
                    "transmission snapshot",
                    "extent",
                    "dispatch exceeds device limits",
                ));
            }
            let params = ImageParams {
                width,
                height,
                format: HDR_SCENE_FORMAT,
                mip_levels,
                ..Default::default()
            };
            let mut image = engine
                .device
                .allocate_image(params, vk::ImageCreateFlags::empty(), SNAPSHOT_USAGE, MemoryLocation::GpuOnly)?;
            image.set_debug_name("HDR transmission snapshot");
            let mut visibility_dispatch = engine.device.allocate_gpu_buffer(
                visibility_dispatch_bytes(mip_levels),
                vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST | vk::BufferUsageFlags::INDIRECT_BUFFER,
            )?;
            visibility_dispatch.set_debug_name("Transmission visibility and snapshot dispatches");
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
            let filtered_mips = unsafe { FilteredMipChain::new(&image, filter) }?;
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
            let sampler = engine.get_sampler(SamplerOptions {
                mag_filter: vk::Filter::LINEAR,
                min_filter: vk::Filter::LINEAR,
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
                ?samples,
                include_blends,
                "Created HDR transmission snapshot"
            );
            let blend_layer = include_blends
                .then(|| {
                    let mut color = Attachment::new(engine, extent, HDR_SCENE_FORMAT, samples, HDR_OUTPUT_USAGE)?;
                    color.image.set_debug_name("Transmission blend layer");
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
                blend_layer,
                visibility_dispatch,
            })
        }
    }

    pub(crate) struct HdrCompositor {
        targets: [Option<Arc<HdrTarget>>; QUEUE_DEPTH],
        snapshots: [Option<Arc<OpaqueSnapshot>>; QUEUE_DEPTH],
        snapshot_pipelines: Option<Arc<SnapshotPipelines>>,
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
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE
                    | vk::FormatFeatureFlags::STORAGE_IMAGE
                    | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR,
            );
            if matches!(&format, Err(VkError::NoSupportedFormat { .. })) {
                return Ok(None);
            }
            format?;
            // Query the actual optimal-tiled image usages. The framebuffer limits alone
            // do not describe multisampled images that will also be sampled by compute.
            let supported_samples = sample_counts(engine, HDR_OUTPUT_USAGE)?;
            if !supported_samples.contains(samples | vk::SampleCountFlags::TYPE_1)
                || !sample_counts(engine, SNAPSHOT_USAGE)?.contains(vk::SampleCountFlags::TYPE_1)
            {
                return Ok(None);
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
                snapshot_pipelines: None,
                supported_samples,
                layout,
                shader,
                pipeline: None,
                commands: CmdBufferRing::new(&engine.device)?,
            }))
        }

        pub(crate) fn snapshot(&mut self, engine: &VulkanEngine, include_blends: bool) -> VulkanResult<Arc<OpaqueSnapshot>> {
            let samples = engine.swapchain.samples;
            let slot = &mut self.snapshots[(engine.get_current_frame() % QUEUE_DEPTH as u64) as usize];
            let extent = engine.swapchain.extent;
            if slot.as_ref().is_none_or(|snapshot| {
                snapshot.image.props().width != extent.width
                    || snapshot.image.props().height != extent.height
                    || snapshot.filtered_mips.filter.samples != samples
                    || (include_blends && snapshot.blend_layer.is_none())
            }) {
                let pipelines = match &self.snapshot_pipelines {
                    Some(pipelines) if pipelines.samples == samples => Arc::clone(pipelines),
                    _ => {
                        let pipelines = Arc::new(SnapshotPipelines::new(engine, samples)?);
                        self.snapshot_pipelines = Some(Arc::clone(&pipelines));
                        pipelines
                    }
                };
                *slot = Some(Arc::new(OpaqueSnapshot::new(engine, extent, pipelines, include_blends)?));
            }
            Ok(Arc::clone(slot.as_ref().unwrap()))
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
                *slot = Some(Arc::new(HdrTarget::new(engine, scene_target, extent)?));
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
