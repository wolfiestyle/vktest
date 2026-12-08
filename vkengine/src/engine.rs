use crate::camera::Camera;
use crate::create::{CreateFromInfo, VkOwned};
use crate::device::{CubeData, ImageData, MappedMemory, TimelineSemaphore, VkBuffer, VulkanDevice};
use crate::instance::{DeviceSelection, VULKAN_VERSION, VkVersion};
use crate::pipeline::{GraphicsPipelineBuilder, GraphicsPipelineTarget, Pipeline};
use crate::renderer::{LightData, MeshPipelineCache};
use crate::swapchain::Swapchain;
use crate::texture::Texture;
use crate::types::{ErrorDescription, VkError, VulkanResult};
use crate::window_surface::{Surface, WindowSurfaceOwner};
use ash::vk;
use glam::{Mat4, UVec2};
use std::slice;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};
use std::time::{Duration, Instant};

mod compute;
pub use compute::{ComputeCommands, ComputeContext, ComputePayload};
#[cfg(feature = "scene")]
mod downsample;
pub(crate) mod offscreen;
use offscreen::{CompositeFrame, OpaqueSnapshot, presentation_target};

const SWAPCHAIN_IMAGE_COUNT: u32 = 3;
pub(crate) const HDR_SCENE_FORMAT: vk::Format = vk::Format::R16G16B16A16_SFLOAT;
pub(crate) const DEFAULT_MSAA_SAMPLES: u32 = 4;
pub(crate) const DEFAULT_VSYNC: bool = true;
pub const QUEUE_DEPTH: usize = 3;
pub const MAX_LIGHTS: usize = 16;

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum SwapchainRebuildReason {
    WindowResized,
    MsaaChangeRequested,
    VsyncChangeRequested,
    AcquireOutOfDate,
    PresentOutOfDate,
    AcquireSuboptimal,
    PresentSuboptimal,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum FrameSkipReason {
    SurfaceNotDrawable,
    SwapchainRebuiltBeforeSubmission,
    AcquireOutOfDate,
    PresentOutOfDate,
}

struct FrameDraws {
    scene: Vec<DrawPayload>,
    clear_color: Option<[f32; 4]>,
    composite: Option<CompositeFrame>,
}

fn next_swapchain_generation() -> u64 {
    // Payloads can cross engine boundaries, so all engines share the counter.
    static NEXT_GENERATION: AtomicU64 = AtomicU64::new(1);
    NEXT_GENERATION
        .try_update(Ordering::Relaxed, Ordering::Relaxed, |n| n.checked_add(1))
        .expect("swapchain generation counter exhausted")
}

#[derive(Debug)]
pub struct VulkanEngine {
    pub(crate) device: Arc<VulkanDevice>,
    window_size: UVec2,
    swapchain_rebuild_reasons: Vec<SwapchainRebuildReason>,
    swapchain_generation: u64,
    last_frame_skip_reason: Option<FrameSkipReason>,
    pub(crate) swapchain: Swapchain,
    pub(crate) reverse_depth: bool,
    main_cmd_buffers: CmdBufferRing,
    frame_state: Vec<FrameState>,
    current_frame: u64,
    default_texture: Texture,
    default_normalmap: Texture,
    pub(crate) pipeline_cache: VkOwned<vk::PipelineCache>,
    pub(crate) mesh_pipelines: Mutex<MeshPipelineCache>,
    pbr_desc_layout: VkOwned<vk::DescriptorSetLayout>,
    pub(crate) transmission_desc_layout: VkOwned<vk::DescriptorSetLayout>,
    prev_frame_time: Instant,
    last_frame_time: Instant,
    cpu_preparation_started: Option<Instant>,
    cpu_time: Duration,
    gpu_time: Option<u64>,
    pub camera: Camera,
    pub projection: Mat4,
    pub view_proj: Mat4,
    pub lights: Vec<LightData>,
    pub(crate) uploaded_light_count: u32,
    pub(crate) light_buffer: UploadBuffer,
}

impl VulkanEngine {
    /// Creates an engine that retains the window and its display for the surface lifetime.
    pub fn new<W>(window: Arc<W>, app_name: &str, device_selection: DeviceSelection) -> VulkanResult<Self>
    where
        W: WindowSurfaceOwner,
    {
        Self::new_with_settings(window, app_name, device_selection, DEFAULT_MSAA_SAMPLES, DEFAULT_VSYNC)
    }

    pub(crate) fn new_with_settings<W>(
        window: Arc<W>, app_name: &str, device_selection: DeviceSelection, msaa_samples: u32, vsync: bool,
    ) -> VulkanResult<Self>
    where
        W: WindowSurfaceOwner,
    {
        let window_size = window.window_size().into();
        let surface = Surface::new(window, app_name)?;
        let device = Arc::new(VulkanDevice::new(&surface, device_selection)?);
        let dev_info = device.dev_info();
        let depth_format = device.find_depth_format(false)?;
        let msaa_samples = Self::checked_msaa_samples(msaa_samples, dev_info.msaa_support)?;
        let gpu_timing = dev_info.timestamp_valid_bits != 0;
        tracing::debug!(
            device = %dev_info.name,
            instance_api_version = %VkVersion(VULKAN_VERSION),
            device_api_version = %VkVersion({
                // SAFETY: The selected physical device belongs to this instance.
                unsafe { device.instance.get_physical_device_properties(dev_info.phys_dev) }.api_version
            }),
            graphics_queue_family = dev_info.graphics_idx,
            present_queue_family = dev_info.present_idx,
            supported_msaa_samples = ?dev_info.msaa_support,
            msaa_samples = msaa_samples.as_raw(),
            gpu_timing,
            "Configured Vulkan device"
        );
        let swapchain = Swapchain::new(
            &device,
            surface,
            window_size,
            SWAPCHAIN_IMAGE_COUNT,
            depth_format,
            msaa_samples,
            vsync,
        )?;
        let reverse_depth = swapchain.has_float_depth();
        tracing::debug!(color_format = ?swapchain.format, ?depth_format, reverse_depth, "Configured render target formats");

        let main_cmd_buffers = CmdBufferRing::new_with_level(&device, vk::CommandBufferLevel::PRIMARY)?;
        let frame_state = (0..QUEUE_DEPTH)
            .map(|_| FrameState::new(&device, gpu_timing))
            .collect::<Result<Vec<_>, _>>()?;

        let default_texture = Texture::new(
            &device,
            UVec2::ONE,
            vk::Format::R8G8B8A8_UNORM,
            ImageData::Single(&[255; 4]),
            Some(vk::Filter::NEAREST.into()),
            Default::default(),
        )?;
        let default_normalmap = Texture::new(
            &device,
            UVec2::ONE,
            vk::Format::R8G8B8A8_UNORM,
            ImageData::Single(&[128, 128, 255, 255]),
            Some(vk::Filter::NEAREST.into()),
            Default::default(),
        )?;

        // TODO: save/load cache data
        let info = vk::PipelineCacheCreateInfo::default();
        // SAFETY: An empty cache has no initial-data pointer or external handles.
        let pipeline_cache = unsafe { info.create_owned(&device) }?;
        let image_desc_layout = Self::pbr_descriptor_layout(&device)?;
        let transmission_desc_layout = OpaqueSnapshot::create_layout(&device)?;

        let camera = Camera::default();
        let now = Instant::now();

        let light_buffer = UploadBuffer::new(
            &device,
            (std::mem::size_of::<LightData>() * MAX_LIGHTS) as _,
            vk::BufferUsageFlags::STORAGE_BUFFER,
            "LightData",
        )?;

        Ok(Self {
            device,
            window_size,
            swapchain_rebuild_reasons: Vec::new(),
            swapchain_generation: next_swapchain_generation(),
            last_frame_skip_reason: None,
            swapchain,
            reverse_depth,
            main_cmd_buffers,
            frame_state,
            current_frame: 0,
            default_texture,
            default_normalmap,
            pipeline_cache,
            mesh_pipelines: Default::default(),
            pbr_desc_layout: image_desc_layout,
            transmission_desc_layout,
            prev_frame_time: now,
            last_frame_time: now,
            cpu_preparation_started: None,
            cpu_time: Default::default(),
            gpu_time: None,
            camera,
            projection: Mat4::IDENTITY,
            view_proj: Mat4::IDENTITY,
            lights: vec![],
            uploaded_light_count: 0,
            light_buffer,
        })
    }

    fn pbr_descriptor_layout(device: &Arc<VulkanDevice>) -> VulkanResult<VkOwned<vk::DescriptorSetLayout>> {
        let bindings = [
            // color
            vk::DescriptorSetLayoutBinding::default()
                .binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // metallic roughness
            vk::DescriptorSetLayoutBinding::default()
                .binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // normal
            vk::DescriptorSetLayoutBinding::default()
                .binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // emissive
            vk::DescriptorSetLayoutBinding::default()
                .binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // occlusion
            vk::DescriptorSetLayoutBinding::default()
                .binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            vk::DescriptorSetLayoutBinding::default()
                .binding(5)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::VERTEX),
            // transmission
            vk::DescriptorSetLayoutBinding::default()
                .binding(6)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
            // volume thickness
            vk::DescriptorSetLayoutBinding::default()
                .binding(7)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::FRAGMENT),
        ];
        let info = vk::DescriptorSetLayoutCreateInfo::default().bindings(&bindings);
        // SAFETY: The binding slice contains distinct binding numbers and no immutable sampler pointers.
        let mut desc_layout = unsafe { info.create_owned(device) }?;
        desc_layout.set_debug_name("PBR desc layout");
        Ok(desc_layout)
    }

    pub fn pbr_desc_layout(&self) -> vk::DescriptorSetLayout {
        *self.pbr_desc_layout
    }

    #[inline]
    pub fn instance(&self) -> &ash::Instance {
        &self.device.instance
    }

    #[inline]
    pub fn device(&self) -> &Arc<VulkanDevice> {
        &self.device
    }

    /// The engine's shared white fallback texture.
    pub fn default_texture(&self) -> &Texture {
        &self.default_texture
    }

    /// The engine's shared flat tangent-space normal map.
    pub fn default_normalmap(&self) -> &Texture {
        &self.default_normalmap
    }

    /// Access the current target for a late draw. Prepare the frame first if it may need recreation.
    pub fn overlay_context(&self) -> OverlayContext<'_> {
        self.draw_context(GraphicsPipelineTarget::from_engine(self))
    }

    pub(crate) fn draw_context(&self, target: GraphicsPipelineTarget) -> OverlayContext<'_> {
        OverlayContext { engine: self, target }
    }

    /// Access the device and recording entry point for pre-scene compute passes.
    pub fn compute_context(&self) -> ComputeContext<'_> {
        ComputeContext { engine: self }
    }

    /// Number of mesh pipeline variants currently cached across render targets.
    pub fn cached_mesh_pipeline_count(&self) -> usize {
        self.mesh_pipelines.lock().unwrap().len()
    }

    pub fn resize(&mut self, width: u32, height: u32) {
        let new_size = UVec2::new(width, height);
        if new_size != self.window_size {
            tracing::debug!(width, height, "Window resize requested");
            self.window_size = new_size;
            self.request_swapchain_rebuild(SwapchainRebuildReason::WindowResized);
        }
    }

    /// Whether the last reported window size has a zero dimension.
    pub fn is_window_hidden(&self) -> bool {
        self.window_size.x == 0 || self.window_size.y == 0
    }

    /// Refreshes the swapchain before recording draw commands. Returns false when
    /// the surface has no drawable extent yet. Starts timing CPU preparation on success.
    pub fn prepare_frame(&mut self) -> VulkanResult<bool> {
        self.prepare_frame_with_settings(self.swapchain.samples, self.swapchain.vsync)
    }

    fn request_swapchain_rebuild(&mut self, reason: SwapchainRebuildReason) {
        if !self.swapchain_rebuild_reasons.contains(&reason) {
            self.swapchain_rebuild_reasons.push(reason);
        }
    }

    fn recreate_swapchain(&mut self, samples: vk::SampleCountFlags, vsync: bool) -> VulkanResult<()> {
        if samples != self.swapchain.samples {
            self.request_swapchain_rebuild(SwapchainRebuildReason::MsaaChangeRequested);
        }
        if vsync != self.swapchain.vsync {
            self.request_swapchain_rebuild(SwapchainRebuildReason::VsyncChangeRequested);
        }
        let old_extent = self.swapchain.extent;
        let started = Instant::now();
        self.swapchain.recreate(self.window_size, samples, vsync)?;
        self.swapchain_generation = next_swapchain_generation();
        tracing::debug!(
            reasons = ?self.swapchain_rebuild_reasons,
            swapchain_generation = self.swapchain_generation,
            old_width = old_extent.width,
            old_height = old_extent.height,
            width = self.swapchain.extent.width,
            height = self.swapchain.extent.height,
            present_mode = ?self.swapchain.present_mode,
            msaa_samples = self.swapchain.samples.as_raw(),
            vsync = self.swapchain.vsync,
            elapsed = ?started.elapsed(),
            "Rebuilt swapchain"
        );
        self.swapchain_rebuild_reasons.clear();
        Ok(())
    }

    fn log_frame_skip(&mut self, reason: FrameSkipReason) {
        if self.last_frame_skip_reason != Some(reason) {
            tracing::debug!(
                ?reason,
                submitted_frames = self.current_frame,
                swapchain_generation = self.swapchain_generation,
                "Skipped frame"
            );
            self.last_frame_skip_reason = Some(reason);
        }
    }

    #[inline]
    pub fn get_msaa_samples(&self) -> u32 {
        self.swapchain.samples.as_raw()
    }

    /// Changes the active sample count. Retry on `SurfaceNotDrawable` after the surface recovers.
    pub fn set_msaa_samples(&mut self, samples: u32) -> VulkanResult<()> {
        let samples = self.validate_msaa_samples(samples)?;
        if samples != self.swapchain.samples {
            self.recreate_swapchain(samples, self.swapchain.vsync)?;
        }
        Ok(())
    }

    pub(crate) fn validate_msaa_samples(&self, samples: u32) -> VulkanResult<vk::SampleCountFlags> {
        Self::checked_msaa_samples(samples, self.device.dev_info().msaa_support)
    }

    fn checked_msaa_samples(samples: u32, supported: vk::SampleCountFlags) -> VulkanResult<vk::SampleCountFlags> {
        if !samples.is_power_of_two() {
            return VkError::invalid_argument("MSAA configuration", "samples", "must be a power of two").into();
        }
        let samples = vk::SampleCountFlags::from_raw(samples);
        if !supported.contains(samples) {
            return VkError::invalid_argument("MSAA configuration", "samples", "sample count is unsupported by the device").into();
        }
        Ok(samples)
    }

    pub(crate) fn prepare_frame_with_settings(&mut self, samples: vk::SampleCountFlags, vsync: bool) -> VulkanResult<bool> {
        self.cpu_preparation_started = None;
        if !self.swapchain_rebuild_reasons.is_empty() || samples != self.swapchain.samples || vsync != self.swapchain.vsync {
            match self.recreate_swapchain(samples, vsync) {
                Ok(()) => (),
                Err(VkError::SurfaceNotDrawable) => {
                    self.log_frame_skip(FrameSkipReason::SurfaceNotDrawable);
                    return Ok(false);
                }
                Err(err) => return Err(err),
            }
        }
        self.cpu_preparation_started = Some(Instant::now());
        Ok(true)
    }

    #[inline]
    pub fn is_vsync_on(&self) -> bool {
        self.swapchain.vsync
    }

    /// Changes the active VSync setting. Retry on `SurfaceNotDrawable` after the surface recovers.
    pub fn set_vsync(&mut self, vsync: bool) -> VulkanResult<()> {
        if vsync != self.swapchain.vsync {
            self.recreate_swapchain(self.swapchain.samples, vsync)?;
        }
        Ok(())
    }

    #[inline]
    pub fn get_frame_timestamp(&self) -> Instant {
        self.last_frame_time
    }

    #[inline]
    pub fn get_frame_time(&self) -> Duration {
        self.last_frame_time - self.prev_frame_time
    }

    #[inline]
    pub fn get_current_frame(&self) -> u64 {
        self.current_frame
    }

    /// Identifies a frame even if the swapchain is recreated before submission.
    #[cfg(feature = "scene")]
    pub(crate) fn frame_id(&self) -> (u64, u64) {
        (self.swapchain_generation, self.current_frame)
    }

    /// CPU preparation time for the last submitted frame, including primary command recording.
    /// The frame-slot wait, swapchain image acquisition and presentation are excluded.
    #[inline]
    pub fn get_cpu_time(&self) -> Duration {
        self.cpu_time
    }

    /// Returns the last measured GPU duration, or zero until a sample is available
    /// or when the graphics queue does not support timestamps.
    pub fn get_gpu_time(&self) -> Duration {
        self.gpu_time_sample().unwrap_or_default()
    }

    pub(crate) fn gpu_time_sample(&self) -> Option<Duration> {
        self.gpu_time
            .map(|ticks| Duration::from_nanos((ticks as f64 * self.device.dev_info().timestamp_period as f64) as u64))
    }

    pub fn get_sampler(&self, params: SamplerOptions) -> VulkanResult<vk::Sampler> {
        self.device.get_sampler(params)
    }

    pub fn create_cubemap(&self, width: u32, height: u32, cube_data: CubeData) -> VulkanResult<Texture> {
        Texture::new(
            &self.device,
            [width, height].into(),
            vk::Format::R8G8B8A8_SRGB,
            ImageData::Cube(cube_data),
            Some(vk::SamplerAddressMode::CLAMP_TO_EDGE.into()),
            Default::default(),
        )
    }

    /// Writes the PBR material bindings, using engine defaults for omitted textures.
    ///
    /// # Safety
    /// `descriptor` must be a live set allocated on this device with the layout returned by
    /// `pbr_desc_layout`. The caller must synchronize host access to the set, ensure no pending
    /// GPU work uses it, and account for any recorded command buffers invalidated by the update.
    ///
    /// Each supplied image descriptor must contain a valid sampled view and compatible sampler
    /// from this device. The image subresources must be in the specified layout when accessed.
    /// `transforms` must describe a live uniform buffer from this device with a valid,
    /// aligned offset and range for the UV transforms. Keep the set, its pool, and all referenced
    /// resources, including any engine defaults, valid through GPU completion.
    #[cfg(feature = "scene")]
    pub(crate) unsafe fn write_pbr_descriptors(
        &self, descriptor: vk::DescriptorSet, images: [Option<&vk::DescriptorImageInfo>; 7], transforms: &vk::DescriptorBufferInfo,
    ) {
        let [color, metal_rough, normal, emissive, occlusion, transmission, thickness] = images;
        let desc_writes = [
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(color.unwrap_or(&self.default_texture.info))),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(metal_rough.unwrap_or(&self.default_texture.info))),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(2)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(normal.unwrap_or(&self.default_normalmap.info))),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(3)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(emissive.unwrap_or(&self.default_texture.info))),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(4)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(occlusion.unwrap_or(&self.default_texture.info))),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(5)
                .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER)
                .buffer_info(slice::from_ref(transforms)),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(6)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(transmission.unwrap_or(&self.default_texture.info))),
            vk::WriteDescriptorSet::default()
                .dst_set(descriptor)
                .dst_binding(7)
                .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                .image_info(slice::from_ref(thickness.unwrap_or(&self.default_texture.info))),
        ];
        // SAFETY: The caller supplies valid handles and exclusive access to the set.
        // The writes borrow the descriptor info for the duration of the update.
        unsafe {
            self.device.update_descriptor_sets(&desc_writes, &[]);
        }
    }

    fn record_primary_command_buffer(
        &self, cmd_buffer: vk::CommandBuffer, compute_passes: &[ComputePayload], draws: &FrameDraws, image_idx: usize,
        frame: &CompletedFrame<'_>,
    ) -> VulkanResult<()> {
        let begin_info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        unsafe {
            self.device
                .begin_command_buffer(cmd_buffer, &begin_info)
                .describe_err("Failed to begin recording command buffer")?;
        }
        let frame_label = self.device.command_label(cmd_buffer, c"Frame", [0.20, 0.35, 0.60, 1.0]);
        let time_query = frame.state.time_query.as_ref();
        if let Some(pool) = time_query {
            // SAFETY: This frame slot has completed its previous submission.
            unsafe { pool.cmd_reset(cmd_buffer) };
        }

        // SAFETY: This primary buffer is recording outside rendering on the passes' device.
        unsafe { ComputePayload::execute_passes(&self.device, cmd_buffer, compute_passes) };

        // SAFETY: The primary command buffer is exclusively recording on this device,
        // and the source stage matches the acquire semaphore's wait stage for this image.
        unsafe {
            self.device.transition_image_layout_with_src_scope(
                cmd_buffer,
                self.swapchain.images[image_idx],
                Swapchain::SUBRESOURCE_RANGE,
                vk::ImageLayout::UNDEFINED,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                (vk::AccessFlags::empty(), vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT),
            );
        }
        let clear_color = draws
            .clear_color
            .or_else(|| (self.scene_rect().extent != self.swapchain.extent).then_some([0.0, 0.0, 0.0, 1.0]));
        unsafe {
            if let Some(composite) = &draws.composite {
                composite.scene.begin_rendering(cmd_buffer);
            } else {
                let depth_image = self.swapchain.depth_image.as_ref().expect("missing depth image");
                depth_image.cmd_attachment_reuse_barrier(cmd_buffer, vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL);
                if let Some(image) = &self.swapchain.msaa_image {
                    image.cmd_attachment_reuse_barrier(cmd_buffer, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL);
                }
            }
            if let Some(pool) = time_query {
                pool.cmd_write(cmd_buffer, FrameTimestamp::Start);
            }
            if let Some(composite) = &draws.composite {
                if let Some(transmission) = &composite.transmission {
                    let snapshot = &transmission.snapshot;
                    {
                        let _rendering = self.device.command_label(cmd_buffer, c"Opaque HDR scene", [0.25, 0.50, 0.65, 1.0]);
                        let color = if transmission.snapshot_blends.is_some() {
                            composite.scene.stored_color_attachment(clear_color)
                        } else {
                            composite.scene.prepare_opaque_resolve(&self.device, cmd_buffer, snapshot);
                            composite.scene.opaque_color_attachment(clear_color, snapshot)
                        };
                        self.record_draw_scope(
                            cmd_buffer,
                            composite.scene.render_area(),
                            &draws.scene,
                            &color,
                            Some(&composite.scene.depth_attachment().store_op(vk::AttachmentStoreOp::STORE)),
                        );
                    }
                    if let Some(snapshot_blends) = &transmission.snapshot_blends {
                        {
                            let _rendering = self.device.command_label(
                                cmd_buffer,
                                c"Blend alpha into transmission snapshot",
                                [0.20, 0.55, 0.55, 1.0],
                            );
                            composite.scene.prepare_snapshot_blends(&self.device, cmd_buffer, snapshot);
                            self.record_draw_scope(
                                cmd_buffer,
                                composite.scene.render_area(),
                                slice::from_ref(snapshot_blends),
                                &snapshot.blend_color_attachment(composite.scene.target.samples()),
                                Some(
                                    &composite.scene.depth_attachment()
                                        .load_op(vk::AttachmentLoadOp::LOAD)
                                        .store_op(vk::AttachmentStoreOp::STORE),
                                ),
                            );
                        }
                        composite.scene.reuse_depth(cmd_buffer);
                        snapshot.prepare_mips(&self.device, cmd_buffer, vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL)?;
                    } else {
                        composite.scene.capture_opaque(&self.device, cmd_buffer, snapshot)?;
                    }
                    {
                        let _rendering =
                            self.device
                                .command_label(cmd_buffer, c"Transmission and blended HDR scene", [0.25, 0.50, 0.65, 1.0]);
                        self.record_draw_scope(
                            cmd_buffer,
                            composite.scene.render_area(),
                            slice::from_ref(&transmission.late_draws),
                            &composite.scene.resume_color_attachment(),
                            Some(&composite.scene.depth_attachment().load_op(vk::AttachmentLoadOp::LOAD)),
                        );
                    }
                } else {
                    let _rendering = self
                        .device
                        .command_label(cmd_buffer, c"HDR scene rendering", [0.25, 0.50, 0.65, 1.0]);
                    self.record_draw_scope(
                        cmd_buffer,
                        composite.scene.render_area(),
                        &draws.scene,
                        &composite.scene.color_attachment(clear_color),
                        Some(&composite.scene.depth_attachment()),
                    );
                }
                composite.scene.finish_rendering(cmd_buffer);
                let _rendering = self
                    .device
                    .command_label(cmd_buffer, c"Fullscreen composite and overlay", [0.25, 0.50, 0.65, 1.0]);
                self.record_draw_scope(
                    cmd_buffer,
                    self.swapchain.extent_rect(),
                    &composite.draws,
                    &self.swapchain.presentation_color_attachment(image_idx),
                    None,
                );
            } else {
                let _rendering = self.device.command_label(cmd_buffer, c"Scene rendering", [0.25, 0.50, 0.65, 1.0]);
                self.record_draw_scope(
                    cmd_buffer,
                    self.swapchain.extent_rect(),
                    &draws.scene,
                    &self.swapchain.color_attachment(image_idx, clear_color),
                    Some(&self.swapchain.depth_attachment(self.reverse_depth)),
                );
            }
            if let Some(pool) = time_query {
                pool.cmd_write(cmd_buffer, FrameTimestamp::End);
            }
            self.device.transition_image_layout(
                cmd_buffer,
                self.swapchain.images[image_idx],
                Swapchain::SUBRESOURCE_RANGE,
                vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                vk::ImageLayout::PRESENT_SRC_KHR,
            );
            drop(frame_label);
            self.device
                .end_command_buffer(cmd_buffer)
                .describe_err("Failed to end recording command buffer")?;
        }
        Ok(())
    }

    /// The primary buffer is recording outside rendering. Every draw must have inheritance
    /// compatible with the attachments, whose layouts and lifetime are managed by the caller.
    unsafe fn record_draw_scope(
        &self, cmd_buffer: vk::CommandBuffer, area: vk::Rect2D, draws: &[DrawPayload], color: &vk::RenderingAttachmentInfo<'_>,
        depth: Option<&vk::RenderingAttachmentInfo<'_>>,
    ) {
        let mut rendering = vk::RenderingInfo::default()
            .flags(vk::RenderingFlags::CONTENTS_SECONDARY_COMMAND_BUFFERS)
            .render_area(area)
            .layer_count(1)
            .color_attachments(slice::from_ref(color));
        if let Some(depth) = depth {
            rendering = rendering.depth_attachment(depth);
        }
        unsafe {
            self.device.cmd_begin_rendering(cmd_buffer, &rendering);
            for draw in draws {
                self.device.cmd_execute_commands(cmd_buffer, slice::from_ref(&draw.cmd_buffer));
            }
            self.device.cmd_end_rendering(cmd_buffer);
        }
    }

    /// # Safety
    /// The secondary command buffer must belong to this device, be ready to begin with the
    /// supplied flags, and have exclusive host access to both the buffer and its command pool.
    pub unsafe fn begin_secondary_draw_commands(
        &self, cmd_buffer: vk::CommandBuffer, flags: vk::CommandBufferUsageFlags,
    ) -> VulkanResult<()> {
        unsafe { self.begin_secondary_draw_commands_for_target(cmd_buffer, flags, GraphicsPipelineTarget::from_engine(self)) }
    }

    /// Begin recording a secondary graphics command buffer for an explicit rendering target.
    ///
    /// # Safety
    /// The requirements of [Self::begin_secondary_draw_commands] apply. The eventual
    /// rendering scope must have attachments compatible with `target`.
    pub unsafe fn begin_secondary_draw_commands_for_target(
        &self, cmd_buffer: vk::CommandBuffer, flags: vk::CommandBufferUsageFlags, target: GraphicsPipelineTarget,
    ) -> VulkanResult<()> {
        let color_format = target.color_format();
        let mut render_info = vk::CommandBufferInheritanceRenderingInfo::default()
            .color_attachment_formats(slice::from_ref(&color_format))
            .depth_attachment_format(target.depth_format())
            .rasterization_samples(target.samples());
        let inherit_info = vk::CommandBufferInheritanceInfo::default().push_next(&mut render_info);
        let begin_info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::RENDER_PASS_CONTINUE | flags)
            .inheritance_info(&inherit_info);
        unsafe {
            self.device
                .begin_command_buffer(cmd_buffer, &begin_info)
                .describe_err("Failed to begin recording secondary command buffer")?;
        }
        Ok(())
    }

    /// # Safety
    /// The buffer must be recording on this device and ready to end. Host access to it and its
    /// command pool must be exclusive.
    pub unsafe fn end_secondary_draw_commands(&self, cmd_buffer: vk::CommandBuffer) -> VulkanResult<vk::CommandBuffer> {
        unsafe {
            self.device
                .end_command_buffer(cmd_buffer)
                .describe_err("Failed to end recording secondary command buffer")?;
        }
        Ok(cmd_buffer)
    }

    pub(crate) fn scene_rect(&self) -> vk::Rect2D {
        fit_scene_rect(self.swapchain.extent, self.camera.fixed_aspect_ratio())
    }

    pub(crate) fn scene_viewport(&self, rect: vk::Rect2D) -> vk::Viewport {
        vk::Viewport {
            x: rect.offset.x as f32,
            y: rect.offset.y as f32,
            width: rect.extent.width as f32,
            height: rect.extent.height as f32,
            ..self.swapchain.viewport()
        }
    }

    pub fn update(&mut self) {
        self.cpu_preparation_started.get_or_insert_with(Instant::now);
        let view = self.camera.get_view_transform();
        self.projection = self.camera.get_projection(self.swapchain.aspect(), self.reverse_depth);
        self.view_proj = self.projection * view;
        let lights = &self.lights[..self.lights.len().min(MAX_LIGHTS)];
        self.light_buffer
            .for_overwrite(self.current_frame)
            .unwrap()
            .map()
            .unwrap()
            .write_slice(lights, 0);
        self.uploaded_light_count = lights.len() as u32;
    }

    pub fn submit_draw_commands(&mut self, draw_commands: impl IntoIterator<Item = DrawPayload>) -> VulkanResult<bool> {
        self.submit_draw_commands_with_clear(draw_commands, None)
    }

    /// Submit draws with an optional linear RGBA color attachment clear.
    pub fn submit_draw_commands_with_clear(
        &mut self, draw_commands: impl IntoIterator<Item = DrawPayload>, clear_color: Option<[f32; 4]>,
    ) -> VulkanResult<bool> {
        self.submit_frame_with_compute([], draw_commands, clear_color)
    }

    /// Executes the compute passes in order before scene rendering on the graphics queue.
    /// Submitted resources are retained through the frame's GPU completion. If the frame
    /// is skipped before submission, the passes are dropped and must be recorded again.
    pub fn submit_frame_with_compute(
        &mut self, compute_passes: impl IntoIterator<Item = ComputePayload>, draw_commands: impl IntoIterator<Item = DrawPayload>,
        clear_color: Option<[f32; 4]>,
    ) -> VulkanResult<bool> {
        self.submit_frame_passes(compute_passes, draw_commands, clear_color, None)
    }

    pub(crate) fn submit_frame_passes(
        &mut self, compute_passes: impl IntoIterator<Item = ComputePayload>, draw_commands: impl IntoIterator<Item = DrawPayload>,
        clear_color: Option<[f32; 4]>, composite: Option<CompositeFrame>,
    ) -> VulkanResult<bool> {
        let preparation_started = self.cpu_preparation_started.take().unwrap_or_else(Instant::now);
        if !self.swapchain_rebuild_reasons.is_empty() {
            // Callers that skipped prepare_frame may have recorded with the old extent.
            let ready = self.prepare_frame();
            self.cpu_preparation_started = None;
            if ready? {
                self.log_frame_skip(FrameSkipReason::SwapchainRebuiltBeforeSubmission);
            }
            return Ok(false);
        }
        let draws = FrameDraws {
            scene: draw_commands.into_iter().collect(),
            clear_color,
            composite,
        };
        let scene_target = draws
            .composite
            .as_ref()
            .map_or_else(|| GraphicsPipelineTarget::from_engine(self), |frame| frame.scene.target);
        let passes = std::iter::once((draws.scene.as_slice(), scene_target))
            .chain(
                draws
                    .composite
                    .as_ref()
                    .and_then(|frame| frame.transmission.as_ref())
                    .into_iter()
                    .flat_map(|transmission| {
                        transmission
                            .snapshot_blends
                            .iter()
                            .chain(std::iter::once(&transmission.late_draws))
                            .map(|draw| (slice::from_ref(draw), scene_target))
                    }),
            )
            .chain(
                draws
                    .composite
                    .as_ref()
                    .map(|frame| (frame.draws.as_slice(), presentation_target(self))),
            );
        if passes
            .flat_map(|(draws, target)| draws.iter().map(move |draw| (draw, target)))
            .any(|(draw, target)| draw.swapchain_generation != self.swapchain_generation || draw.target != target)
        {
            return Err(VkError::invalid_argument(
                "VulkanEngine::submit_frame_with_compute",
                "draw_commands",
                "draw was recorded for a different engine, swapchain generation, or graphics target",
            ));
        }
        let compute_passes: Vec<_> = compute_passes.into_iter().collect();
        if compute_passes.iter().any(|pass| !Arc::ptr_eq(pass.device(), self.device())) {
            return Err(VkError::invalid_argument(
                "VulkanEngine::submit_frame_with_compute",
                "compute_passes",
                "compute pass belongs to another device",
            ));
        }
        let frame_idx = (self.current_frame % self.frame_state.len() as u64) as usize;
        let frame = &self.frame_state[frame_idx];
        let image_avail_sem = *frame.image_avail_sem;
        let in_flight_sem = frame.in_flight_sem.handle();
        let command_buffer = self.main_cmd_buffers[self.current_frame];
        let cpu_preparation = preparation_started.elapsed();

        // wait for previous frame finished, so we can modify or reuse resources
        let completed = frame.wait_for_completion()?;

        // the swapchain image id is available before it's actually ready to use, but we still
        // need to wait for a free semaphore
        let (image_idx, acquire_suboptimal) = unsafe {
            let acquire_res =
                self.device
                    .swapchain_fn()
                    .acquire_next_image(self.swapchain.handle, u64::MAX, image_avail_sem, vk::Fence::null());
            match acquire_res {
                Ok(image) => image,
                Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                    self.request_swapchain_rebuild(SwapchainRebuildReason::AcquireOutOfDate);
                    self.log_frame_skip(FrameSkipReason::AcquireOutOfDate);
                    return Ok(false);
                }
                Err(e) => return Err(VkError::VulkanMsg("Failed to acquire swapchain image", e)),
            }
        };
        let recording_started = Instant::now();
        let render_finish_sem = self.swapchain.render_finished_semaphore(image_idx as usize);

        // ..that's all the info we need to record a new command buffer
        unsafe {
            self.device
                .reset_command_buffer(command_buffer, Default::default())
                .describe_err("Failed to reset command buffer")?;
        }
        self.record_primary_command_buffer(command_buffer, &compute_passes, &draws, image_idx as _, &completed)?;
        let cpu_time = cpu_preparation + recording_started.elapsed();
        let timestamps = completed.timestamps();

        // cleanup previous frame resources
        let frame = &mut self.frame_state[frame_idx];
        frame.execute_on_finish();

        if let Some(timestamps) = timestamps {
            self.gpu_time = Some(elapsed_timestamp_ticks(timestamps, self.device.dev_info().timestamp_valid_bits));
        }
        self.prev_frame_time = self.last_frame_time;
        self.last_frame_time = Instant::now();

        // submit work for the next frame
        let next_frame = self.current_frame + 1;
        let signal_values = [0, next_frame];
        let signal_sems = [render_finish_sem, in_flight_sem];
        let mut timeline_info = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&signal_values);
        let submit_info = vk::SubmitInfo::default()
            .wait_semaphores(slice::from_ref(&image_avail_sem))
            .wait_dst_stage_mask(&[vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT])
            .command_buffers(slice::from_ref(&command_buffer))
            .signal_semaphores(&signal_sems)
            .push_next(&mut timeline_info);
        unsafe {
            self.device
                .with_queues(|graphics, _| self.device.queue_submit(graphics, slice::from_ref(&submit_info), vk::Fence::null()))
                .describe_err("Failed to submit draw command buffer")?
        }

        self.cpu_time = cpu_time;
        frame.wait_frame = next_frame;
        frame.payload = draws.scene;
        if let Some(composite) = draws.composite {
            if let Some(transmission) = composite.transmission {
                frame.payload.extend(transmission.snapshot_blends);
                frame.payload.push(transmission.late_draws);
            }
            frame.payload.extend(composite.draws);
        }
        frame.compute_passes = compute_passes;
        self.current_frame += 1;
        self.uploaded_light_count = 0;

        let present_info = vk::PresentInfoKHR::default()
            .wait_semaphores(slice::from_ref(&render_finish_sem))
            .swapchains(slice::from_ref(&self.swapchain.handle))
            .image_indices(slice::from_ref(&image_idx));
        let present_result = self
            .device
            .with_queues(|_, present| unsafe { self.device.swapchain_fn().queue_present(present, &present_info) });
        if acquire_suboptimal && matches!(present_result, Ok(_) | Err(vk::Result::ERROR_OUT_OF_DATE_KHR)) {
            self.request_swapchain_rebuild(SwapchainRebuildReason::AcquireSuboptimal);
        }
        match present_result {
            Ok(suboptimal) => {
                if suboptimal {
                    self.request_swapchain_rebuild(SwapchainRebuildReason::PresentSuboptimal);
                }
                self.last_frame_skip_reason = None;
                Ok(true)
            }
            Err(vk::Result::ERROR_OUT_OF_DATE_KHR) => {
                self.request_swapchain_rebuild(SwapchainRebuildReason::PresentOutOfDate);
                self.log_frame_skip(FrameSkipReason::PresentOutOfDate);
                Ok(false)
            }
            Err(err) => Err(VkError::VulkanMsg("Failed to present queue", err)),
        }
    }
}

fn elapsed_timestamp_ticks([start, end]: [u64; 2], valid_bits: u32) -> u64 {
    let mask = u64::MAX.checked_shr(u64::BITS - valid_bits).unwrap_or(0);
    end.wrapping_sub(start) & mask
}

#[cfg(test)]
#[test]
fn elapsed_gpu_timestamps_wrap_at_the_queue_counter_width() {
    assert_eq!(elapsed_timestamp_ticks([5, 9], 36), 4);
    assert_eq!(elapsed_timestamp_ticks([(1 << 36) - 2, 3], 36), 5);
    assert_eq!(elapsed_timestamp_ticks([u64::MAX - 1, 3], 64), 5);
}

fn fit_scene_rect(extent: vk::Extent2D, aspect: Option<f32>) -> vk::Rect2D {
    let Some(aspect) = aspect else {
        return vk::Rect2D {
            extent,
            offset: vk::Offset2D::default(),
        };
    };
    let width = extent.width.min(((extent.height as f32 * aspect).round() as u32).max(1));
    let height = extent.height.min(((extent.width as f32 / aspect).round() as u32).max(1));
    vk::Rect2D {
        offset: vk::Offset2D {
            x: ((extent.width - width) / 2) as i32,
            y: ((extent.height - height) / 2) as i32,
        },
        extent: vk::Extent2D { width, height },
    }
}

#[cfg(test)]
#[test]
fn fits_fixed_camera_aspect_in_wide_and_tall_windows() {
    let wide = vk::Extent2D { width: 800, height: 600 };
    let tall = vk::Extent2D { width: 600, height: 800 };
    let square = vk::Extent2D { width: 600, height: 600 };
    let letterbox = fit_scene_rect(wide, Some(1.0));
    assert_eq!(letterbox.extent, square);
    assert_eq!(letterbox.offset, vk::Offset2D { x: 100, y: 0 });
    let letterbox = fit_scene_rect(tall, Some(1.0));
    assert_eq!(letterbox.extent, square);
    assert_eq!(letterbox.offset, vk::Offset2D { x: 0, y: 100 });
    assert_eq!(fit_scene_rect(wide, None).extent, wide);
}

impl Drop for VulkanEngine {
    fn drop(&mut self) {
        self.device.device_wait_idle().unwrap();
        for frame in &mut self.frame_state {
            frame.execute_on_finish();
        }
    }
}

#[cfg(all(test, feature = "winit", any(target_os = "windows", target_os = "linux")))]
#[test]
#[ignore = "requires a Vulkan device, validation layers and a window system"]
#[allow(deprecated)]
fn retains_delayed_draw_until_gpu_completion() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "windows")]
    use winit::platform::windows::EventLoopBuilderExtWindows as _;
    #[cfg(target_os = "linux")]
    use winit::platform::x11::EventLoopBuilderExtX11 as _;
    use winit::{event_loop::EventLoop, window::Window};

    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = events.create_window(Window::default_attributes().with_visible(false))?;
    let mut engine = VulkanEngine::new(Arc::new(window), "Draw lifetime test", Default::default())?;
    assert!(engine.frame_state[0].wait_for_completion()?.timestamps().is_none());
    let timeline = &engine.frame_state[0].in_flight_sem;
    timeline.wait_on_host(0, 0)?;
    assert!(matches!(
        timeline.wait_on_host(1, 0),
        Err(VkError::VulkanMsg(_, vk::Result::TIMEOUT))
    ));

    let mut ring = CmdBufferRing::new(engine.device())?;
    let abandoned = engine.overlay_context().begin_draw(&mut ring)?;
    let abandoned_buffer = abandoned.command_buffer();
    drop(abandoned);
    let vertices = Arc::new(engine.device.allocate_cpu_buffer(16, vk::BufferUsageFlags::VERTEX_BUFFER)?);
    let indices = Arc::new(engine.device.allocate_cpu_buffer(16, vk::BufferUsageFlags::INDEX_BUFFER)?);
    // These shaders require no descriptors, vertex attributes, or push constants.
    let (pipeline, next_pipeline) = unsafe {
        use inline_spirv::inline_spirv;

        let shader = crate::Shader::new(
            engine.device(),
            inline_spirv!("#version 450\nvoid main() { gl_Position = vec4(0, 0, 0, 1); }", vert, glsl),
            inline_spirv!(
                "#version 450\nlayout(location = 0) out vec4 color;\nvoid main() { color = vec4(1); }",
                frag,
                glsl
            ),
        )?;
        let context = engine.overlay_context();
        let ranges = [
            vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::FRAGMENT)
                .offset(8)
                .size(8),
            vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::VERTEX)
                .offset(4)
                .size(8),
        ];
        (
            Arc::new(context.build_pipeline(Pipeline::builder_graphics(&shader))?),
            Arc::new(context.build_pipeline(Pipeline::builder_graphics(&shader).push_constants(&ranges))?),
        )
    };
    let retained_vertices = Arc::downgrade(&vertices);
    let retained_indices = Arc::downgrade(&indices);
    let retained_pipeline = Arc::downgrade(&pipeline);
    let retained_next_pipeline = Arc::downgrade(&next_pipeline);
    let mut recording = engine.overlay_context().begin_draw(&mut ring)?;
    assert_eq!(recording.command_buffer(), abandoned_buffer);
    // SAFETY: The recorder has no bound pipeline, so it rejects the call before using the writes.
    assert!(matches!(
        unsafe { recording.push_descriptor_set(0, &[]) },
        Err(VkError::InvalidArgument {
            operation: "RecordingDrawCommands::push_descriptor_set",
            argument: "self",
            ..
        })
    ));
    assert!(matches!(
        recording.bind_vertex_buffer(&indices, 0, 0),
        Err(VkError::InvalidArgument { .. })
    ));
    assert!(matches!(
        recording.bind_vertex_buffer(&vertices, u32::MAX, 0),
        Err(VkError::InvalidArgument { .. })
    ));
    assert!(matches!(
        recording.bind_index_buffer(&indices, 1, vk::IndexType::UINT32),
        Err(VkError::InvalidArgument { .. })
    ));
    recording.bind_pipeline(&pipeline)?;
    recording.bind_pipeline(&next_pipeline)?;
    recording.push_constant_block(&[1_u32, 2, 3])?;
    recording.bind_vertex_buffer(&vertices, 0, 0)?;
    recording.bind_index_buffer(&indices, 0, vk::IndexType::UINT32)?;
    let retained_slot = Arc::downgrade(recording.slot);
    let recorded = recording.finish()?;
    let replacement = engine.overlay_context().begin_draw(&mut ring)?;
    assert_ne!(replacement.command_buffer(), recorded.cmd_buffer);
    drop(replacement);
    drop(ring);

    let cube = engine.create_cubemap(1, 1, CubeData::from_array([&[255; 4]; 6]))?;
    let storage = Arc::downgrade(&cube.storage);
    let mut renderer = crate::SkyboxRenderer::new(&engine)?;
    let delayed = renderer.render(&engine, &cube)?;
    let other_window = events.create_window(Window::default_attributes().with_visible(false))?;
    let other_engine = VulkanEngine::new(Arc::new(other_window), "Foreign binding device", Default::default())?;
    let mut other_ring = CmdBufferRing::new(other_engine.device())?;
    let mut foreign_recording = other_engine.overlay_context().begin_draw(&mut other_ring)?;
    assert!(matches!(
        foreign_recording.bind_pipeline(&pipeline),
        Err(VkError::InvalidArgument { .. })
    ));
    assert!(matches!(
        foreign_recording.bind_vertex_buffer(&vertices, 0, 0),
        Err(VkError::InvalidArgument { .. })
    ));
    assert!(matches!(
        foreign_recording.bind_index_buffer(&indices, 0, vk::IndexType::UINT32),
        Err(VkError::InvalidArgument { .. })
    ));
    assert!(foreign_recording.resources.is_empty());
    drop(foreign_recording);
    drop((other_ring, other_engine, pipeline, next_pipeline, vertices, indices));
    let next = renderer.render(&engine, &cube)?;
    assert_ne!(delayed.cmd_buffer, next.cmd_buffer);
    assert!(engine.submit_draw_commands([next])?);
    if engine.device.dev_info().timestamp_valid_bits != 0 {
        assert!(engine.frame_state[0].wait_for_completion()?.timestamps().is_some());
    }
    for _ in 0..QUEUE_DEPTH + 1 {
        let draw = renderer.render(&engine, &cube)?;
        assert!(engine.submit_draw_commands([draw])?);
    }
    drop(renderer);
    drop(cube);
    assert!(engine.submit_draw_commands([delayed, recorded])?);
    assert!(storage.upgrade().is_some());
    assert!(retained_slot.upgrade().is_some());
    assert!(retained_pipeline.upgrade().is_some());
    assert!(retained_next_pipeline.upgrade().is_some());
    assert!(retained_vertices.upgrade().is_some());
    assert!(retained_indices.upgrade().is_some());
    for _ in 0..QUEUE_DEPTH {
        assert!(engine.submit_draw_commands([])?);
    }
    assert!(storage.upgrade().is_none());
    assert!(retained_slot.upgrade().is_none());
    assert!(retained_pipeline.upgrade().is_none());
    assert!(retained_next_pipeline.upgrade().is_none());
    assert!(retained_vertices.upgrade().is_none());
    assert!(retained_indices.upgrade().is_none());

    // Exercise the timestamp-disabled frame path on the same device, even if it supports timing.
    engine.device.device_wait_idle()?;
    engine.frame_state = (0..QUEUE_DEPTH)
        .map(|_| FrameState::new(engine.device(), false))
        .collect::<VulkanResult<_>>()?;
    engine.gpu_time = None;
    assert!(engine.frame_state.iter().all(|frame| frame.time_query.is_none()));
    for _ in 0..=QUEUE_DEPTH {
        assert!(engine.submit_draw_commands([])?);
    }
    assert!(engine.frame_state[0].wait_for_completion()?.timestamps().is_none());
    assert_eq!(engine.gpu_time_sample(), None);
    assert_eq!(engine.get_gpu_time(), Duration::ZERO);
    Ok(())
}

struct CommandSlot {
    pool: Arc<VkOwned<vk::CommandPool>>,
    buffer: vk::CommandBuffer,
}

pub struct CmdBufferRing {
    slots: [Arc<CommandSlot>; QUEUE_DEPTH + 1],
}

impl CmdBufferRing {
    #[inline]
    pub fn new(device: &Arc<VulkanDevice>) -> VulkanResult<Self> {
        Self::new_with_level(device, vk::CommandBufferLevel::SECONDARY)
    }

    fn new_with_level(device: &Arc<VulkanDevice>, level: vk::CommandBufferLevel) -> VulkanResult<Self> {
        let info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER)
            .queue_family_index(device.dev_info().graphics_idx);
        // SAFETY: The pool uses the graphics family selected at device creation.
        let mut pool = unsafe { info.create_owned(device) }?;
        pool.set_debug_name("CmdBufferRing pool");
        // we use N + 1 command buffers so we can write on them right away without waiting for the previous frame
        // SAFETY: The fresh pool is exclusively accessed and the level and count are valid.
        let buffers = unsafe { pool.allocate_buffers(level, QUEUE_DEPTH as u32 + 1) }?;
        let buffers: [_; QUEUE_DEPTH + 1] = buffers.try_into().unwrap();
        let pool = Arc::new(pool);
        Ok(Self {
            slots: buffers.map(|buffer| {
                Arc::new(CommandSlot {
                    pool: pool.clone(),
                    buffer,
                })
            }),
        })
    }

    pub(crate) fn begin_draw_for_target(
        &mut self, engine: &VulkanEngine, target: GraphicsPipelineTarget,
    ) -> VulkanResult<RecordingDrawCommands<'_>> {
        let slot = self.reset_secondary_slot(engine)?;
        // SAFETY: The slot is reset and its ring is exclusively borrowed while recording.
        unsafe { engine.begin_secondary_draw_commands_for_target(slot.buffer, vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT, target) }?;
        Ok(RecordingDrawCommands {
            slot,
            swapchain_generation: engine.swapchain_generation,
            target,
            bound_pipeline: None,
            resources: Vec::new(),
        })
    }

    fn reset_secondary_slot(&mut self, engine: &VulkanEngine) -> VulkanResult<&mut Arc<CommandSlot>> {
        let index = (engine.current_frame % self.slots.len() as u64) as usize;
        if !Arc::ptr_eq(self.slots[index].pool.device(), engine.device()) {
            return Err(VkError::invalid_argument(
                "secondary draw recording",
                "engine",
                "must use the same device as the command pool",
            ));
        }
        // A caller can hold an unsubmitted pass across ring wrap, or record twice in one frame.
        if Arc::strong_count(&self.slots[index]) != 1 {
            *self = Self::new(engine.device())?;
        }
        let slot = &mut self.slots[index];
        // SAFETY: The slot is unretained, and the mutable ring borrow excludes other recording.
        unsafe { engine.device.reset_command_buffer(slot.buffer, Default::default()) }?;
        Ok(slot)
    }

    /// Resets the current ring slot for an externally managed recording.
    ///
    /// # Safety
    /// The buffer must no longer be pending or needed by an outstanding recording. Synchronize
    /// all host access to this pool, including recording through previously obtained handles.
    pub unsafe fn get_current_buffer(&mut self, engine: &VulkanEngine) -> VulkanResult<vk::CommandBuffer> {
        if !Arc::ptr_eq(self.slots[0].pool.device(), engine.device()) {
            return Err(VkError::invalid_argument(
                "CmdBufferRing::get_current_buffer",
                "engine",
                "must use the same device as the command pool",
            ));
        }
        let cmd_buffer = self[engine.current_frame];
        unsafe { engine.device.reset_command_buffer(cmd_buffer, Default::default())? };
        Ok(cmd_buffer)
    }
}

impl std::ops::Index<u64> for CmdBufferRing {
    type Output = vk::CommandBuffer;

    #[inline]
    fn index(&self, index: u64) -> &Self::Output {
        &self.slots[(index % (QUEUE_DEPTH as u64 + 1)) as usize].buffer
    }
}

impl std::fmt::Debug for CmdBufferRing {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("CmdBufferRing")
            .field("pool", &self.slots[0].pool)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
pub struct UploadBuffer {
    buffers: [Arc<VkBuffer>; QUEUE_DEPTH + 1],
}

impl UploadBuffer {
    pub fn new(device: &Arc<VulkanDevice>, size: vk::DeviceSize, usage: vk::BufferUsageFlags, name: &str) -> VulkanResult<Self> {
        let buffers = (0..QUEUE_DEPTH + 1)
            .map(|_| {
                let mut buffer = device.allocate_cpu_buffer(size, usage)?;
                buffer.set_debug_name(name);
                Ok(Arc::new(buffer))
            })
            .collect::<VulkanResult<Vec<_>>>()?
            .try_into()
            .unwrap();
        Ok(Self { buffers })
    }

    /// Borrow a slot so a recorded draw can retain it through GPU completion.
    pub fn shared_buffer(&self, frame: u64) -> &Arc<VkBuffer> {
        &self.buffers[(frame % self.buffers.len() as u64) as usize]
    }

    /// Get a slot for a full overwrite, replacing it when a recorded draw still retains it.
    /// Write all contents needed by the next draw before using the slot again.
    pub fn for_overwrite(&mut self, frame: u64) -> VulkanResult<&mut VkBuffer> {
        let slot = &mut self.buffers[(frame % (QUEUE_DEPTH as u64 + 1)) as usize];
        if Arc::strong_count(slot) != 1 {
            *slot = Arc::new(slot.device().allocate_buffer(slot.size(), *slot.props())?);
        }
        Ok(Arc::get_mut(slot).unwrap())
    }

    #[inline]
    pub fn get_current_buffer(&self, engine: &VulkanEngine) -> &VkBuffer {
        &self[engine.current_frame]
    }

    #[inline]
    pub fn get_current_buffer_mut(&mut self, engine: &VulkanEngine) -> &mut VkBuffer {
        &mut self[engine.current_frame]
    }

    pub fn map(&mut self, engine: &VulkanEngine) -> VulkanResult<MappedMemory<'_>> {
        self.get_current_buffer_mut(engine).map()
    }

    pub fn descriptor(&self, engine: &VulkanEngine) -> vk::DescriptorBufferInfo {
        self.get_current_buffer(engine).descriptor()
    }

    pub fn descriptor_slice(&self, offset: u64, range: u64, engine: &VulkanEngine) -> vk::DescriptorBufferInfo {
        self.get_current_buffer(engine).descriptor_slice(offset, range)
    }
}

impl std::ops::Index<u64> for UploadBuffer {
    type Output = VkBuffer;

    #[inline]
    fn index(&self, index: u64) -> &Self::Output {
        &self.buffers[(index % (QUEUE_DEPTH as u64 + 1)) as usize]
    }
}

impl std::ops::IndexMut<u64> for UploadBuffer {
    #[inline]
    fn index_mut(&mut self, index: u64) -> &mut Self::Output {
        Arc::get_mut(&mut self.buffers[(index % (QUEUE_DEPTH as u64 + 1)) as usize]).expect("upload slot retained by a draw")
    }
}

/// The device and current render target for recording draws after the scene.
pub struct OverlayContext<'frame> {
    engine: &'frame VulkanEngine,
    target: GraphicsPipelineTarget,
}

impl OverlayContext<'_> {
    pub fn device(&self) -> &Arc<VulkanDevice> {
        self.engine.device()
    }

    pub fn target(&self) -> GraphicsPipelineTarget {
        self.target
    }

    pub fn extent(&self) -> vk::Extent2D {
        self.engine.swapchain.extent
    }

    pub fn viewport(&self) -> vk::Viewport {
        self.engine.swapchain.viewport()
    }

    /// The engine's fallback white texture.
    pub fn default_texture(&self) -> &Texture {
        self.engine.default_texture()
    }

    /// Build a graphics pipeline compatible with this target's color, depth and sample count.
    ///
    /// # Safety
    /// Shader modules and layouts must be live on this device. The other builder settings
    /// must satisfy Vulkan valid usage and match the shaders.
    pub unsafe fn build_pipeline(&self, builder: GraphicsPipelineBuilder<'_>) -> VulkanResult<Pipeline> {
        unsafe { builder.build_for_target(self.engine, self.target) }
    }

    /// Begin a managed secondary draw for this target.
    pub fn begin_draw<'ring>(&self, ring: &'ring mut CmdBufferRing) -> VulkanResult<RecordingDrawCommands<'ring>> {
        ring.begin_draw_for_target(self.engine, self.target)
    }
}

/// A managed recording for secondary graphics commands executed inside dynamic rendering.
/// Dropping it without finishing abandons the draw. The ring resets the slot before reusing it.
pub struct RecordingDrawCommands<'ring> {
    slot: &'ring mut Arc<CommandSlot>,
    swapchain_generation: u64,
    target: GraphicsPipelineTarget,
    bound_pipeline: Option<Arc<Pipeline>>,
    resources: Vec<Arc<dyn Send + Sync>>,
}

impl RecordingDrawCommands<'_> {
    /// Access the raw handle for Vulkan commands valid inside this rendering scope.
    /// Raw recording must preserve the guard's exclusive pool access and keep the buffer in
    /// its recording state. Retain every referenced resource through GPU completion.
    pub fn command_buffer(&self) -> vk::CommandBuffer {
        self.slot.buffer
    }

    /// Binds a graphics pipeline from this device and retains it through GPU completion.
    pub fn bind_pipeline(&mut self, pipeline: &Arc<Pipeline>) -> VulkanResult<()> {
        if !Arc::ptr_eq(self.slot.pool.device(), pipeline.handle().device()) {
            return Err(VkError::invalid_argument(
                "RecordingDrawCommands::bind_pipeline",
                "pipeline",
                "belongs to another device",
            ));
        }
        if pipeline.bind_point != vk::PipelineBindPoint::GRAPHICS {
            return Err(VkError::invalid_argument(
                "RecordingDrawCommands::bind_pipeline",
                "pipeline",
                "secondary draws require a graphics pipeline",
            ));
        }
        if pipeline.graphics_target != Some(self.target) {
            return Err(VkError::invalid_argument(
                "RecordingDrawCommands::bind_pipeline",
                "pipeline",
                "was built for a different graphics target",
            ));
        }
        if let Some(previous) = self.bound_pipeline.replace(pipeline.clone()) {
            self.keep_alive(previous);
        }
        // SAFETY: The guard exclusively owns the active graphics recording. The pipeline
        // has the correct device and bind point, and the payload will retain it and its layout.
        unsafe { pipeline.handle().cmd_bind(self.slot.buffer, vk::PipelineBindPoint::GRAPHICS) };
        Ok(())
    }

    /// Binds descriptor sets using the layout of the last pipeline bound through this recorder.
    ///
    /// # Safety
    /// Once a pipeline has been bound, the sets must belong to its device and match its
    /// layout starting at `first_set`. The sets and dynamic offsets must satisfy
    /// `vkCmdBindDescriptorSets`. Retain the sets, their pools, and referenced resources
    /// through GPU completion and synchronize their use.
    pub unsafe fn bind_descriptor_sets(&mut self, first_set: u32, sets: &[vk::DescriptorSet], dynamic_offsets: &[u32]) -> VulkanResult<()> {
        let pipeline = self.bound_pipeline.as_ref().ok_or(VkError::invalid_argument(
            "RecordingDrawCommands::bind_descriptor_sets",
            "self",
            "bind a graphics pipeline before binding descriptor sets",
        ))?;
        if sets.is_empty() {
            return Err(VkError::invalid_argument(
                "RecordingDrawCommands::bind_descriptor_sets",
                "sets",
                "must not be empty",
            ));
        }
        // SAFETY: The active recorder retains the pipeline and its layout. The caller
        // supplies compatible sets and offsets and retains their resources.
        unsafe {
            pipeline
                .layout()
                .cmd_bind_descriptor_sets(self.slot.buffer, vk::PipelineBindPoint::GRAPHICS, first_set, sets, dynamic_offsets)
        };
        Ok(())
    }

    /// Pushes descriptors using the layout of the last pipeline bound through this recorder.
    ///
    /// # Safety
    /// After binding a pipeline, `set` must be its push descriptor set and `writes` must satisfy
    /// `vkCmdPushDescriptorSetKHR`. Retain the referenced resources through GPU completion
    /// and synchronize their use.
    pub unsafe fn push_descriptor_set(&mut self, set: u32, writes: &[vk::WriteDescriptorSet<'_>]) -> VulkanResult<()> {
        let pipeline = self.bound_pipeline.as_ref().ok_or(VkError::invalid_argument(
            "RecordingDrawCommands::push_descriptor_set",
            "self",
            "bind a graphics pipeline before pushing descriptors",
        ))?;
        if writes.is_empty() {
            return Err(VkError::invalid_argument(
                "RecordingDrawCommands::push_descriptor_set",
                "writes",
                "must not be empty",
            ));
        }
        // SAFETY: The recorder owns the active recording and retains the pipeline. The caller
        // supplies valid writes and retains the descriptor resources.
        unsafe {
            pipeline
                .layout()
                .cmd_push_descriptor_set(self.slot.buffer, vk::PipelineBindPoint::GRAPHICS, set, writes)
        };
        Ok(())
    }

    /// Pushes a value matching the shader's layout across the bound pipeline's declared ranges.
    /// The value's first byte corresponds to the lowest declared offset. Include explicit
    /// padding for gaps between ranges, which are skipped when recording updates.
    pub fn push_constant_block<T: bytemuck::NoUninit>(&mut self, value: &T) -> VulkanResult<()> {
        let pipeline = self.bound_pipeline.as_ref().ok_or(VkError::invalid_argument(
            "RecordingDrawCommands::push_constant_block",
            "self",
            "bind a graphics pipeline before pushing constants",
        ))?;
        // SAFETY: The recorder owns the active recording and retains the bound pipeline.
        unsafe {
            pipeline.layout_info().push_constant_block(
                self.slot.pool.device(),
                self.slot.buffer,
                value,
                "RecordingDrawCommands::push_constant_block",
            )
        }
    }

    /// Binds a vertex buffer from this device and retains it through GPU completion.
    pub fn bind_vertex_buffer(&mut self, buffer: &Arc<VkBuffer>, binding: u32, offset: vk::DeviceSize) -> VulkanResult<()> {
        let device = self.slot.pool.device();
        if !Arc::ptr_eq(device, buffer.device()) {
            return Err(VkError::invalid_argument(
                "RecordingDrawCommands::bind_vertex_buffer",
                "buffer",
                "belongs to another device",
            ));
        }
        if !buffer.props().usage.contains(vk::BufferUsageFlags::VERTEX_BUFFER) {
            return Err(VkError::invalid_argument(
                "RecordingDrawCommands::bind_vertex_buffer",
                "buffer",
                "lacks vertex buffer usage",
            ));
        }
        if binding >= device.dev_info().max_vertex_input_bindings || offset >= buffer.size() {
            return Err(VkError::invalid_argument(
                "RecordingDrawCommands::bind_vertex_buffer",
                "binding / offset",
                "is out of range",
            ));
        }
        self.keep_alive(buffer.clone());
        // SAFETY: The guard exclusively owns the active recording. The buffer device, usage,
        // binding, and offset were checked, and the payload will retain the buffer.
        unsafe { buffer.cmd_bind_vertex(self.slot.buffer, binding, offset) };
        Ok(())
    }

    /// Binds a buffer of 16-bit or 32-bit indices from this device and retains it through GPU completion.
    pub fn bind_index_buffer(&mut self, buffer: &Arc<VkBuffer>, offset: vk::DeviceSize, index_type: vk::IndexType) -> VulkanResult<()> {
        if !Arc::ptr_eq(self.slot.pool.device(), buffer.device()) {
            return Err(VkError::invalid_argument(
                "RecordingDrawCommands::bind_index_buffer",
                "buffer",
                "belongs to another device",
            ));
        }
        if !buffer.props().usage.contains(vk::BufferUsageFlags::INDEX_BUFFER) {
            return Err(VkError::invalid_argument(
                "RecordingDrawCommands::bind_index_buffer",
                "buffer",
                "lacks index buffer usage",
            ));
        }
        let index_size = match index_type {
            vk::IndexType::UINT16 => 2,
            vk::IndexType::UINT32 => 4,
            _ => {
                return Err(VkError::invalid_argument(
                    "RecordingDrawCommands::bind_index_buffer",
                    "index_type",
                    "unsupported index type",
                ));
            }
        };
        if offset >= buffer.size() || !buffer.index_offset_is_aligned(offset, index_size) {
            return Err(VkError::invalid_argument(
                "RecordingDrawCommands::bind_index_buffer",
                "offset",
                "is out of range or misaligned",
            ));
        }
        self.keep_alive(buffer.clone());
        // SAFETY: The guard exclusively owns the active recording. The buffer device, usage,
        // offset, and index type were checked, and the payload will retain the buffer.
        unsafe { buffer.cmd_bind_index(self.slot.buffer, offset, index_type) };
        Ok(())
    }

    /// Retain a resource through GPU completion, or until an unsubmitted draw is dropped.
    pub fn keep_alive(&mut self, resource: Arc<dyn Send + Sync>) {
        self.resources.push(resource);
    }

    /// Retain a texture's image and view through GPU completion.
    pub fn keep_texture_alive(&mut self, texture: &Texture) {
        self.keep_alive(texture.storage.clone());
    }

    pub fn finish(mut self) -> VulkanResult<DrawPayload> {
        let cmd_buffer = self.slot.buffer;
        // SAFETY: The ring started recording this buffer and remains exclusively borrowed.
        unsafe { self.slot.pool.device().end_command_buffer(cmd_buffer) }
            .describe_err("Failed to end recording secondary command buffer")?;
        if let Some(pipeline) = self.bound_pipeline.take() {
            self.keep_alive(pipeline);
        }
        self.resources.push(self.slot.clone());
        Ok(DrawPayload {
            cmd_buffer,
            swapchain_generation: self.swapchain_generation,
            target: self.target,
            resources: self.resources,
            on_frame_finish: None,
        })
    }
}

#[allow(clippy::type_complexity)]
pub struct DrawPayload {
    cmd_buffer: vk::CommandBuffer,
    swapchain_generation: u64,
    target: GraphicsPipelineTarget,
    resources: Vec<Arc<dyn Send + Sync>>,
    on_frame_finish: Option<Box<dyn FnOnce(&VulkanDevice) + Send + Sync>>,
}

impl std::fmt::Debug for DrawPayload {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("DrawPayload")
            .field("cmd_buffer", &self.cmd_buffer)
            .field("on_frame_finish", &self.on_frame_finish.as_ref().map(|_| "..."))
            .finish()
    }
}

impl DrawPayload {
    /// Wrap an externally recorded secondary command buffer for this engine's current render target.
    ///
    /// # Safety
    /// The buffer must be executable and compatible with the engine's rendering inheritance.
    /// The supplied owner must retain its pool and all referenced Vulkan objects and memory.
    /// Do not reset, re-record, resubmit, destroy, or incompatibly modify them while the payload
    /// is outstanding, including after submission until GPU completion.
    ///
    /// ```compile_fail,E0133
    /// use std::sync::Arc;
    /// use vkengine::{DrawPayload, VulkanEngine};
    /// fn unchecked(engine: &VulkanEngine, buffer: ash::vk::CommandBuffer) {
    ///     let _ = DrawPayload::new(engine, buffer, Arc::new(()));
    /// }
    /// ```
    pub unsafe fn new(engine: &VulkanEngine, cmd_buffer: vk::CommandBuffer, owner: Arc<dyn Send + Sync>) -> Self {
        Self {
            cmd_buffer,
            swapchain_generation: engine.swapchain_generation,
            target: GraphicsPipelineTarget::from_engine(engine),
            resources: vec![owner],
            on_frame_finish: None,
        }
    }

    /// Run a callback after a submitted draw completes. Dropping an unsubmitted draw drops its captures.
    ///
    /// # Safety
    /// The requirements of [`Self::new`] apply.
    pub unsafe fn new_with_callback<F>(
        engine: &VulkanEngine, cmd_buffer: vk::CommandBuffer, owner: Arc<dyn Send + Sync>, on_frame_finish: F,
    ) -> Self
    where
        F: FnOnce(&VulkanDevice) + Send + Sync + 'static,
    {
        // SAFETY: The caller supplies the same recording and ownership guarantees as for new.
        let mut payload = unsafe { Self::new(engine, cmd_buffer, owner) };
        payload.on_frame_finish = Some(Box::new(on_frame_finish));
        payload
    }

    /// Holds a resource for the lifetime of the recorded or submitted draw.
    pub(crate) fn keep_alive(&mut self, resource: Arc<dyn Send + Sync>) {
        self.resources.push(resource);
    }
}

impl VkOwned<vk::QueryPool> {
    /// # Safety
    /// The command buffer must be recording on this device. The query range and
    /// synchronization must satisfy `vkCmdResetQueryPool`. Keep the pool alive through execution.
    pub unsafe fn cmd_reset(&self, commands: vk::CommandBuffer, first: u32, count: u32) {
        unsafe { self.device().cmd_reset_query_pool(commands, **self, first, count) };
    }

    /// # Safety
    /// The command buffer must be recording on this device, and the query and stage
    /// must satisfy `vkCmdWriteTimestamp`. Keep the pool alive through execution.
    pub unsafe fn cmd_write_timestamp(&self, commands: vk::CommandBuffer, stage: vk::PipelineStageFlags, query: u32) {
        unsafe { self.device().cmd_write_timestamp(commands, stage, **self, query) };
    }

    /// # Safety
    /// The query range, data layout, flags and synchronization must satisfy
    /// `vkGetQueryPoolResults`. Vulkan's writes must produce valid values of `T`.
    pub unsafe fn get_results<T>(&self, first: u32, data: &mut [T], flags: vk::QueryResultFlags) -> ash::prelude::VkResult<()> {
        unsafe { self.device().get_query_pool_results(**self, first, data, flags) }
    }
}

enum FrameTimestamp {
    Start = 0,
    End = 1,
}

#[derive(Debug)]
struct TimestampQueryPool(VkOwned<vk::QueryPool>);

impl TimestampQueryPool {
    const COUNT: usize = 2;

    fn new(device: &Arc<VulkanDevice>) -> VulkanResult<Self> {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(Self::COUNT as u32);
        // SAFETY: The info creates a timestamp pool with a valid, nonzero query count.
        let mut pool = unsafe { info.create_owned(device) }?;
        pool.set_debug_name("Timestamp QueryPool");
        Ok(Self(pool))
    }

    /// # Safety
    /// The command buffer must be recording on this device and prior uses of the pool must be synchronized.
    unsafe fn cmd_reset(&self, commands: vk::CommandBuffer) {
        unsafe { self.0.cmd_reset(commands, 0, Self::COUNT as u32) };
    }

    /// # Safety
    /// The command buffer must be recording on a graphics queue on this device that supports
    /// timestamps. The query must have been reset, and the pool must outlive the submission.
    unsafe fn cmd_write(&self, commands: vk::CommandBuffer, timestamp: FrameTimestamp) {
        let stage = match timestamp {
            FrameTimestamp::Start => vk::PipelineStageFlags::TOP_OF_PIPE,
            FrameTimestamp::End => vk::PipelineStageFlags::BOTTOM_OF_PIPE,
        };
        unsafe { self.0.cmd_write_timestamp(commands, stage, timestamp as u32) };
    }

    /// # Safety
    /// The submission that reset and wrote both queries must have completed.
    unsafe fn read_completed(&self) -> Option<[u64; Self::COUNT]> {
        #[repr(C, align(8))]
        struct Results([u64; TimestampQueryPool::COUNT]);
        let mut results = Results([0; Self::COUNT]);
        // SAFETY: The caller guarantees the queries were written. The output holds one
        // aligned u64 per query, matching TYPE_64 with no extra result fields.
        unsafe { self.0.get_results(0, &mut results.0, vk::QueryResultFlags::TYPE_64) }.ok()?;
        Some(results.0)
    }
}

/// Proof that this slot's previous submission, if any, reached its timeline value.
struct CompletedFrame<'a> {
    state: &'a FrameState,
}

impl CompletedFrame<'_> {
    fn timestamps(&self) -> Option<[u64; TimestampQueryPool::COUNT]> {
        if self.state.wait_frame == 0 {
            return None;
        }
        let pool = self.state.time_query.as_ref()?;
        // SAFETY: The wait succeeded for the nonzero value set by the submission that wrote this pool.
        unsafe { pool.read_completed() }
    }
}

struct FrameState {
    image_avail_sem: VkOwned<vk::Semaphore>, // present -> image acquired
    in_flight_sem: TimelineSemaphore,        // queue submit -> frame finished
    time_query: Option<TimestampQueryPool>,
    wait_frame: u64,
    payload: Vec<DrawPayload>,
    compute_passes: Vec<ComputePayload>,
}

impl FrameState {
    fn new(device: &Arc<VulkanDevice>, gpu_timing: bool) -> VulkanResult<Self> {
        let mut image_avail_sem = device.make_semaphore(vk::SemaphoreType::BINARY)?;
        let mut in_flight_sem = device.make_timeline_semaphore()?;
        let time_query = gpu_timing.then(|| TimestampQueryPool::new(device)).transpose()?;
        image_avail_sem.set_debug_name("Image available semaphore");
        in_flight_sem.set_debug_name("In-flight semaphore");
        Ok(Self {
            image_avail_sem,
            in_flight_sem,
            wait_frame: 0,
            payload: vec![],
            compute_passes: vec![],
            time_query,
        })
    }

    fn wait_for_completion(&self) -> VulkanResult<CompletedFrame<'_>> {
        self.in_flight_sem.wait_on_host(self.wait_frame, u64::MAX)?;
        Ok(CompletedFrame { state: self })
    }

    fn execute_on_finish(&mut self) {
        for pl in self.payload.drain(..) {
            if let Some(f) = pl.on_frame_finish {
                f(self.in_flight_sem.device())
            }
        }
        self.compute_passes.clear();
    }
}

impl std::fmt::Debug for FrameState {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("FrameState")
            .field("image_avail_sem", &self.image_avail_sem)
            .field("in_flight_sem", &self.in_flight_sem)
            .field("wait_frame", &self.wait_frame)
            .field("time_query", &self.time_query)
            .finish_non_exhaustive()
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct SamplerOptions {
    pub mag_filter: vk::Filter,
    pub min_filter: vk::Filter,
    pub mipmap_mode: vk::SamplerMipmapMode,
    pub mipmapping: bool,
    pub wrap_u: vk::SamplerAddressMode,
    pub wrap_v: vk::SamplerAddressMode,
    pub anisotropy: Option<u8>,
}

impl SamplerOptions {
    /// Whether sampling needs the format's linear-filter feature, matching the sampler `create_sampler` builds.
    #[cfg(feature = "scene")]
    pub(crate) fn uses_linear_filtering(&self) -> bool {
        self.mag_filter == vk::Filter::LINEAR
            || self.min_filter == vk::Filter::LINEAR
            || (self.mipmapping && self.mipmap_mode == vk::SamplerMipmapMode::LINEAR)
    }

    pub(crate) fn create_sampler(&self, device: &VulkanDevice) -> VulkanResult<vk::Sampler> {
        if ![self.mag_filter, self.min_filter]
            .into_iter()
            .all(|f| matches!(f, vk::Filter::NEAREST | vk::Filter::LINEAR))
            || (self.mipmapping && !matches!(self.mipmap_mode, vk::SamplerMipmapMode::NEAREST | vk::SamplerMipmapMode::LINEAR))
            || ![self.wrap_u, self.wrap_v].into_iter().all(|mode| {
                matches!(
                    mode,
                    vk::SamplerAddressMode::REPEAT
                        | vk::SamplerAddressMode::MIRRORED_REPEAT
                        | vk::SamplerAddressMode::CLAMP_TO_EDGE
                        | vk::SamplerAddressMode::CLAMP_TO_BORDER
                )
            })
        {
            return Err(VkError::invalid_argument(
                "SamplerOptions::create_sampler",
                "self",
                "unsupported sampler options",
            ));
        }
        let info = vk::SamplerCreateInfo::default()
            .mag_filter(self.mag_filter)
            .min_filter(self.min_filter)
            .address_mode_u(self.wrap_u)
            .address_mode_v(self.wrap_v)
            .address_mode_w(vk::SamplerAddressMode::REPEAT)
            .anisotropy_enable(self.anisotropy.is_some())
            .max_anisotropy(self.anisotropy.unwrap_or(1) as f32)
            .border_color(vk::BorderColor::INT_OPAQUE_BLACK)
            .unnormalized_coordinates(false)
            .compare_enable(false)
            .compare_op(vk::CompareOp::ALWAYS)
            .min_lod(0.0)
            // A positive clamp preserves the minification filter for base-level sampling.
            .max_lod(if self.mipmapping { vk::LOD_CLAMP_NONE } else { 0.25 })
            .mipmap_mode(if self.mipmapping {
                self.mipmap_mode
            } else {
                vk::SamplerMipmapMode::NEAREST
            });
        // SAFETY: Filter and address modes are checked above and get_sampler clamps enabled anisotropy.
        unsafe { info.create(device) }
    }
}

impl Default for SamplerOptions {
    fn default() -> Self {
        Self {
            mag_filter: vk::Filter::LINEAR,
            min_filter: vk::Filter::LINEAR,
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            mipmapping: true,
            wrap_u: vk::SamplerAddressMode::REPEAT,
            wrap_v: vk::SamplerAddressMode::REPEAT,
            anisotropy: None,
        }
    }
}

impl From<vk::Filter> for SamplerOptions {
    fn from(filter: vk::Filter) -> Self {
        Self {
            mag_filter: filter,
            min_filter: filter,
            ..Default::default()
        }
    }
}

impl From<vk::SamplerAddressMode> for SamplerOptions {
    fn from(wrap: vk::SamplerAddressMode) -> Self {
        Self {
            wrap_u: wrap,
            wrap_v: wrap,
            ..Default::default()
        }
    }
}

#[cfg(all(test, feature = "scene"))]
mod tests {
    use super::*;

    #[test]
    fn linear_filtering_follows_the_created_sampler() {
        let nearest = SamplerOptions {
            mag_filter: vk::Filter::NEAREST,
            min_filter: vk::Filter::NEAREST,
            mipmap_mode: vk::SamplerMipmapMode::NEAREST,
            ..SamplerOptions::default()
        };
        assert!(!nearest.uses_linear_filtering());
        assert!(SamplerOptions::default().uses_linear_filtering());
        assert!(SamplerOptions { mag_filter: vk::Filter::LINEAR, ..nearest }.uses_linear_filtering());
        assert!(SamplerOptions { min_filter: vk::Filter::LINEAR, ..nearest }.uses_linear_filtering());
        let linear_mips = SamplerOptions {
            mipmap_mode: vk::SamplerMipmapMode::LINEAR,
            ..nearest
        };
        assert!(linear_mips.uses_linear_filtering());
        // create_sampler uses nearest mip selection when mipmapping is off.
        assert!(!SamplerOptions { mipmapping: false, ..linear_mips }.uses_linear_filtering());
    }
}
