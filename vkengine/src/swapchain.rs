use crate::create::{CreateFromInfo, VkOwned};
use crate::device::{ImageParams, VkImage, VulkanDevice};
use crate::types::{ErrorDescription, VkError, VulkanResult};
use crate::window_surface::Surface;
use ash::vk;
use glam::UVec2;
use gpu_allocator::MemoryLocation;
use std::sync::Arc;

pub struct Swapchain {
    // Destroy all swapchain resources before releasing the surface.
    state: SwapchainState,
    surface: Surface,
}

pub struct SwapchainState {
    device: Arc<VulkanDevice>,
    pub handle: vk::SwapchainKHR,
    pub images: Vec<vk::Image>,
    image_views: Vec<VkOwned<vk::ImageView>>,
    render_finished_sems: Vec<VkOwned<vk::Semaphore>>,
    pub format: vk::Format,
    pub color_space: vk::ColorSpaceKHR,
    pub extent: vk::Extent2D,
    pub(crate) present_mode: vk::PresentModeKHR,
    pub samples: vk::SampleCountFlags,
    pub msaa_image: Option<VkImage>,
    msaa_imgview: Option<VkOwned<vk::ImageView>>,
    pub depth_image: Option<VkImage>,
    depth_imgview: Option<VkOwned<vk::ImageView>>,
    pub depth_format: vk::Format,
    pub vsync: bool,
}

impl Swapchain {
    pub const SUBRESOURCE_RANGE: vk::ImageSubresourceRange = vk::ImageSubresourceRange {
        aspect_mask: vk::ImageAspectFlags::COLOR,
        base_mip_level: 0,
        level_count: 1,
        base_array_layer: 0,
        layer_count: 1,
    };

    pub(crate) fn new(
        device: &Arc<VulkanDevice>, surface: Surface, win_size: UVec2, image_count: u32, depth_format: vk::Format,
        samples: vk::SampleCountFlags, vsync: bool,
    ) -> VulkanResult<Self> {
        let mut state = SwapchainState::create(device, &surface, win_size, image_count, vsync, false, None)?;
        state.create_msaa_attachment(samples)?;
        state.create_depth_attachment(depth_format)?;
        tracing::debug!(present_mode = ?state.present_mode, width = state.extent.width, height = state.extent.height, "Configured swapchain");
        Ok(Self { state, surface })
    }

    #[cfg(feature = "scene")]
    pub(crate) fn hdr_output_supported(&self) -> VulkanResult<bool> {
        let instance = &self.state.device.instance;
        Ok(instance.swapchain_colorspace_enabled
            && instance
                .query_surface_info(self.state.device.dev_info().phys_dev, self.surface.handle())?
                .find_hdr_surface_format()
                .is_some())
    }

    pub(crate) fn recreate(&mut self, win_size: UVec2, samples: vk::SampleCountFlags, vsync: bool, hdr_output: bool) -> VulkanResult<()> {
        let device = Arc::clone(&self.state.device);
        let mut state = SwapchainState::create(
            &device,
            &self.surface,
            win_size,
            self.state.images.len() as _,
            vsync,
            hdr_output,
            Some(&mut self.state),
        )?;
        if state.hdr_output_enabled() {
            // Scene depth and MSAA live in the compositor. The HDR swapchain is single-sampled.
            state.samples = samples;
            state.depth_format = self.state.depth_format;
        } else {
            state.create_msaa_attachment(samples)?;
            state.create_depth_attachment(self.state.depth_format)?;
        }
        self.state = state;
        Ok(())
    }
}

impl std::ops::Deref for Swapchain {
    type Target = SwapchainState;

    fn deref(&self) -> &Self::Target {
        &self.state
    }
}

impl SwapchainState {
    fn create(
        device: &Arc<VulkanDevice>, surface: &Surface, win_size: UVec2, image_count: u32, vsync: bool, hdr_output: bool,
        old_swapchain: Option<&mut Self>,
    ) -> VulkanResult<Self> {
        let (width, height) = (win_size.x, win_size.y);
        if width == 0 || height == 0 {
            return Err(VkError::SurfaceNotDrawable);
        }
        let old_handle = old_swapchain.as_ref().map_or(vk::SwapchainKHR::null(), |old| old.handle);
        if old_handle != vk::SwapchainKHR::null() {
            device.device_wait_idle()?;
        }
        let surface_info = device.instance.query_surface_info(device.dev_info().phys_dev, surface.handle())?;
        let extent = surface_info.calc_extent(width, height).ok_or(VkError::SurfaceNotDrawable)?;
        let hdr_format = surface_info
            .find_hdr_surface_format()
            .filter(|_| hdr_output && device.instance.swapchain_colorspace_enabled);
        let sdr_format = surface_info.find_sdr_surface_format();
        let mut surface_format = hdr_format.or(sdr_format).ok_or_else(|| {
            VkError::invalid_argument(
                "SwapchainState::create",
                "surface format",
                "the surface offers no supported output format",
            )
        })?;
        let present_mode = surface_info.find_present_mode(vsync);
        let img_count = surface_info.calc_image_count(image_count);
        let families = [device.dev_info().graphics_idx, device.dev_info().present_idx];
        let img_sharing_mode = if families[0] != families[1] {
            vk::SharingMode::CONCURRENT
        } else {
            vk::SharingMode::EXCLUSIVE
        };

        let swapchain_ci = vk::SwapchainCreateInfoKHR::default()
            .surface(surface.handle())
            .min_image_count(img_count)
            .image_format(surface_format.format)
            .image_color_space(surface_format.color_space)
            .image_extent(extent)
            .image_array_layers(1)
            .image_usage(vk::ImageUsageFlags::COLOR_ATTACHMENT)
            .image_sharing_mode(img_sharing_mode)
            .queue_family_indices(&families)
            .pre_transform(surface_info.capabilities.current_transform)
            .composite_alpha(vk::CompositeAlphaFlagsKHR::OPAQUE)
            .present_mode(present_mode)
            .clipped(true)
            .old_swapchain(old_handle);

        let mut result = unsafe { device.swapchain_fn().create_swapchain(&swapchain_ci, None) };
        // Vulkan retires the old handle even when creation fails.
        if let Some(old) = old_swapchain {
            old.destroy_handle();
        }
        if let Some(sdr) = sdr_format
            && hdr_format.is_some()
            && matches!(
                result,
                Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED | vk::Result::ERROR_INITIALIZATION_FAILED)
            )
        {
            tracing::warn!("HDR swapchain creation failed, using SDR output");
            surface_format = sdr;
            let fallback = swapchain_ci
                .image_format(sdr.format)
                .image_color_space(sdr.color_space)
                .old_swapchain(vk::SwapchainKHR::null());
            result = unsafe { device.swapchain_fn().create_swapchain(&fallback, None) };
        }
        if result == Err(vk::Result::ERROR_INITIALIZATION_FAILED) {
            // The window may have been minimized between the capability query and creation.
            let surface = device.instance.query_surface_info(device.dev_info().phys_dev, surface.handle())?;
            if surface.calc_extent(width, height).is_none() {
                return Err(VkError::SurfaceNotDrawable);
            }
        }
        let swapchain = result.describe_err("Failed to create swapchain")?;

        let mut swapchain = Self {
            device: Arc::clone(device),
            handle: swapchain,
            images: Vec::new(),
            image_views: Vec::new(),
            render_finished_sems: Vec::new(),
            format: surface_format.format,
            color_space: surface_format.color_space,
            extent,
            present_mode,
            samples: vk::SampleCountFlags::TYPE_1,
            msaa_image: None,
            msaa_imgview: None,
            depth_image: None,
            depth_imgview: None,
            depth_format: vk::Format::UNDEFINED,
            vsync,
        };

        swapchain.images = unsafe {
            device
                .swapchain_fn()
                .get_swapchain_images(swapchain.handle)
                .describe_err("Failed to get swapchain images")?
        };

        for (index, &image) in swapchain.images.iter().enumerate() {
            let info = vk::ImageViewCreateInfo::default()
                .image(image)
                .format(surface_format.format)
                .view_type(vk::ImageViewType::TYPE_2D)
                .subresource_range(Swapchain::SUBRESOURCE_RANGE);
            // SAFETY: The swapchain owns this one-layer image in the selected surface format.
            let view = unsafe { info.create_owned(device) }?;
            swapchain.image_views.push(view);

            // Waiting on this image's next acquire signal makes its present wait semaphore reusable.
            let mut sem = device.make_semaphore(vk::SemaphoreType::BINARY)?;
            sem.set_debug_name(&format!("Render finished semaphore {index}"));
            swapchain.render_finished_sems.push(sem);
        }

        Ok(swapchain)
    }

    fn destroy_handle(&mut self) {
        self.render_finished_sems.clear();
        self.image_views.clear();
        let handle = std::mem::replace(&mut self.handle, vk::SwapchainKHR::null());
        if handle != vk::SwapchainKHR::null() {
            unsafe { self.device.swapchain_fn().destroy_swapchain(handle, None) };
        }
    }

    pub(crate) fn render_finished_semaphore(&self, image_idx: usize) -> vk::Semaphore {
        *self.render_finished_sems[image_idx]
    }

    fn create_msaa_attachment(&mut self, samples: vk::SampleCountFlags) -> VulkanResult<()> {
        if samples == vk::SampleCountFlags::TYPE_1 {
            return Ok(());
        }
        let mut image = self.device.allocate_image(
            ImageParams {
                width: self.extent.width,
                height: self.extent.height,
                samples,
                format: self.format,
                ..Default::default()
            },
            vk::ImageCreateFlags::empty(),
            vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
            MemoryLocation::GpuOnly,
        )?;
        // SAFETY: The attachment is a single-layer 2D image and swapchain state drops its view first.
        let mut imgview = unsafe { image.create_view(vk::ImageViewType::TYPE_2D) }?;

        image.set_debug_name("MSAA color image");
        imgview.set_debug_name("MSAA color image view");
        self.samples = samples;
        self.msaa_image = Some(image);
        self.msaa_imgview = Some(imgview);
        Ok(())
    }

    fn create_depth_attachment(&mut self, depth_format: vk::Format) -> VulkanResult<()> {
        if depth_format == vk::Format::UNDEFINED {
            return VkError::internal("SwapchainState::create_depth_attachment", "depth format is undefined").into();
        }
        let mut depth_image = self.device.allocate_image(
            ImageParams {
                width: self.extent.width,
                height: self.extent.height,
                samples: self.samples,
                format: depth_format,
                ..Default::default()
            },
            vk::ImageCreateFlags::empty(),
            vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT,
            MemoryLocation::GpuOnly,
        )?;

        // SAFETY: The attachment is a single-layer 2D image and swapchain state drops its view first.
        let mut depth_imgview = unsafe { depth_image.create_view(vk::ImageViewType::TYPE_2D) }?;

        depth_image.set_debug_name("Depth image");
        depth_imgview.set_debug_name("Depth image view");

        self.depth_image = Some(depth_image);
        self.depth_imgview = Some(depth_imgview);
        self.depth_format = depth_format;
        Ok(())
    }

    pub(crate) fn hdr_output_enabled(&self) -> bool {
        self.color_space == vk::ColorSpaceKHR::EXTENDED_SRGB_LINEAR_EXT
    }

    #[inline]
    pub fn viewport(&self) -> vk::Viewport {
        vk::Viewport {
            x: 0.0,
            y: 0.0,
            width: self.extent.width as f32,
            height: self.extent.height as f32,
            min_depth: 0.0,
            max_depth: 1.0,
        }
    }

    #[inline]
    pub fn extent_rect(&self) -> vk::Rect2D {
        vk::Rect2D {
            offset: Default::default(),
            extent: self.extent,
        }
    }

    #[inline]
    pub fn aspect(&self) -> f32 {
        self.extent.width as f32 / self.extent.height as f32
    }

    #[inline]
    pub fn has_float_depth(&self) -> bool {
        matches!(self.depth_format, vk::Format::D32_SFLOAT | vk::Format::D32_SFLOAT_S8_UINT)
    }

    pub(crate) fn color_attachment(&self, image_idx: usize, clear_color: Option<[f32; 4]>) -> vk::RenderingAttachmentInfo<'_> {
        rendering_color_attachment(*self.image_views[image_idx], self.msaa_imgview.as_deref().copied(), clear_color)
    }

    pub(crate) fn depth_attachment(&self, rev_depth: bool) -> vk::RenderingAttachmentInfo<'_> {
        rendering_depth_attachment(*self.depth_imgview.as_deref().expect("missing depth image view"), rev_depth)
    }

    pub(crate) fn presentation_color_attachment(&self, image_idx: usize) -> vk::RenderingAttachmentInfo<'_> {
        rendering_color_attachment(*self.image_views[image_idx], None, None)
    }
}

pub(crate) fn rendering_color_attachment(
    color: vk::ImageView, msaa: Option<vk::ImageView>, clear_color: Option<[f32; 4]>,
) -> vk::RenderingAttachmentInfo<'static> {
    let layout = vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL;
    let attachment = vk::RenderingAttachmentInfo::default().image_layout(layout);
    let attachment = if let Some(msaa) = msaa {
        attachment
            .image_view(msaa)
            .store_op(vk::AttachmentStoreOp::DONT_CARE)
            .resolve_mode(vk::ResolveModeFlags::AVERAGE)
            .resolve_image_view(color)
            .resolve_image_layout(layout)
    } else {
        attachment.image_view(color).store_op(vk::AttachmentStoreOp::STORE)
    };
    match clear_color {
        Some(float32) => attachment.load_op(vk::AttachmentLoadOp::CLEAR).clear_value(vk::ClearValue {
            color: vk::ClearColorValue { float32 },
        }),
        None => attachment.load_op(vk::AttachmentLoadOp::DONT_CARE),
    }
}

pub(crate) fn rendering_depth_attachment(depth: vk::ImageView, reverse_depth: bool) -> vk::RenderingAttachmentInfo<'static> {
    vk::RenderingAttachmentInfo::default()
        .image_view(depth)
        .image_layout(vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL)
        .load_op(vk::AttachmentLoadOp::CLEAR)
        .store_op(vk::AttachmentStoreOp::DONT_CARE)
        .clear_value(vk::ClearValue {
            depth_stencil: vk::ClearDepthStencilValue {
                depth: if reverse_depth { 0.0 } else { 1.0 },
                stencil: 0,
            },
        })
}

impl Drop for SwapchainState {
    fn drop(&mut self) {
        self.destroy_handle();
        // Release views before dropping their attachments.
        drop(self.msaa_imgview.take());
        drop(self.depth_imgview.take());
    }
}

impl std::fmt::Debug for Swapchain {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Swapchain")
            .field("handle", &self.handle)
            .field("format", &self.format)
            .field("extent", &self.extent)
            .field("samples", &self.samples)
            .field("vsync", &self.vsync)
            .finish_non_exhaustive()
    }
}
