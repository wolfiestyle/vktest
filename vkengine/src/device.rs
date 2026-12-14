use crate::create::{CreateFromInfo, CreationGuard, VkOwned, guard_device_handle};
use crate::debug::{CommandLabel, DebugUtils};
use crate::engine::SamplerOptions;
use crate::format::{FormatInfo, image_aspect_flags, image_format_extension, is_ycbcr_format};
use crate::instance::{DeviceInfo, DeviceSelection, VulkanInstance};
use crate::types::*;
use ash::khr;
use ash::vk;
use glam::UVec2;
use gpu_allocator::MemoryLocation;
use gpu_allocator::vulkan::{Allocation, AllocationCreateDesc, AllocationScheme, Allocator, AllocatorCreateDesc};
use std::collections::HashMap;
use std::ffi::CStr;
use std::mem::{ManuallyDrop, size_of};
use std::slice;
use std::sync::{Arc, Mutex};

mod compute;
pub(crate) mod upload;
use upload::TextureBatch;
#[cfg(feature = "image")]
mod rgb;
pub(crate) use compute::ComputeRecording;

const TRANSFER_LABEL_COLOR: [f32; 4] = [0.25, 0.60, 0.65, 1.0];
const BUFFER_UPLOAD_CHUNK_SIZE: usize = 32 * 1024 * 1024;
const IMAGE_ATTACHMENT_USAGE: vk::ImageUsageFlags = vk::ImageUsageFlags::from_raw(
    vk::ImageUsageFlags::COLOR_ATTACHMENT.as_raw()
        | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT.as_raw()
        | vk::ImageUsageFlags::INPUT_ATTACHMENT.as_raw(),
);

pub struct VulkanDevice {
    pub(crate) instance: Arc<VulkanInstance>,
    dev_info: DeviceInfo,
    device: ash::Device,
    #[cfg(feature = "image")]
    rgb_pipelines: [std::sync::OnceLock<Option<rgb::ExpansionPipeline>>; 3],
    format_properties: Mutex<HashMap<vk::Format, vk::FormatProperties>>,
    // The two roles can identify the same Vulkan queue.
    queues: Mutex<(vk::Queue, vk::Queue)>,
    // Immutable samplers must survive their layouts, including layouts held after engine drop.
    samplers: Mutex<HashMap<SamplerOptions, vk::Sampler>>,
    // Held from command buffer allocation through completion and release.
    transfer: Mutex<TransferState>,
    swapchain_fn: khr::swapchain::Device,
    pushdesc_fn: khr::push_descriptor::Device,
    allocator: ManuallyDrop<Mutex<Allocator>>,
    #[cfg(any(debug_assertions, profile_gpu_markers, feature = "gpu-markers"))]
    debug_utils: Option<DebugUtils>,
}

impl VulkanDevice {
    pub(crate) fn new(surface: &crate::window_surface::Surface, selection: DeviceSelection) -> VulkanResult<Self> {
        let instance = Arc::clone(&surface.instance);
        let dev_info = instance.pick_physical_device(surface.handle(), selection)?;
        tracing::info!(device = %dev_info.name, driver = %dev_info.driver, "Selected Vulkan device");
        let device = CreationGuard::new(instance.create_logical_device(&dev_info)?, |device| unsafe {
            device.destroy_device(None)
        });
        let graphics_queue = unsafe { device.get_device_queue(dev_info.graphics_idx, 0) };
        let present_queue = unsafe { device.get_device_queue(dev_info.present_idx, 0) };
        let swapchain_fn = khr::swapchain::Device::new(&instance, &device);
        let pushdesc_fn = khr::push_descriptor::Device::new(&instance, &device);

        let pool_info = vk::CommandPoolCreateInfo::default()
            .flags(vk::CommandPoolCreateFlags::TRANSIENT)
            .queue_family_index(dev_info.graphics_idx);
        // SAFETY: Logical device creation enabled this graphics queue family.
        let transfer_pool = guard_device_handle(&device, unsafe { pool_info.create(&device) }?);
        // SAFETY: The default fence info contains no pointers or handles.
        let transfer_fence = guard_device_handle(&device, unsafe { vk::FenceCreateInfo::default().create(&device) }?);

        let allocator = Allocator::new(&AllocatorCreateDesc {
            instance: (**instance).clone(),
            device: (*device).clone(),
            physical_device: dev_info.phys_dev,
            debug_settings: Default::default(),
            buffer_device_address: false,
            allocation_sizes: Default::default(),
        })?;

        let transfer_fence = transfer_fence.take();
        let transfer_pool = transfer_pool.take();
        let device = device.take();
        let this = Self {
            #[cfg(any(debug_assertions, profile_gpu_markers, feature = "gpu-markers"))]
            debug_utils: instance.debug_utils_enabled.then(|| DebugUtils::new(&instance, &device)),
            instance,
            #[cfg(feature = "image")]
            rgb_pipelines: Default::default(),
            format_properties: Default::default(),
            dev_info,
            device,
            queues: Mutex::new((graphics_queue, present_queue)),
            samplers: Default::default(),
            transfer: Mutex::new(TransferState {
                pool: transfer_pool,
                fence: Some(transfer_fence),
            }),
            swapchain_fn,
            pushdesc_fn,
            allocator: ManuallyDrop::new(allocator.into()),
        };

        this.debug(|d| unsafe {
            d.set_object_name(transfer_pool, "One-time command pool");
            d.set_object_name(transfer_fence, "One-time fence");
        });

        Ok(this)
    }

    /// Returns the selected device's properties and queue families.
    pub fn dev_info(&self) -> &DeviceInfo {
        &self.dev_info
    }

    /// Borrows the logical device and its Vulkan dispatch table.
    ///
    /// ```compile_fail,E0616
    /// fn access_mutably(device: &mut vkengine::VulkanDevice) {
    ///     let _ = &mut device.device;
    /// }
    /// ```
    #[inline]
    pub fn device(&self) -> &ash::Device {
        &self.device
    }

    /// Borrows this device's swapchain dispatch table.
    ///
    /// ```compile_fail,E0616
    /// fn access_mutably(device: &mut vkengine::VulkanDevice) {
    ///     let _ = &mut device.swapchain_fn;
    /// }
    /// ```
    #[inline]
    pub fn swapchain_fn(&self) -> &khr::swapchain::Device {
        &self.swapchain_fn
    }

    /// Borrows this device's push-descriptor dispatch table.
    ///
    /// ```compile_fail,E0616
    /// fn access_mutably(device: &mut vkengine::VulkanDevice) {
    ///     let _ = &mut device.pushdesc_fn;
    /// }
    /// ```
    #[inline]
    pub fn pushdesc_fn(&self) -> &khr::push_descriptor::Device {
        &self.pushdesc_fn
    }

    /// Runs a host operation with exclusive access to the graphics and presentation queues, in that order.
    /// Use the handles only during the callback. The callback must not reenter queue access or
    /// call engine operations that acquire the transfer pool (the transfer pool is locked first).
    pub fn with_queues<R>(&self, operation: impl FnOnce(vk::Queue, vk::Queue) -> R) -> R {
        let queues = self.queues.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        operation(queues.0, queues.1)
    }

    /// Waits for all queues while excluding concurrent host submissions and presentation.
    pub fn device_wait_idle(&self) -> ash::prelude::VkResult<()> {
        self.with_queues(|_, _| unsafe { self.device.device_wait_idle() })
    }

    /// Get a cached sampler. The device retains it for the device's lifetime.
    pub fn get_sampler(&self, mut params: SamplerOptions) -> VulkanResult<vk::Sampler> {
        use std::collections::hash_map::Entry;
        if let Some(aniso) = &mut params.anisotropy {
            *aniso = (*aniso).clamp(1, self.dev_info().max_aniso as u8);
        }
        match self.samplers.lock().unwrap().entry(params) {
            Entry::Occupied(entry) => Ok(*entry.get()),
            Entry::Vacant(entry) => {
                let sampler = params.create_sampler(self)?;
                Ok(*entry.insert(sampler))
            }
        }
    }

    /// Creates an owned binary semaphore or a timeline semaphore with initial value zero.
    pub fn make_semaphore(self: &Arc<Self>, sem_type: vk::SemaphoreType) -> VulkanResult<VkOwned<vk::Semaphore>> {
        if !matches!(sem_type, vk::SemaphoreType::BINARY | vk::SemaphoreType::TIMELINE) {
            return Err(VkError::invalid_argument(
                "VulkanDevice::make_semaphore",
                "sem_type",
                "unsupported semaphore type",
            ));
        }
        let mut sem_type_ci = vk::SemaphoreTypeCreateInfo::default().semaphore_type(sem_type);
        let info = vk::SemaphoreCreateInfo::default().push_next(&mut sem_type_ci);
        // SAFETY: Both semaphore types are enabled, the initial value is zero and the chained info is live.
        unsafe { info.create_owned(self) }
    }

    /// Creates an owned timeline semaphore with initial value zero.
    pub fn make_timeline_semaphore(self: &Arc<Self>) -> VulkanResult<TimelineSemaphore> {
        self.make_semaphore(vk::SemaphoreType::TIMELINE).map(TimelineSemaphore)
    }

    pub(crate) fn begin_one_time_commands(&self) -> VulkanResult<TransferCommands<'_>> {
        let state = self.transfer.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(state.pool)
            .level(vk::CommandBufferLevel::PRIMARY)
            .command_buffer_count(1);
        // SAFETY: The live transfer pool belongs to this device and is locked by this operation.
        let buffer = unsafe { info.create(&self.device) }?[0];
        let commands = TransferCommands {
            device: self,
            state,
            buffer,
            pending: false,
        };
        let begin_info = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
        // SAFETY: The fresh command buffer and its pool are exclusively accessed.
        unsafe { self.device.begin_command_buffer(buffer, &begin_info) }.describe_err("Failed to begin recording command buffer")?;
        Ok(commands)
    }

    pub fn allocate_buffer(self: &Arc<Self>, size: vk::DeviceSize, params: BufferParams) -> VulkanResult<VkBuffer> {
        let buffer_ci = vk::BufferCreateInfo::default()
            .size(size)
            .usage(params.usage)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        let buffer = guard_device_handle(&self.device, unsafe {
            self.device
                .create_buffer(&buffer_ci, None)
                .describe_err("Failed to create buffer")?
        });

        let buffer_info = vk::BufferMemoryRequirementsInfo2::default().buffer(*buffer);
        let mut ded_reqs = vk::MemoryDedicatedRequirements::default();
        let mut mem_reqs = vk::MemoryRequirements2::default().push_next(&mut ded_reqs);
        unsafe { self.device.get_buffer_memory_requirements2(&buffer_info, &mut mem_reqs) };

        let requirements = mem_reqs.memory_requirements;
        let allocation_scheme = if ded_reqs.prefers_dedicated_allocation != vk::FALSE {
            AllocationScheme::DedicatedBuffer(*buffer)
        } else {
            AllocationScheme::GpuAllocatorManaged
        };
        let allocation = self.allocator.lock().unwrap().allocate(&AllocationCreateDesc {
            name: "Buffer",
            requirements,
            location: params.location,
            linear: true,
            allocation_scheme,
        })?;

        let resource = MemoryObject {
            device: Arc::clone(self),
            handle: buffer.take(),
            memory: ManuallyDrop::new(allocation),
            size,
            props: params,
            usage: (),
        };

        unsafe {
            self.device
                .bind_buffer_memory(resource.handle(), resource.memory.memory(), resource.memory.offset())
                .describe_err("Failed to bind buffer memory")?
        };

        Ok(resource)
    }

    #[inline]
    pub fn allocate_cpu_buffer(self: &Arc<Self>, size: vk::DeviceSize, usage: vk::BufferUsageFlags) -> VulkanResult<VkBuffer> {
        let params = BufferParams {
            usage,
            location: MemoryLocation::CpuToGpu,
        };
        self.allocate_buffer(size, params)
    }

    #[inline]
    pub fn allocate_gpu_buffer(self: &Arc<Self>, size: vk::DeviceSize, usage: vk::BufferUsageFlags) -> VulkanResult<VkBuffer> {
        let params = BufferParams {
            usage,
            location: MemoryLocation::GpuOnly,
        };
        self.allocate_buffer(size, params)
    }

    /// Copies the entire source into a distinct destination buffer on this device.
    pub fn copy_buffer(&self, src_buffer: &VkBuffer, dst_buffer: &VkBuffer, dst_offset: u64) -> VulkanResult<()> {
        if !std::ptr::eq(self, src_buffer.device().as_ref()) {
            return Err(VkError::invalid_argument(
                "VulkanDevice::copy_buffer",
                "src_buffer",
                "must belong to the submitting device",
            ));
        }
        src_buffer.copy_to(dst_buffer, dst_offset)
    }

    /// Uploads data to a GPU buffer using up to 32 MiB of staging space per upload.
    pub fn create_buffer_from_data<T: bytemuck::NoUninit>(
        self: &Arc<Self>, data: &[T], usage: vk::BufferUsageFlags,
    ) -> VulkanResult<VkBuffer> {
        let bytes: &[u8] = bytemuck::cast_slice(data);
        if bytes.is_empty() {
            return Err(VkError::invalid_argument(
                "VulkanDevice::create_buffer_from_data",
                "data",
                "must contain at least one byte",
            ));
        }
        let mut dst_buffer = self.allocate_gpu_buffer(bytes.len() as u64, vk::BufferUsageFlags::TRANSFER_DST | usage)?;
        let staging_size = bytes.len().min(BUFFER_UPLOAD_CHUNK_SIZE) as u64;
        let mut staging = self.allocate_cpu_buffer(staging_size, vk::BufferUsageFlags::TRANSFER_SRC)?;

        for (index, chunk) in bytes.chunks(BUFFER_UPLOAD_CHUNK_SIZE).enumerate() {
            let dst_offset = (index * BUFFER_UPLOAD_CHUNK_SIZE) as u64;
            staging.map()?.write_bytes(chunk, 0);
            // The copy waits for completion before the next chunk overwrites staging.
            staging.copy_prefix_to(&dst_buffer, dst_offset, chunk.len() as u64)?;
        }

        if self.debug_utils().is_some() {
            dst_buffer.set_debug_name(&format!("Buffer {:?}", (dst_buffer.props().location, dst_buffer.props().usage)));
        }
        Ok(dst_buffer)
    }

    pub fn allocate_image(
        self: &Arc<Self>, params: ImageParams, flags: vk::ImageCreateFlags, img_usage: vk::ImageUsageFlags, location: MemoryLocation,
    ) -> VulkanResult<VkImage> {
        self.validate_image_creation(params, flags, img_usage)?;
        self.allocate_validated_image(params, flags, img_usage, location)
    }

    // Only called after checking the image parameters and the device format limits.
    fn allocate_validated_image(
        self: &Arc<Self>, params: ImageParams, flags: vk::ImageCreateFlags, img_usage: vk::ImageUsageFlags, location: MemoryLocation,
    ) -> VulkanResult<VkImage> {
        let image_ci = vk::ImageCreateInfo::default()
            .image_type(vk::ImageType::TYPE_2D)
            .extent(params.extent())
            .array_layers(params.layers)
            .mip_levels(params.mip_levels)
            .samples(params.samples)
            .format(params.format)
            .tiling(vk::ImageTiling::OPTIMAL)
            .initial_layout(vk::ImageLayout::UNDEFINED)
            .usage(img_usage)
            .flags(flags)
            .sharing_mode(vk::SharingMode::EXCLUSIVE);

        // SAFETY: The image description was checked against the enabled flags, usage and device limits.
        let image = guard_device_handle(&self.device, unsafe {
            self.device.create_image(&image_ci, None).describe_err("Failed to create image")?
        });

        let image_info = vk::ImageMemoryRequirementsInfo2::default().image(*image);
        let mut ded_reqs = vk::MemoryDedicatedRequirements::default();
        let mut mem_reqs = vk::MemoryRequirements2::default().push_next(&mut ded_reqs);
        unsafe { self.device.get_image_memory_requirements2(&image_info, &mut mem_reqs) };

        let requirements = mem_reqs.memory_requirements;
        let allocation_scheme = if ded_reqs.prefers_dedicated_allocation != vk::FALSE {
            AllocationScheme::DedicatedImage(*image)
        } else {
            AllocationScheme::GpuAllocatorManaged
        };
        let allocation = self.allocator.lock().unwrap().allocate(&AllocationCreateDesc {
            name: "Image",
            requirements,
            location,
            linear: false,
            allocation_scheme,
        })?;

        let resource = VkImage {
            device: Arc::clone(self),
            handle: image.take(),
            memory: ManuallyDrop::new(allocation),
            size: requirements.size,
            props: params,
            usage: img_usage,
        };

        unsafe {
            self.device
                .bind_image_memory(resource.handle(), resource.memory.memory(), resource.memory.offset())
                .describe_err("Failed to bind image memory")?;
        }

        Ok(resource)
    }

    fn validate_image_creation(&self, params: ImageParams, flags: vk::ImageCreateFlags, usage: vk::ImageUsageFlags) -> VulkanResult<()> {
        validate_image_create_params(params, flags, usage)?;
        let framebuffer = self.dev_info().max_framebuffer_extent;
        if usage.intersects(IMAGE_ATTACHMENT_USAGE) && (params.width > framebuffer.width || params.height > framebuffer.height) {
            return Err(VkError::invalid_argument(
                "VulkanDevice::allocate_image",
                "params.width / params.height",
                "exceed framebuffer limits",
            ));
        }
        self.validate_image_limits(params, flags, usage)
    }

    fn validate_image_limits(&self, params: ImageParams, flags: vk::ImageCreateFlags, usage: vk::ImageUsageFlags) -> VulkanResult<()> {
        let limits = self.image_format_limits(params.format, usage, flags)?;
        if params.width > limits.max_extent.width
            || params.height > limits.max_extent.height
            || params.layers > limits.max_array_layers
            || params.mip_levels > limits.max_mip_levels
            || !limits.sample_counts.contains(params.samples)
        {
            return Err(VkError::invalid_argument(
                "VulkanDevice::allocate_image",
                "params",
                "exceeds the device limits for the requested format, usage or flags",
            ));
        }
        Ok(())
    }

    pub(crate) fn image_format_limits(
        &self, format: vk::Format, usage: vk::ImageUsageFlags, flags: vk::ImageCreateFlags,
    ) -> VulkanResult<vk::ImageFormatProperties> {
        // SAFETY: The physical device belongs to this instance. The callers supply defined
        // formats and nonempty usage flags for optimal-tiled 2D images.
        match unsafe {
            self.instance.get_physical_device_image_format_properties(
                self.dev_info().phys_dev,
                format,
                vk::ImageType::TYPE_2D,
                vk::ImageTiling::OPTIMAL,
                usage,
                flags,
            )
        } {
            Ok(limits) => Ok(limits),
            Err(vk::Result::ERROR_FORMAT_NOT_SUPPORTED) => Err(VkError::invalid_argument(
                "VulkanDevice::allocate_image",
                "params.format / usage / flags",
                "format does not support the requested usage or flags",
            )),
            Err(err) => Err(VkError::VulkanMsg("Failed to query image format properties", err)),
        }
    }

    fn layout_to_access_and_stage(layout: vk::ImageLayout, is_dst: bool) -> (vk::AccessFlags, vk::PipelineStageFlags) {
        match layout {
            vk::ImageLayout::UNDEFINED if !is_dst => (vk::AccessFlags::empty(), vk::PipelineStageFlags::TOP_OF_PIPE),
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL => (vk::AccessFlags::TRANSFER_READ, vk::PipelineStageFlags::TRANSFER),
            vk::ImageLayout::TRANSFER_DST_OPTIMAL => (vk::AccessFlags::TRANSFER_WRITE, vk::PipelineStageFlags::TRANSFER),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL => (vk::AccessFlags::SHADER_READ, vk::PipelineStageFlags::FRAGMENT_SHADER),
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL if is_dst => (
                vk::AccessFlags::COLOR_ATTACHMENT_READ | vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            ),
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            ),
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_READ | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS | vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            ),
            vk::ImageLayout::GENERAL => (vk::AccessFlags::SHADER_WRITE, vk::PipelineStageFlags::COMPUTE_SHADER),
            vk::ImageLayout::PRESENT_SRC_KHR if is_dst => (vk::AccessFlags::empty(), vk::PipelineStageFlags::BOTTOM_OF_PIPE),
            _ => panic!("Unsupported layout transition"),
        }
    }

    /// # Safety
    /// The command buffer must be recording on this device with exclusive host access to it and
    /// its pool. The image, subresources, layouts and synchronization must be valid for the barrier.
    pub unsafe fn transition_image_layout(
        &self, cmd_buffer: vk::CommandBuffer, image: vk::Image, subresource: vk::ImageSubresourceRange, old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout,
    ) {
        let src_scope = Self::layout_to_access_and_stage(old_layout, false);
        // SAFETY: The caller guarantees the transition and its synchronization are valid.
        unsafe { self.transition_image_layout_with_src_scope(cmd_buffer, image, subresource, old_layout, new_layout, src_scope) };
    }

    /// # Safety
    /// The requirements of `transition_image_layout` apply. The source stages must support
    /// the supplied access mask, and the source scope must cover the prior uses being synchronized.
    pub(crate) unsafe fn transition_image_layout_with_src_scope(
        &self, cmd_buffer: vk::CommandBuffer, image: vk::Image, subresource: vk::ImageSubresourceRange, old_layout: vk::ImageLayout,
        new_layout: vk::ImageLayout, (src_access, src_stage): (vk::AccessFlags, vk::PipelineStageFlags),
    ) {
        let (dst_access, dst_stage) = Self::layout_to_access_and_stage(new_layout, true);

        let barrier = vk::ImageMemoryBarrier::default()
            .image(image)
            .old_layout(old_layout)
            .new_layout(new_layout)
            .src_access_mask(src_access)
            .dst_access_mask(dst_access)
            .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
            .subresource_range(subresource);
        unsafe {
            self.device.cmd_pipeline_barrier(
                cmd_buffer,
                src_stage,
                dst_stage,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                slice::from_ref(&barrier),
            );
        }
    }

    pub(crate) fn create_image_from_mips(self: &Arc<Self>, size: UVec2, format: vk::Format, mips: &[&[u8]]) -> VulkanResult<VkImage> {
        let (staging_size, regions) = mip_upload_layout(size, format, mips.iter().map(|level| level.len()))?;
        let params = ImageParams {
            width: size.x,
            height: size.y,
            format,
            mip_levels: mips.len() as u32,
            ..Default::default()
        };
        let image = self.allocate_image(
            params,
            vk::ImageCreateFlags::empty(),
            Self::MIP_UPLOAD_USAGE,
            MemoryLocation::GpuOnly,
        )?;
        let mut staging = self.allocate_cpu_buffer(staging_size as vk::DeviceSize, vk::BufferUsageFlags::TRANSFER_SRC)?;
        {
            let mut mem = staging.map()?;
            for (&data, region) in mips.iter().zip(&regions) {
                mem.write_bytes(data, region.buffer_offset as usize);
            }
        }

        let commands = self.begin_one_time_commands()?;
        let cmd = commands.buffer();
        let label = self.command_label(cmd, c"Upload texture mip levels", TRANSFER_LABEL_COLOR);
        // SAFETY: The transfer pool guard covers recording into this operation's command buffer.
        unsafe { image.cmd_transition_layout(cmd, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL) };
        unsafe {
            self.device
                .cmd_copy_buffer_to_image(cmd, *staging, *image, vk::ImageLayout::TRANSFER_DST_OPTIMAL, &regions);
            let barrier = vk::ImageMemoryBarrier::default()
                .old_layout(vk::ImageLayout::TRANSFER_DST_OPTIMAL)
                .new_layout(vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)
                .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                .dst_access_mask(vk::AccessFlags::SHADER_READ)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .image(*image)
                .subresource_range(params.subresource_range());
            self.device.cmd_pipeline_barrier(
                cmd,
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                slice::from_ref(&barrier),
            );
        }
        drop(label);
        commands.submit_and_wait()?;
        Ok(image)
    }

    const MIP_UPLOAD_USAGE: vk::ImageUsageFlags =
        vk::ImageUsageFlags::from_raw(vk::ImageUsageFlags::SAMPLED.as_raw() | vk::ImageUsageFlags::TRANSFER_DST.as_raw());

    const BASE_UPLOAD_USAGE: vk::ImageUsageFlags =
        vk::ImageUsageFlags::from_raw(Self::MIP_UPLOAD_USAGE.as_raw() | vk::ImageUsageFlags::TRANSFER_SRC.as_raw());

    #[cfg(feature = "scene")]
    pub(crate) fn supports_texture_upload(
        &self, size: UVec2, format: vk::Format, mip_levels: u32, linear_filtering: bool,
    ) -> VulkanResult<bool> {
        if (linear_filtering && !self.supports_linear_sampling(format)) || (mip_levels > 1 && !self.supports_mipmap_blits(format)) {
            return Ok(false);
        }
        let params = ImageParams {
            width: size.x,
            height: size.y,
            format,
            mip_levels,
            ..Default::default()
        };
        let block = FormatInfo::try_from(format)?.block_extent;
        let usage = if block.width == 1 && block.height == 1 {
            Self::BASE_UPLOAD_USAGE
        } else {
            if mip_levels > 1 {
                return Ok(false);
            }
            Self::MIP_UPLOAD_USAGE
        };
        match self.validate_image_creation(params, vk::ImageCreateFlags::empty(), usage) {
            Ok(()) => Ok(true),
            Err(VkError::InvalidArgument { .. }) => Ok(false),
            Err(error) => Err(error),
        }
    }

    #[cfg(feature = "scene")]
    pub(crate) fn supports_sampled_mips(&self, size: UVec2, format: vk::Format, levels: u32) -> bool {
        let params = ImageParams {
            width: size.x,
            height: size.y,
            format,
            mip_levels: levels,
            ..Default::default()
        };
        self.validate_image_creation(params, vk::ImageCreateFlags::empty(), Self::MIP_UPLOAD_USAGE)
            .is_ok()
    }

    pub fn create_image_from_data(
        self: &Arc<Self>, params: ImageParams, data: ImageData, flags: vk::ImageCreateFlags,
    ) -> VulkanResult<VkImage> {
        let commands = self.begin_one_time_commands()?;
        let mut batch = TextureBatch::new(commands.buffer());
        let image = self.record_image(params, data, flags, &mut batch)?;
        commands.submit_and_wait()?;
        Ok(image)
    }

    pub(crate) fn record_image(
        self: &Arc<Self>, params: ImageParams, data: ImageData, flags: vk::ImageCreateFlags, batch: &mut TextureBatch,
    ) -> VulkanResult<VkImage> {
        let (size, region) = image_base_copy_layout(params, UVec2::ZERO, params.size(), 0, data)?;
        if params.layers != region.image_subresource.layer_count {
            return VkError::invalid_argument(
                "VulkanDevice::create_image_from_data",
                "data",
                "layer count must match params.layers",
            )
            .into();
        }
        // create destination image that will be usable from shaders
        let mut tex_image = self.allocate_image(params, flags, Self::BASE_UPLOAD_USAGE, MemoryLocation::GpuOnly)?;
        if params.mip_levels > 1 && !self.supports_mipmap_blits(params.format) {
            return VkError::UnsupportedMipmapBlit { format: params.format }.into();
        }
        let cmd_buffer = batch.cmd;
        let src_buffer = batch.stage(self, size as u64)?;
        data.write_to_buffer(&mut src_buffer.map()?);
        let label = self.command_label(cmd_buffer, c"Upload texture", TRANSFER_LABEL_COLOR);
        // SAFETY: The batch exclusively owns the recording and this image is new.
        unsafe { tex_image.cmd_transition_layout(cmd_buffer, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL) };
        // SAFETY: The copy layout verifies the staging size and the image region. The image
        // is in transfer-dst layout and the batch retains staging until completion.
        unsafe {
            self.device.cmd_copy_buffer_to_image(
                cmd_buffer,
                **src_buffer,
                *tex_image,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                slice::from_ref(&region),
            );
            // generate mipmaps and set image to the final layout
            tex_image.cmd_generate_mipmaps(cmd_buffer);
        }
        drop(label);

        if self.debug_utils().is_some() {
            tex_image.set_debug_name(&format!("Image {:?}", (params.width, params.height, params.layers)));
        }

        Ok(tex_image)
    }

    /// Updates the base level of an image on this device.
    ///
    /// # Safety
    /// The layout, ownership, and synchronization requirements of [`VkImage::update_from_data`] apply.
    pub unsafe fn update_image_from_data(
        &self, image: &VkImage, current_layout: vk::ImageLayout, pos: UVec2, dims: UVec2, base_layer: u32, data: ImageData,
    ) -> VulkanResult<()> {
        if !std::ptr::eq(self, image.device().as_ref()) {
            return Err(VkError::invalid_argument(
                "VulkanDevice::update_image_from_data",
                "image",
                "must belong to the updating device",
            ));
        }
        unsafe { image.update_from_data(current_layout, pos, dims, base_layer, data) }
    }

    pub(crate) fn supports_vertex_buffer_format(&self, format: vk::Format) -> bool {
        self.format_properties(format)
            .buffer_features
            .contains(vk::FormatFeatureFlags::VERTEX_BUFFER)
    }

    fn format_properties(&self, format: vk::Format) -> vk::FormatProperties {
        *self.format_properties.lock().unwrap().entry(format).or_insert_with(|| {
            // SAFETY: This physical device was selected from the instance retained here.
            unsafe {
                self.instance
                    .get_physical_device_format_properties(self.dev_info().phys_dev, format)
            }
        })
    }

    pub(crate) fn supports_mipmap_blits(&self, format: vk::Format) -> bool {
        let required =
            vk::FormatFeatureFlags::BLIT_SRC | vk::FormatFeatureFlags::BLIT_DST | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        self.format_properties(format).optimal_tiling_features.contains(required)
    }

    pub(crate) fn supports_linear_sampling(&self, format: vk::Format) -> bool {
        let required = vk::FormatFeatureFlags::SAMPLED_IMAGE | vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        self.format_properties(format).optimal_tiling_features.contains(required)
    }

    pub fn find_supported_format(
        &self, candidates: &[vk::Format], tiling: vk::ImageTiling, features: vk::FormatFeatureFlags,
    ) -> VulkanResult<vk::Format> {
        candidates
            .iter()
            .cloned()
            .find(|&fmt| {
                let props = self.format_properties(fmt);
                match tiling {
                    vk::ImageTiling::LINEAR => props.linear_tiling_features.contains(features),
                    vk::ImageTiling::OPTIMAL => props.optimal_tiling_features.contains(features),
                    _ => panic!("Unsupported tiling mode"),
                }
            })
            .ok_or(VkError::NoSupportedFormat { tiling, features })
    }

    pub fn find_depth_format(&self, stencil: bool) -> VulkanResult<vk::Format> {
        let formats: &[_] = if stencil {
            &[
                vk::Format::D32_SFLOAT_S8_UINT,
                vk::Format::D24_UNORM_S8_UINT,
                vk::Format::D16_UNORM_S8_UINT,
            ]
        } else {
            &[
                vk::Format::D32_SFLOAT,
                vk::Format::D32_SFLOAT_S8_UINT,
                vk::Format::X8_D24_UNORM_PACK32,
                vk::Format::D24_UNORM_S8_UINT,
                vk::Format::D16_UNORM,
                vk::Format::D16_UNORM_S8_UINT,
            ]
        };
        self.find_supported_format(formats, vk::ImageTiling::OPTIMAL, vk::FormatFeatureFlags::DEPTH_STENCIL_ATTACHMENT)
    }

    #[inline]
    pub fn debug<F: FnOnce(&DebugUtils)>(&self, debug_f: F) {
        if let Some(debug) = self.debug_utils() {
            debug_f(debug);
        }
    }

    #[inline]
    fn debug_utils(&self) -> Option<&DebugUtils> {
        #[cfg(any(debug_assertions, profile_gpu_markers, feature = "gpu-markers"))]
        return self.debug_utils.as_ref();
        #[cfg(not(any(debug_assertions, profile_gpu_markers, feature = "gpu-markers")))]
        return None;
    }

    /// Ends the label on drop. The guard must drop before the command buffer stops recording.
    #[inline]
    pub(crate) fn command_label(&self, cmd_buffer: vk::CommandBuffer, name: &CStr, color: [f32; 4]) -> CommandLabel<'_> {
        CommandLabel::new(self.debug_utils(), cmd_buffer, name, color)
    }

    /// Begin a debug label on a raw command buffer and end it when the guard drops.
    ///
    /// # Safety
    /// The command buffer must be recording on this device. Keep exclusive access to it
    /// and its pool until the guard drops, before ending or abandoning recording.
    pub unsafe fn begin_command_label(&self, cmd_buffer: vk::CommandBuffer, name: &CStr, color: [f32; 4]) -> impl Drop + '_ {
        self.command_label(cmd_buffer, name, color)
    }

    pub fn get_memory_info(&self) -> String {
        format!("{:#?}", self.allocator.lock().unwrap())
    }
}

impl std::ops::Deref for VulkanDevice {
    type Target = ash::Device;

    #[inline]
    fn deref(&self) -> &Self::Target {
        &self.device
    }
}

impl VkOwned<vk::Semaphore> {
    /// Waits for this timeline semaphore to reach `value`.
    ///
    /// # Safety
    /// This semaphore must have been created as a timeline semaphore, and `value`
    /// must satisfy the Vulkan requirements for a timeline semaphore wait.
    pub unsafe fn wait(&self, value: u64, timeout: u64) -> VulkanResult<()> {
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(slice::from_ref(self))
            .values(slice::from_ref(&value));
        unsafe { self.device().wait_semaphores(&info, timeout) }.describe_err("Failed waiting semaphore")
    }
}

/// An owned Vulkan semaphore created with the timeline type.
#[derive(Debug)]
pub struct TimelineSemaphore(VkOwned<vk::Semaphore>);

impl TimelineSemaphore {
    /// Blocks the calling thread until the counter reaches `value` or the timeout expires.
    /// The timeout is in nanoseconds. Zero polls the current counter value.
    pub fn wait_on_host(&self, value: u64, timeout: u64) -> VulkanResult<()> {
        // SAFETY: Only the timeline factory constructs this type and ownership keeps the handle live.
        unsafe { self.0.wait(value, timeout) }
    }

    /// Returns the raw handle for use in Vulkan submissions.
    pub fn handle(&self) -> vk::Semaphore {
        *self.0
    }

    pub fn set_debug_name(&mut self, name: &str) {
        self.0.set_debug_name(name);
    }

    pub(crate) fn device(&self) -> &Arc<VulkanDevice> {
        self.0.device()
    }
}

impl VkOwned<vk::CommandPool> {
    /// # Safety
    /// Synchronize host access to the pool and pass a valid level and nonzero count.
    /// The returned buffers are valid only while they remain allocated from this pool.
    pub unsafe fn allocate_buffers(&self, level: vk::CommandBufferLevel, count: u32) -> VulkanResult<Vec<vk::CommandBuffer>> {
        let info = vk::CommandBufferAllocateInfo::default()
            .command_pool(**self)
            .level(level)
            .command_buffer_count(count);
        unsafe { info.create(self.device()) }
    }
}

impl VkOwned<vk::DescriptorPool> {
    /// # Safety
    /// Synchronize host access to the pool. The nonempty list of layouts must contain
    /// live handles on this device valid for allocation from this pool. The returned
    /// sets are valid only while they remain allocated from this pool.
    pub unsafe fn allocate_sets(&self, layouts: &[vk::DescriptorSetLayout]) -> VulkanResult<Vec<vk::DescriptorSet>> {
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(**self)
            .set_layouts(layouts);
        unsafe { info.create(self.device()) }
    }
}

impl Drop for VulkanDevice {
    fn drop(&mut self) {
        unsafe {
            #[cfg(feature = "image")]
            for slot in &mut self.rgb_pipelines {
                // The cache belongs to this device and no uploads can still hold it.
                drop(slot.take());
            }
            for (_, sampler) in self.samplers.get_mut().unwrap().drain() {
                self.device.destroy_sampler(sampler, None);
            }
            ManuallyDrop::drop(&mut self.allocator);
            let transfer = self.transfer.get_mut().unwrap_or_else(std::sync::PoisonError::into_inner);
            self.device.destroy_command_pool(transfer.pool, None);
            if let Some(fence) = transfer.fence {
                self.device.destroy_fence(fence, None);
            }
            self.device.destroy_device(None);
        }
    }
}

impl std::fmt::Debug for VulkanDevice {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VulkanDevice")
            .field("instance", &self.instance)
            .field("dev_info", self.dev_info())
            .field("transfer", &self.transfer)
            .finish_non_exhaustive()
    }
}

#[derive(Debug)]
struct TransferState {
    pool: vk::CommandPool,
    fence: Option<vk::Fence>,
}

#[must_use = "call submit_and_wait to execute the transfer, or drop the guard to discard it"]
pub(crate) struct TransferCommands<'a> {
    device: &'a VulkanDevice,
    state: std::sync::MutexGuard<'a, TransferState>,
    buffer: vk::CommandBuffer,
    pending: bool,
}

impl TransferCommands<'_> {
    pub(crate) fn buffer(&self) -> vk::CommandBuffer {
        self.buffer
    }

    /// # Safety
    /// Keep this recording outside rendering and video coding scopes while using the recorder.
    pub(crate) unsafe fn compute(&mut self) -> ComputeRecording<'_> {
        // SAFETY: This guard holds the pool lock and owns the active recording on the
        // graphics and compute queue family. The caller keeps it outside rendering.
        unsafe { ComputeRecording::new(self.device, self.buffer) }
    }

    /// Submits the transfer and waits before returning to the caller that owns its resources.
    pub(crate) fn submit_and_wait(mut self) -> VulkanResult<()> {
        let device = self.device;
        // SAFETY: The guard keeps this buffer and its pool exclusively accessed.
        unsafe { device.end_command_buffer(self.buffer) }.describe_err("Failed to end recording command buffer")?;
        let fence = match self.state.fence {
            Some(fence) => fence,
            None => {
                // SAFETY: The default fence info creates an unsignaled fence on this device.
                let fence = unsafe { vk::FenceCreateInfo::default().create(device) }?;
                self.state.fence = Some(fence);
                // SAFETY: The newly created fence is exclusively accessed by this transfer.
                device.debug(|debug| unsafe { debug.set_object_name(fence, "One-time fence") });
                fence
            }
        };
        let info = vk::SubmitInfo::default().command_buffers(slice::from_ref(&self.buffer));
        // SAFETY: The buffer is executable, the fence is unsignaled, and queue access is locked.
        // The transfer caller owns the referenced resources until this method returns.
        let result = device.with_queues(|graphics, _| unsafe { device.queue_submit(graphics, slice::from_ref(&info), fence) });
        if result == Err(vk::Result::ERROR_DEVICE_LOST) {
            self.discard_fence();
        }
        result.describe_err("Failed to submit transfer")?;
        self.pending = true;

        // SAFETY: The transfer state lock excludes other host access to this fence.
        let wait = unsafe { device.wait_for_fences(slice::from_ref(&fence), true, u64::MAX) };
        let completion = wait_for_transfer(wait, || {
            // SAFETY: The fallback waits on the same graphics queue under its host lock.
            device.with_queues(|graphics, _| unsafe { device.queue_wait_idle(graphics) })
        });
        // Device loss also ends Vulkan's pending-resource lifetime requirements.
        self.pending = false;
        if let Err(error) = completion {
            self.discard_fence();
            return Err(VkError::VulkanMsg("Transfer device lost while waiting for completion", error));
        }

        // SAFETY: The transfer has completed and the fence is still exclusively accessed.
        if let Err(error) = unsafe { device.reset_fences(slice::from_ref(&fence)) } {
            self.discard_fence();
            if error == vk::Result::ERROR_DEVICE_LOST {
                return Err(VkError::VulkanMsg("Transfer device lost while resetting its fence", error));
            }
            // The copy completed. The next transfer will allocate a new unsignaled fence.
        }
        Ok(())
    }

    fn discard_fence(&mut self) {
        if let Some(fence) = self.state.fence.take() {
            // SAFETY: The transfer completed or Vulkan reported device loss.
            unsafe { self.device.destroy_fence(fence, None) };
        }
    }
}

impl Drop for TransferCommands<'_> {
    fn drop(&mut self) {
        // Unwinding while the submission is pending would also release the caller's resources.
        if self.pending {
            std::process::abort();
        }
        // SAFETY: This buffer is not pending, and the guard still holds its pool lock.
        unsafe { self.device.free_command_buffers(self.state.pool, slice::from_ref(&self.buffer)) };
    }
}

/// Returns only after completion or device loss, so the transfer's borrowed resources can be released.
fn wait_for_transfer(
    fence_result: ash::prelude::VkResult<()>, wait_idle: impl FnOnce() -> ash::prelude::VkResult<()>,
) -> ash::prelude::VkResult<()> {
    match fence_result {
        Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST) => fence_result,
        Err(wait_error) => match wait_idle() {
            result @ (Ok(()) | Err(vk::Result::ERROR_DEVICE_LOST)) => result,
            Err(idle_error) => {
                // Resources may still be in use. A subscriber panic must not bypass the abort.
                let _report = std::panic::catch_unwind(|| {
                    tracing::error!(fence_error = ?wait_error, queue_error = ?idle_error, "Cannot establish Vulkan transfer completion");
                });
                std::process::abort();
            }
        },
    }
}

/// An owned Vulkan buffer with read-only access to its handle.
///
/// ```compile_fail,E0616
/// fn replace_handle(dst: &mut vkengine::VkBuffer, src: &vkengine::VkBuffer) {
///     dst.handle = src.handle();
/// }
/// ```
pub type VkBuffer = MemoryObject<vk::Buffer, BufferParams>;
/// An owned Vulkan image with read-only access to its creation properties.
///
/// ```compile_fail,E0594
/// fn change_layer_count(image: &mut vkengine::VkImage) {
///     image.props().layers = 1;
/// }
/// ```
pub type VkImage = MemoryObject<vk::Image, ImageParams, vk::ImageUsageFlags>;

/// Trait for Vulkan handles that can be destroyed
pub trait VulkanHandle: Copy {
    /// Destroy this handle using the given device
    unsafe fn destroy(self, device: &ash::Device);
}

macro_rules! impl_vulkan_handle {
    ($($handle:ty => $destroy:ident),+ $(,)?) => {
        $(
            impl VulkanHandle for $handle {
                unsafe fn destroy(self, device: &ash::Device) {
                    unsafe { device.$destroy(self, None) };
                }
            }
        )+
    };
}

impl_vulkan_handle! {
    vk::Buffer => destroy_buffer,
    vk::Image => destroy_image,
    vk::ImageView => destroy_image_view,
    vk::CommandPool => destroy_command_pool,
    vk::DescriptorPool => destroy_descriptor_pool,
    vk::DescriptorSetLayout => destroy_descriptor_set_layout,
    vk::Fence => destroy_fence,
    vk::Pipeline => destroy_pipeline,
    vk::PipelineCache => destroy_pipeline_cache,
    vk::PipelineLayout => destroy_pipeline_layout,
    vk::QueryPool => destroy_query_pool,
    vk::Semaphore => destroy_semaphore,
    vk::Sampler => destroy_sampler,
    vk::ShaderModule => destroy_shader_module,
}

pub struct MemoryObject<T: VulkanHandle, P, U = ()> {
    device: Arc<VulkanDevice>,
    handle: T,
    memory: ManuallyDrop<Allocation>,
    size: u64,
    props: P,
    usage: U,
}

impl<T: VulkanHandle, P, U> MemoryObject<T, P, U> {
    /// Names this allocation on its owning device when Vulkan debug utilities are enabled.
    pub fn set_debug_name(&mut self, name: &str)
    where
        T: vk::Handle,
    {
        // SAFETY: The allocation owns the live handle and its device. The mutable borrow
        // excludes other safe accesses, and raw handle users must synchronize their calls.
        self.device.debug(|debug| unsafe { debug.set_object_name(self.handle, name) });
    }

    /// Returns the raw Vulkan handle. The allocation retains ownership.
    #[inline]
    pub fn handle(&self) -> T {
        self.handle
    }

    /// Returns the properties used to create this allocation.
    #[inline]
    pub fn props(&self) -> &P {
        &self.props
    }

    #[inline]
    pub fn size(&self) -> u64 {
        self.size
    }

    #[inline]
    pub fn device(&self) -> &Arc<VulkanDevice> {
        &self.device
    }

    pub fn map(&mut self) -> VulkanResult<MappedMemory<'_>> {
        let mapped = self.memory.mapped_slice_mut().ok_or(VkError::MemoryNotMapped)?;
        Ok(MappedMemory { mapped })
    }
}

impl<T: VulkanHandle, P, U> std::ops::Deref for MemoryObject<T, P, U> {
    type Target = T;
    fn deref(&self) -> &Self::Target {
        &self.handle
    }
}

impl<T: VulkanHandle, P, U> Drop for MemoryObject<T, P, U> {
    fn drop(&mut self) {
        unsafe {
            self.handle.destroy(&self.device);
            self.device
                .allocator
                .lock()
                .unwrap()
                .free(ManuallyDrop::take(&mut self.memory))
                .expect("Failed to free memory");
        }
    }
}

impl<T: VulkanHandle + std::fmt::Debug, P: std::fmt::Debug, U> std::fmt::Debug for MemoryObject<T, P, U> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("MemoryObject")
            .field("handle", &self.handle)
            .field("size", &self.size)
            .field("props", &self.props)
            .finish_non_exhaustive()
    }
}

impl<P> MemoryObject<vk::Buffer, P> {
    pub fn descriptor(&self) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo {
            buffer: self.handle,
            offset: 0,
            range: self.size(),
        }
    }

    pub fn descriptor_slice(&self, offset: u64, range: u64) -> vk::DescriptorBufferInfo {
        vk::DescriptorBufferInfo {
            buffer: self.handle,
            offset,
            range,
        }
    }
}

impl MemoryObject<vk::Buffer, BufferParams> {
    pub(crate) fn index_offset_is_aligned(&self, offset: vk::DeviceSize, index_size: vk::DeviceSize) -> bool {
        (self.memory.offset() + offset).is_multiple_of(index_size)
    }

    /// Records a vertex buffer bind at one binding index.
    ///
    /// # Safety
    /// The command buffer must be recording on this device with exclusive host access.
    /// The binding, offset, and buffer usage must be valid. Keep the buffer alive through execution.
    pub unsafe fn cmd_bind_vertex(&self, cmd_buffer: vk::CommandBuffer, binding: u32, offset: vk::DeviceSize) {
        unsafe {
            self.device
                .cmd_bind_vertex_buffers(cmd_buffer, binding, slice::from_ref(&self.handle), slice::from_ref(&offset))
        };
    }

    /// Records an index buffer bind.
    ///
    /// # Safety
    /// The command buffer must be recording on this device with exclusive host access.
    /// The offset, index type, and buffer usage must be valid. Keep the buffer alive through execution.
    pub unsafe fn cmd_bind_index(&self, cmd_buffer: vk::CommandBuffer, offset: vk::DeviceSize, index_type: vk::IndexType) {
        unsafe { self.device.cmd_bind_index_buffer(cmd_buffer, self.handle, offset, index_type) };
    }

    /// Copies this entire buffer into a distinct buffer on the same device.
    pub fn copy_to(&self, dst_buffer: &Self, dst_offset: vk::DeviceSize) -> VulkanResult<()> {
        self.copy_prefix_to(dst_buffer, dst_offset, self.size())
    }

    fn copy_prefix_to(&self, dst_buffer: &Self, dst_offset: vk::DeviceSize, size: vk::DeviceSize) -> VulkanResult<()> {
        if !Arc::ptr_eq(self.device(), dst_buffer.device()) {
            return Err(VkError::invalid_argument(
                "VkBuffer::copy_to",
                "dst_buffer",
                "must belong to the same device as the source",
            ));
        }
        // Distinct VkBuffers own disjoint allocations.
        if self.handle() == dst_buffer.handle() {
            return Err(VkError::invalid_argument(
                "VkBuffer::copy_to",
                "dst_buffer",
                "overlaps the source buffer",
            ));
        }
        if !self.props().usage.contains(vk::BufferUsageFlags::TRANSFER_SRC) {
            return Err(VkError::invalid_argument(
                "VkBuffer::copy_to",
                "self",
                "source buffer requires TRANSFER_SRC usage",
            ));
        }
        if !dst_buffer.props().usage.contains(vk::BufferUsageFlags::TRANSFER_DST) {
            return Err(VkError::invalid_argument(
                "VkBuffer::copy_to",
                "dst_buffer",
                "requires TRANSFER_DST usage",
            ));
        }
        let copy_region = buffer_copy_region(self.size(), dst_buffer.size(), dst_offset, size)?;
        let commands = self.device.begin_one_time_commands()?;
        let cmd_buffer = commands.buffer();
        let label = self.device.command_label(cmd_buffer, c"Copy buffer", TRANSFER_LABEL_COLOR);
        unsafe {
            self.device
                .cmd_copy_buffer(cmd_buffer, self.handle(), dst_buffer.handle(), slice::from_ref(&copy_region));
            if dst_buffer.props().usage.contains(vk::BufferUsageFlags::STORAGE_BUFFER) {
                let barrier = vk::BufferMemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
                    .dst_access_mask(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE)
                    .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                    .buffer(dst_buffer.handle())
                    .offset(dst_offset)
                    .size(copy_region.size);
                self.device.cmd_pipeline_barrier(
                    cmd_buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    slice::from_ref(&barrier),
                    &[],
                );
            }
        }
        drop(label);
        commands.submit_and_wait()
    }

    pub fn resize(&mut self, new_size: vk::DeviceSize, preserve_contents: bool) -> VulkanResult<()> {
        let mut new_props = self.props;
        if preserve_contents {
            if !self.props.usage.contains(vk::BufferUsageFlags::TRANSFER_SRC) {
                return Err(VkError::invalid_argument(
                    "VkBuffer::resize",
                    "preserve_contents",
                    "preserving contents requires TRANSFER_SRC usage on the buffer",
                ));
            }
            new_props.usage |= vk::BufferUsageFlags::TRANSFER_DST;
        }
        let new_buffer = self.device.allocate_buffer(new_size, new_props)?;
        if preserve_contents {
            let commands = self.device.begin_one_time_commands()?;
            let cmd_buffer = commands.buffer();
            let label = self
                .device
                .command_label(cmd_buffer, c"Copy existing buffer contents", TRANSFER_LABEL_COLOR);
            let copy_region = vk::BufferCopy {
                src_offset: 0,
                dst_offset: 0,
                size: self.size.min(new_buffer.size),
            };
            unsafe {
                self.device
                    .cmd_copy_buffer(cmd_buffer, self.handle, *new_buffer, slice::from_ref(&copy_region));
            }
            drop(label);
            commands.submit_and_wait()?;
        }
        *self = new_buffer;
        Ok(())
    }

    pub fn ensure_capacity(&mut self, size: vk::DeviceSize, preserve_contents: bool) -> VulkanResult<bool> {
        if size > self.size {
            let new_size = 1u64 << ((size - 1).ilog2() + 1); // nearest power of two rounded up
            self.resize(new_size, preserve_contents)?;
            Ok(true)
        } else {
            Ok(false)
        }
    }
}

impl VkImage {
    /// Returns the usage flags the image was created with.
    pub fn usage(&self) -> vk::ImageUsageFlags {
        self.usage
    }

    /// Creates an owned view covering the full image.
    ///
    /// # Safety
    /// The view type must be valid for this image. Keep the image alive until the view is dropped.
    pub unsafe fn create_view(&self, view_type: vk::ImageViewType) -> VulkanResult<VkOwned<vk::ImageView>> {
        unsafe { self.create_view_subresource(view_type, self.props.subresource_range()) }
    }

    /// Creates an owned view covering a subresource range.
    ///
    /// # Safety
    /// The view type and range must be valid for this image. Keep the image alive until the view is dropped.
    pub unsafe fn create_view_subresource(
        &self, view_type: vk::ImageViewType, subresource: vk::ImageSubresourceRange,
    ) -> VulkanResult<VkOwned<vk::ImageView>> {
        let info = self.view_info(view_type, subresource);
        unsafe { info.create_owned(&self.device) }
    }

    /// Creates an owned view covering the full image with a component mapping.
    ///
    /// # Safety
    /// The view type and swizzle must be valid for this image. Keep the image alive until the view is dropped.
    pub unsafe fn create_view_swizzle(
        &self, view_type: vk::ImageViewType, swizzle: vk::ComponentMapping,
    ) -> VulkanResult<VkOwned<vk::ImageView>> {
        let info = self.view_info(view_type, self.props.subresource_range()).components(swizzle);
        unsafe { info.create_owned(&self.device) }
    }

    /// A mutable image may support storage only through its integer view.
    /// Keep the sampled view independent of that usage and its swizzle restrictions.
    ///
    /// # Safety
    /// The image must support sampling, the view type and mapping must be valid,
    /// and the caller must keep the image alive through the lifetime of the view.
    pub(crate) unsafe fn sampled_view(
        &self, view_type: vk::ImageViewType, mapping: vk::ComponentMapping,
    ) -> VulkanResult<VkOwned<vk::ImageView>> {
        let mut usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::SAMPLED);
        let info = self
            .view_info(view_type, self.props.subresource_range())
            .components(mapping)
            .push_next(&mut usage);
        unsafe { info.create_owned(&self.device) }
    }

    fn view_info(&self, view_type: vk::ImageViewType, subresource: vk::ImageSubresourceRange) -> vk::ImageViewCreateInfo<'static> {
        vk::ImageViewCreateInfo::default()
            .image(self.handle)
            .format(self.props.format)
            .view_type(view_type)
            .subresource_range(subresource)
    }

    /// # Safety
    /// The command buffer must be recording on this device with exclusive host access.
    /// Both layouts and synchronization must be valid for every subresource of this image.
    pub(crate) unsafe fn cmd_transition_layout(
        &self, cmd_buffer: vk::CommandBuffer, old_layout: vk::ImageLayout, new_layout: vk::ImageLayout,
    ) {
        unsafe {
            self.device
                .transition_image_layout(cmd_buffer, self.handle, self.props.subresource_range(), old_layout, new_layout)
        };
    }

    /// # Safety
    /// The command buffer must be recording on this device with exclusive host access.
    /// The image must be the corresponding color or depth attachment, and its contents may be discarded.
    pub(crate) unsafe fn cmd_attachment_reuse_barrier(&self, cmd_buffer: vk::CommandBuffer, layout: vk::ImageLayout) {
        let (src_access, src_stage) = match layout {
            vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL => (
                vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
            ),
            vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL => (
                vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
            ),
            _ => panic!("Unsupported image barrier"),
        };
        let range = self.props.subresource_range();
        unsafe {
            self.device.transition_image_layout_with_src_scope(
                cmd_buffer,
                self.handle,
                range,
                vk::ImageLayout::UNDEFINED,
                layout,
                (src_access, src_stage),
            )
        };
    }

    /// # Safety
    /// The command buffer must be recording on this device. The full image must be in
    /// TRANSFER_DST_OPTIMAL, with usage and format features that support the required blits.
    pub(crate) unsafe fn cmd_generate_mipmaps(&self, cmd_buffer: vk::CommandBuffer) {
        // SAFETY: The caller supplies the transfer destination layout for all levels.
        unsafe { self.finish_mipmaps(cmd_buffer, vk::ImageLayout::TRANSFER_DST_OPTIMAL) };
    }

    /// # Safety
    /// As for cmd_generate_mipmaps, except level zero can also be a compute-written GENERAL image.
    unsafe fn finish_mipmaps(&self, cmd_buffer: vk::CommandBuffer, base_layout: vk::ImageLayout) {
        let params = self.props;
        let source = |level| {
            let layout = if level == 0 {
                base_layout
            } else {
                vk::ImageLayout::TRANSFER_DST_OPTIMAL
            };
            let (access, stage) = VulkanDevice::layout_to_access_and_stage(layout, false);
            (layout, access, stage)
        };
        let _label = (params.mip_levels > 1).then(|| self.device.command_label(cmd_buffer, c"Generate mipmaps", TRANSFER_LABEL_COLOR));
        unsafe {
            let aspect_mask = params.aspect_flags();
            let mut barrier = vk::ImageMemoryBarrier::default()
                .image(self.handle)
                .src_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .dst_queue_family_index(vk::QUEUE_FAMILY_IGNORED)
                .subresource_range(vk::ImageSubresourceRange {
                    aspect_mask,
                    base_mip_level: 0,
                    level_count: 1,
                    base_array_layer: 0,
                    layer_count: params.layers,
                });
            let mut width = params.width;
            let mut height = params.height;
            for i in 1..params.mip_levels {
                // prepare source mip level for reading
                barrier.subresource_range.base_mip_level = i - 1;
                let (layout, access, stage) = source(barrier.subresource_range.base_mip_level);
                barrier.old_layout = layout;
                barrier.new_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                barrier.src_access_mask = access;
                barrier.dst_access_mask = vk::AccessFlags::TRANSFER_READ;
                self.device.cmd_pipeline_barrier(
                    cmd_buffer,
                    stage,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    slice::from_ref(&barrier),
                );
                // perform the blit on the destination mip level
                let width_2 = 1.max(width / 2);
                let height_2 = 1.max(height / 2);
                let blit = vk::ImageBlit::default()
                    .src_offsets([
                        vk::Offset3D::default(),
                        vk::Offset3D {
                            x: width as _,
                            y: height as _,
                            z: 1,
                        },
                    ])
                    .src_subresource(vk::ImageSubresourceLayers {
                        aspect_mask,
                        mip_level: i - 1,
                        base_array_layer: 0,
                        layer_count: params.layers,
                    })
                    .dst_offsets([
                        vk::Offset3D::default(),
                        vk::Offset3D {
                            x: width_2 as _,
                            y: height_2 as _,
                            z: 1,
                        },
                    ])
                    .dst_subresource(vk::ImageSubresourceLayers {
                        aspect_mask,
                        mip_level: i,
                        base_array_layer: 0,
                        layer_count: params.layers,
                    });
                self.device.cmd_blit_image(
                    cmd_buffer,
                    self.handle,
                    vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    self.handle,
                    vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                    slice::from_ref(&blit),
                    vk::Filter::LINEAR,
                );
                // transition the source level into shader read
                barrier.old_layout = vk::ImageLayout::TRANSFER_SRC_OPTIMAL;
                barrier.new_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
                barrier.src_access_mask = vk::AccessFlags::TRANSFER_READ;
                barrier.dst_access_mask = vk::AccessFlags::SHADER_READ;
                self.device.cmd_pipeline_barrier(
                    cmd_buffer,
                    vk::PipelineStageFlags::TRANSFER,
                    vk::PipelineStageFlags::ALL_COMMANDS,
                    vk::DependencyFlags::empty(),
                    &[],
                    &[],
                    slice::from_ref(&barrier),
                );
                // use the current destination image as the source for the next iteration
                width = width_2;
                height = height_2;
            }
            // transition the last mip level
            barrier.subresource_range.base_mip_level = params.mip_levels - 1;
            let (layout, access, stage) = source(barrier.subresource_range.base_mip_level);
            barrier.old_layout = layout;
            barrier.new_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
            barrier.src_access_mask = access;
            barrier.dst_access_mask = vk::AccessFlags::SHADER_READ;
            self.device.cmd_pipeline_barrier(
                cmd_buffer,
                stage,
                vk::PipelineStageFlags::ALL_COMMANDS,
                vk::DependencyFlags::empty(),
                &[],
                &[],
                slice::from_ref(&barrier),
            );
        }
    }

    /// Updates the base level, regenerates mipmaps, and leaves the image shader-readable.
    ///
    /// # Safety
    /// `current_layout` must describe every subresource when the update executes on this
    /// device's graphics queue. Use `UNDEFINED` only when the entire image may be discarded.
    /// The image must be owned by that queue family. Synchronize access from other queues
    /// and the host, and ensure later uses expect `SHADER_READ_ONLY_OPTIMAL`.
    pub unsafe fn update_from_data(
        &self, current_layout: vk::ImageLayout, pos: UVec2, dims: UVec2, base_layer: u32, data: ImageData,
    ) -> VulkanResult<()> {
        let params = self.props;
        let mut required_usage = vk::ImageUsageFlags::TRANSFER_DST | vk::ImageUsageFlags::SAMPLED;
        if params.mip_levels > 1 {
            required_usage |= vk::ImageUsageFlags::TRANSFER_SRC;
        }
        if !self.usage().contains(required_usage) {
            return Err(VkError::invalid_argument(
                "VkImage::update_from_data",
                "self",
                "image is missing usage flags required for the update",
            ));
        }
        let (size, region) = image_base_copy_layout(params, pos, dims, base_layer, data)?;
        if params.mip_levels > 1 && !self.device.supports_mipmap_blits(params.format) {
            return Err(VkError::invalid_argument(
                "VkImage::update_from_data",
                "self",
                "image format does not support mipmap regeneration",
            ));
        }

        let mut src_buffer = self
            .device
            .allocate_cpu_buffer(size as vk::DeviceSize, vk::BufferUsageFlags::TRANSFER_SRC)?;
        data.write_to_buffer(&mut src_buffer.map()?);

        let commands = self.device.begin_one_time_commands()?;
        let cmd_buffer = commands.buffer();
        let label = self.device.command_label(cmd_buffer, c"Update texture", TRANSFER_LABEL_COLOR);
        // Synchronize prior graphics or compute uses on this queue, including sampled reads.
        let src_access = if current_layout == vk::ImageLayout::UNDEFINED {
            vk::AccessFlags::empty()
        } else {
            vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE
        };
        // SAFETY: The caller supplies layout and ownership. The pool lock covers recording,
        // and validation established the usage, format, copy bounds, and staging size.
        unsafe {
            self.device.transition_image_layout_with_src_scope(
                cmd_buffer,
                self.handle,
                params.subresource_range(),
                current_layout,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                (src_access, vk::PipelineStageFlags::ALL_COMMANDS),
            );
            self.device.cmd_copy_buffer_to_image(
                cmd_buffer,
                *src_buffer,
                self.handle,
                vk::ImageLayout::TRANSFER_DST_OPTIMAL,
                slice::from_ref(&region),
            );
            self.cmd_generate_mipmaps(cmd_buffer);
        }
        drop(label);
        commands.submit_and_wait()
    }
}

#[derive(Debug)]
pub struct MappedMemory<'a> {
    mapped: &'a mut [u8],
}

impl MappedMemory<'_> {
    /// Copies bytes from this mapping into `bytes`.
    ///
    /// # Safety
    /// The range must be initialized and visible to the host, and any device writes to it
    /// must be synchronized with this read. Invalidate non-coherent memory before reading it.
    pub unsafe fn read_bytes(&self, bytes: &mut [u8], offset: usize) {
        bytes.copy_from_slice(&self.mapped[offset..offset + bytes.len()]);
    }

    #[inline]
    pub fn write_bytes(&mut self, bytes: &[u8], offset: usize) {
        self.mapped[offset..offset + bytes.len()].copy_from_slice(bytes);
    }

    #[inline]
    pub fn write_slice<T: bytemuck::NoUninit>(&mut self, slice: &[T], offset: usize) {
        let byte_offset = offset * size_of::<T>();
        self.write_bytes(bytemuck::cast_slice(slice), byte_offset)
    }

    #[inline]
    pub fn write_object<T: bytemuck::Pod>(&mut self, object: &T, offset: usize) {
        let byte_offset = offset * size_of::<T>();
        self.write_bytes(bytemuck::bytes_of(object), byte_offset)
    }
}

#[derive(Debug, Clone, Copy)]
pub struct CubeData<'a> {
    posx: &'a [u8],
    negx: &'a [u8],
    posy: &'a [u8],
    negy: &'a [u8],
    posz: &'a [u8],
    negz: &'a [u8],
}

impl<'a> CubeData<'a> {
    pub fn from_array(array: [&'a [u8]; 6]) -> Self {
        CubeData {
            posx: array[0],
            negx: array[1],
            posy: array[2],
            negy: array[3],
            posz: array[4],
            negz: array[5],
        }
    }

    pub fn try_from_iter(iter: impl IntoIterator<Item = &'a [u8]>) -> Option<Self> {
        let mut iter = iter.into_iter();
        Some(CubeData {
            posx: iter.next()?,
            negx: iter.next()?,
            posy: iter.next()?,
            negy: iter.next()?,
            posz: iter.next()?,
            negz: iter.next()?,
        })
    }

    fn check_size(&self, layer_size: usize) -> bool {
        self.posx.len() == layer_size
            && self.negx.len() == layer_size
            && self.posy.len() == layer_size
            && self.negy.len() == layer_size
            && self.posz.len() == layer_size
            && self.negz.len() == layer_size
    }
}

#[derive(Debug, Clone, Copy)]
pub enum ImageData<'a> {
    Single(&'a [u8]),
    Array(&'a [&'a [u8]]),
    Cube(CubeData<'a>),
}

impl<'a> ImageData<'a> {
    pub fn layer_count(&self) -> u32 {
        match self {
            Self::Single(_) => 1,
            Self::Array(s) => s.len() as _,
            Self::Cube(_) => 6,
        }
    }

    fn check_size(&self, layer_size: usize) -> bool {
        match self {
            Self::Single(data) => data.len() == layer_size,
            Self::Array(data_arr) => data_arr.iter().all(|data| data.len() == layer_size),
            Self::Cube(cube) => cube.check_size(layer_size),
        }
    }

    pub(crate) fn image_create_flags(&self) -> vk::ImageCreateFlags {
        match self {
            Self::Cube(_) => vk::ImageCreateFlags::CUBE_COMPATIBLE,
            _ => vk::ImageCreateFlags::empty(),
        }
    }

    pub(crate) fn view_type(&self) -> vk::ImageViewType {
        match self {
            Self::Array(layers) if layers.len() > 1 => vk::ImageViewType::TYPE_2D_ARRAY,
            Self::Single(_) | Self::Array(_) => vk::ImageViewType::TYPE_2D,
            Self::Cube(_) => vk::ImageViewType::CUBE,
        }
    }

    #[rustfmt::skip]
    fn write_to_buffer(self, mem: &mut MappedMemory) {
        match self {
            ImageData::Single(bytes) => {
                mem.write_bytes(bytes, 0);
            }
            ImageData::Array(bytes_arr) => {
                let mut offset = 0;
                for &bytes in bytes_arr.iter() {
                    mem.write_bytes(bytes, offset);
                    offset += bytes.len();
                }
            }
            ImageData::Cube(CubeData { posx, negx, posy, negy, posz, negz })=> {
                let mut offset = 0;
                for bytes in [posx, negx, posy, negy, posz, negz] {
                    mem.write_bytes(bytes, offset);
                    offset += bytes.len();
                }
            }
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct BufferParams {
    pub usage: vk::BufferUsageFlags,
    pub location: MemoryLocation,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct ImageParams {
    pub width: u32,
    pub height: u32,
    pub layers: u32,
    pub mip_levels: u32,
    pub samples: vk::SampleCountFlags,
    pub format: vk::Format,
}

impl Default for ImageParams {
    #[inline]
    fn default() -> Self {
        Self {
            width: 1,
            height: 1,
            layers: 1,
            mip_levels: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            format: vk::Format::UNDEFINED,
        }
    }
}

impl ImageParams {
    #[inline]
    pub fn size(&self) -> UVec2 {
        UVec2 {
            x: self.width,
            y: self.height,
        }
    }

    fn contains_update_rect(&self, pos: UVec2, dims: UVec2) -> bool {
        dims.min_element() != 0 && pos.checked_add(dims).is_some_and(|end| end.cmple(self.size()).all())
    }

    #[inline]
    pub fn extent(&self) -> vk::Extent3D {
        vk::Extent3D {
            width: self.width,
            height: self.height,
            depth: 1,
        }
    }

    #[inline]
    pub fn aspect_flags(&self) -> vk::ImageAspectFlags {
        image_aspect_flags(self.format)
    }

    #[inline]
    pub fn subresource_range(&self) -> vk::ImageSubresourceRange {
        vk::ImageSubresourceRange {
            aspect_mask: self.aspect_flags(),
            base_mip_level: 0,
            level_count: self.mip_levels,
            base_array_layer: 0,
            layer_count: self.layers,
        }
    }
}

fn buffer_copy_region(src_size: u64, dst_size: u64, dst_offset: u64, size: u64) -> VulkanResult<vk::BufferCopy> {
    if size == 0 || size > src_size || dst_offset.checked_add(size).is_none_or(|end| end > dst_size) {
        return Err(VkError::invalid_argument(
            "VkBuffer::copy_to",
            "self / dst_buffer / dst_offset",
            "buffer copy is empty or exceeds the source or destination",
        ));
    }
    Ok(vk::BufferCopy::default().dst_offset(dst_offset).size(size))
}

fn validate_image_create_params(params: ImageParams, flags: vk::ImageCreateFlags, usage: vk::ImageUsageFlags) -> VulkanResult<()> {
    if params.size().min_element() == 0 || params.layers == 0 {
        return Err(VkError::invalid_argument(
            "VulkanDevice::allocate_image",
            "params",
            "width, height and array layer count must be nonzero",
        ));
    }
    if params.mip_levels == 0 || params.mip_levels > params.size().max_element().ilog2() + 1 {
        return Err(VkError::invalid_argument(
            "VulkanDevice::allocate_image",
            "params.mip_levels",
            "invalid for the image dimensions",
        ));
    }
    let supported_flags = vk::ImageCreateFlags::CUBE_COMPATIBLE | vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::ALIAS;
    if !supported_flags.contains(flags) {
        return Err(VkError::invalid_argument(
            "VulkanDevice::allocate_image",
            "flags",
            "unsupported image creation flags",
        ));
    }
    let supported_usage = IMAGE_ATTACHMENT_USAGE
        | vk::ImageUsageFlags::TRANSFER_SRC
        | vk::ImageUsageFlags::TRANSFER_DST
        | vk::ImageUsageFlags::SAMPLED
        | vk::ImageUsageFlags::STORAGE
        | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT;
    if usage.is_empty() || !supported_usage.contains(usage) {
        return Err(VkError::invalid_argument(
            "VulkanDevice::allocate_image",
            "usage",
            "unsupported image usage",
        ));
    }
    let cube = flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE);
    if cube && (params.width != params.height || params.layers < 6) {
        return Err(VkError::invalid_argument(
            "VulkanDevice::allocate_image",
            "params",
            "cube-compatible images must be square and have at least six layers",
        ));
    }
    let samples = params.samples.as_raw();
    if !samples.is_power_of_two() || samples > vk::SampleCountFlags::TYPE_64.as_raw() {
        return Err(VkError::invalid_argument(
            "VulkanDevice::allocate_image",
            "params.samples",
            "invalid image sample count",
        ));
    }
    if params.samples != vk::SampleCountFlags::TYPE_1 && (cube || params.mip_levels != 1 || usage.contains(vk::ImageUsageFlags::STORAGE)) {
        return Err(VkError::invalid_argument(
            "VulkanDevice::allocate_image",
            "params / flags / usage",
            "multisampled images require one mip and cannot be cube-compatible or storage images",
        ));
    }
    if usage.contains(vk::ImageUsageFlags::TRANSIENT_ATTACHMENT)
        && (!usage.intersects(IMAGE_ATTACHMENT_USAGE)
            || !(IMAGE_ATTACHMENT_USAGE | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT).contains(usage))
    {
        return Err(VkError::invalid_argument(
            "VulkanDevice::allocate_image",
            "usage",
            "transient images require attachment-only usage",
        ));
    }

    FormatInfo::try_from(params.format)?;
    // These formats require extensions or YCbCr conversion that the device setup does not enable.
    if is_ycbcr_format(params.format) || image_format_extension(params.format).is_some() {
        return Err(VkError::invalid_argument(
            "VulkanDevice::allocate_image",
            "params.format",
            "format requires an unsupported extension or conversion",
        ));
    }
    let color = params.aspect_flags() == vk::ImageAspectFlags::COLOR;
    if (usage.contains(vk::ImageUsageFlags::COLOR_ATTACHMENT) && !color)
        || (usage.contains(vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT) && color)
    {
        return Err(VkError::invalid_argument(
            "VulkanDevice::allocate_image",
            "params.format / usage",
            "format aspects do not match the attachment usage",
        ));
    }
    Ok(())
}

const IMAGE_STAGING_OVERFLOW: VkError =
    VkError::invalid_argument("image upload", "dimensions / format", "image staging byte size overflows");

fn image_copy_format(format: vk::Format) -> VulkanResult<FormatInfo> {
    if image_aspect_flags(format) != vk::ImageAspectFlags::COLOR || is_ycbcr_format(format) {
        return Err(VkError::invalid_argument(
            "image upload",
            "format",
            "requires a single-plane color format",
        ));
    }
    FormatInfo::try_from(format)
}

fn image_layer_byte_size(info: FormatInfo, dims: UVec2) -> VulkanResult<usize> {
    let blocks_x = dims.x.div_ceil(info.block_extent.width) as usize;
    let blocks_y = dims.y.div_ceil(info.block_extent.height) as usize;
    blocks_x
        .checked_mul(blocks_y)
        .and_then(|blocks| blocks.checked_mul(info.size))
        .ok_or(IMAGE_STAGING_OVERFLOW)
}

fn image_base_copy_layout(
    params: ImageParams, pos: UVec2, dims: UVec2, base_layer: u32, data: ImageData,
) -> VulkanResult<(usize, vk::BufferImageCopy)> {
    let layers = match data {
        ImageData::Array(slices) => {
            u32::try_from(slices.len()).map_err(|_| VkError::invalid_argument("image upload", "data", "layer count is out of bounds"))?
        }
        _ => data.layer_count(),
    };
    if layers == 0 || base_layer.checked_add(layers).is_none_or(|end| end > params.layers) {
        return Err(VkError::invalid_argument(
            "image upload",
            "data / base_layer",
            "layer range is out of bounds",
        ));
    }
    if !params.contains_update_rect(pos, dims) || pos.max_element() > i32::MAX as u32 {
        return Err(VkError::invalid_argument(
            "image upload",
            "pos / dims",
            "copy rectangle is out of bounds",
        ));
    }
    if params.samples != vk::SampleCountFlags::TYPE_1 {
        return Err(VkError::invalid_argument(
            "image upload",
            "params.samples",
            "requires a single-sampled image",
        ));
    }
    let info = image_copy_format(params.format)?;
    let block = UVec2::new(info.block_extent.width, info.block_extent.height);
    let end = pos + dims;
    if !pos.x.is_multiple_of(block.x)
        || !pos.y.is_multiple_of(block.y)
        || (!dims.x.is_multiple_of(block.x) && end.x != params.width)
        || (!dims.y.is_multiple_of(block.y) && end.y != params.height)
    {
        return Err(VkError::invalid_argument(
            "image upload",
            "pos / dims",
            "copy rectangle is not aligned to texel blocks",
        ));
    }

    let layer_size = image_layer_byte_size(info, dims)?;
    let size = layer_size
        .checked_mul(layers as usize)
        .filter(|&size| size <= isize::MAX as usize)
        .ok_or(IMAGE_STAGING_OVERFLOW)?;
    if !data.check_size(layer_size) {
        return Err(VkError::invalid_argument(
            "image upload",
            "data",
            "byte count does not match the expected size",
        ));
    }

    let region = vk::BufferImageCopy::default()
        .image_subresource(vk::ImageSubresourceLayers {
            aspect_mask: vk::ImageAspectFlags::COLOR,
            mip_level: 0,
            base_array_layer: base_layer,
            layer_count: layers,
        })
        .image_offset(vk::Offset3D {
            x: pos.x as i32,
            y: pos.y as i32,
            z: 0,
        })
        .image_extent(vk::Extent3D {
            width: dims.x,
            height: dims.y,
            depth: 1,
        });
    Ok((size, region))
}

fn mip_upload_layout(
    size: UVec2, format: vk::Format, level_sizes: impl ExactSizeIterator<Item = usize>,
) -> VulkanResult<(usize, Vec<vk::BufferImageCopy>)> {
    if size.min_element() == 0 || level_sizes.len() == 0 || level_sizes.len() > (size.max_element().ilog2() + 1) as usize {
        return VkError::invalid_argument("mip upload", "params", "invalid image dimensions or mip count").into();
    }
    let info = image_copy_format(format)?;
    // Offsets must be divisible by the block size. Also align to four bytes for Vulkan copy compatibility.
    let alignment = match info.size % 4 {
        0 => info.size,
        2 => info.size * 2,
        _ => info.size * 4,
    };
    let mut end = 0usize;
    let mut regions = Vec::with_capacity(level_sizes.len());
    for (level, len) in level_sizes.enumerate() {
        let width = (size.x >> level).max(1);
        let height = (size.y >> level).max(1);
        let expected = image_layer_byte_size(info, UVec2::new(width, height))?;
        if len != expected {
            return VkError::invalid_argument("mip upload", "data", "mip data size does not match the format and dimensions").into();
        }
        let offset = end
            .checked_add((alignment - end % alignment) % alignment)
            .ok_or(IMAGE_STAGING_OVERFLOW)?;
        end = offset
            .checked_add(len)
            .filter(|&size| size <= isize::MAX as usize)
            .ok_or(IMAGE_STAGING_OVERFLOW)?;
        regions.push(
            vk::BufferImageCopy::default()
                .buffer_offset(offset as vk::DeviceSize)
                .image_subresource(vk::ImageSubresourceLayers {
                    aspect_mask: vk::ImageAspectFlags::COLOR,
                    mip_level: level as u32,
                    base_array_layer: 0,
                    layer_count: 1,
                })
                .image_extent(vk::Extent3D { width, height, depth: 1 }),
        );
    }
    Ok((end, regions))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_wait_uses_queue_idle_when_the_fence_wait_fails() {
        let failure = Err(vk::Result::ERROR_OUT_OF_HOST_MEMORY);
        assert_eq!(wait_for_transfer(failure, || Ok(())), Ok(()));
        assert_eq!(
            wait_for_transfer(failure, || Err(vk::Result::ERROR_DEVICE_LOST)),
            Err(vk::Result::ERROR_DEVICE_LOST)
        );
    }

    #[test]
    fn transfer_wait_skips_queue_idle_after_completion_or_device_loss() {
        for result in [Ok(()), Err(vk::Result::ERROR_DEVICE_LOST)] {
            assert_eq!(wait_for_transfer(result, || panic!("queue wait should be skipped")), result);
        }
    }

    #[test]
    fn rejects_invalid_image_creation_parameters() {
        let params = ImageParams {
            width: 8,
            height: 8,
            layers: 6,
            mip_levels: 4,
            format: vk::Format::R8G8B8A8_UNORM,
            ..Default::default()
        };
        let cube = vk::ImageCreateFlags::CUBE_COMPATIBLE;
        let sampled = vk::ImageUsageFlags::SAMPLED;
        assert!(validate_image_create_params(params, cube, sampled).is_ok());
        assert!(matches!(
            validate_image_create_params(ImageParams { width: 0, ..params }, cube, sampled),
            Err(VkError::InvalidArgument {
                operation: "VulkanDevice::allocate_image",
                argument: "params",
                ..
            })
        ));
        for invalid in [
            ImageParams { height: 4, ..params },
            ImageParams { layers: 5, ..params },
            ImageParams { mip_levels: 0, ..params },
            ImageParams { mip_levels: 5, ..params },
            ImageParams {
                samples: vk::SampleCountFlags::TYPE_1 | vk::SampleCountFlags::TYPE_2,
                ..params
            },
            ImageParams {
                samples: vk::SampleCountFlags::TYPE_4,
                mip_levels: 1,
                ..params
            },
            ImageParams {
                format: vk::Format::UNDEFINED,
                ..params
            },
        ] {
            assert!(validate_image_create_params(invalid, cube, sampled).is_err(), "{invalid:?}");
        }
        assert!(validate_image_create_params(params, vk::ImageCreateFlags::SPARSE_BINDING, sampled).is_err());
        assert!(validate_image_create_params(params, cube, vk::ImageUsageFlags::empty()).is_err());
        assert!(validate_image_create_params(params, cube, vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT).is_err());
        let depth = ImageParams {
            format: vk::Format::D32_SFLOAT,
            ..params
        };
        assert!(validate_image_create_params(depth, vk::ImageCreateFlags::empty(), vk::ImageUsageFlags::COLOR_ATTACHMENT).is_err());
        let transient = vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSIENT_ATTACHMENT;
        assert!(validate_image_create_params(params, cube, transient).is_ok());
        assert!(validate_image_create_params(params, cube, transient | sampled).is_err());
    }

    #[test]
    fn initial_copy_uses_block_sizes_and_rejects_unsupported_aspects_and_overflow() {
        let params = ImageParams {
            width: 7,
            height: 5,
            layers: 2,
            format: vk::Format::BC1_RGBA_UNORM_BLOCK,
            ..Default::default()
        };
        let bytes = [0; 32];
        let layers: [&[u8]; 2] = [&bytes; 2];
        let (size, region) = image_base_copy_layout(params, UVec2::ZERO, params.size(), 0, ImageData::Array(&layers)).unwrap();
        assert_eq!(size, 64);
        assert_eq!(region.image_extent, params.extent());
        assert_eq!(region.image_subresource.layer_count, 2);
        for format in [vk::Format::D24_UNORM_S8_UINT, vk::Format::G8_B8R8_2PLANE_420_UNORM] {
            let params = ImageParams {
                format,
                layers: 1,
                ..params
            };
            assert!(image_base_copy_layout(params, UVec2::ZERO, params.size(), 0, ImageData::Single(&bytes)).is_err());
        }
        let huge = ImageParams {
            width: u32::MAX,
            height: u32::MAX,
            layers: 1,
            format: vk::Format::R8G8B8A8_UNORM,
            ..params
        };
        assert!(matches!(
            image_base_copy_layout(huge, UVec2::ZERO, huge.size(), 0, ImageData::Single(&[])),
            Err(VkError::InvalidArgument {
                operation: "image upload",
                argument: "dimensions / format",
                ..
            })
        ));
    }

    #[test]
    fn buffer_copy_must_fit_the_source_and_remaining_destination_bytes() {
        let region = buffer_copy_region(8, 16, 12, 4).unwrap();
        assert_eq!((region.src_offset, region.dst_offset, region.size), (0, 12, 4));
        assert!(buffer_copy_region(4, 16, 0, 5).is_err());
        assert!(buffer_copy_region(4, 16, 13, 4).is_err());
        assert!(buffer_copy_region(16, 16, 1, 16).is_err());
        assert!(buffer_copy_region(1, 16, 17, 1).is_err());
        assert!(buffer_copy_region(1, 16, 0, 0).is_err());
        assert!(buffer_copy_region(4, u64::MAX, u64::MAX - 4, 4).is_ok());
        assert!(buffer_copy_region(4, u64::MAX, u64::MAX - 3, 4).is_err());
    }

    #[test]
    fn plans_compressed_mips_in_blocks_and_copies_in_texels() {
        let (size, regions) = mip_upload_layout(UVec2::new(7, 5), vk::Format::BC1_RGB_UNORM_BLOCK, [32, 8, 8].into_iter()).unwrap();
        assert_eq!(size, 48);
        for (level, (region, (offset, width, height))) in regions.iter().zip([(0, 7, 5), (32, 3, 2), (40, 1, 1)]).enumerate() {
            assert_eq!(region.buffer_offset, offset);
            assert_eq!(region.image_subresource.mip_level, level as u32);
            assert_eq!(region.image_extent, vk::Extent3D { width, height, depth: 1 });
        }
    }

    #[test]
    fn aligns_mips_to_both_texel_and_copy_alignment() {
        let (size, regions) = mip_upload_layout(UVec2::new(3, 1), vk::Format::R8G8B8_UNORM, [9, 3].into_iter()).unwrap();
        assert_eq!(size, 15);
        assert_eq!(regions[1].buffer_offset, 12);
    }

    #[test]
    fn rejects_unusable_mip_upload_layouts() {
        let size = UVec2::new(2, 2);
        let rgba = vk::Format::R8G8B8A8_UNORM;
        assert!(mip_upload_layout(size, rgba, [].into_iter()).is_err());
        assert!(mip_upload_layout(size, rgba, [16, 4, 4].into_iter()).is_err());
        assert!(mip_upload_layout(size, rgba, [15, 4].into_iter()).is_err());
        assert!(mip_upload_layout(size, vk::Format::G8_B8R8_2PLANE_420_UNORM, [12].into_iter()).is_err());
        assert!(mip_upload_layout(size, vk::Format::D24_UNORM_S8_UINT, [16].into_iter()).is_err());
    }

    #[test]
    fn image_update_checks_layer_ranges_and_rectangle_overflow() {
        let params = ImageParams {
            layers: 3,
            format: vk::Format::R8G8B8A8_UNORM,
            ..Default::default()
        };
        let layer = &[0; 4];
        let data = ImageData::Array(&[layer, layer]);
        let (size, region) = image_base_copy_layout(params, UVec2::ZERO, UVec2::ONE, 1, data).unwrap();
        assert_eq!(size, 8);
        assert_eq!(region.image_subresource.base_array_layer, 1);
        assert_eq!(region.image_subresource.layer_count, 2);
        assert!(image_base_copy_layout(params, UVec2::ZERO, UVec2::ONE, 2, data).is_err());
        assert!(image_base_copy_layout(params, UVec2::ZERO, UVec2::ONE, u32::MAX, data).is_err());
        assert!(image_base_copy_layout(params, UVec2::ONE, UVec2::splat(u32::MAX), 0, data).is_err());
        assert!(image_base_copy_layout(params, UVec2::ZERO, UVec2::ONE, 0, ImageData::Array(&[])).is_err());
    }

    #[test]
    fn image_update_sizes_compressed_blocks_and_allows_partial_blocks_at_edges() {
        let params = ImageParams {
            width: 7,
            height: 5,
            format: vk::Format::BC1_RGB_UNORM_BLOCK,
            ..Default::default()
        };
        let data = ImageData::Single(&[0; 8]);
        let (size, region) = image_base_copy_layout(params, UVec2::new(4, 4), UVec2::new(3, 1), 0, data).unwrap();
        assert_eq!(size, 8);
        assert_eq!(
            region.image_extent,
            vk::Extent3D {
                width: 3,
                height: 1,
                depth: 1
            }
        );
        assert!(image_base_copy_layout(params, UVec2::new(3, 4), UVec2::new(4, 1), 0, data).is_err());
        assert!(image_base_copy_layout(params, UVec2::ZERO, UVec2::new(3, 1), 0, data).is_err());
    }

    #[test]
    fn accepts_image_updates_that_end_at_the_right_and_bottom_edges() {
        let image = ImageParams {
            width: 8,
            height: 6,
            ..ImageParams::default()
        };

        for (pos, dims) in [
            (UVec2::new(6, 2), UVec2::new(2, 1)),
            (UVec2::new(2, 4), UVec2::new(1, 2)),
            (UVec2::new(7, 5), UVec2::ONE),
            (UVec2::ZERO, UVec2::new(8, 6)),
        ] {
            assert!(
                image.contains_update_rect(pos, dims),
                "rejected update at {pos:?} with size {dims:?}"
            );
        }
    }

    #[test]
    fn rejects_image_updates_that_extend_past_an_edge() {
        let image = ImageParams {
            width: 8,
            height: 6,
            ..ImageParams::default()
        };

        for (pos, dims) in [
            (UVec2::new(6, 2), UVec2::new(3, 1)),
            (UVec2::new(2, 4), UVec2::new(1, 3)),
            (UVec2::new(8, 2), UVec2::ONE),
            (UVec2::new(2, 6), UVec2::ONE),
        ] {
            assert!(
                !image.contains_update_rect(pos, dims),
                "accepted update at {pos:?} with size {dims:?}"
            );
        }
    }
}
