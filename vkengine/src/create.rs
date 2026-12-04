use crate::device::{VulkanDevice, VulkanHandle};
use crate::types::{ErrorDescription, VulkanResult};
use ash::vk;
use std::fmt;
use std::sync::Arc;

#[must_use]
pub(crate) struct CreationGuard<T, F: FnOnce(T)>(Option<(T, F)>);

impl<T, F: FnOnce(T)> CreationGuard<T, F> {
    pub(crate) fn new(value: T, cleanup: F) -> Self {
        Self(Some((value, cleanup)))
    }

    pub(crate) fn take(mut self) -> T {
        self.0.take().unwrap().0
    }
}

impl<T, F: FnOnce(T)> std::ops::Deref for CreationGuard<T, F> {
    type Target = T;

    fn deref(&self) -> &Self::Target {
        &self.0.as_ref().unwrap().0
    }
}

impl<T, F: FnOnce(T)> Drop for CreationGuard<T, F> {
    fn drop(&mut self) {
        if let Some((value, cleanup)) = self.0.take() {
            cleanup(value);
        }
    }
}

pub(crate) fn guard_device_handle<T: VulkanHandle>(device: &ash::Device, handle: T) -> CreationGuard<T, impl FnOnce(T) + '_> {
    CreationGuard::new(handle, |handle| unsafe { handle.destroy(device) })
}

/// Owns a Vulkan handle with an individual device-level destructor.
pub struct VkOwned<H: VulkanHandle> {
    handle: H,
    device: Arc<VulkanDevice>,
}

impl<H: VulkanHandle> VkOwned<H> {
    /// Names this object on its owning device when Vulkan debug utilities are enabled.
    pub fn set_debug_name(&mut self, name: &str)
    where
        H: vk::Handle,
    {
        // SAFETY: The owner keeps the handle and its device live. Naming requires exclusive
        // access to the owner; users of copied raw handles must synchronize their Vulkan calls.
        self.device.debug(|debug| unsafe { debug.set_object_name(self.handle, name) });
    }

    pub(crate) fn device(&self) -> &Arc<VulkanDevice> {
        &self.device
    }

    /// # Safety
    ///
    /// The handle must be live, uniquely owned, and created on this device.
    pub(crate) unsafe fn from_raw(handle: H, device: &Arc<VulkanDevice>) -> Self {
        Self {
            handle,
            device: Arc::clone(device),
        }
    }
}

impl<H: VulkanHandle> std::ops::Deref for VkOwned<H> {
    type Target = H;

    fn deref(&self) -> &Self::Target {
        &self.handle
    }
}

impl<H: VulkanHandle> Drop for VkOwned<H> {
    fn drop(&mut self) {
        unsafe { self.handle.destroy(&self.device) };
    }
}

impl<H: VulkanHandle + fmt::Debug> fmt::Debug for VkOwned<H> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        self.handle.fmt(f)
    }
}

/// Creates a Vulkan object or allocates Vulkan objects from a pool.
///
/// # Safety
///
/// If `Output` implements `VulkanHandle`, a successful `create` must return a
/// live, individually destroyable handle created on the supplied device and
/// transfer sole responsibility for its destruction to the caller.
pub unsafe trait CreateFromInfo {
    type Output;

    /// # Safety
    /// The device and create info must satisfy the corresponding Vulkan creation or allocation
    /// command's valid usage, including all pointers, counts, handles and host synchronization.
    ///
    /// ```compile_fail,E0133
    /// use vkengine::CreateFromInfo;
    /// fn unchecked(device: &ash::Device) {
    ///     let _ = ash::vk::FenceCreateInfo::default().create(device);
    /// }
    /// ```
    unsafe fn create(&self, device: &ash::Device) -> VulkanResult<Self::Output>;

    /// # Safety
    /// The requirements of [`Self::create`] apply. Any dependencies of the returned object
    /// must remain valid for their required Vulkan lifetimes.
    ///
    /// ```compile_fail,E0133
    /// use vkengine::CreateFromInfo;
    /// fn unchecked(device: &std::sync::Arc<vkengine::VulkanDevice>) {
    ///     let _ = ash::vk::FenceCreateInfo::default().create_owned(device);
    /// }
    /// ```
    unsafe fn create_owned(&self, device: &Arc<VulkanDevice>) -> VulkanResult<VkOwned<Self::Output>>
    where
        Self::Output: VulkanHandle,
    {
        // SAFETY: The caller supplies the preconditions of create.
        let handle = unsafe { self.create(device)? };
        // SAFETY: The trait contract transfers unique ownership on success.
        Ok(unsafe { VkOwned::from_raw(handle, device) })
    }
}

unsafe impl CreateFromInfo for vk::ShaderModuleCreateInfo<'_> {
    type Output = vk::ShaderModule;

    #[inline]
    unsafe fn create(&self, device: &ash::Device) -> VulkanResult<Self::Output> {
        unsafe {
            device
                .create_shader_module(self, None)
                .describe_err("Failed to create shader module")
        }
    }
}

unsafe impl CreateFromInfo for vk::DescriptorSetLayoutCreateInfo<'_> {
    type Output = vk::DescriptorSetLayout;

    #[inline]
    unsafe fn create(&self, device: &ash::Device) -> VulkanResult<Self::Output> {
        unsafe {
            device
                .create_descriptor_set_layout(self, None)
                .describe_err("Failed to create descriptor set layout")
        }
    }
}

unsafe impl CreateFromInfo for vk::PipelineLayoutCreateInfo<'_> {
    type Output = vk::PipelineLayout;

    #[inline]
    unsafe fn create(&self, device: &ash::Device) -> VulkanResult<Self::Output> {
        unsafe {
            device
                .create_pipeline_layout(self, None)
                .describe_err("Failed to create pipeline layout")
        }
    }
}

unsafe impl CreateFromInfo for vk::PipelineCacheCreateInfo<'_> {
    type Output = vk::PipelineCache;

    #[inline]
    unsafe fn create(&self, device: &ash::Device) -> VulkanResult<Self::Output> {
        unsafe {
            device
                .create_pipeline_cache(self, None)
                .describe_err("Failed to create pipeline cache")
        }
    }
}

unsafe impl CreateFromInfo for vk::CommandPoolCreateInfo<'_> {
    type Output = vk::CommandPool;

    #[inline]
    unsafe fn create(&self, device: &ash::Device) -> VulkanResult<Self::Output> {
        unsafe { device.create_command_pool(self, None).describe_err("Failed to create command pool") }
    }
}

unsafe impl CreateFromInfo for vk::CommandBufferAllocateInfo<'_> {
    type Output = Vec<vk::CommandBuffer>;

    #[inline]
    unsafe fn create(&self, device: &ash::Device) -> VulkanResult<Self::Output> {
        unsafe {
            device
                .allocate_command_buffers(self)
                .describe_err("Failed to allocate command buffers")
        }
    }
}

unsafe impl CreateFromInfo for vk::SemaphoreCreateInfo<'_> {
    type Output = vk::Semaphore;

    #[inline]
    unsafe fn create(&self, device: &ash::Device) -> VulkanResult<Self::Output> {
        unsafe { device.create_semaphore(self, None).describe_err("Failed to create semaphore") }
    }
}

unsafe impl CreateFromInfo for vk::FenceCreateInfo<'_> {
    type Output = vk::Fence;

    #[inline]
    unsafe fn create(&self, device: &ash::Device) -> VulkanResult<Self::Output> {
        unsafe { device.create_fence(self, None).describe_err("Failed to create fence") }
    }
}

unsafe impl CreateFromInfo for vk::ImageViewCreateInfo<'_> {
    type Output = vk::ImageView;

    #[inline]
    unsafe fn create(&self, device: &ash::Device) -> VulkanResult<Self::Output> {
        unsafe { device.create_image_view(self, None).describe_err("Failed to create image view") }
    }
}

unsafe impl CreateFromInfo for vk::SamplerCreateInfo<'_> {
    type Output = vk::Sampler;

    #[inline]
    unsafe fn create(&self, device: &ash::Device) -> VulkanResult<Self::Output> {
        unsafe { device.create_sampler(self, None).describe_err("Failed to create texture sampler") }
    }
}

unsafe impl CreateFromInfo for vk::QueryPoolCreateInfo<'_> {
    type Output = vk::QueryPool;

    #[inline]
    unsafe fn create(&self, device: &ash::Device) -> VulkanResult<Self::Output> {
        unsafe { device.create_query_pool(self, None).describe_err("Failed to create query pool") }
    }
}

unsafe impl CreateFromInfo for vk::DescriptorPoolCreateInfo<'_> {
    type Output = vk::DescriptorPool;

    unsafe fn create(&self, device: &ash::Device) -> VulkanResult<Self::Output> {
        unsafe {
            device
                .create_descriptor_pool(self, None)
                .describe_err("Failed to create descriptor pool")
        }
    }
}

unsafe impl CreateFromInfo for vk::DescriptorSetAllocateInfo<'_> {
    type Output = Vec<vk::DescriptorSet>;

    unsafe fn create(&self, device: &ash::Device) -> VulkanResult<Self::Output> {
        unsafe {
            device
                .allocate_descriptor_sets(self)
                .describe_err("Failed to allocate descriptor sets")
        }
    }
}
