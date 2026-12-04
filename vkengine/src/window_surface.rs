use crate::{VulkanResult, WindowSize, instance::VulkanInstance};
use ash::vk;
use raw_window_handle::{HasDisplayHandle, HasWindowHandle};
use std::marker::PhantomData;
use std::sync::{Arc, MutexGuard};

/// Owns the native window and display used to create a Vulkan surface.
///
/// # Safety
/// Handles returned together must describe a window and its associated display.
/// Both must stay valid while an owner is alive, including while the owner is
/// shared. Handle access must enforce any platform thread requirements for
/// surface creation.
pub unsafe trait WindowSurfaceOwner: HasDisplayHandle + HasWindowHandle + WindowSize + Send + Sync + 'static {}

// SAFETY: Desktop winit windows keep their native window and associated display
// alive, and enforce platform thread requirements when acquiring the handles.
#[cfg(all(
    feature = "winit",
    any(
        target_os = "windows",
        target_os = "macos",
        all(unix, not(any(target_os = "ios", target_os = "android")))
    )
))]
unsafe impl WindowSurfaceOwner for winit::window::Window {}

pub(crate) struct Surface {
    pub(crate) instance: Arc<VulkanInstance>,
    handle: vk::SurfaceKHR,
    // The owner is dropped after the surface destructor runs.
    _window: Arc<dyn WindowSurfaceOwner>,
    // A guard is Sync but !Send. Workers can borrow the engine, while its
    // surface stays on the creation thread for thread-owned native windows.
    _window_thread: PhantomData<MutexGuard<'static, ()>>,
}

impl Surface {
    pub(crate) fn new<W: WindowSurfaceOwner>(window: Arc<W>, app_name: &str) -> VulkanResult<Self> {
        let instance = Arc::new(VulkanInstance::new(window.as_ref(), app_name)?);
        // SAFETY: This owner supplies paired handles and is retained through destruction.
        let handle = unsafe { instance.create_surface(window.as_ref()) }?;
        Ok(Self {
            instance,
            handle,
            _window: window,
            _window_thread: PhantomData,
        })
    }

    pub(crate) fn handle(&self) -> vk::SurfaceKHR {
        self.handle
    }
}

impl std::fmt::Debug for Surface {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Surface").field("handle", &self.handle).finish_non_exhaustive()
    }
}

impl Drop for Surface {
    fn drop(&mut self) {
        // SAFETY: The engine drops its swapchain first. The instance and window are still live.
        unsafe { self.instance.surface_utils.destroy_surface(self.handle, None) };
    }
}

#[cfg(not(any(target_os = "macos", target_os = "ios")))]
pub(crate) use ash_window::{create_surface, enumerate_required_extensions};
#[cfg(any(target_os = "macos", target_os = "ios"))]
pub(crate) use metal::{create_surface, enumerate_required_extensions};

// ash-window 0.13 pulls in block 0.1 through its older raw-window-metal dependency.
#[cfg(any(target_os = "macos", target_os = "ios"))]
mod metal {
    use ash::prelude::VkResult;
    use ash::{ext, khr, vk};
    use raw_window_handle::{RawDisplayHandle, RawWindowHandle};
    use raw_window_metal::Layer;
    use std::ffi::c_char;

    pub(crate) fn enumerate_required_extensions(display: RawDisplayHandle) -> VkResult<&'static [*const c_char]> {
        const METAL_EXTENSIONS: &[*const c_char] = &[khr::surface::NAME.as_ptr(), ext::metal_surface::NAME.as_ptr()];

        match display {
            RawDisplayHandle::AppKit(_) | RawDisplayHandle::UiKit(_) => Ok(METAL_EXTENSIONS),
            _ => Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT),
        }
    }

    /// # Safety
    ///
    /// Follow the ash-window surface creation requirements. Call on the main thread,
    /// and keep the window, display, entry and instance alive until the surface is destroyed.
    pub(crate) unsafe fn create_surface(
        entry: &ash::Entry, instance: &ash::Instance, display: RawDisplayHandle, window: RawWindowHandle,
        allocation_callbacks: Option<&vk::AllocationCallbacks<'_>>,
    ) -> VkResult<vk::SurfaceKHR> {
        let layer = match (display, window) {
            #[cfg(target_os = "macos")]
            (RawDisplayHandle::AppKit(_), RawWindowHandle::AppKit(window)) => unsafe { Layer::from_ns_view(window.ns_view) },
            #[cfg(target_os = "ios")]
            (RawDisplayHandle::UiKit(_), RawWindowHandle::UiKit(window)) => unsafe { Layer::from_ui_view(window.ui_view) },
            _ => return Err(vk::Result::ERROR_EXTENSION_NOT_PRESENT),
        };

        let create_info = vk::MetalSurfaceCreateInfoEXT::default().layer(layer.as_ptr().as_ptr().cast());
        let metal_surface = ext::metal_surface::Instance::new(entry, instance);
        unsafe { metal_surface.create_metal_surface(&create_info, allocation_callbacks) }
    }
}
