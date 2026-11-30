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
