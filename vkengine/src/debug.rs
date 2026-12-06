use ash::ext;
use ash::vk::{self, Handle};
use std::borrow::Cow;
use std::ffi::{CStr, CString, c_void};

fn sanitize_nul(name: &str) -> Cow<'_, str> {
    if name.contains('\0') {
        Cow::Owned(name.replace('\0', " "))
    } else {
        Cow::Borrowed(name)
    }
}

pub struct DebugUtils {
    debug_dfn: ext::debug_utils::Device,
}

impl DebugUtils {
    pub fn new(instance: &ash::Instance, device: &ash::Device) -> Self {
        let debug_dfn = ext::debug_utils::Device::new(instance, device);
        Self { debug_dfn }
    }

    /// # Safety
    /// The object must be live on this device and host access to it must be exclusive.
    pub unsafe fn set_object_name<O: Handle + Copy>(&self, object: O, name: &str) {
        // Asset names can contain NULs, which would otherwise break a profiling build on import.
        let name = CString::new(sanitize_nul(name).as_bytes()).unwrap();
        let name_info = vk::DebugUtilsObjectNameInfoEXT::default().object_handle(object).object_name(&name);
        unsafe {
            self.debug_dfn
                .set_debug_utils_object_name(&name_info)
                .expect("Failed to set DebugUtils object name");
        }
    }

    /// # Safety
    /// The object must be live on this device and host access to it must be exclusive.
    pub unsafe fn set_object_tag<O: Handle + Copy>(&self, object: O, tag_name: u64, tag: &[u8]) {
        let tag_info = vk::DebugUtilsObjectTagInfoEXT::default()
            .object_handle(object)
            .tag_name(tag_name)
            .tag(tag);
        unsafe {
            self.debug_dfn
                .set_debug_utils_object_tag(&tag_info)
                .expect("Failed to set DebugUtils object tag");
        }
    }

    /// # Safety
    /// The buffer must be recording on this device with exclusive host access to the buffer and its pool.
    pub unsafe fn cmd_begin_label(&self, cmd_buffer: vk::CommandBuffer, name: &str, color: [f32; 4]) {
        let name = CString::new(name).unwrap();
        self.begin_label(cmd_buffer, &name, color);
    }

    fn begin_label(&self, cmd_buffer: vk::CommandBuffer, name: &CStr, color: [f32; 4]) {
        let label_info = vk::DebugUtilsLabelEXT::default().label_name(name).color(color);
        unsafe {
            self.debug_dfn.cmd_begin_debug_utils_label(cmd_buffer, &label_info);
        }
    }

    /// # Safety
    /// The buffer must be recording on this device with exclusive host access to the buffer and its pool.
    pub unsafe fn cmd_insert_label(&self, cmd_buffer: vk::CommandBuffer, name: &str, color: [f32; 4]) {
        let name = CString::new(name).unwrap();
        let label_info = vk::DebugUtilsLabelEXT::default().label_name(&name).color(color);
        unsafe {
            self.debug_dfn.cmd_insert_debug_utils_label(cmd_buffer, &label_info);
        }
    }

    /// # Safety
    /// The buffer must be recording on this device with exclusive host access to the buffer and its pool. A matching label must be open.
    pub unsafe fn cmd_end_label(&self, cmd_buffer: vk::CommandBuffer) {
        unsafe {
            self.debug_dfn.cmd_end_debug_utils_label(cmd_buffer);
        }
    }

    /// # Safety
    /// The queue must belong to this device and be exclusively accessed, e.g. inside VulkanDevice::with_queues.
    pub unsafe fn queue_begin_label(&self, queue: vk::Queue, name: &str, color: [f32; 4]) {
        let name = CString::new(name).unwrap();
        let label_info = vk::DebugUtilsLabelEXT::default().label_name(&name).color(color);
        unsafe {
            self.debug_dfn.queue_begin_debug_utils_label(queue, &label_info);
        }
    }

    /// # Safety
    /// The queue must belong to this device and be exclusively accessed, e.g. inside VulkanDevice::with_queues.
    pub unsafe fn queue_insert_label(&self, queue: vk::Queue, name: &str, color: [f32; 4]) {
        let name = CString::new(name).unwrap();
        let label_info = vk::DebugUtilsLabelEXT::default().label_name(&name).color(color);
        unsafe { self.debug_dfn.queue_insert_debug_utils_label(queue, &label_info) }
    }

    /// # Safety
    /// The queue must belong to this device and be exclusively accessed, e.g. inside VulkanDevice::with_queues. A matching label must be open.
    pub unsafe fn queue_end_label(&self, queue: vk::Queue) {
        unsafe {
            self.debug_dfn.queue_end_debug_utils_label(queue);
        }
    }
}

#[must_use = "the command label ends when the guard is dropped"]
pub(crate) struct CommandLabel<'a> {
    debug: Option<&'a DebugUtils>,
    cmd_buffer: vk::CommandBuffer,
}

impl<'a> CommandLabel<'a> {
    #[inline]
    pub(crate) fn new(debug: Option<&'a DebugUtils>, cmd_buffer: vk::CommandBuffer, name: &CStr, color: [f32; 4]) -> Self {
        if let Some(debug) = debug {
            debug.begin_label(cmd_buffer, name, color);
        }
        Self { debug, cmd_buffer }
    }
}

impl Drop for CommandLabel<'_> {
    #[inline]
    fn drop(&mut self) {
        if let Some(debug) = self.debug {
            // SAFETY: The recording scope retains exclusive pool access until after this guard drops.
            unsafe { debug.cmd_end_label(self.cmd_buffer) };
        }
    }
}

pub struct DebugUtilsInstance {
    debug_ifn: ext::debug_utils::Instance,
    messenger: vk::DebugUtilsMessengerEXT,
}

impl DebugUtilsInstance {
    #[cfg(debug_assertions)]
    pub fn new(entry: &ash::Entry, instance: &ash::Instance) -> Self {
        let debug_ifn = ext::debug_utils::Instance::new(entry, instance);
        let dbg_messenger_ci = Self::create_debug_messenger_ci();
        let messenger = unsafe {
            debug_ifn
                .create_debug_utils_messenger(&dbg_messenger_ci, None)
                .expect("Error creating debug utils callback")
        };
        Self { debug_ifn, messenger }
    }

    pub fn create_debug_messenger_ci() -> vk::DebugUtilsMessengerCreateInfoEXT<'static> {
        vk::DebugUtilsMessengerCreateInfoEXT::default()
            .message_severity(
                vk::DebugUtilsMessageSeverityFlagsEXT::ERROR
            //| vk::DebugUtilsMessageSeverityFlagsEXT::VERBOSE
            //| vk::DebugUtilsMessageSeverityFlagsEXT::INFO
            | vk::DebugUtilsMessageSeverityFlagsEXT::WARNING,
            )
            .message_type(
                vk::DebugUtilsMessageTypeFlagsEXT::GENERAL
                    | vk::DebugUtilsMessageTypeFlagsEXT::PERFORMANCE
                    | vk::DebugUtilsMessageTypeFlagsEXT::VALIDATION,
            )
            .pfn_user_callback(Some(vulkan_debug_utils_callback))
    }
}

impl Drop for DebugUtilsInstance {
    fn drop(&mut self) {
        unsafe {
            self.debug_ifn.destroy_debug_utils_messenger(self.messenger, None);
        }
    }
}

extern "system" fn vulkan_debug_utils_callback(
    msg_severity: vk::DebugUtilsMessageSeverityFlagsEXT, msg_type: vk::DebugUtilsMessageTypeFlagsEXT,
    cb_data: *const vk::DebugUtilsMessengerCallbackDataEXT, _user_data: *mut c_void,
) -> vk::Bool32 {
    // A host subscriber must not unwind across the Vulkan callback boundary.
    let _ = std::panic::catch_unwind(|| {
        // SAFETY: Vulkan keeps the callback data and its message alive until this call returns.
        let data = unsafe { &*cb_data };
        let message = unsafe { CStr::from_ptr(data.p_message) }.to_string_lossy();
        let message_id = data.message_id_number;
        if msg_severity == vk::DebugUtilsMessageSeverityFlagsEXT::ERROR {
            tracing::error!(target: "vkengine::vulkan::validation", message_type = ?msg_type, message_id, "{message}");
        } else {
            tracing::warn!(target: "vkengine::vulkan::validation", message_type = ?msg_type, message_id, "{message}");
        }
    });
    vk::FALSE
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn sanitizes_nuls_and_borrows_unchanged_names() {
        let name = "Glass tint";
        assert!(matches!(sanitize_nul(name), Cow::Borrowed(value) if std::ptr::eq(value, name)));
        assert_eq!(sanitize_nul("\0Glass\0\0Teñido\0"), " Glass  Teñido ");
    }
}
