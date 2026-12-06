use super::VulkanDevice;
use crate::pipeline::{Pipeline, PipelineLayoutInfo};
use crate::types::{VkError, VulkanResult};
use ash::vk;

pub(crate) struct ComputeRecording<'a> {
    device: &'a VulkanDevice,
    buffer: vk::CommandBuffer,
    bound_layout: Option<PipelineLayoutInfo>,
}

impl<'a> ComputeRecording<'a> {
    /// # Safety
    /// The buffer must be recording on this device in a compute-capable pool. The caller
    /// must keep exclusive host access to the buffer and pool and stay outside rendering and
    /// video coding scopes while using the recorder.
    pub(crate) unsafe fn new(device: &'a VulkanDevice, buffer: vk::CommandBuffer) -> Self {
        Self {
            device,
            buffer,
            bound_layout: None,
        }
    }

    /// # Safety
    /// Keep the pipeline alive for the remainder of recording and any subsequent execution.
    pub(crate) unsafe fn bind_pipeline(&mut self, pipeline: &Pipeline) -> VulkanResult<()> {
        if !std::ptr::eq(self.device, pipeline.handle().device().as_ref()) {
            return Err(VkError::invalid_argument(
                "ComputeCommands::bind_pipeline",
                "pipeline",
                "belongs to another device",
            ));
        }
        if pipeline.bind_point != vk::PipelineBindPoint::COMPUTE {
            return Err(VkError::invalid_argument(
                "ComputeCommands::bind_pipeline",
                "pipeline",
                "compute passes require a compute pipeline",
            ));
        }
        // SAFETY: The recorder has exclusive access. The checks establish the device and
        // bind point, and the caller retains the pipeline.
        unsafe { pipeline.handle().cmd_bind(self.buffer, vk::PipelineBindPoint::COMPUTE) };
        self.bound_layout = Some(pipeline.layout_info().clone());
        Ok(())
    }

    /// # Safety
    /// Once a pipeline has been bound, the sets and dynamic offsets must satisfy
    /// `vkCmdBindDescriptorSets` for its layout and device. Keep the sets, their pools,
    /// and referenced resources live through execution and synchronize their use.
    pub(crate) unsafe fn bind_descriptor_sets(
        &mut self, first_set: u32, sets: &[vk::DescriptorSet], dynamic_offsets: &[u32],
    ) -> VulkanResult<()> {
        let layout = self.bound_layout.as_ref().ok_or(VkError::invalid_argument(
            "ComputeCommands::bind_descriptor_sets",
            "self",
            "bind a compute pipeline before binding descriptor sets",
        ))?;
        if sets.is_empty() {
            return Err(VkError::invalid_argument(
                "ComputeCommands::bind_descriptor_sets",
                "sets",
                "must not be empty",
            ));
        }
        // SAFETY: The pipeline supplies the layout for this active recording. The caller
        // supplies compatible sets and offsets and retains their resources.
        unsafe {
            self.device.cmd_bind_descriptor_sets(
                self.buffer,
                vk::PipelineBindPoint::COMPUTE,
                layout.handle,
                first_set,
                sets,
                dynamic_offsets,
            )
        };
        Ok(())
    }

    /// # Safety
    /// After a pipeline has been bound, `set` must be its push descriptor set and `writes`
    /// must satisfy `vkCmdPushDescriptorSetKHR`. Keep the referenced objects and memory live
    /// through execution and synchronize their use.
    pub(crate) unsafe fn push_descriptor_set(&mut self, set: u32, writes: &[vk::WriteDescriptorSet<'_>]) -> VulkanResult<()> {
        let layout = self.bound_layout.as_ref().ok_or(VkError::invalid_argument(
            "ComputeCommands::push_descriptor_set",
            "self",
            "bind a compute pipeline before pushing descriptors",
        ))?;
        if writes.is_empty() {
            return Err(VkError::invalid_argument(
                "ComputeCommands::push_descriptor_set",
                "writes",
                "must not be empty",
            ));
        }
        // SAFETY: The layout belongs to the live pipeline bound on this device. The caller
        // provides valid writes and retains the resources.
        unsafe {
            self.device
                .pushdesc_fn()
                .cmd_push_descriptor_set(self.buffer, vk::PipelineBindPoint::COMPUTE, layout.handle, set, writes)
        };
        Ok(())
    }

    pub(crate) fn push_constant_block<T: bytemuck::NoUninit>(&mut self, value: &T) -> VulkanResult<()> {
        let layout = self.bound_layout.as_ref().ok_or(VkError::invalid_argument(
            "ComputeCommands::push_constant_block",
            "self",
            "bind a compute pipeline before pushing constants",
        ))?;
        // SAFETY: The bound pipeline remains live, and the recorder owns the active recording.
        unsafe { layout.push_constant_block(self.device, self.buffer, value, "ComputeCommands::push_constant_block") }
    }

    /// # Safety
    /// The current pipeline state, descriptors, push constants, resources, and synchronization
    /// must satisfy Vulkan dispatch requirements through execution.
    pub(crate) unsafe fn dispatch(&mut self, groups: [u32; 3]) -> VulkanResult<()> {
        if self.bound_layout.is_none() {
            return Err(VkError::invalid_argument(
                "ComputeCommands::dispatch",
                "self",
                "bind a compute pipeline before dispatch",
            ));
        }
        if groups
            .iter()
            .zip(self.device.dev_info().max_compute_work_group_count)
            .any(|(&count, limit)| count > limit)
        {
            return Err(VkError::invalid_argument(
                "ComputeCommands::dispatch",
                "groups",
                "exceeds the workgroup count limit",
            ));
        }
        let [x, y, z] = groups;
        // SAFETY: Recording scope and group counts are valid. The caller supplies valid
        // shader resources and synchronization.
        unsafe { self.device.cmd_dispatch(self.buffer, x, y, z) };
        Ok(())
    }
}
