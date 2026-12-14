use super::{CmdBufferRing, CommandSlot, VulkanEngine};
use crate::device::ComputeRecording;
use crate::types::ErrorDescription;
use crate::{ComputePipelineBuilder, Pipeline, Texture, VulkanDevice, VulkanResult};
use ash::vk;
use std::slice;
use std::sync::Arc;

/// The device and recording entry point for pre-scene compute passes.
pub struct ComputeContext<'frame> {
    pub(super) engine: &'frame VulkanEngine,
}

impl ComputeContext<'_> {
    pub fn device(&self) -> &Arc<VulkanDevice> {
        self.engine.device()
    }

    /// Builds a compute pipeline on this device.
    ///
    /// # Safety
    /// Shader modules, layouts, and specialization data must satisfy [`ComputePipelineBuilder::build`].
    pub unsafe fn build_pipeline(&self, builder: ComputePipelineBuilder<'_>) -> VulkanResult<Pipeline> {
        unsafe { builder.build(self.engine) }
    }

    /// Begins a secondary compute pass for execution before scene rendering.
    pub fn begin_compute<'ring>(&self, ring: &'ring mut CmdBufferRing) -> VulkanResult<ComputeCommands<'ring>> {
        ComputeCommands::begin(ring.reset_secondary_slot(self.engine)?)
    }
}

/// Records a secondary compute pass outside dynamic rendering.
/// Dropping the recorder without finishing abandons the pass.
#[must_use = "finish the recording to submit the compute pass"]
pub struct ComputeCommands<'ring> {
    slot: &'ring Arc<CommandSlot>,
    recording: ComputeRecording<'ring>,
    resources: Vec<Arc<dyn Send + Sync>>,
}

impl<'ring> ComputeCommands<'ring> {
    fn begin(slot: &'ring mut Arc<CommandSlot>) -> VulkanResult<Self> {
        let inheritance = vk::CommandBufferInheritanceInfo::default();
        let info = vk::CommandBufferBeginInfo::default()
            .flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
            .inheritance_info(&inheritance);
        // SAFETY: The ring reset this secondary slot and remains exclusively borrowed.
        unsafe { slot.pool.device().begin_command_buffer(slot.buffer, &info) }.describe_err("Failed to begin compute recording")?;
        // SAFETY: The exclusive ring borrow covers this active recording, which began
        // outside rendering on the engine's compute-capable queue family.
        let recording = unsafe { ComputeRecording::new(slot.pool.device(), slot.buffer) };
        Ok(Self {
            slot,
            recording,
            resources: Vec::new(),
        })
    }

    /// Returns the raw handle for commands such as descriptor binding and image barriers.
    /// Raw Vulkan calls must preserve the recording state and exclusive pool access. Record
    /// commands valid in a secondary buffer outside rendering, and retain referenced resources.
    /// The pass must leave shared images in layouts valid for subsequent users.
    pub fn command_buffer(&self) -> vk::CommandBuffer {
        self.slot.buffer
    }

    /// Binds a compute pipeline from this device and retains it through GPU completion.
    pub fn bind_pipeline(&mut self, pipeline: &Arc<Pipeline>) -> VulkanResult<()> {
        // SAFETY: The caller's Arc keeps the pipeline alive for recording the bind. The
        // payload retains a clone for subsequent execution.
        unsafe { self.recording.bind_pipeline(pipeline) }?;
        self.keep_alive(pipeline.clone());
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
        // SAFETY: The recorder retains the pipeline. The caller guarantees that the sets,
        // offsets, and referenced resources are valid for its layout and device.
        unsafe { self.recording.bind_descriptor_sets(first_set, sets, dynamic_offsets) }
    }

    /// Pushes descriptors using the layout of the last pipeline bound through this recorder.
    ///
    /// # Safety
    /// After binding a pipeline, `set` must be its push descriptor set and `writes` must satisfy
    /// `vkCmdPushDescriptorSetKHR`. Retain the referenced resources through GPU completion
    /// and synchronize their use.
    pub unsafe fn push_descriptor_set(&mut self, set: u32, writes: &[vk::WriteDescriptorSet<'_>]) -> VulkanResult<()> {
        // SAFETY: The recorder retains the pipeline. The caller guarantees the descriptor writes
        // and their resources are valid.
        unsafe { self.recording.push_descriptor_set(set, writes) }
    }

    /// Pushes a value matching the shader's layout across the bound pipeline's declared ranges.
    /// The value's first byte corresponds to the lowest declared offset. Include explicit
    /// padding for gaps between ranges, which are skipped when recording updates.
    pub fn push_constant_block<T: bytemuck::NoUninit>(&mut self, value: &T) -> VulkanResult<()> {
        self.recording.push_constant_block(value)
    }

    /// Records a dispatch using the currently bound compute pipeline.
    ///
    /// # Safety
    /// The pipeline's descriptors, push constants, and shader accesses must be valid at
    /// execution. Retain every referenced resource (including descriptor pools where needed).
    /// Synchronize dependent commands within this pass and any uses outside the frame queue.
    /// The engine inserts memory barriers between passes and before the scene. Any necessary
    /// image layout transitions are the caller's responsibility. Do not use swapchain images
    /// from the pre-scene pass because it can execute before the image-acquire wait stage.
    pub unsafe fn dispatch(&mut self, groups: [u32; 3]) -> VulkanResult<()> {
        // SAFETY: The caller provides valid shader resources and synchronization.
        unsafe { self.recording.dispatch(groups) }
    }

    /// Retains a resource through GPU completion or until the unsubmitted pass is dropped.
    pub fn keep_alive(&mut self, resource: Arc<dyn Send + Sync>) {
        self.resources.push(resource);
    }

    /// Retains a texture's image and view through GPU completion.
    pub fn keep_texture_alive(&mut self, texture: &Texture) {
        self.keep_alive(texture.storage.clone());
    }

    pub fn finish(self) -> VulkanResult<ComputePayload> {
        // SAFETY: The ring started recording this secondary buffer and remains borrowed.
        unsafe { self.slot.pool.device().end_command_buffer(self.slot.buffer) }.describe_err("Failed to end compute recording")?;
        Ok(ComputePayload {
            slot: self.slot.clone(),
            _resources: self.resources,
        })
    }
}

/// A recorded one-shot compute pass for the pre-scene portion of a frame.
#[must_use = "submit this pass with a frame to execute it"]
pub struct ComputePayload {
    slot: Arc<CommandSlot>,
    _resources: Vec<Arc<dyn Send + Sync>>,
}

impl ComputePayload {
    pub(super) fn device(&self) -> &Arc<VulkanDevice> {
        self.slot.pool.device()
    }

    /// The primary must be recording outside rendering and all passes must be on its device.
    pub(super) unsafe fn execute_passes(device: &VulkanDevice, primary: vk::CommandBuffer, passes: &[Self]) {
        if passes.is_empty() {
            return;
        }
        let access = vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE;
        let stages = vk::PipelineStageFlags2::ALL_COMMANDS;
        let memory = vk::MemoryBarrier2::default()
            .src_stage_mask(stages)
            .dst_stage_mask(stages)
            .src_access_mask(vk::AccessFlags2::MEMORY_WRITE)
            .dst_access_mask(access);
        // The barriers cover prior queue work, boundaries between passes, and later scene reads.
        // The recording API leaves image layout transitions to the caller.
        let barrier = || unsafe { device.cmd_pipeline_barrier2(primary, &vk::DependencyInfo::default().memory_barriers(&[memory])) };
        barrier();
        for pass in passes {
            // SAFETY: The payload owns an executable, one-shot secondary for this device.
            unsafe { device.cmd_execute_commands(primary, slice::from_ref(&pass.slot.buffer)) };
            barrier();
        }
    }
}
