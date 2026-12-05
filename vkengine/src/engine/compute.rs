use super::{CmdBufferRing, CommandSlot, VulkanEngine};
use crate::types::ErrorDescription;
use crate::{ComputePipelineBuilder, Pipeline, Texture, VkError, VulkanDevice, VulkanResult};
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
    slot: &'ring mut Arc<CommandSlot>,
    pipeline_bound: bool,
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
        Ok(Self {
            slot,
            pipeline_bound: false,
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
        if !Arc::ptr_eq(self.slot.pool.device(), pipeline.handle().device()) {
            return Err(VkError::InvalidArgument("compute pipeline belongs to another device"));
        }
        if pipeline.bind_point != vk::PipelineBindPoint::COMPUTE {
            return Err(VkError::InvalidArgument("compute passes require a compute pipeline"));
        }
        self.keep_alive(pipeline.clone());
        // SAFETY: The guard owns the active compute recording. The pipeline has the correct
        // device and bind point, and the payload will retain it and its layout.
        unsafe { pipeline.handle().cmd_bind(self.slot.buffer, vk::PipelineBindPoint::COMPUTE) };
        self.pipeline_bound = true;
        Ok(())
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
        if !self.pipeline_bound {
            return Err(VkError::InvalidArgument("bind a compute pipeline before dispatch"));
        }
        let device = self.slot.pool.device();
        if groups
            .iter()
            .zip(device.dev_info().max_compute_work_group_count)
            .any(|(&count, limit)| count > limit)
        {
            return Err(VkError::InvalidArgument("compute dispatch exceeds the workgroup count limit"));
        }
        let [x, y, z] = groups;
        // SAFETY: This is an exclusive compute recording outside rendering, group counts are
        // within device limits, and the caller provides valid shader resources and synchronization.
        unsafe { device.cmd_dispatch(self.slot.buffer, x, y, z) };
        Ok(())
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
        let access = vk::AccessFlags::MEMORY_READ | vk::AccessFlags::MEMORY_WRITE;
        let memory = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::MEMORY_WRITE)
            .dst_access_mask(access);
        let stages = vk::PipelineStageFlags::ALL_COMMANDS;
        // The barriers cover prior queue work, boundaries between passes, and later scene reads.
        // The recording API leaves image layout transitions to the caller.
        let barrier = || unsafe { device.cmd_pipeline_barrier(primary, stages, stages, vk::DependencyFlags::empty(), &[memory], &[], &[]) };
        barrier();
        for pass in passes {
            // SAFETY: The payload owns an executable, one-shot secondary for this device.
            unsafe { device.cmd_execute_commands(primary, slice::from_ref(&pass.slot.buffer)) };
            barrier();
        }
    }
}
