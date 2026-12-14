//! Completion points on the graphics queue, shared by frames and transfers.
use super::*;
use std::collections::VecDeque;
use std::time::Duration;

/// A submitted point on one device's graphics timeline. Clones identify the
/// same submission. Dropping the handle neither waits nor cancels work.
#[derive(Clone, Debug)]
pub struct GpuCompletion {
    device: Arc<VulkanDevice>,
    value: u64,
}

impl GpuCompletion {
    /// Values are comparable only on the same device and queue.
    pub fn value(&self) -> u64 {
        self.value
    }

    pub fn device(&self) -> &Arc<VulkanDevice> {
        &self.device
    }

    pub fn is_complete(&self) -> VulkanResult<bool> {
        Ok(self.device.completed_value()? >= self.value)
    }

    /// Returns false on timeout, including a zero-duration poll.
    pub fn wait_timeout(&self, timeout: Duration) -> VulkanResult<bool> {
        let nanos = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        match self.device.wait_value(self.value, nanos) {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }

    pub fn wait(&self) -> VulkanResult<()> {
        self.device
            .wait_value(self.value, u64::MAX)
            .describe_err("Failed to wait for GPU completion")
    }

    /// Wait in a later GPU submission at the first stage consuming the result.
    /// Image layout transitions remain the caller's responsibility.
    pub fn at(&self, stages: vk::PipelineStageFlags2) -> GpuDependency {
        GpuDependency {
            completion: self.clone(),
            stages,
        }
    }

    // A failed host wait alone never permits freeing pending Vulkan resources.
    pub(crate) fn retire(&self) -> VulkanResult<()> {
        self.device.retire_value(self.value)
    }
}

/// A GPU-side wait. Submissions combine waits on the graphics timeline.
#[derive(Clone, Debug)]
pub struct GpuDependency {
    completion: GpuCompletion,
    stages: vk::PipelineStageFlags2,
}

impl GpuDependency {
    pub(crate) fn validate(&self, device: &VulkanDevice) -> VulkanResult<()> {
        use vk::PipelineStageFlags2 as S;
        if !std::ptr::eq(self.completion.device.as_ref(), device) {
            return Err(VkError::invalid_argument(
                "graphics submit",
                "dependency",
                "completion belongs to another device",
            ));
        }
        let supported = S::TOP_OF_PIPE
            | S::DRAW_INDIRECT
            | S::VERTEX_INPUT
            | S::VERTEX_SHADER
            | S::FRAGMENT_SHADER
            | S::EARLY_FRAGMENT_TESTS
            | S::LATE_FRAGMENT_TESTS
            | S::COLOR_ATTACHMENT_OUTPUT
            | S::COMPUTE_SHADER
            | S::TRANSFER
            | S::COPY
            | S::BLIT
            | S::CLEAR
            | S::RESOLVE
            | S::INDEX_INPUT
            | S::VERTEX_ATTRIBUTE_INPUT
            | S::PRE_RASTERIZATION_SHADERS
            | S::BOTTOM_OF_PIPE
            | S::ALL_GRAPHICS
            | S::ALL_COMMANDS;
        if self.stages.is_empty() || !supported.contains(self.stages) {
            return Err(VkError::invalid_argument(
                "graphics submit",
                "stages",
                "unsupported or empty destination stages",
            ));
        }
        Ok(())
    }

    pub(crate) fn merge(&mut self, other: &Self) {
        debug_assert!(Arc::ptr_eq(&self.completion.device, &other.completion.device));
        self.completion.value = self.completion.value.max(other.completion.value);
        self.stages |= other.stages;
    }
}

impl VulkanDevice {
    pub(crate) fn completed_value(&self) -> VulkanResult<u64> {
        // SAFETY: This timeline is private and lives as long as the device.
        Ok(unsafe { self.get_semaphore_counter_value(self.graphics_timeline) }?)
    }

    fn wait_value(&self, value: u64, timeout: u64) -> ash::prelude::VkResult<()> {
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(slice::from_ref(&self.graphics_timeline))
            .values(slice::from_ref(&value));
        // SAFETY: Only successfully submitted values are exposed to callers.
        unsafe { self.wait_semaphores(&info, timeout) }
    }

    pub(super) fn retire_value(&self, value: u64) -> VulkanResult<()> {
        wait_for_transfer(self.wait_value(value, u64::MAX), || {
            // SAFETY: Same queue as the original submission, under its host lock.
            self.with_queues(|graphics, _| unsafe { self.queue_wait_idle(graphics) })
        })
        .describe_err("Device lost while retiring GPU resources")
    }

    /// Submit executable primary command buffers on the graphics queue.
    ///
    /// # Safety
    /// Command buffers must belong to this device and queue family and satisfy
    /// Vulkan submission and synchronization requirements. Retain their pools
    /// and all referenced objects through completion, even if the handle is dropped.
    pub unsafe fn submit_graphics(
        self: &Arc<Self>, commands: &[vk::CommandBuffer], waits: &[GpuDependency],
    ) -> VulkanResult<GpuCompletion> {
        let mut dependency: Option<GpuDependency> = None;
        for wait in waits {
            wait.validate(self)?;
            match &mut dependency {
                Some(merged) => merged.merge(wait),
                None => dependency = Some(wait.clone()),
            }
        }
        // SAFETY: Caller supplies valid commands. No WSI semaphores are used.
        unsafe { self.submit_graphics_inner(commands, dependency.as_ref(), None) }
    }

    /// # Safety
    /// As for submit_graphics. The optional binary semaphore pair must be
    /// the live acquire and presentation semaphores for the current image.
    pub(crate) unsafe fn submit_graphics_inner(
        self: &Arc<Self>, commands: &[vk::CommandBuffer], wait: Option<&GpuDependency>, wsi: Option<(vk::Semaphore, vk::Semaphore)>,
    ) -> VulkanResult<GpuCompletion> {
        let command = |&buffer| vk::CommandBufferSubmitInfo::default().command_buffer(buffer);
        // Keep single-buffer uploads and frames allocation-free.
        let single;
        let multiple;
        let buffers: &[_] = match commands {
            [] => &[],
            [buffer] => {
                single = command(buffer);
                slice::from_ref(&single)
            }
            _ => {
                multiple = commands.iter().map(command).collect::<Vec<_>>();
                &multiple
            }
        };
        let mut waits = [vk::SemaphoreSubmitInfo::default(); 2];
        let mut n = 0;
        // Retirement and presentation must cover the entire submission.
        let signal = vk::SemaphoreSubmitInfo::default().stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS);
        let mut signals = [signal; 2];
        if let Some((acquire, present)) = wsi {
            waits[n] = waits[n]
                .semaphore(acquire)
                .stage_mask(vk::PipelineStageFlags2::COLOR_ATTACHMENT_OUTPUT);
            n += 1;
            signals[1] = signal.semaphore(present);
        }
        if let Some(wait) = wait {
            wait.validate(self)?;
            waits[n] = waits[n]
                .semaphore(self.graphics_timeline)
                .value(wait.completion.value)
                .stage_mask(wait.stages);
            n += 1;
        }
        let m = 1 + usize::from(wsi.is_some());
        // Assign and publish in actual queue order, including across threads.
        let mut queues = self.queues.lock().unwrap_or_else(std::sync::PoisonError::into_inner);
        let value = queues
            .submitted
            .checked_add(1)
            .ok_or(VkError::internal("graphics submit", "timeline exhausted"))?;
        signals[0] = signal.semaphore(self.graphics_timeline).value(value);
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(buffers)
            .wait_semaphore_infos(&waits[..n])
            .signal_semaphore_infos(&signals[..m]);
        // SAFETY: The queue is locked, wait values were previously submitted,
        // and the signal strictly increases. The caller owns command lifetimes.
        unsafe { self.queue_submit2(queues.graphics, &[submit], vk::Fence::null()) }.describe_err("Failed to submit graphics commands")?;
        queues.submitted = value;
        Ok(GpuCompletion {
            device: self.clone(),
            value,
        })
    }
}

/// Retains resources independently of the caller's completion handle.
/// Collect regularly from the owning thread. Shutdown drains outstanding work.
pub struct GpuRetirementQueue<T> {
    pending: VecDeque<(GpuCompletion, T)>,
}

impl<T> Default for GpuRetirementQueue<T> {
    fn default() -> Self {
        Self { pending: VecDeque::new() }
    }
}

impl<T> GpuRetirementQueue<T> {
    /// Add the last use of a resource. Register in submission order for prompt reclamation.
    pub fn retain_until(&mut self, completion: &GpuCompletion, resource: T) {
        self.pending.push_back((completion.clone(), resource));
    }

    /// Retire the completed prefix, in insertion order.
    pub fn collect(&mut self) -> VulkanResult<usize> {
        let mut count = 0;
        while let Some((completion, _)) = self.pending.front() {
            if !completion.is_complete()? {
                break;
            }
            self.pending.pop_front();
            count += 1;
        }
        Ok(count)
    }
}

impl<T> Drop for GpuRetirementQueue<T> {
    fn drop(&mut self) {
        for (completion, _) in &self.pending {
            let _ = completion.retire();
        }
    }
}

#[cfg(all(test, feature = "winit", any(target_os = "windows", target_os = "linux")))]
mod tests;
