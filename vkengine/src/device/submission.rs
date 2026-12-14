//! Device-local completion timelines and cross-queue dependencies.
use super::*;
use std::collections::VecDeque;
use std::time::Duration;

/// Submission role. Dedicated worker families are preferred. A role without
/// a dedicated family uses the graphics queue and its completion timeline.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum GpuQueue {
    Graphics,
    Compute,
    Transfer,
}

/// A submitted point on one device's queue timeline. Clones identify the
/// same submission. Dropping the handle neither waits nor cancels work.
#[derive(Clone, Debug)]
pub struct GpuCompletion {
    device: Arc<VulkanDevice>,
    family: u32,
    value: u64,
}

impl GpuCompletion {
    /// Actual queue family, including graphics fallback. Each family uses queue zero.
    pub fn queue_family(&self) -> u32 {
        self.family
    }

    /// Values are comparable only on the same device and queue.
    pub fn value(&self) -> u64 {
        self.value
    }

    pub fn device(&self) -> &Arc<VulkanDevice> {
        &self.device
    }

    pub fn is_complete(&self) -> VulkanResult<bool> {
        Ok(self.device.completed_value(self.family)? >= self.value)
    }

    /// Returns false on timeout, including a zero-duration poll.
    pub fn wait_timeout(&self, timeout: Duration) -> VulkanResult<bool> {
        let nanos = u64::try_from(timeout.as_nanos()).unwrap_or(u64::MAX);
        match self.device.wait_value(self.family, self.value, nanos) {
            Ok(()) => Ok(true),
            Err(vk::Result::TIMEOUT) => Ok(false),
            Err(error) => Err(error.into()),
        }
    }

    pub fn wait(&self) -> VulkanResult<()> {
        self.device
            .wait_value(self.family, self.value, u64::MAX)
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
        self.device.retire_value(self.family, self.value)
    }
}

/// A GPU-side wait. Submissions combine waits only within the same timeline.
#[derive(Clone, Debug)]
pub struct GpuDependency {
    completion: GpuCompletion,
    stages: vk::PipelineStageFlags2,
}

impl GpuDependency {
    fn validate(&self, device: &VulkanDevice, family: u32) -> VulkanResult<()> {
        use vk::PipelineStageFlags2 as S;
        if !std::ptr::eq(self.completion.device.as_ref(), device) {
            return Err(VkError::invalid_argument(
                "queue submit",
                "dependency",
                "completion belongs to another device",
            ));
        }
        let mut supported = S::TOP_OF_PIPE | S::BOTTOM_OF_PIPE | S::ALL_COMMANDS | S::TRANSFER | S::COPY;
        if family == device.dev_info.graphics_idx || family == device.dev_info.compute_idx {
            supported |= S::COMPUTE_SHADER | S::DRAW_INDIRECT | S::CLEAR;
        }
        if family == device.dev_info.graphics_idx {
            supported |= S::VERTEX_INPUT
                | S::VERTEX_SHADER
                | S::FRAGMENT_SHADER
                | S::EARLY_FRAGMENT_TESTS
                | S::LATE_FRAGMENT_TESTS
                | S::COLOR_ATTACHMENT_OUTPUT
                | S::BLIT
                | S::RESOLVE
                | S::INDEX_INPUT
                | S::VERTEX_ATTRIBUTE_INPUT
                | S::PRE_RASTERIZATION_SHADERS
                | S::ALL_GRAPHICS;
        }
        if self.stages.is_empty() || !supported.contains(self.stages) {
            return Err(VkError::invalid_argument(
                "queue submit",
                "stages",
                "unsupported or empty destination stages",
            ));
        }
        Ok(())
    }

    pub(crate) fn add_frame_wait(self, device: &VulkanDevice, waits: &mut Vec<Self>) -> VulkanResult<()> {
        self.validate(device, device.dev_info.graphics_idx)?;
        if let Some(wait) = waits.iter_mut().find(|w| w.completion.family == self.completion.family) {
            wait.completion.value = wait.completion.value.max(self.completion.value);
            wait.stages |= self.stages;
        } else {
            waits.push(self);
        }
        Ok(())
    }
}

impl VulkanDevice {
    /// Use this family when creating command pools for the requested role.
    pub fn queue_family(&self, queue: GpuQueue) -> u32 {
        match queue {
            GpuQueue::Graphics => self.dev_info.graphics_idx,
            GpuQueue::Compute => self.dev_info.compute_idx,
            GpuQueue::Transfer => self.dev_info.transfer_idx,
        }
    }

    pub(super) fn completed_value(&self, family: u32) -> VulkanResult<u64> {
        // SAFETY: This timeline is private and lives as long as the device.
        Ok(unsafe { self.get_semaphore_counter_value(self.queue_state(family).timeline) }?)
    }

    fn wait_value(&self, family: u32, value: u64, timeout: u64) -> ash::prelude::VkResult<()> {
        let info = vk::SemaphoreWaitInfo::default()
            .semaphores(slice::from_ref(&self.queue_state(family).timeline))
            .values(slice::from_ref(&value));
        // SAFETY: Only successfully submitted values are exposed to callers.
        unsafe { self.wait_semaphores(&info, timeout) }
    }

    pub(super) fn retire_value(&self, family: u32, value: u64) -> VulkanResult<()> {
        wait_for_transfer(self.wait_value(family, value, u64::MAX), || {
            // SAFETY: Same queue as the original submission, under its host lock.
            let queue = self.queue_state(family);
            let _lock = queue.lock();
            unsafe { self.queue_wait_idle(queue.handle) }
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
        unsafe { self.submit(GpuQueue::Graphics, commands, waits) }
    }

    /// Submit primary command buffers and wait on any combination of this device's timelines.
    /// A wait establishes ordering and visibility, but does not transfer queue family ownership.
    ///
    /// # Safety
    /// Command buffers must be executable on this device and allocated for the resolved
    /// queue family. The caller must provide all required synchronization, including
    /// ownership transfers, and keep commands and resources alive through completion.
    pub unsafe fn submit(
        self: &Arc<Self>, queue: GpuQueue, commands: &[vk::CommandBuffer], waits: &[GpuDependency],
    ) -> VulkanResult<GpuCompletion> {
        unsafe { self.submit_inner(queue, commands, waits, None) }
    }

    /// # Safety
    /// As for submit. The optional binary pair is only valid on graphics and must
    /// be the live acquire and presentation semaphores for the current image.
    pub(crate) unsafe fn submit_inner(
        self: &Arc<Self>, role: GpuQueue, commands: &[vk::CommandBuffer], dependencies: &[GpuDependency],
        wsi: Option<(vk::Semaphore, vk::Semaphore)>,
    ) -> VulkanResult<GpuCompletion> {
        debug_assert!(wsi.is_none() || role == GpuQueue::Graphics);
        let family = self.queue_family(role);
        let queue = self.queue_state(family);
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
        // At most one timeline per submission role plus a binary acquire.
        let mut waits = [vk::SemaphoreSubmitInfo::default(); 4];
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
        for wait in dependencies {
            wait.validate(self, family)?;
            let timeline = self.queue_state(wait.completion.family).timeline;
            if let Some(existing) = waits[..n].iter_mut().find(|w| w.semaphore == timeline) {
                existing.value = existing.value.max(wait.completion.value);
                existing.stage_mask |= wait.stages;
            } else {
                waits[n] = waits[n].semaphore(timeline).value(wait.completion.value).stage_mask(wait.stages);
                n += 1;
            }
        }
        let m = 1 + usize::from(wsi.is_some());
        // Assign and publish in actual queue order, including across threads.
        let mut submitted = queue.lock();
        let value = submitted
            .checked_add(1)
            .ok_or(VkError::internal("queue submit", "timeline exhausted"))?;
        signals[0] = signal.semaphore(queue.timeline).value(value);
        let submit = vk::SubmitInfo2::default()
            .command_buffer_infos(buffers)
            .wait_semaphore_infos(&waits[..n])
            .signal_semaphore_infos(&signals[..m]);
        // SAFETY: The queue is locked, wait values were previously submitted,
        // and the signal strictly increases. The caller owns command lifetimes.
        unsafe { self.queue_submit2(queue.handle, &[submit], vk::Fence::null()) }.describe_err("Failed to submit queue commands")?;
        *submitted = value;
        Ok(GpuCompletion {
            device: self.clone(),
            family,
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
