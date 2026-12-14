//! Graphics-queue upload recordings. A batch owns the temporary buffers and
//! integer views referenced by its commands through the timeline signal.
use super::*;

pub(crate) struct TextureBatch {
    pub(super) cmd: vk::CommandBuffer,
    staging: Vec<VkBuffer>,
    used: usize,
    pooled: bool,
    reused: usize,
    #[cfg(feature = "image")]
    pub(super) views: Vec<VkOwned<vk::ImageView>>,
}

impl TextureBatch {
    pub(super) fn new(cmd: vk::CommandBuffer) -> Self {
        Self {
            cmd,
            staging: Vec::new(),
            used: 0,
            pooled: false,
            reused: 0,
            #[cfg(feature = "image")]
            views: Vec::new(),
        }
    }

    // Separate buffers keep descriptor and copy offsets naturally aligned.
    pub(super) fn stage(&mut self, device: &Arc<VulkanDevice>, size: u64) -> VulkanResult<&mut VkBuffer> {
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER;
        let index = self.used;
        if let Some((offset, _)) = self.staging[index..]
            .iter()
            .enumerate()
            .filter(|(_, buffer)| buffer.size() >= size)
            .min_by_key(|(_, buffer)| buffer.size())
        {
            self.staging.swap(index, index + offset);
            self.reused += 1;
        } else {
            // Release an undersized buffer first so the allocator can reuse its memory.
            if index < self.staging.len() {
                self.staging.swap_remove(index);
            }
            // Round pooled allocations up within a bounded range so a buffer
            // used for RGB can also hold RGBA at the same resolution.
            let capacity = if self.pooled && size <= 64 * 1024 * 1024 {
                size.next_power_of_two()
            } else {
                size
            };
            self.staging.push(device.allocate_cpu_buffer(capacity, usage)?);
            let last = self.staging.len() - 1;
            self.staging.swap(index, last);
        }
        self.used += 1;
        Ok(&mut self.staging[index])
    }
}

#[cfg(feature = "gltf")]
pub(crate) use ring::UploadRing;

#[cfg(feature = "gltf")]
mod ring {
    use super::*;
    use crate::engine::QUEUE_DEPTH;

    struct Slot {
        batch: TextureBatch,
        signal: u64,
    }

    pub(crate) struct UploadRing {
        _pool: VkOwned<vk::CommandPool>,
        timeline: TimelineSemaphore,
        slots: Vec<Slot>,
        free: Vec<VkBuffer>,
        submitted: u64,
        completed: u64,
    }

    impl UploadRing {
        pub(crate) fn new(device: &Arc<VulkanDevice>) -> VulkanResult<Self> {
            let info = vk::CommandPoolCreateInfo::default()
                .queue_family_index(device.dev_info().graphics_idx)
                .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER | vk::CommandPoolCreateFlags::TRANSIENT);
            // SAFETY: The pool is private to the ring and belongs to the graphics queue family.
            let pool = unsafe { info.create_owned(device) }?;
            let buffers = unsafe { pool.allocate_buffers(vk::CommandBufferLevel::PRIMARY, QUEUE_DEPTH as u32) }?;
            let slots = buffers
                .into_iter()
                .map(|cmd| Slot {
                    batch: TextureBatch::new(cmd),
                    signal: 0,
                })
                .collect();
            Ok(Self {
                _pool: pool,
                timeline: device.make_timeline_semaphore()?,
                slots,
                free: Vec::new(),
                submitted: 0,
                completed: 0,
            })
        }

        pub(crate) fn poll(&mut self) -> VulkanResult<bool> {
            if self.completed != self.submitted {
                // SAFETY: This semaphore is live, timeline-typed and signaled only by this ring.
                self.completed = unsafe { self.timeline.device().get_semaphore_counter_value(self.timeline.handle()) }?;
                for slot in &mut self.slots {
                    if slot.signal <= self.completed {
                        slot.batch.views.clear();
                        self.free.append(&mut slot.batch.staging);
                    }
                }
            }
            Ok(self.completed == self.submitted)
        }

        pub(crate) fn available(&mut self) -> VulkanResult<bool> {
            self.poll()?;
            Ok(self.slots[self.submitted as usize % QUEUE_DEPTH].signal <= self.completed)
        }

        pub(crate) fn submissions(&self) -> u64 {
            self.submitted
        }

        /// Returns false without calling record when all slots are pending.
        /// # Safety
        /// The caller must retain the destination images until completion or ring drop.
        pub(crate) unsafe fn record(&mut self, record: impl FnOnce(&mut TextureBatch) -> VulkanResult<()>) -> VulkanResult<bool> {
            let index = self.submitted as usize % QUEUE_DEPTH;
            if self.slots[index].signal > self.completed && !self.available()? {
                return Ok(false);
            }
            let slot = &mut self.slots[index];
            let device = self.timeline.device();
            let batch = &mut slot.batch;
            batch.pooled = true;
            batch.used = 0;
            batch.reused = 0;
            batch.staging.append(&mut self.free);
            let cmd = batch.cmd;
            let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: The timeline retired the previous submission and &mut self
            // excludes other host access. Begin implicitly resets the command buffer.
            unsafe { device.begin_command_buffer(cmd, &begin) }?;
            record(batch)?;
            self.free.extend(batch.staging.drain(batch.used..));
            unsafe { device.end_command_buffer(cmd) }?;
            if batch.used == 0 {
                return Ok(true);
            }
            let next = self
                .submitted
                .checked_add(1)
                .ok_or(VkError::internal("texture upload", "timeline exhausted"))?;
            let values = [next];
            let signals = [self.timeline.handle()];
            let mut timeline = vk::TimelineSemaphoreSubmitInfo::default().signal_semaphore_values(&values);
            let submit = vk::SubmitInfo::default()
                .command_buffers(slice::from_ref(&cmd))
                .signal_semaphores(&signals)
                .push_next(&mut timeline);
            // SAFETY: The queue lock serializes submissions. No fallible work
            // intervenes between a successful submit and tracking its signal.
            device.with_queues(|graphics, _| unsafe { device.queue_submit(graphics, &[submit], vk::Fence::null()) })?;
            slot.signal = next;
            self.submitted = next;
            tracing::debug!(batch = next, images = batch.used, reused = batch.reused, "Submitted texture batch");
            Ok(true)
        }
    }

    impl Drop for UploadRing {
        fn drop(&mut self) {
            if self.completed == self.submitted {
                return;
            }
            // Cancellation and synchronous consumers must also retire pending commands.
            let device = self.timeline.device();
            let handles = [self.timeline.handle()];
            let values = [self.submitted];
            let info = vk::SemaphoreWaitInfo::default().semaphores(&handles).values(&values);
            // SAFETY: All signals were submitted to this queue. As with one-time
            // transfers, never release pending resources on an inconclusive wait.
            let wait = unsafe { device.wait_semaphores(&info, u64::MAX) };
            let _ = wait_for_transfer(wait, || {
                device.with_queues(|graphics, _| unsafe { device.queue_wait_idle(graphics) })
            });
        }
    }
}
