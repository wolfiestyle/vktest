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
        completion: Option<GpuCompletion>,
    }

    pub(crate) struct UploadRing {
        pool: VkOwned<vk::CommandPool>,
        last: Option<GpuCompletion>,
        slots: Vec<Slot>,
        free: Vec<VkBuffer>,
        submitted: u64,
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
                    completion: None,
                })
                .collect();
            Ok(Self {
                pool: pool,
                last: None,
                slots,
                free: Vec::new(),
                submitted: 0,
            })
        }

        pub(crate) fn last_completion(&self) -> Option<&GpuCompletion> {
            self.last.as_ref()
        }

        pub(crate) fn poll(&mut self) -> VulkanResult<bool> {
            if self.slots.iter().all(|slot| slot.completion.is_none()) {
                return Ok(true);
            }
            let completed = self.pool.device().completed_value()?;
            let mut idle = true;
            for slot in &mut self.slots {
                if let Some(point) = &slot.completion {
                    if point.value() > completed {
                        idle = false;
                        continue;
                    }
                    slot.completion = None;
                    slot.batch.views.clear();
                    self.free.append(&mut slot.batch.staging);
                }
            }
            Ok(idle)
        }

        pub(crate) fn available(&mut self) -> VulkanResult<bool> {
            self.poll()?;
            Ok(self.slots[self.submitted as usize % QUEUE_DEPTH].completion.is_none())
        }

        pub(crate) fn submissions(&self) -> u64 {
            self.submitted
        }

        /// Returns false without calling record when all slots are pending.
        /// # Safety
        /// The caller must retain the destination images until completion or ring drop.
        pub(crate) unsafe fn record(&mut self, record: impl FnOnce(&mut TextureBatch) -> VulkanResult<()>) -> VulkanResult<bool> {
            let index = self.submitted as usize % QUEUE_DEPTH;
            if self.slots[index].completion.is_some() && !self.available()? {
                return Ok(false);
            }
            let slot = &mut self.slots[index];
            let device = self.pool.device();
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
            let next = self.submitted + 1;
            // SAFETY: The private pool and temporary resources live until the
            // returned point retires. Callers retain all destination images.
            let completion = unsafe { device.submit_graphics(&[cmd], &[]) }?;
            slot.completion = Some(completion.clone());
            self.last = Some(completion);
            self.submitted = next;
            tracing::debug!(batch = next, images = batch.used, reused = batch.reused, "Submitted texture batch");
            Ok(true)
        }
    }

    impl Drop for UploadRing {
        fn drop(&mut self) {
            // All slots use the same queue. Its last signal covers earlier batches.
            if self.slots.iter().any(|slot| slot.completion.is_some())
                && let Some(last) = &self.last
            {
                let _ = last.retire();
            }
        }
    }
}
