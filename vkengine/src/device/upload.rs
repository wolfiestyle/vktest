//! Graphics-queue upload recordings. A batch owns the temporary buffers and
//! image views referenced by its commands through the timeline signal.
use super::*;

// Store dispatch handles instead of VkOwned: a strong Arc back to the device would
// keep the device (and its cache) alive forever.
pub(super) struct UploadPipeline {
    device: Box<ash::Device>,
    set: vk::DescriptorSetLayout,
    pub(super) layout: vk::PipelineLayout,
    pub(super) pipeline: vk::Pipeline,
}

impl Drop for UploadPipeline {
    fn drop(&mut self) {
        // SAFETY: VulkanDevice clears this private cache before destroying the device.
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_set_layout(self.set, None);
        }
    }
}

impl UploadPipeline {
    pub(super) fn new(device: &ash::Device, code: &[u32], source: vk::DescriptorType) -> VulkanResult<Self> {
        let binding = |binding, ty| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [binding(0, source), binding(1, vk::DescriptorType::STORAGE_IMAGE)];
        let set_info = vk::DescriptorSetLayoutCreateInfo::default()
            .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
            .bindings(&bindings);
        // SAFETY: Both bindings match every shader variant. All creation inputs and
        // temporary handles remain live until the consuming create call returns.
        unsafe {
            let set = guard_device_handle(device, set_info.create(device)?);
            let info = vk::PipelineLayoutCreateInfo::default().set_layouts(slice::from_ref(&*set));
            let layout = guard_device_handle(device, info.create(device)?);
            let module = guard_device_handle(device, vk::ShaderModuleCreateInfo::default().code(code).create(device)?);
            let stage = vk::PipelineShaderStageCreateInfo::default()
                .stage(vk::ShaderStageFlags::COMPUTE)
                .module(*module)
                .name(c"main");
            let info = vk::ComputePipelineCreateInfo::default().layout(*layout).stage(stage);
            let pipelines = device
                .create_compute_pipelines(vk::PipelineCache::null(), &[info], None)
                .map_err(|(partial, err)| {
                    for handle in partial {
                        device.destroy_pipeline(handle, None);
                    }
                    err
                })
                .describe_err("Failed to create upload compute pipeline")?;
            Ok(Self {
                device: Box::new(device.clone()),
                set: set.take(),
                layout: layout.take(),
                pipeline: pipelines[0],
            })
        }
    }
}

pub(crate) struct TextureBatch {
    pub(super) cmd: vk::CommandBuffer,
    staging: Vec<VkBuffer>,
    used: usize,
    pooled: bool,
    reused: usize,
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
            // All slots are submitted to the graphics timeline.
            let device = self.pool.device();
            let completed = device.completed_value(device.queue_family(GpuQueue::Graphics))?;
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

#[cfg(all(test, feature = "image", feature = "winit", any(target_os = "windows", target_os = "linux")))]
pub(super) fn readback(image: &VkImage) -> VulkanResult<Vec<u8>> {
    let device = image.device();
    let params = image.props();
    let mut len = 0;
    let mut regions = Vec::new();
    for mip in 0..params.mip_levels {
        let width = (params.width >> mip).max(1);
        let height = (params.height >> mip).max(1);
        regions.push(
            vk::BufferImageCopy::default()
                .buffer_offset(len as u64)
                .image_extent(vk::Extent3D { width, height, depth: 1 })
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(mip)
                        .layer_count(1),
                ),
        );
        len += width as usize * height as usize * FormatInfo::try_from(params.format)?.size;
    }
    let mut output = device.allocate_cpu_buffer(len as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    assert!(output.memory.memory_properties().contains(vk::MemoryPropertyFlags::HOST_COHERENT));
    let commands = device.begin_one_time_commands()?;
    let cmd = commands.buffer();
    // SAFETY: Freshly uploaded textures have no other users. All levels are
    // shader-readable and each region writes a disjoint part of the buffer.
    unsafe {
        device.transition_image_layout(
            cmd,
            **image,
            params.subresource_range(),
            ImageState {
                access: vk::AccessFlags2::MEMORY_WRITE,
                ..ImageState::SAMPLED
            },
            ImageState::COPY_SRC,
        );
        device.cmd_copy_image_to_buffer(cmd, **image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, *output, &regions);
        let barrier = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::TRANSFER)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags2::HOST_READ);
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&[barrier]));
    }
    commands.submit_and_wait()?;
    let mut bytes = vec![0; len];
    // SAFETY: Host-coherent memory, synchronized above and written in full.
    unsafe { output.map()?.read_bytes(&mut bytes, 0) };
    Ok(bytes)
}
