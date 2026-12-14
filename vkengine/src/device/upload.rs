//! Texture upload recordings. A batch owns the temporary buffers and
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
    compute: Option<vk::CommandBuffer>,
    transfer: Option<vk::CommandBuffer>,
    transfer_used: bool,
    compute_used: bool,
    graphics_used: bool,
    acquires: Vec<vk::ImageMemoryBarrier2<'static>>,
    // Exclusive buffers stay with their first queue family across ring wraps.
    staging: Vec<(GpuQueue, VkBuffer)>,
    used: usize,
    pooled: bool,
    reused: usize,
    pub(super) views: Vec<VkOwned<vk::ImageView>>,
}

impl TextureBatch {
    pub(super) fn new(cmd: vk::CommandBuffer) -> Self {
        Self {
            cmd,
            compute: None,
            transfer: None,
            transfer_used: false,
            compute_used: false,
            graphics_used: false,
            acquires: Vec::new(),
            staging: Vec::new(),
            used: 0,
            pooled: false,
            reused: 0,
            views: Vec::new(),
        }
    }

    pub(super) fn compute_queue(&self) -> GpuQueue {
        if self.compute.is_some() {
            GpuQueue::Compute
        } else {
            GpuQueue::Graphics
        }
    }

    pub(super) fn copy_queue(&self, compute_mips: bool) -> GpuQueue {
        if self.transfer.is_some() {
            GpuQueue::Transfer
        } else if compute_mips {
            // Compute queues also support copies. Avoid graphics -> compute -> graphics.
            self.compute_queue()
        } else {
            GpuQueue::Graphics
        }
    }

    pub(super) fn command(&self, queue: GpuQueue) -> vk::CommandBuffer {
        match queue {
            GpuQueue::Graphics => self.cmd,
            GpuQueue::Compute => self.compute.expect("dedicated compute recording"),
            GpuQueue::Transfer => self.transfer.expect("dedicated transfer recording"),
        }
    }

    /// # Safety
    /// Both command buffers must be recording. Submit the release before the
    /// acquire with an ALL_COMMANDS semaphore dependency between the queues.
    unsafe fn handoff(
        &mut self, image: &VkImage, range: vk::ImageSubresourceRange, from: GpuQueue, to: GpuQueue, src: ImageState, dst: ImageState,
    ) {
        let device = image.device();
        let src_family = device.queue_family(from);
        let dst_family = device.queue_family(to);
        debug_assert_ne!(src_family, dst_family);
        let barrier = src
            .barrier_to(dst, image.handle(), range)
            .src_queue_family_index(src_family)
            .dst_queue_family_index(dst_family);
        // Identical ranges, layouts and family indices on both sides. The
        // semaphore carries the dependency between the two active scopes.
        let release = barrier
            .dst_stage_mask(vk::PipelineStageFlags2::NONE)
            .dst_access_mask(vk::AccessFlags2::NONE);
        let acquire = barrier
            .src_stage_mask(vk::PipelineStageFlags2::NONE)
            .src_access_mask(vk::AccessFlags2::NONE);
        unsafe {
            device.cmd_pipeline_barrier2(self.command(from), &vk::DependencyInfo::default().image_memory_barriers(&[release]));
            // Only defer the final transition for a fully prepared image. A
            // graphics-side blit or dispatch needs its base level immediately.
            if to == GpuQueue::Graphics && dst == ImageState::SAMPLED && range.level_count == image.props().mip_levels {
                self.acquires.push(acquire);
            } else {
                device.cmd_pipeline_barrier2(self.command(to), &vk::DependencyInfo::default().image_memory_barriers(&[acquire]));
            }
        }
        self.transfer_used |= from == GpuQueue::Transfer;
        self.compute_used |= from == GpuQueue::Compute;
    }

    /// # Safety
    /// The producer wrote level zero of this new image in base. Remaining
    /// levels are undefined. Retain image and batch through the graphics join.
    pub(super) unsafe fn finish(&mut self, image: &VkImage, producer: GpuQueue, mut base: ImageState, mips: Option<mipmap::MipChain<'_>>) {
        let range = image.props().subresource_range();
        let levels = image.props().mip_levels;
        let consumer = if mips.is_some() { self.compute_queue() } else { GpuQueue::Graphics };
        self.graphics_used |= producer == GpuQueue::Graphics || (levels > 1 && consumer == GpuQueue::Graphics);
        unsafe {
            if producer != consumer {
                let target = if levels > 1 && mips.is_none() {
                    ImageState::BLIT_SRC
                } else {
                    ImageState::SAMPLED
                };
                self.handoff(image, range.level_count(1), producer, consumer, base, target);
                base = target;
            }
            if let Some(chain) = mips {
                chain.record(image, self, base);
                if consumer != GpuQueue::Graphics {
                    // The base may have been copied or expanded, and subsequent
                    // levels were written and sampled by compute dispatches.
                    let prior = ImageState {
                        access: vk::AccessFlags2::MEMORY_READ | vk::AccessFlags2::MEMORY_WRITE,
                        ..ImageState::SAMPLED
                    };
                    self.handoff(image, range, consumer, GpuQueue::Graphics, prior, ImageState::SAMPLED);
                }
            } else if levels > 1 {
                let rest = range.base_mip_level(1).level_count(levels - 1);
                image
                    .device()
                    .transition_image_layout(self.cmd, image.handle(), rest, ImageState::UNDEFINED, ImageState::BLIT_DST);
                image.cmd_generate_mipmaps(self.cmd, base);
            } else if producer == consumer {
                image.cmd_transition_layout(self.cmd, base, ImageState::SAMPLED);
            }
        }
    }

    // Separate buffers keep descriptor and copy offsets naturally aligned.
    pub(super) fn stage(&mut self, device: &Arc<VulkanDevice>, queue: GpuQueue, size: u64) -> VulkanResult<&mut VkBuffer> {
        let usage = vk::BufferUsageFlags::TRANSFER_SRC | vk::BufferUsageFlags::STORAGE_BUFFER;
        let index = self.used;
        if let Some((offset, _)) = self.staging[index..]
            .iter()
            .enumerate()
            .filter(|(_, (owner, buffer))| *owner == queue && buffer.size() >= size)
            .min_by_key(|(_, (_, buffer))| buffer.size())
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
            self.staging.push((queue, device.allocate_cpu_buffer(capacity, usage)?));
            let last = self.staging.len() - 1;
            self.staging.swap(index, last);
        }
        self.used += 1;
        Ok(&mut self.staging[index].1)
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
        pools: Vec<VkOwned<vk::CommandPool>>,
        acquires: Vec<vk::ImageMemoryBarrier2<'static>>,
        last: Option<GpuCompletion>,
        slots: Vec<Slot>,
        free: Vec<(GpuQueue, VkBuffer)>,
        submitted: u64,
    }

    impl UploadRing {
        pub(crate) fn new(device: &Arc<VulkanDevice>) -> VulkanResult<Self> {
            let mut pools = Vec::new();
            let mut allocate = |role| -> VulkanResult<Vec<vk::CommandBuffer>> {
                let info = vk::CommandPoolCreateInfo::default()
                    .queue_family_index(device.queue_family(role))
                    .flags(vk::CommandPoolCreateFlags::RESET_COMMAND_BUFFER | vk::CommandPoolCreateFlags::TRANSIENT);
                // SAFETY: Each pool is private to this ring and used only on its family.
                let pool = unsafe { info.create_owned(device) }?;
                let buffers = unsafe { pool.allocate_buffers(vk::CommandBufferLevel::PRIMARY, QUEUE_DEPTH as u32) }?;
                pools.push(pool);
                Ok(buffers)
            };
            let mut slots: Vec<_> = allocate(GpuQueue::Graphics)?
                .into_iter()
                .map(|cmd| Slot {
                    batch: TextureBatch::new(cmd),
                    completion: None,
                })
                .collect();
            for role in [GpuQueue::Transfer, GpuQueue::Compute] {
                if device.queue_family(role) == device.queue_family(GpuQueue::Graphics) {
                    continue;
                }
                for (slot, cmd) in slots.iter_mut().zip(allocate(role)?) {
                    match role {
                        GpuQueue::Transfer => slot.batch.transfer = Some(cmd),
                        GpuQueue::Compute => slot.batch.compute = Some(cmd),
                        GpuQueue::Graphics => unreachable!(),
                    }
                }
            }
            Ok(Self {
                pools,
                acquires: Vec::new(),
                last: None,
                slots,
                free: Vec::new(),
                submitted: 0,
            })
        }

        /// Publish worker-owned textures once, immediately before graphics can
        /// use them. The upload cache retains the images even after slot reuse.
        pub(crate) fn acquire_for_graphics(&mut self) -> VulkanResult<()> {
            if self.acquires.is_empty() {
                return Ok(());
            }
            let pool = &self.pools[0];
            let device = pool.device();
            let wait = self
                .last
                .as_ref()
                .expect("submitted releases")
                .at(vk::PipelineStageFlags2::ALL_COMMANDS);
            let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: A fresh primary from the private graphics pool. Every
            // release is covered by last and the pool lives through retirement.
            unsafe {
                let cmd = pool.allocate_buffers(vk::CommandBufferLevel::PRIMARY, 1)?[0];
                device.begin_command_buffer(cmd, &begin)?;
                device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().image_memory_barriers(&self.acquires));
                device.end_command_buffer(cmd)?;
                self.last = Some(device.submit_graphics(&[cmd], &[wait])?);
            }
            tracing::debug!(images = self.acquires.len(), "Submitted graphics texture acquires");
            self.acquires.clear();
            Ok(())
        }

        pub(crate) fn last_completion(&self) -> Option<&GpuCompletion> {
            self.last.as_ref()
        }

        pub(crate) fn poll(&mut self) -> VulkanResult<bool> {
            let mut idle = true;
            for slot in &mut self.slots {
                if let Some(point) = &slot.completion {
                    if !point.is_complete()? {
                        idle = false;
                        continue;
                    }
                    slot.completion = None;
                    slot.batch.views.clear();
                    self.free.append(&mut slot.batch.staging);
                }
            }
            Ok(idle && self.last.as_ref().map_or(Ok(true), GpuCompletion::is_complete)?)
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
        /// Retain destination images until ring drop or completion of
        /// acquire_for_graphics. Call that method before any graphics use.
        pub(crate) unsafe fn record(&mut self, record: impl FnOnce(&mut TextureBatch) -> VulkanResult<()>) -> VulkanResult<bool> {
            let index = self.submitted as usize % QUEUE_DEPTH;
            if self.slots[index].completion.is_some() && !self.available()? {
                return Ok(false);
            }
            let slot = &mut self.slots[index];
            let device = self.pools[0].device();
            let batch = &mut slot.batch;
            batch.pooled = true;
            batch.used = 0;
            batch.reused = 0;
            batch.staging.append(&mut self.free);
            batch.transfer_used = false;
            batch.compute_used = false;
            batch.graphics_used = false;
            batch.acquires.clear();
            let commands = [batch.transfer, batch.compute, Some(batch.cmd)];
            let begin = vk::CommandBufferBeginInfo::default().flags(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT);
            // SAFETY: The timeline retired the previous submission and &mut self
            // excludes other host access. Begin implicitly resets the command buffer.
            for cmd in commands.into_iter().flatten() {
                unsafe { device.begin_command_buffer(cmd, &begin) }?;
            }
            record(batch)?;
            self.free.extend(batch.staging.drain(batch.used..));
            for cmd in commands.into_iter().flatten() {
                unsafe { device.end_command_buffer(cmd) }?;
            }
            if batch.used == 0 {
                return Ok(true);
            }
            let next = self.submitted + 1;
            // SAFETY: The private pool and temporary resources live until the
            // returned point retires. Callers retain all destination images.
            let completion = unsafe { batch.submit(device, self.last.as_ref()) }?;
            self.acquires.append(&mut batch.acquires);
            slot.completion = Some(completion.clone());
            self.last = Some(completion);
            self.submitted = next;
            tracing::debug!(
                batch = next,
                images = batch.used,
                reused = batch.reused,
                transfer = batch.transfer_used,
                compute = batch.compute_used,
                graphics = batch.graphics_used,
                "Submitted texture batch"
            );
            Ok(true)
        }
    }

    impl TextureBatch {
        /// # Safety
        /// All command buffers must be executable and retained with their
        /// resources through the returned completion.
        unsafe fn submit(&self, device: &Arc<VulkanDevice>, previous: Option<&GpuCompletion>) -> VulkanResult<GpuCompletion> {
            // A batch finishes on its last active queue. Only that queue must
            // join the previous batch, so transfer can overlap earlier compute.
            let mut point: Option<GpuCompletion> = None;
            let last = if self.graphics_used {
                GpuQueue::Graphics
            } else if self.compute_used {
                GpuQueue::Compute
            } else {
                GpuQueue::Transfer
            };
            for (role, used) in [
                (GpuQueue::Transfer, self.transfer_used),
                (GpuQueue::Compute, self.compute_used),
                (GpuQueue::Graphics, self.graphics_used),
            ] {
                if !used {
                    continue;
                }
                let stages = vk::PipelineStageFlags2::ALL_COMMANDS;
                let mut waits = Vec::new();
                if let Some(worker) = &point {
                    waits.push(worker.at(stages));
                }
                if role == last
                    && let Some(prior) = previous
                    && prior.queue_family() != device.queue_family(role)
                {
                    waits.push(prior.at(stages));
                }
                match unsafe { device.submit(role, &[self.command(role)], &waits) } {
                    Ok(done) => point = Some(done),
                    Err(error) => {
                        // A partial submission still owns staging, views and
                        // destination images until its last worker retires.
                        if let Some(worker) = point {
                            worker.retire()?;
                        }
                        return Err(error);
                    }
                }
            }
            Ok(point.expect("non-empty upload batch"))
        }
    }

    impl Drop for UploadRing {
        fn drop(&mut self) {
            // The last batch joins earlier batches, including across queues.
            if let Some(last) = &self.last {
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
