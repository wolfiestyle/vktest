use super::*;
use inline_spirv::include_spirv;

// Store dispatch handles instead of VkOwned: a strong Arc back to the device would
// keep the device (and its cache) alive forever.
pub(super) struct ExpansionPipeline {
    device: Box<ash::Device>,
    set: vk::DescriptorSetLayout,
    layout: vk::PipelineLayout,
    pipeline: vk::Pipeline,
}

impl Drop for ExpansionPipeline {
    fn drop(&mut self) {
        // SAFETY: VulkanDevice clears this private cache before destroying the device.
        unsafe {
            self.device.destroy_pipeline(self.pipeline, None);
            self.device.destroy_pipeline_layout(self.layout, None);
            self.device.destroy_descriptor_set_layout(self.set, None);
        }
    }
}

impl ExpansionPipeline {
    fn new(device: &ash::Device, code: &[u32]) -> VulkanResult<Self> {
        let binding = |binding, ty| {
            vk::DescriptorSetLayoutBinding::default()
                .binding(binding)
                .descriptor_type(ty)
                .descriptor_count(1)
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
        };
        let bindings = [
            binding(0, vk::DescriptorType::STORAGE_BUFFER),
            binding(1, vk::DescriptorType::STORAGE_IMAGE),
        ];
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
                .describe_err("Failed to create RGB expansion pipeline")?;
            Ok(Self {
                device: Box::new(device.clone()),
                set: set.take(),
                layout: layout.take(),
                pipeline: pipelines[0],
            })
        }
    }
}

impl VulkanDevice {
    /// None requests CPU conversion before any commands have been submitted.
    pub(crate) fn try_expand_rgb(self: &Arc<Self>, params: ImageParams, bytes: &[u8]) -> VulkanResult<Option<VkImage>> {
        let commands = self.begin_one_time_commands()?;
        let mut batch = TextureBatch::new(commands.buffer());
        let started = std::time::Instant::now();
        let Some(image) = self.record_rgb(params, bytes, &mut batch)? else {
            return Ok(None);
        };
        commands.submit_and_wait()?;
        tracing::debug!(size = ?[params.width, params.height], elapsed = ?started.elapsed(), "Expanded RGB on GPU");
        Ok(Some(image))
    }

    pub(crate) fn record_rgb(
        self: &Arc<Self>, params: ImageParams, bytes: &[u8], batch: &mut TextureBatch,
    ) -> VulkanResult<Option<VkImage>> {
        use vk::Format;
        let started = std::time::Instant::now();
        // Each invocation reads 12 bytes, covering 4, 2 or 1 packed RGB pixels.
        let (slot, storage, channel_bytes, code): (_, _, u32, &[u32]) = match params.format {
            Format::R8G8B8A8_UNORM | Format::R8G8B8A8_SRGB => (
                &self.rgb_pipelines[0],
                Format::R8G8B8A8_UINT,
                1,
                include_spirv!("src/shaders/expand_rgb.comp.glsl", comp, glsl, D BITS="8"),
            ),
            Format::R16G16B16A16_UNORM => (
                &self.rgb_pipelines[1],
                Format::R16G16B16A16_UINT,
                2,
                include_spirv!("src/shaders/expand_rgb.comp.glsl", comp, glsl, D BITS="16"),
            ),
            Format::R32G32B32A32_SFLOAT => (
                &self.rgb_pipelines[2],
                Format::R32G32B32A32_UINT,
                4,
                include_spirv!("src/shaders/expand_rgb.comp.glsl", comp, glsl, D BITS="32"),
            ),
            _ => return Ok(None),
        };
        let flags = vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE;
        let usage = Self::BASE_UPLOAD_USAGE | vk::ImageUsageFlags::STORAGE;

        let Some(count) = params.width.checked_mul(params.height) else {
            return Ok(None);
        };
        let stride = u64::from(3 * channel_bytes);
        if params.layers != 1 || u64::from(count) * stride != bytes.len() as u64 {
            return Err(VkError::invalid_argument(
                "try_expand_rgb",
                "bytes",
                "expected a single tightly packed RGB image",
            ));
        }
        let size = (bytes.len() as u64).next_multiple_of(4);
        let limits = self.dev_info();
        if size > u64::from(limits.max_storage_buffer_range)
            || limits.extensions.contains(khr::portability_subset::NAME)
            || !self
                .format_properties(storage)
                .optimal_tiling_features
                .contains(vk::FormatFeatureFlags::STORAGE_IMAGE)
            || (params.mip_levels > 1 && !self.supports_mipmap_blits(params.format))
        {
            return Ok(None);
        }
        // EXTENDED_USAGE permits the UINT view to supply STORAGE support. Check
        // the ordinary view and transfer operations independently as well.
        for result in [
            self.validate_image_creation(params, vk::ImageCreateFlags::empty(), Self::BASE_UPLOAD_USAGE),
            self.validate_image_limits(params, flags, usage),
        ] {
            match result {
                Err(VkError::InvalidArgument { .. }) => return Ok(None),
                other => other?,
            }
        }
        // Spill into Y for large images on devices with a 65535-group X limit.
        let groups = count.div_ceil(128 * (4 / channel_bytes));
        let x = groups.min(limits.max_compute_work_group_count[0]);
        let y = groups.div_ceil(x);
        if y > limits.max_compute_work_group_count[1] {
            return Ok(None);
        }
        let Some(kernel) = slot.get_or_init(|| {
            ExpansionPipeline::new(&self.device, code)
                .map_err(|error| {
                    tracing::warn!(?error, ?storage, "Using CPU RGB expansion");
                })
                .ok()
        }) else {
            return Ok(None);
        };

        let image = self.allocate_validated_image(params, flags, usage, MemoryLocation::GpuOnly)?;
        let mut view_usage = vk::ImageViewUsageCreateInfo::default().usage(vk::ImageUsageFlags::STORAGE);
        let base = params.subresource_range().level_count(1);
        let view_info = image
            .view_info(vk::ImageViewType::TYPE_2D, base)
            .format(storage)
            .push_next(&mut view_usage);
        // SAFETY: The compatible integer view covers only mip zero and drops before the image.
        let view = unsafe { view_info.create_owned(self) }?;
        let staging = batch.stage(self, size)?;
        let mut mapped = staging.map()?;
        mapped.write_bytes(bytes, 0);
        mapped.write_bytes(&[0; 3][..size as usize - bytes.len()], bytes.len());
        let input = [vk::DescriptorBufferInfo::default().buffer(**staging).range(size)];
        let output = [vk::DescriptorImageInfo::default()
            .image_view(*view)
            .image_layout(vk::ImageLayout::GENERAL)];
        let writes = [
            vk::WriteDescriptorSet::default()
                .dst_binding(0)
                .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
                .buffer_info(&input),
            vk::WriteDescriptorSet::default()
                .dst_binding(1)
                .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                .image_info(&output),
        ];
        let cmd = batch.cmd;
        // SAFETY: The graphics queue supports compute. The exclusive batch
        // retains staging and the integer view until completion.
        unsafe {
            self.transition_image_layout(cmd, *image, base, vk::ImageLayout::UNDEFINED, vk::ImageLayout::GENERAL);
            if params.mip_levels > 1 {
                let rest = params.subresource_range().base_mip_level(1).level_count(params.mip_levels - 1);
                self.transition_image_layout(cmd, *image, rest, vk::ImageLayout::UNDEFINED, vk::ImageLayout::TRANSFER_DST_OPTIMAL);
            }
            self.device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
            self.pushdesc_fn
                .cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::COMPUTE, kernel.layout, 0, &writes);
            self.device.cmd_dispatch(cmd, x, y, 1);
            image.finish_mipmaps(cmd, vk::ImageLayout::GENERAL);
        }
        batch.views.push(view);
        tracing::debug!(?storage, size = ?[params.width, params.height], elapsed = ?started.elapsed(), "Recorded GPU RGB expansion");
        Ok(Some(image))
    }
}

#[cfg(all(test, feature = "winit", any(target_os = "windows", target_os = "linux")))]
mod tests;
