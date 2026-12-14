use super::*;
use inline_spirv::include_spirv;

pub(super) struct MipChain<'a> {
    kernel: &'a UploadPipeline,
    sampler: vk::Sampler,
    views: Vec<VkOwned<vk::ImageView>>,
    pairs: Vec<(vk::ImageView, vk::ImageView)>,
}

impl VulkanDevice {
    #[cfg(feature = "scene")]
    pub(crate) fn supports_compute_cube_mips(&self, format: vk::Format) -> bool {
        self.mip_pipeline(format).is_some()
    }

    /// # Safety
    /// The base level was written on this recording. The remaining levels
    /// can be discarded. Keep the cube and batch alive through completion.
    pub(crate) unsafe fn record_cube_mips(&self, image: &VkImage, batch: &mut TextureBatch) -> VulkanResult<()> {
        let chain = self
            .mip_kernel(image.props)
            .and_then(|kernel| MipChain::prepare(image, kernel))
            .ok_or(VkError::internal("cube mipmaps", "compute mipmap preparation failed"))?;
        unsafe { chain.record(image, batch, ImageState::COMPUTE_STORAGE_WRITE) };
        Ok(())
    }

    pub(super) fn mip_kernel(&self, params: ImageParams) -> Option<&UploadPipeline> {
        if params.mip_levels <= 1 || !matches!(params.layers, 1 | 6) {
            return None;
        }
        self.mip_pipeline(params.format)
    }

    fn mip_pipeline(&self, format: vk::Format) -> Option<&UploadPipeline> {
        use vk::Format as F;
        if !self.supports_linear_sampling(format) {
            return None;
        }
        let srgb = format == F::R8G8B8A8_SRGB;
        let storage = match format {
            F::R8G8B8A8_SRGB if !self.dev_info.extensions.contains(khr::portability_subset::NAME) => F::R8G8B8A8_UNORM,
            F::R8G8B8A8_UNORM | F::R16G16B16A16_UNORM | F::R16G16B16A16_SFLOAT | F::R32G32B32A32_SFLOAT => format,
            _ => return None,
        };
        // The device enables shaderStorageImageWriteWithoutFormat. Check the
        // actual view format too, so the linear formats can share one shader.
        let mut features = vk::FormatProperties3::default();
        let mut props = vk::FormatProperties2::default().push_next(&mut features);
        unsafe {
            self.instance
                .get_physical_device_format_properties2(self.dev_info.phys_dev, storage, &mut props)
        };
        if !features
            .optimal_tiling_features
            .contains(vk::FormatFeatureFlags2::STORAGE_IMAGE | vk::FormatFeatureFlags2::STORAGE_WRITE_WITHOUT_FORMAT)
        {
            return None;
        }
        self.mip_pipelines[usize::from(srgb)]
            .get_or_init(|| {
                let code: &[u32] = if srgb {
                    include_spirv!("src/shaders/mipmap.comp.glsl", comp, glsl, D ENCODE_SRGB="1")
                } else {
                    include_spirv!("src/shaders/mipmap.comp.glsl", comp, glsl)
                };
                UploadPipeline::new(&self.device, code, vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                    .map_err(|error| tracing::warn!(?error, srgb, "Using mipmap blits"))
                    .ok()
            })
            .as_ref()
    }

    pub(super) fn allocate_upload_image(
        self: &Arc<Self>, params: ImageParams, flags: vk::ImageCreateFlags,
    ) -> VulkanResult<(VkImage, Option<MipChain<'_>>)> {
        self.validate_image_creation(params, flags, Self::BASE_UPLOAD_USAGE)?;
        if let Some(kernel) = self.mip_kernel(params) {
            let usage = Self::BASE_UPLOAD_USAGE | vk::ImageUsageFlags::STORAGE;
            let extended = if params.format == vk::Format::R8G8B8A8_SRGB {
                flags | vk::ImageCreateFlags::MUTABLE_FORMAT | vk::ImageCreateFlags::EXTENDED_USAGE
            } else {
                flags
            };
            match self.validate_image_limits(params, extended, usage) {
                Ok(()) => {
                    let image = self.allocate_validated_image(params, extended, usage, MemoryLocation::GpuOnly)?;
                    let chain = MipChain::prepare(&image, kernel);
                    return Ok((image, chain));
                }
                Err(VkError::InvalidArgument { .. }) => (),
                Err(e) => return Err(e),
            }
        }
        Ok((
            self.allocate_validated_image(params, flags, Self::BASE_UPLOAD_USAGE, MemoryLocation::GpuOnly)?,
            None,
        ))
    }
}

impl<'a> MipChain<'a> {
    // Complete all fallible work before recording. A failed view or sampler
    // leaves the same image usable by the transfer path.
    pub(super) fn prepare(image: &VkImage, kernel: &'a UploadPipeline) -> Option<Self> {
        Self::new(image, kernel)
            .map_err(|error| tracing::warn!(?error, "Using mipmap blits"))
            .ok()
    }

    fn new(image: &VkImage, kernel: &'a UploadPipeline) -> VulkanResult<Self> {
        let params = image.props;
        let sampler = image
            .device
            .get_sampler(SamplerOptions::from(vk::SamplerAddressMode::CLAMP_TO_EDGE))?;
        let mut views = Vec::with_capacity(params.mip_levels as usize * 2);
        let mut pairs = Vec::with_capacity(params.mip_levels as usize - 1);
        let mut view = |level, format, usage| -> VulkanResult<vk::ImageView> {
            let range = params.subresource_range().base_mip_level(level).level_count(1);
            let mut usage = vk::ImageViewUsageCreateInfo::default().usage(usage);
            let info = image
                .view_info(vk::ImageViewType::TYPE_2D_ARRAY, range)
                .format(format)
                .push_next(&mut usage);
            // SAFETY: Compatible formats and individually checked view usages.
            let owned = unsafe { info.create_owned(&image.device) }?;
            let handle = *owned;
            views.push(owned);
            Ok(handle)
        };
        let mut source = view(0, params.format, vk::ImageUsageFlags::SAMPLED)?;
        for level in 1..params.mip_levels {
            let srgb = params.format == vk::Format::R8G8B8A8_SRGB;
            let target = if srgb {
                view(level, vk::Format::R8G8B8A8_UNORM, vk::ImageUsageFlags::STORAGE)?
            } else {
                view(level, params.format, vk::ImageUsageFlags::STORAGE | vk::ImageUsageFlags::SAMPLED)?
            };
            pairs.push((source, target));
            source = if srgb && level + 1 < params.mip_levels {
                view(level, params.format, vk::ImageUsageFlags::SAMPLED)?
            } else {
                target
            };
        }
        Ok(Self {
            kernel,
            sampler,
            views,
            pairs,
        })
    }

    /// # Safety
    /// The base level was just written in base, all other levels are unused.
    /// The image and batch must live until this submission completes.
    pub(super) unsafe fn record(self, image: &VkImage, batch: &mut TextureBatch, base: ImageState) {
        let cmd = batch.command(batch.compute_queue());
        let device = &image.device;
        let range = image.props.subresource_range();
        let rest = range.base_mip_level(1).level_count(image.props.mip_levels - 1);
        let _label = device.command_label(cmd, c"Compute mipmaps", TRANSFER_LABEL_COLOR);
        let mut size = image.props.size();
        let kernel = self.kernel;
        batch.views.extend(self.views);
        // SAFETY: Views select disjoint levels. Publish each level both for
        // the next dispatch and for subsequent sampling by the renderer.
        unsafe {
            if base != ImageState::SAMPLED {
                device.transition_image_layout(cmd, image.handle, range.level_count(1), base, ImageState::SAMPLED);
            }
            device.transition_image_layout(cmd, image.handle, rest, ImageState::UNDEFINED, ImageState::COMPUTE_STORAGE_WRITE);
            device.cmd_bind_pipeline(cmd, vk::PipelineBindPoint::COMPUTE, kernel.pipeline);
            for (i, (source, target)) in self.pairs.into_iter().enumerate() {
                let input = [vk::DescriptorImageInfo::default()
                    .image_view(source)
                    .sampler(self.sampler)
                    .image_layout(ImageState::SAMPLED.layout)];
                let output = [vk::DescriptorImageInfo::default()
                    .image_view(target)
                    .image_layout(ImageState::COMPUTE_STORAGE_WRITE.layout)];
                let writes = [
                    vk::WriteDescriptorSet::default()
                        .dst_binding(0)
                        .descriptor_type(vk::DescriptorType::COMBINED_IMAGE_SAMPLER)
                        .image_info(&input),
                    vk::WriteDescriptorSet::default()
                        .dst_binding(1)
                        .descriptor_type(vk::DescriptorType::STORAGE_IMAGE)
                        .image_info(&output),
                ];
                device
                    .pushdesc_fn
                    .cmd_push_descriptor_set(cmd, vk::PipelineBindPoint::COMPUTE, kernel.layout, 0, &writes);
                size = (size / 2).max(UVec2::ONE);
                device.cmd_dispatch(cmd, size.x.div_ceil(8), size.y.div_ceil(8), image.props.layers);
                let level = range.base_mip_level(i as u32 + 1).level_count(1);
                device.transition_image_layout(cmd, image.handle, level, ImageState::COMPUTE_STORAGE_WRITE, ImageState::SAMPLED);
            }
        }
    }
}

#[cfg(all(test, feature = "scene", feature = "winit", any(target_os = "windows", target_os = "linux")))]
mod tests;
