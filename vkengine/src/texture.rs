use crate::ImageState;
use crate::create::VkOwned;
use crate::device::upload::TextureBatch;
use crate::device::{ImageData, ImageParams, VkImage, VulkanDevice};
use crate::engine::SamplerOptions;
use crate::format::FormatInfo;
use crate::types::{VkError, VulkanResult};
use ash::vk;
use glam::UVec2;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, Default)]
pub struct TextureOptions {
    pub gen_mipmaps: bool,
    pub swizzle: Option<vk::ComponentMapping>,
}

pub(crate) struct TextureStorage {
    // The view must drop before the image it references.
    _image_view: VkOwned<vk::ImageView>,
    image: VkImage,
    view_type: vk::ImageViewType,
    component_mapping: vk::ComponentMapping,
}

pub struct Texture {
    pub(crate) storage: Arc<TextureStorage>,
    pub(crate) info: vk::DescriptorImageInfo,
    uploaded_mip_chain: bool,
}

impl Texture {
    pub(crate) fn array_view(&self) -> VulkanResult<VkOwned<vk::ImageView>> {
        // SAFETY: Textures own 2D images with one or more array layers.
        unsafe {
            self.image()
                .sampled_view(vk::ImageViewType::TYPE_2D_ARRAY, self.storage.component_mapping)
        }
    }

    pub fn image(&self) -> &VkImage {
        &self.storage.image
    }

    pub fn info(&self) -> vk::DescriptorImageInfo {
        self.info
    }

    #[cfg(feature = "scene")]
    pub(crate) fn with_sampler(&self, sampler: vk::Sampler) -> Self {
        Self {
            storage: Arc::clone(&self.storage),
            info: self.info.sampler(sampler),
            uploaded_mip_chain: self.uploaded_mip_chain,
        }
    }

    pub(crate) fn validate_linear_sampled(
        &self, device: &Arc<VulkanDevice>, view_type: vk::ImageViewType, operation: &'static str, argument: &'static str,
    ) -> VulkanResult<()> {
        let invalid = |reason| VkError::invalid_argument(operation, argument, reason);
        if !Arc::ptr_eq(self.device(), device) {
            return Err(invalid("sampled texture belongs to another device"));
        }
        if self.storage.view_type != view_type {
            return Err(invalid("sampled texture view type does not match the shader"));
        }
        if !matches!(
            self.info.image_layout,
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL | vk::ImageLayout::GENERAL
        ) {
            return Err(invalid("texture is not in a shader-readable layout"));
        }
        let image = self.image();
        let props = image.props();
        if props.samples != vk::SampleCountFlags::TYPE_1 || !image.usage().contains(vk::ImageUsageFlags::SAMPLED) {
            return Err(invalid("shader requires a single-sampled image with SAMPLED usage"));
        }
        let float_sampled_color = FormatInfo::try_from(props.format).is_ok_and(|info| info.float_sampled_color);
        if !float_sampled_color || !device.supports_linear_sampling(props.format) {
            return Err(invalid(
                "shader requires a floating-point sampled color format that supports linear filtering",
            ));
        }
        Ok(())
    }

    /// Upload a texture, resolving sampler options through the image's device cache.
    /// Pass `None` when the descriptor will use an immutable sampler or no sampler.
    pub fn new(
        device: &Arc<VulkanDevice>, size: UVec2, format: vk::Format, data: ImageData, sampler: Option<SamplerOptions>,
        options: TextureOptions,
    ) -> VulkanResult<Self> {
        Self::new_in(device, size, format, data, sampler, options, None)
    }

    pub(crate) fn new_in(
        device: &Arc<VulkanDevice>, size: UVec2, format: vk::Format, data: ImageData, sampler: Option<SamplerOptions>,
        options: TextureOptions, batch: Option<&mut TextureBatch>,
    ) -> VulkanResult<Self> {
        if size.min_element() == 0 {
            return Err(VkError::invalid_argument(
                "Texture::new",
                "size",
                "image dimensions must be nonzero",
            ));
        }
        let params = ImageParams {
            width: size.x,
            height: size.y,
            format,
            layers: data.layer_count(),
            mip_levels: if options.gen_mipmaps { size.max_element().ilog2() + 1 } else { 1 },
            ..Default::default()
        };
        let image = match batch {
            Some(batch) => device.record_image(params, data, data.image_create_flags(), batch)?,
            None => device.create_image_from_data(params, data, data.image_create_flags())?,
        };
        Self::from_uploaded_image(image, data.view_type(), sampler, options.swizzle)
    }

    /// Upload an immutable sampled 2D texture from tightly packed mip data, starting at level zero.
    /// Pass `None` when the descriptor will use an immutable sampler or no sampler.
    pub fn from_mip_levels(
        device: &Arc<VulkanDevice>, size: UVec2, format: vk::Format, mips: &[&[u8]], sampler: Option<SamplerOptions>,
    ) -> VulkanResult<Self> {
        Self::from_mip_levels_with_swizzle(device, size, format, mips, sampler, None)
    }

    pub(crate) fn from_mip_levels_with_swizzle(
        device: &Arc<VulkanDevice>, size: UVec2, format: vk::Format, mips: &[&[u8]], sampler: Option<SamplerOptions>,
        swizzle: Option<vk::ComponentMapping>,
    ) -> VulkanResult<Self> {
        let image = device.create_image_from_mips(size, format, mips)?;
        let mut texture = Self::from_uploaded_image(image, vk::ImageViewType::TYPE_2D, sampler, swizzle)?;
        texture.uploaded_mip_chain = true;
        Ok(texture)
    }

    fn from_uploaded_image(
        image: VkImage, view_type: vk::ImageViewType, sampler: Option<SamplerOptions>, swizzle: Option<vk::ComponentMapping>,
    ) -> VulkanResult<Self> {
        let mapping = swizzle.unwrap_or_default();
        if ![mapping.r, mapping.g, mapping.b, mapping.a].into_iter().all(|c| {
            matches!(
                c,
                vk::ComponentSwizzle::IDENTITY
                    | vk::ComponentSwizzle::ZERO
                    | vk::ComponentSwizzle::ONE
                    | vk::ComponentSwizzle::R
                    | vk::ComponentSwizzle::G
                    | vk::ComponentSwizzle::B
                    | vk::ComponentSwizzle::A
            )
        }) {
            return Err(VkError::invalid_argument(
                "Texture::from_uploaded_image",
                "swizzle",
                "invalid image view component swizzle",
            ));
        }
        let sampler = sampler
            .map(|options| image.device().get_sampler(options))
            .transpose()?
            .unwrap_or_default();
        // SAFETY: The view type and mapping match the uploaded image. Storage drops the view first.
        let image_view = unsafe { image.sampled_view(view_type, mapping) }?;
        Ok(Self {
            info: vk::DescriptorImageInfo {
                sampler,
                image_view: *image_view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            },
            storage: Arc::new(TextureStorage {
                _image_view: image_view,
                image,
                view_type,
                component_mapping: mapping,
            }),
            uploaded_mip_chain: false,
        })
    }

    /// Allocate a texture with an undefined layout. Pass `None` when the descriptor
    /// will use an immutable sampler or no sampler.
    pub fn new_empty(
        device: &Arc<VulkanDevice>, params: ImageParams, flags: vk::ImageCreateFlags, sampler: Option<SamplerOptions>,
    ) -> VulkanResult<Self> {
        Self::new_empty_with_name(device, params, flags, sampler, None)
    }

    pub(crate) fn new_empty_with_name(
        device: &Arc<VulkanDevice>, params: ImageParams, flags: vk::ImageCreateFlags, sampler: Option<SamplerOptions>, name: Option<&str>,
    ) -> VulkanResult<Self> {
        if params.aspect_flags() != vk::ImageAspectFlags::COLOR {
            return Err(VkError::invalid_argument(
                "Texture::new_empty",
                "params.format",
                "empty textures require a color format",
            ));
        }
        if flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) && params.layers != 6 {
            return Err(VkError::invalid_argument(
                "Texture::new_empty",
                "params.layers",
                "a full cube view requires six layers",
            ));
        }
        let mut image = device.allocate_image(
            params,
            flags,
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::GpuOnly,
        )?;
        if let Some(name) = name {
            image.set_debug_name(name);
        }
        let view_type = if flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) {
            vk::ImageViewType::CUBE
        } else if params.layers > 1 {
            vk::ImageViewType::TYPE_2D_ARRAY
        } else {
            vk::ImageViewType::TYPE_2D
        };
        let sampler = sampler.map(|options| device.get_sampler(options)).transpose()?.unwrap_or_default();
        // SAFETY: The view type matches the newly allocated image. Storage drops the view first.
        let image_view = unsafe { image.create_view(view_type) }?;
        Ok(Self {
            info: vk::DescriptorImageInfo {
                sampler,
                image_view: *image_view,
                image_layout: vk::ImageLayout::UNDEFINED,
            },
            storage: Arc::new(TextureStorage {
                _image_view: image_view,
                image,
                view_type,
                component_mapping: Default::default(),
            }),
            uploaded_mip_chain: false,
        })
    }

    #[inline]
    pub fn device(&self) -> &Arc<VulkanDevice> {
        self.storage.image.device()
    }

    #[cfg(feature = "image")]
    pub(crate) fn try_rgb_upload_in(
        device: &Arc<VulkanDevice>, size: UVec2, format: vk::Format, bytes: &[u8], sampler: Option<SamplerOptions>,
        options: TextureOptions, batch: Option<&mut TextureBatch>,
    ) -> VulkanResult<Option<Self>> {
        let params = ImageParams {
            width: size.x,
            height: size.y,
            format,
            mip_levels: if options.gen_mipmaps {
                size.max_element().checked_ilog2().unwrap_or(0) + 1
            } else {
                1
            },
            ..Default::default()
        };
        match batch {
            Some(batch) => device.record_rgb(params, bytes, batch)?,
            None => device.try_expand_rgb(params, bytes)?,
        }
        .map(|image| Self::from_uploaded_image(image, vk::ImageViewType::TYPE_2D, sampler, options.swizzle))
        .transpose()
    }

    /// Upload a decoded image with the same sampler options as [`Self::new`].
    #[cfg(feature = "image")]
    pub fn from_dynamicimage(
        device: &Arc<VulkanDevice>, image: &image::DynamicImage, is_srgb: bool, gen_mipmaps: bool, sampler: Option<SamplerOptions>,
    ) -> VulkanResult<Texture> {
        Self::from_dynamicimage_in(device, image, is_srgb, gen_mipmaps, sampler, None)
    }

    #[cfg(feature = "image")]
    pub(crate) fn from_dynamicimage_in(
        device: &Arc<VulkanDevice>, image: &image::DynamicImage, is_srgb: bool, gen_mipmaps: bool, sampler: Option<SamplerOptions>,
        mut batch: Option<&mut TextureBatch>,
    ) -> VulkanResult<Texture> {
        let pixels = decoded_pixels(image, is_srgb);
        let options = TextureOptions {
            gen_mipmaps,
            swizzle: pixels.swizzle,
        };
        if let Some(rgba) = expanded_format(pixels.format) {
            if let Some(texture) = Self::try_rgb_upload_in(
                device,
                pixels.size.into(),
                rgba,
                &pixels.bytes,
                sampler,
                options,
                batch.as_deref_mut(),
            )? {
                return Ok(texture);
            }
            let bytes = match image {
                image::DynamicImage::ImageRgb16(_) => bytemuck::cast_slice(&image.to_rgba16().into_raw()).to_vec(),
                image::DynamicImage::ImageRgb32F(_) => bytemuck::cast_slice(&image.to_rgba32f().into_raw()).to_vec(),
                _ => image.to_rgba8().into_raw(),
            };
            return Self::new_in(device, pixels.size.into(), rgba, ImageData::Single(&bytes), sampler, options, batch);
        }
        Self::new_in(
            device,
            pixels.size.into(),
            pixels.format,
            ImageData::Single(&pixels.bytes),
            sampler,
            options,
            batch,
        )
    }

    /// Updates the image pixels for every texture that shares this image.
    pub fn update(&mut self, pos: UVec2, size: UVec2, data: &[u8]) -> VulkanResult<()> {
        if self.uploaded_mip_chain {
            return VkError::invalid_argument(
                "Texture::update",
                "self",
                "cannot replace base-level pixels on a texture with supplied mip data",
            )
            .into();
        }
        // SAFETY: This texture tracks the layout of its full image. Engine work on it uses
        // the graphics queue, and the update synchronizes prior uses there before returning
        // the image to shader-read layout.
        unsafe {
            self.storage
                .image
                .update_from_data(self.info.image_layout, pos, size, 0, ImageData::Single(data))
        }?;
        self.info.image_layout = vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL;
        Ok(())
    }

    /// # Safety
    /// The command buffer and its pool must be exclusively accessed and the buffer must be recording
    /// on this texture's device. The tracked layout and requested transition must be valid.
    /// No other texture may share this image when recording a transition.
    /// This records the new tracked layout immediately. The caller must submit the transition
    /// in order on the graphics queue before any later use of this texture.
    pub unsafe fn transition_layout(&mut self, cmd_buffer: vk::CommandBuffer, src: ImageState, dst: ImageState) {
        debug_assert_eq!(self.info.image_layout, src.layout);
        // SAFETY: The caller controls the recording and this texture owns the image and range.
        unsafe { self.storage.image.cmd_transition_layout(cmd_buffer, src, dst) };
        self.info.image_layout = dst.layout;
    }
}

impl std::fmt::Debug for Texture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Texture")
            .field("image", &self.storage.image)
            .field("info", &self.info)
            .finish()
    }
}

#[cfg(feature = "image")]
pub(crate) struct DecodedPixels<'a> {
    pub size: [u32; 2],
    pub format: vk::Format,
    pub bytes: std::borrow::Cow<'a, [u8]>,
    pub swizzle: Option<vk::ComponentMapping>,
}

#[cfg(feature = "image")]
pub(crate) fn expanded_format(source: vk::Format) -> Option<vk::Format> {
    use vk::Format;
    match source {
        Format::R8G8B8_UNORM => Some(Format::R8G8B8A8_UNORM),
        Format::R8G8B8_SRGB => Some(Format::R8G8B8A8_SRGB),
        Format::R16G16B16_UNORM => Some(Format::R16G16B16A16_UNORM),
        Format::R32G32B32_SFLOAT => Some(Format::R32G32B32A32_SFLOAT),
        _ => None,
    }
}

#[cfg(feature = "image")]
pub(crate) fn decoded_pixels(image: &image::DynamicImage, is_srgb: bool) -> DecodedPixels<'_> {
    use image::DynamicImage::*;
    use std::borrow::Cow;

    let rgba8_format = if is_srgb {
        vk::Format::R8G8B8A8_SRGB
    } else {
        vk::Format::R8G8B8A8_UNORM
    };
    let luma_swizzle = vk::ComponentMapping {
        r: vk::ComponentSwizzle::R,
        g: vk::ComponentSwizzle::R,
        b: vk::ComponentSwizzle::R,
        a: vk::ComponentSwizzle::ONE,
    };
    let luma_alpha_swizzle = vk::ComponentMapping {
        a: vk::ComponentSwizzle::G,
        ..luma_swizzle
    };

    let (bytes, format, swizzle): (Cow<'_, [u8]>, _, _) = match image {
        ImageLuma8(img) => {
            let format = if is_srgb { vk::Format::R8_SRGB } else { vk::Format::R8_UNORM };
            (Cow::Borrowed(img.as_raw()), format, Some(luma_swizzle))
        }
        ImageLumaA8(_) if is_srgb => {
            // Store alpha in RGBA's linear alpha channel.
            (Cow::Owned(image.to_rgba8().into_raw()), rgba8_format, None)
        }
        ImageLumaA8(img) => (Cow::Borrowed(img.as_raw()), vk::Format::R8G8_UNORM, Some(luma_alpha_swizzle)),
        ImageRgb8(img) => (
            Cow::Borrowed(img.as_raw()),
            if is_srgb {
                vk::Format::R8G8B8_SRGB
            } else {
                vk::Format::R8G8B8_UNORM
            },
            None,
        ),
        ImageRgba8(img) => (Cow::Borrowed(img.as_raw()), rgba8_format, None),
        ImageLuma16(img) => (
            Cow::Borrowed(bytemuck::cast_slice(img.as_raw())),
            vk::Format::R16_UNORM,
            Some(luma_swizzle),
        ),
        ImageLumaA16(img) => (
            Cow::Borrowed(bytemuck::cast_slice(img.as_raw())),
            vk::Format::R16G16_UNORM,
            Some(luma_alpha_swizzle),
        ),
        ImageRgb16(img) => (Cow::Borrowed(bytemuck::cast_slice(img.as_raw())), vk::Format::R16G16B16_UNORM, None),
        ImageRgba16(img) => (
            Cow::Borrowed(bytemuck::cast_slice(img.as_raw())),
            vk::Format::R16G16B16A16_UNORM,
            None,
        ),
        ImageRgb32F(img) => (
            Cow::Borrowed(bytemuck::cast_slice(img.as_raw())),
            vk::Format::R32G32B32_SFLOAT,
            None,
        ),
        ImageRgba32F(img) => (
            Cow::Borrowed(bytemuck::cast_slice(img.as_raw())),
            vk::Format::R32G32B32A32_SFLOAT,
            None,
        ),
        _ => (Cow::Owned(image.to_rgba8().into_raw()), rgba8_format, None),
    };

    DecodedPixels {
        size: [image.width(), image.height()],
        format,
        bytes,
        swizzle,
    }
}
