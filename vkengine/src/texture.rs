use crate::create::{CreateFromInfo, VkOwned};
use crate::device::{ImageData, ImageParams, VkImage, VulkanDevice};
use crate::types::{VkError, VulkanResult};
use ash::vk;
use glam::UVec2;
use std::sync::Arc;

#[derive(Debug, Clone, Copy, Default)]
pub struct TextureOptions {
    pub gen_mipmaps: bool,
    pub swizzle: Option<vk::ComponentMapping>,
}

pub struct Texture {
    // The view must drop before the image it references.
    _image_view: VkOwned<vk::ImageView>,
    pub image: VkImage,
    pub info: vk::DescriptorImageInfo,
    uploaded_mip_chain: bool,
}

impl Texture {
    pub fn new(
        device: &Arc<VulkanDevice>, size: UVec2, format: vk::Format, data: ImageData, sampler: vk::Sampler, options: TextureOptions,
    ) -> VulkanResult<Self> {
        let params = ImageParams {
            width: size.x,
            height: size.y,
            format,
            layers: data.layer_count(),
            mip_levels: if options.gen_mipmaps { size.max_element().ilog2() + 1 } else { 1 },
            ..Default::default()
        };
        let image = device.create_image_from_data(params, data, data.image_create_flags())?;
        Self::from_uploaded_image(image, data.view_type(), sampler, options.swizzle)
    }

    /// Upload an immutable sampled 2D texture from tightly packed mip data, starting at level zero.
    pub fn from_mip_levels(
        device: &Arc<VulkanDevice>, size: UVec2, format: vk::Format, mips: &[&[u8]], sampler: vk::Sampler,
    ) -> VulkanResult<Self> {
        Self::from_mip_levels_with_swizzle(device, size, format, mips, sampler, None)
    }

    pub(crate) fn from_mip_levels_with_swizzle(
        device: &Arc<VulkanDevice>, size: UVec2, format: vk::Format, mips: &[&[u8]], sampler: vk::Sampler,
        swizzle: Option<vk::ComponentMapping>,
    ) -> VulkanResult<Self> {
        let image = device.create_image_from_mips(size, format, mips)?;
        let mut texture = Self::from_uploaded_image(image, vk::ImageViewType::TYPE_2D, sampler, swizzle)?;
        texture.uploaded_mip_chain = true;
        Ok(texture)
    }

    fn from_uploaded_image(
        image: VkImage, view_type: vk::ImageViewType, sampler: vk::Sampler, swizzle: Option<vk::ComponentMapping>,
    ) -> VulkanResult<Self> {
        let image_view = image
            .view_info(view_type, image.props.subresource_range())
            .components(swizzle.unwrap_or_default())
            .create_owned(image.device())?;
        Ok(Self {
            info: vk::DescriptorImageInfo {
                sampler,
                image_view: *image_view,
                image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            },
            _image_view: image_view,
            image,
            uploaded_mip_chain: false,
        })
    }

    pub fn new_empty(
        device: &Arc<VulkanDevice>, params: ImageParams, flags: vk::ImageCreateFlags, sampler: vk::Sampler,
    ) -> VulkanResult<Self> {
        let image = device.allocate_image(
            params,
            flags,
            vk::ImageUsageFlags::SAMPLED
                | vk::ImageUsageFlags::STORAGE
                | vk::ImageUsageFlags::TRANSFER_SRC
                | vk::ImageUsageFlags::TRANSFER_DST,
            gpu_allocator::MemoryLocation::GpuOnly,
        )?;
        let view_type = if flags.contains(vk::ImageCreateFlags::CUBE_COMPATIBLE) {
            vk::ImageViewType::CUBE
        } else {
            vk::ImageViewType::TYPE_2D
        };
        let image_view = image.view_info(view_type, image.props.subresource_range()).create_owned(device)?;
        Ok(Self {
            info: vk::DescriptorImageInfo {
                sampler,
                image_view: *image_view,
                image_layout: vk::ImageLayout::UNDEFINED,
            },
            _image_view: image_view,
            image,
            uploaded_mip_chain: false,
        })
    }

    #[inline]
    pub fn device(&self) -> &Arc<VulkanDevice> {
        self.image.device()
    }

    #[cfg(feature = "image")]
    #[allow(unused_assignments)]
    pub fn from_dynamicimage(
        device: &Arc<VulkanDevice>, image: &image::DynamicImage, is_srgb: bool, gen_mipmaps: bool, sampler: vk::Sampler,
    ) -> VulkanResult<Texture> {
        use image::DynamicImage::*;

        let mut temp8 = vec![];
        let mut temp16 = vec![];
        let mut temp32 = vec![];

        let bytes = match image {
            ImageLuma8(img) => img.as_raw(),
            ImageLumaA8(img) => img.as_raw(),
            ImageRgb8(_) => {
                temp8 = image.to_rgba8().into_raw();
                &temp8
            }
            ImageRgba8(img) => img.as_raw(),
            ImageLuma16(img) => bytemuck::cast_slice(img.as_raw()),
            ImageLumaA16(img) => bytemuck::cast_slice(img.as_raw()),
            ImageRgb16(_) => {
                temp16 = image.to_rgba16().into_raw();
                bytemuck::cast_slice(&temp16)
            }
            ImageRgba16(img) => bytemuck::cast_slice(img.as_raw()),
            ImageRgb32F(_) => {
                temp32 = image.to_rgba32f().into_raw();
                bytemuck::cast_slice(&temp32)
            }
            ImageRgba32F(img) => bytemuck::cast_slice(img.as_raw()),
            _ => {
                temp8 = image.to_rgba8().into_raw();
                &temp8
            }
        };

        let format = match image {
            ImageLuma8(_) if is_srgb => vk::Format::R8_SRGB,
            ImageLuma8(_) if !is_srgb => vk::Format::R8_UNORM,
            ImageLumaA8(_) if is_srgb => vk::Format::R8G8_SRGB,
            ImageLumaA8(_) if !is_srgb => vk::Format::R8G8_UNORM,
            ImageRgb8(_) | ImageRgba8(_) if is_srgb => vk::Format::R8G8B8A8_SRGB,
            ImageRgb8(_) | ImageRgba8(_) if !is_srgb => vk::Format::R8G8B8A8_UNORM,
            ImageLuma16(_) => vk::Format::R16_UNORM,
            ImageLumaA16(_) => vk::Format::R16G16_UNORM,
            ImageRgb16(_) | ImageRgba16(_) => vk::Format::R16G16B16A16_UNORM,
            ImageRgb32F(_) | ImageRgba32F(_) => vk::Format::R32G32B32A32_SFLOAT,
            _ => {
                if is_srgb {
                    vk::Format::R8G8B8A8_SRGB
                } else {
                    vk::Format::R8G8B8A8_UNORM
                }
            }
        };

        let swizzle = match image {
            ImageLuma8(_) | ImageLuma16(_) => Some(vk::ComponentMapping {
                r: vk::ComponentSwizzle::R,
                g: vk::ComponentSwizzle::R,
                b: vk::ComponentSwizzle::R,
                a: vk::ComponentSwizzle::ONE,
            }),
            ImageLumaA8(_) | ImageLumaA16(_) => Some(vk::ComponentMapping {
                r: vk::ComponentSwizzle::R,
                g: vk::ComponentSwizzle::R,
                b: vk::ComponentSwizzle::R,
                a: vk::ComponentSwizzle::G,
            }),
            _ => None,
        };

        Texture::new(
            device,
            [image.width(), image.height()].into(),
            format,
            ImageData::Single(bytes),
            sampler,
            TextureOptions { gen_mipmaps, swizzle },
        )
    }

    pub fn update(&mut self, pos: UVec2, size: UVec2, data: &[u8]) -> VulkanResult<()> {
        if self.uploaded_mip_chain {
            return VkError::InvalidArgument("Cannot replace base-level pixels on a texture with supplied mip data").into();
        }
        self.device()
            .update_image_from_data(&self.image, pos, size, 0, ImageData::Single(data))
    }

    pub fn transition_layout(&mut self, cmd_buffer: vk::CommandBuffer, new_layout: vk::ImageLayout) {
        self.device().transition_image_layout(
            cmd_buffer,
            *self.image,
            self.image.props.subresource_range(),
            self.info.image_layout,
            new_layout,
        );
        self.info.image_layout = new_layout;
    }
}

impl std::fmt::Debug for Texture {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("Texture")
            .field("image", &self.image)
            .field("info", &self.info)
            .finish()
    }
}
