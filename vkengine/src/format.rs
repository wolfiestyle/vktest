use crate::types::VkError;
use ash::{img, khr, nv, vk};
use std::ffi::CStr;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct FormatInfo {
    /// Size in bytes of a texel block as defined by Vulkan.
    /// Buffer copies of multi-plane and combined depth/stencil formats use per-plane or per-aspect sizes.
    pub size: usize,
    /// Number of distinct channels in the format.
    pub channels: u32,
    /// Width and height of a block in texels.
    pub block_extent: vk::Extent2D,
    /// Whether the color format is compatible with 32-bit floating-point sampling without YCbCr conversion.
    /// Device support for sampling and filtering is queried separately.
    pub float_sampled_color: bool,
}

impl FormatInfo {
    const fn texel(size: usize, channels: u32) -> Self {
        Self::block(size, channels, [1, 1])
    }

    const fn block(size: usize, channels: u32, [width, height]: [u32; 2]) -> Self {
        Self {
            size,
            channels,
            block_extent: vk::Extent2D { width, height },
            float_sampled_color: false,
        }
    }

    const fn float_texel(size: usize, channels: u32) -> Self {
        Self::float_block(size, channels, [1, 1])
    }

    const fn float_block(size: usize, channels: u32, extent: [u32; 2]) -> Self {
        Self {
            float_sampled_color: true,
            ..Self::block(size, channels, extent)
        }
    }

    /// Returns whether the Vulkan format uses sRGB encoding for its color components.
    pub const fn is_srgb(format: vk::Format) -> bool {
        use vk::Format;

        matches!(
            format,
            Format::R8_SRGB
                | Format::R8G8_SRGB
                | Format::R8G8B8_SRGB
                | Format::B8G8R8_SRGB
                | Format::R8G8B8A8_SRGB
                | Format::B8G8R8A8_SRGB
                | Format::A8B8G8R8_SRGB_PACK32
                | Format::BC1_RGB_SRGB_BLOCK
                | Format::BC1_RGBA_SRGB_BLOCK
                | Format::BC2_SRGB_BLOCK
                | Format::BC3_SRGB_BLOCK
                | Format::BC7_SRGB_BLOCK
                | Format::ETC2_R8G8B8_SRGB_BLOCK
                | Format::ETC2_R8G8B8A1_SRGB_BLOCK
                | Format::ETC2_R8G8B8A8_SRGB_BLOCK
                | Format::ASTC_4X4_SRGB_BLOCK
                | Format::ASTC_5X4_SRGB_BLOCK
                | Format::ASTC_5X5_SRGB_BLOCK
                | Format::ASTC_6X5_SRGB_BLOCK
                | Format::ASTC_6X6_SRGB_BLOCK
                | Format::ASTC_8X5_SRGB_BLOCK
                | Format::ASTC_8X6_SRGB_BLOCK
                | Format::ASTC_8X8_SRGB_BLOCK
                | Format::ASTC_10X5_SRGB_BLOCK
                | Format::ASTC_10X6_SRGB_BLOCK
                | Format::ASTC_10X8_SRGB_BLOCK
                | Format::ASTC_10X10_SRGB_BLOCK
                | Format::ASTC_12X10_SRGB_BLOCK
                | Format::ASTC_12X12_SRGB_BLOCK
                | Format::PVRTC1_2BPP_SRGB_BLOCK_IMG
                | Format::PVRTC1_4BPP_SRGB_BLOCK_IMG
                | Format::PVRTC2_2BPP_SRGB_BLOCK_IMG
                | Format::PVRTC2_4BPP_SRGB_BLOCK_IMG
        )
    }
}

impl TryFrom<vk::Format> for FormatInfo {
    type Error = VkError;

    fn try_from(format: vk::Format) -> Result<Self, Self::Error> {
        Ok(match format {
            vk::Format::R4G4_UNORM_PACK8 => Self::float_texel(1, 2),
            vk::Format::R4G4B4A4_UNORM_PACK16
            | vk::Format::B4G4R4A4_UNORM_PACK16
            | vk::Format::A4R4G4B4_UNORM_PACK16
            | vk::Format::A4B4G4R4_UNORM_PACK16 => Self::float_texel(2, 4),
            vk::Format::R5G6B5_UNORM_PACK16 | vk::Format::B5G6R5_UNORM_PACK16 => Self::float_texel(2, 3),
            vk::Format::R5G5B5A1_UNORM_PACK16
            | vk::Format::B5G5R5A1_UNORM_PACK16
            | vk::Format::A1R5G5B5_UNORM_PACK16
            | vk::Format::A1B5G5R5_UNORM_PACK16_KHR => Self::float_texel(2, 4),
            vk::Format::R8_UNORM
            | vk::Format::R8_SNORM
            | vk::Format::R8_USCALED
            | vk::Format::R8_SSCALED
            | vk::Format::R8_SRGB
            | vk::Format::A8_UNORM_KHR => Self::float_texel(1, 1),
            vk::Format::R8G8_UNORM
            | vk::Format::R8G8_SNORM
            | vk::Format::R8G8_USCALED
            | vk::Format::R8G8_SSCALED
            | vk::Format::R8G8_SRGB => Self::float_texel(2, 2),
            vk::Format::R8G8B8_UNORM
            | vk::Format::R8G8B8_SNORM
            | vk::Format::R8G8B8_USCALED
            | vk::Format::R8G8B8_SSCALED
            | vk::Format::R8G8B8_SRGB
            | vk::Format::B8G8R8_UNORM
            | vk::Format::B8G8R8_SNORM
            | vk::Format::B8G8R8_USCALED
            | vk::Format::B8G8R8_SSCALED
            | vk::Format::B8G8R8_SRGB => Self::float_texel(3, 3),
            vk::Format::R8G8B8A8_UNORM
            | vk::Format::R8G8B8A8_SNORM
            | vk::Format::R8G8B8A8_USCALED
            | vk::Format::R8G8B8A8_SSCALED
            | vk::Format::R8G8B8A8_SRGB
            | vk::Format::B8G8R8A8_UNORM
            | vk::Format::B8G8R8A8_SNORM
            | vk::Format::B8G8R8A8_USCALED
            | vk::Format::B8G8R8A8_SSCALED
            | vk::Format::B8G8R8A8_SRGB
            | vk::Format::A8B8G8R8_UNORM_PACK32
            | vk::Format::A8B8G8R8_SNORM_PACK32
            | vk::Format::A8B8G8R8_USCALED_PACK32
            | vk::Format::A8B8G8R8_SSCALED_PACK32
            | vk::Format::A8B8G8R8_SRGB_PACK32
            | vk::Format::A2R10G10B10_UNORM_PACK32
            | vk::Format::A2R10G10B10_SNORM_PACK32
            | vk::Format::A2R10G10B10_USCALED_PACK32
            | vk::Format::A2R10G10B10_SSCALED_PACK32
            | vk::Format::A2B10G10R10_UNORM_PACK32
            | vk::Format::A2B10G10R10_SNORM_PACK32
            | vk::Format::A2B10G10R10_USCALED_PACK32
            | vk::Format::A2B10G10R10_SSCALED_PACK32 => Self::float_texel(4, 4),
            vk::Format::R16_UNORM | vk::Format::R16_SNORM | vk::Format::R16_USCALED | vk::Format::R16_SSCALED | vk::Format::R16_SFLOAT => {
                Self::float_texel(2, 1)
            }
            vk::Format::R16G16_UNORM
            | vk::Format::R16G16_SNORM
            | vk::Format::R16G16_USCALED
            | vk::Format::R16G16_SSCALED
            | vk::Format::R16G16_SFLOAT => Self::float_texel(4, 2),
            vk::Format::R16G16B16_UNORM
            | vk::Format::R16G16B16_SNORM
            | vk::Format::R16G16B16_USCALED
            | vk::Format::R16G16B16_SSCALED
            | vk::Format::R16G16B16_SFLOAT => Self::float_texel(6, 3),
            vk::Format::R16G16B16A16_UNORM
            | vk::Format::R16G16B16A16_SNORM
            | vk::Format::R16G16B16A16_USCALED
            | vk::Format::R16G16B16A16_SSCALED
            | vk::Format::R16G16B16A16_SFLOAT => Self::float_texel(8, 4),
            vk::Format::R32_SFLOAT => Self::float_texel(4, 1),
            vk::Format::R32G32_SFLOAT => Self::float_texel(8, 2),
            vk::Format::R32G32B32_SFLOAT => Self::float_texel(12, 3),
            vk::Format::R32G32B32A32_SFLOAT => Self::float_texel(16, 4),
            vk::Format::B10G11R11_UFLOAT_PACK32 | vk::Format::E5B9G9R9_UFLOAT_PACK32 => Self::float_texel(4, 3),
            vk::Format::BC1_RGB_UNORM_BLOCK | vk::Format::BC1_RGB_SRGB_BLOCK => Self::float_block(8, 3, [4, 4]),
            vk::Format::BC1_RGBA_UNORM_BLOCK | vk::Format::BC1_RGBA_SRGB_BLOCK => Self::float_block(8, 4, [4, 4]),
            vk::Format::BC2_UNORM_BLOCK
            | vk::Format::BC2_SRGB_BLOCK
            | vk::Format::BC3_UNORM_BLOCK
            | vk::Format::BC3_SRGB_BLOCK
            | vk::Format::BC7_UNORM_BLOCK
            | vk::Format::BC7_SRGB_BLOCK => Self::float_block(16, 4, [4, 4]),
            vk::Format::BC4_UNORM_BLOCK | vk::Format::BC4_SNORM_BLOCK => Self::float_block(8, 1, [4, 4]),
            vk::Format::BC5_UNORM_BLOCK | vk::Format::BC5_SNORM_BLOCK => Self::float_block(16, 2, [4, 4]),
            vk::Format::BC6H_UFLOAT_BLOCK | vk::Format::BC6H_SFLOAT_BLOCK => Self::float_block(16, 3, [4, 4]),
            vk::Format::ETC2_R8G8B8_UNORM_BLOCK | vk::Format::ETC2_R8G8B8_SRGB_BLOCK => Self::float_block(8, 3, [4, 4]),
            vk::Format::ETC2_R8G8B8A1_UNORM_BLOCK | vk::Format::ETC2_R8G8B8A1_SRGB_BLOCK => Self::float_block(8, 4, [4, 4]),
            vk::Format::ETC2_R8G8B8A8_UNORM_BLOCK | vk::Format::ETC2_R8G8B8A8_SRGB_BLOCK => Self::float_block(16, 4, [4, 4]),
            vk::Format::EAC_R11_UNORM_BLOCK | vk::Format::EAC_R11_SNORM_BLOCK => Self::float_block(8, 1, [4, 4]),
            vk::Format::EAC_R11G11_UNORM_BLOCK | vk::Format::EAC_R11G11_SNORM_BLOCK => Self::float_block(16, 2, [4, 4]),
            vk::Format::ASTC_4X4_UNORM_BLOCK | vk::Format::ASTC_4X4_SRGB_BLOCK | vk::Format::ASTC_4X4_SFLOAT_BLOCK => {
                Self::float_block(16, 4, [4, 4])
            }
            vk::Format::ASTC_5X4_UNORM_BLOCK | vk::Format::ASTC_5X4_SRGB_BLOCK | vk::Format::ASTC_5X4_SFLOAT_BLOCK => {
                Self::float_block(16, 4, [5, 4])
            }
            vk::Format::ASTC_5X5_UNORM_BLOCK | vk::Format::ASTC_5X5_SRGB_BLOCK | vk::Format::ASTC_5X5_SFLOAT_BLOCK => {
                Self::float_block(16, 4, [5, 5])
            }
            vk::Format::ASTC_6X5_UNORM_BLOCK | vk::Format::ASTC_6X5_SRGB_BLOCK | vk::Format::ASTC_6X5_SFLOAT_BLOCK => {
                Self::float_block(16, 4, [6, 5])
            }
            vk::Format::ASTC_6X6_UNORM_BLOCK | vk::Format::ASTC_6X6_SRGB_BLOCK | vk::Format::ASTC_6X6_SFLOAT_BLOCK => {
                Self::float_block(16, 4, [6, 6])
            }
            vk::Format::ASTC_8X5_UNORM_BLOCK | vk::Format::ASTC_8X5_SRGB_BLOCK | vk::Format::ASTC_8X5_SFLOAT_BLOCK => {
                Self::float_block(16, 4, [8, 5])
            }
            vk::Format::ASTC_8X6_UNORM_BLOCK | vk::Format::ASTC_8X6_SRGB_BLOCK | vk::Format::ASTC_8X6_SFLOAT_BLOCK => {
                Self::float_block(16, 4, [8, 6])
            }
            vk::Format::ASTC_8X8_UNORM_BLOCK | vk::Format::ASTC_8X8_SRGB_BLOCK | vk::Format::ASTC_8X8_SFLOAT_BLOCK => {
                Self::float_block(16, 4, [8, 8])
            }
            vk::Format::ASTC_10X5_UNORM_BLOCK | vk::Format::ASTC_10X5_SRGB_BLOCK | vk::Format::ASTC_10X5_SFLOAT_BLOCK => {
                Self::float_block(16, 4, [10, 5])
            }
            vk::Format::ASTC_10X6_UNORM_BLOCK | vk::Format::ASTC_10X6_SRGB_BLOCK | vk::Format::ASTC_10X6_SFLOAT_BLOCK => {
                Self::float_block(16, 4, [10, 6])
            }
            vk::Format::ASTC_10X8_UNORM_BLOCK | vk::Format::ASTC_10X8_SRGB_BLOCK | vk::Format::ASTC_10X8_SFLOAT_BLOCK => {
                Self::float_block(16, 4, [10, 8])
            }
            vk::Format::ASTC_10X10_UNORM_BLOCK | vk::Format::ASTC_10X10_SRGB_BLOCK | vk::Format::ASTC_10X10_SFLOAT_BLOCK => {
                Self::float_block(16, 4, [10, 10])
            }
            vk::Format::ASTC_12X10_UNORM_BLOCK | vk::Format::ASTC_12X10_SRGB_BLOCK | vk::Format::ASTC_12X10_SFLOAT_BLOCK => {
                Self::float_block(16, 4, [12, 10])
            }
            vk::Format::ASTC_12X12_UNORM_BLOCK | vk::Format::ASTC_12X12_SRGB_BLOCK | vk::Format::ASTC_12X12_SFLOAT_BLOCK => {
                Self::float_block(16, 4, [12, 12])
            }
            vk::Format::PVRTC1_2BPP_UNORM_BLOCK_IMG
            | vk::Format::PVRTC2_2BPP_UNORM_BLOCK_IMG
            | vk::Format::PVRTC1_2BPP_SRGB_BLOCK_IMG
            | vk::Format::PVRTC2_2BPP_SRGB_BLOCK_IMG => Self::float_block(8, 4, [8, 4]),
            vk::Format::PVRTC1_4BPP_UNORM_BLOCK_IMG
            | vk::Format::PVRTC2_4BPP_UNORM_BLOCK_IMG
            | vk::Format::PVRTC1_4BPP_SRGB_BLOCK_IMG
            | vk::Format::PVRTC2_4BPP_SRGB_BLOCK_IMG => Self::float_block(8, 4, [4, 4]),
            vk::Format::R10X6_UNORM_PACK16 => Self::float_texel(2, 1),
            vk::Format::R10X6G10X6_UNORM_2PACK16 => Self::float_texel(4, 2),
            vk::Format::R10X6G10X6B10X6A10X6_UNORM_4PACK16 => Self::float_texel(8, 4),
            vk::Format::R12X4_UNORM_PACK16 => Self::float_texel(2, 1),
            vk::Format::R12X4G12X4_UNORM_2PACK16 => Self::float_texel(4, 2),
            vk::Format::R12X4G12X4B12X4A12X4_UNORM_4PACK16 => Self::float_texel(8, 4),
            vk::Format::R8_UINT | vk::Format::R8_SINT | vk::Format::S8_UINT => Self::texel(1, 1),
            vk::Format::R8G8_UINT | vk::Format::R8G8_SINT => Self::texel(2, 2),
            vk::Format::R8G8B8_UINT | vk::Format::R8G8B8_SINT | vk::Format::B8G8R8_UINT | vk::Format::B8G8R8_SINT => Self::texel(3, 3),
            vk::Format::R8G8B8A8_UINT
            | vk::Format::R8G8B8A8_SINT
            | vk::Format::B8G8R8A8_UINT
            | vk::Format::B8G8R8A8_SINT
            | vk::Format::A8B8G8R8_UINT_PACK32
            | vk::Format::A8B8G8R8_SINT_PACK32
            | vk::Format::A2R10G10B10_UINT_PACK32
            | vk::Format::A2R10G10B10_SINT_PACK32
            | vk::Format::A2B10G10R10_UINT_PACK32
            | vk::Format::A2B10G10R10_SINT_PACK32 => Self::texel(4, 4),
            vk::Format::R16_UINT | vk::Format::R16_SINT => Self::texel(2, 1),
            vk::Format::R16G16_UINT | vk::Format::R16G16_SINT | vk::Format::D24_UNORM_S8_UINT => Self::texel(4, 2),
            vk::Format::R16G16B16_UINT | vk::Format::R16G16B16_SINT => Self::texel(6, 3),
            vk::Format::R16G16B16A16_UINT | vk::Format::R16G16B16A16_SINT => Self::texel(8, 4),
            vk::Format::R32_UINT | vk::Format::R32_SINT => Self::texel(4, 1),
            vk::Format::R32G32_UINT | vk::Format::R32G32_SINT => Self::texel(8, 2),
            vk::Format::R32G32B32_UINT | vk::Format::R32G32B32_SINT => Self::texel(12, 3),
            vk::Format::R32G32B32A32_UINT | vk::Format::R32G32B32A32_SINT => Self::texel(16, 4),
            vk::Format::R64_UINT | vk::Format::R64_SINT | vk::Format::R64_SFLOAT => Self::texel(8, 1),
            vk::Format::R64G64_UINT | vk::Format::R64G64_SINT | vk::Format::R64G64_SFLOAT => Self::texel(16, 2),
            vk::Format::R64G64B64_UINT | vk::Format::R64G64B64_SINT | vk::Format::R64G64B64_SFLOAT => Self::texel(24, 3),
            vk::Format::R64G64B64A64_UINT | vk::Format::R64G64B64A64_SINT | vk::Format::R64G64B64A64_SFLOAT => Self::texel(32, 4),
            vk::Format::D16_UNORM_S8_UINT => Self::texel(3, 2),
            vk::Format::D32_SFLOAT_S8_UINT => Self::texel(5, 2),
            vk::Format::R16G16_S10_5_NV => Self::texel(4, 2),
            vk::Format::D16_UNORM => Self::texel(2, 1),
            vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D32_SFLOAT => Self::texel(4, 1),
            vk::Format::G8B8G8R8_422_UNORM | vk::Format::B8G8R8G8_422_UNORM => Self::block(4, 3, [2, 1]),
            vk::Format::G10X6B10X6G10X6R10X6_422_UNORM_4PACK16
            | vk::Format::B10X6G10X6R10X6G10X6_422_UNORM_4PACK16
            | vk::Format::G12X4B12X4G12X4R12X4_422_UNORM_4PACK16
            | vk::Format::B12X4G12X4R12X4G12X4_422_UNORM_4PACK16
            | vk::Format::G16B16G16R16_422_UNORM
            | vk::Format::B16G16R16G16_422_UNORM => Self::block(8, 3, [2, 1]),
            // Multi-plane entries describe the format itself. Copies address each plane separately.
            vk::Format::G8_B8_R8_3PLANE_420_UNORM
            | vk::Format::G8_B8R8_2PLANE_420_UNORM
            | vk::Format::G8_B8_R8_3PLANE_422_UNORM
            | vk::Format::G8_B8R8_2PLANE_422_UNORM
            | vk::Format::G8_B8_R8_3PLANE_444_UNORM
            | vk::Format::G8_B8R8_2PLANE_444_UNORM => Self::texel(3, 3),
            vk::Format::G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16
            | vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
            | vk::Format::G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16
            | vk::Format::G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16
            | vk::Format::G16_B16_R16_3PLANE_420_UNORM
            | vk::Format::G16_B16R16_2PLANE_420_UNORM
            | vk::Format::G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16
            | vk::Format::G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16
            | vk::Format::G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16
            | vk::Format::G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16
            | vk::Format::G16_B16_R16_3PLANE_422_UNORM
            | vk::Format::G16_B16R16_2PLANE_422_UNORM
            | vk::Format::G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16
            | vk::Format::G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16
            | vk::Format::G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16
            | vk::Format::G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16
            | vk::Format::G16_B16_R16_3PLANE_444_UNORM
            | vk::Format::G16_B16R16_2PLANE_444_UNORM => Self::texel(6, 3),
            _ => return Err(VkError::invalid_argument("FormatInfo::try_from", "format", "unknown format")),
        })
    }
}

pub fn image_aspect_flags(format: vk::Format) -> vk::ImageAspectFlags {
    match format {
        vk::Format::D16_UNORM_S8_UINT | vk::Format::D24_UNORM_S8_UINT | vk::Format::D32_SFLOAT_S8_UINT => {
            vk::ImageAspectFlags::DEPTH | vk::ImageAspectFlags::STENCIL
        }
        vk::Format::D16_UNORM | vk::Format::X8_D24_UNORM_PACK32 | vk::Format::D32_SFLOAT => vk::ImageAspectFlags::DEPTH,
        vk::Format::S8_UINT => vk::ImageAspectFlags::STENCIL,
        _ => vk::ImageAspectFlags::COLOR,
    }
}

/// Returns the device extension required by a known image format outside Vulkan 1.3 core.
pub(crate) fn image_format_extension(format: vk::Format) -> Option<&'static CStr> {
    match format {
        vk::Format::A8_UNORM_KHR | vk::Format::A1B5G5R5_UNORM_PACK16_KHR => Some(khr::maintenance5::NAME),
        vk::Format::R16G16_S10_5_NV => Some(nv::optical_flow::NAME),
        vk::Format::PVRTC1_2BPP_UNORM_BLOCK_IMG
        | vk::Format::PVRTC1_4BPP_UNORM_BLOCK_IMG
        | vk::Format::PVRTC2_2BPP_UNORM_BLOCK_IMG
        | vk::Format::PVRTC2_4BPP_UNORM_BLOCK_IMG
        | vk::Format::PVRTC1_2BPP_SRGB_BLOCK_IMG
        | vk::Format::PVRTC1_4BPP_SRGB_BLOCK_IMG
        | vk::Format::PVRTC2_2BPP_SRGB_BLOCK_IMG
        | vk::Format::PVRTC2_4BPP_SRGB_BLOCK_IMG => Some(img::format_pvrtc::NAME),
        _ => None,
    }
}

pub(crate) fn is_ycbcr_format(format: vk::Format) -> bool {
    matches!(
        format,
        vk::Format::G8B8G8R8_422_UNORM
            | vk::Format::B8G8R8G8_422_UNORM
            | vk::Format::G10X6B10X6G10X6R10X6_422_UNORM_4PACK16
            | vk::Format::B10X6G10X6R10X6G10X6_422_UNORM_4PACK16
            | vk::Format::G12X4B12X4G12X4R12X4_422_UNORM_4PACK16
            | vk::Format::B12X4G12X4R12X4G12X4_422_UNORM_4PACK16
            | vk::Format::G16B16G16R16_422_UNORM
            | vk::Format::B16G16R16G16_422_UNORM
            | vk::Format::G8_B8_R8_3PLANE_420_UNORM
            | vk::Format::G8_B8R8_2PLANE_420_UNORM
            | vk::Format::G8_B8_R8_3PLANE_422_UNORM
            | vk::Format::G8_B8R8_2PLANE_422_UNORM
            | vk::Format::G8_B8_R8_3PLANE_444_UNORM
            | vk::Format::G8_B8R8_2PLANE_444_UNORM
            | vk::Format::G10X6_B10X6_R10X6_3PLANE_420_UNORM_3PACK16
            | vk::Format::G10X6_B10X6R10X6_2PLANE_420_UNORM_3PACK16
            | vk::Format::G12X4_B12X4_R12X4_3PLANE_420_UNORM_3PACK16
            | vk::Format::G12X4_B12X4R12X4_2PLANE_420_UNORM_3PACK16
            | vk::Format::G16_B16_R16_3PLANE_420_UNORM
            | vk::Format::G16_B16R16_2PLANE_420_UNORM
            | vk::Format::G10X6_B10X6_R10X6_3PLANE_422_UNORM_3PACK16
            | vk::Format::G10X6_B10X6R10X6_2PLANE_422_UNORM_3PACK16
            | vk::Format::G12X4_B12X4_R12X4_3PLANE_422_UNORM_3PACK16
            | vk::Format::G12X4_B12X4R12X4_2PLANE_422_UNORM_3PACK16
            | vk::Format::G16_B16_R16_3PLANE_422_UNORM
            | vk::Format::G16_B16R16_2PLANE_422_UNORM
            | vk::Format::G10X6_B10X6_R10X6_3PLANE_444_UNORM_3PACK16
            | vk::Format::G10X6_B10X6R10X6_2PLANE_444_UNORM_3PACK16
            | vk::Format::G12X4_B12X4_R12X4_3PLANE_444_UNORM_3PACK16
            | vk::Format::G12X4_B12X4R12X4_2PLANE_444_UNORM_3PACK16
            | vk::Format::G16_B16_R16_3PLANE_444_UNORM
            | vk::Format::G16_B16R16_2PLANE_444_UNORM
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use vk::{Format, ImageAspectFlags as Aspect};

    #[test]
    fn identifies_srgb_encoding_in_uncompressed_and_compressed_formats() {
        for (format, expected) in [
            (Format::R8G8B8A8_SRGB, true),
            (Format::B8G8R8A8_SRGB, true),
            (Format::A8B8G8R8_SRGB_PACK32, true),
            (Format::BC7_SRGB_BLOCK, true),
            (Format::ETC2_R8G8B8A8_SRGB_BLOCK, true),
            (Format::ASTC_12X12_SRGB_BLOCK, true),
            (Format::PVRTC2_4BPP_SRGB_BLOCK_IMG, true),
            (Format::R8G8B8A8_UNORM, false),
            (Format::B8G8R8A8_UNORM, false),
            (Format::BC7_UNORM_BLOCK, false),
            (Format::ASTC_12X12_UNORM_BLOCK, false),
            (Format::R16G16B16A16_SFLOAT, false),
            (Format::UNDEFINED, false),
        ] {
            assert_eq!(FormatInfo::is_srgb(format), expected, "{format:?}");
        }
    }

    #[test]
    fn reports_block_extents_sizes_and_channel_counts() {
        for (format, size, channels, [width, height]) in [
            (Format::R8_UNORM, 1, 1, [1, 1]),
            (Format::R8G8B8A8_SRGB, 4, 4, [1, 1]),
            (Format::R16G16B16A16_SFLOAT, 8, 4, [1, 1]),
            (Format::B10G11R11_UFLOAT_PACK32, 4, 3, [1, 1]),
            (Format::A8_UNORM_KHR, 1, 1, [1, 1]),
            (Format::A4B4G4R4_UNORM_PACK16, 2, 4, [1, 1]),
            (Format::D32_SFLOAT, 4, 1, [1, 1]),
            (Format::D32_SFLOAT_S8_UINT, 5, 2, [1, 1]),
            (Format::BC1_RGB_SRGB_BLOCK, 8, 3, [4, 4]),
            (Format::BC1_RGBA_SRGB_BLOCK, 8, 4, [4, 4]),
            (Format::BC4_SNORM_BLOCK, 8, 1, [4, 4]),
            (Format::BC5_UNORM_BLOCK, 16, 2, [4, 4]),
            (Format::BC6H_SFLOAT_BLOCK, 16, 3, [4, 4]),
            (Format::ETC2_R8G8B8_UNORM_BLOCK, 8, 3, [4, 4]),
            (Format::ASTC_5X4_SFLOAT_BLOCK, 16, 4, [5, 4]),
            (Format::ASTC_8X8_SRGB_BLOCK, 16, 4, [8, 8]),
            (Format::PVRTC1_2BPP_UNORM_BLOCK_IMG, 8, 4, [8, 4]),
            (Format::PVRTC1_4BPP_UNORM_BLOCK_IMG, 8, 4, [4, 4]),
            (Format::G8B8G8R8_422_UNORM, 4, 3, [2, 1]),
            (Format::G8_B8R8_2PLANE_420_UNORM, 3, 3, [1, 1]),
            (Format::G16_B16R16_2PLANE_444_UNORM, 6, 3, [1, 1]),
        ] {
            let info = FormatInfo::try_from(format).unwrap();
            assert_eq!(
                (info.size, info.channels, info.block_extent),
                (size, channels, vk::Extent2D { width, height }),
                "{format:?}"
            );
        }
        assert!(matches!(
            FormatInfo::try_from(Format::UNDEFINED),
            Err(VkError::InvalidArgument { .. })
        ));
    }

    #[test]
    fn selects_the_aspects_present_in_each_image_format() {
        for (format, expected) in [
            (Format::R8G8B8A8_SRGB, Aspect::COLOR),
            (Format::D32_SFLOAT, Aspect::DEPTH),
            (Format::S8_UINT, Aspect::STENCIL),
            (Format::D24_UNORM_S8_UINT, Aspect::DEPTH | Aspect::STENCIL),
        ] {
            assert_eq!(image_aspect_flags(format), expected, "{format:?}");
        }
    }

    #[test]
    fn classifies_color_formats_for_float_sampled_shaders() {
        for format in [Format::R8G8B8A8_SRGB, Format::R16G16B16A16_SFLOAT, Format::BC6H_UFLOAT_BLOCK] {
            assert!(FormatInfo::try_from(format).unwrap().float_sampled_color, "{format:?}");
        }
        for format in [
            Format::R8G8B8A8_UINT,
            Format::R16G16_SINT,
            Format::R16G16_S10_5_NV,
            Format::R64_SFLOAT,
            Format::D32_SFLOAT,
            Format::G8_B8R8_2PLANE_420_UNORM,
        ] {
            assert!(!FormatInfo::try_from(format).unwrap().float_sampled_color, "{format:?}");
        }
    }
}
