use crate::device::VulkanDevice;
use ash::vk;
use basisu::{DecodeFlags, SourceFormat, TargetFormat, Transcoder};
use glam::UVec2;
use gltf_import::ImageData;
use ktx2::{ColorModel, Reader, SupercompressionScheme, TransferFunction};

pub(crate) struct BasisTexture<'a> {
    transcoder: Transcoder<'a>,
    pub size: UVec2,
    srgb: bool,
}

impl<'a> BasisTexture<'a> {
    pub fn read(image: &'a ImageData, expected_srgb: Option<bool>) -> Result<Self, String> {
        let bytes = match image {
            ImageData::Ktx2(bytes) => bytes,
            ImageData::Missing(error) => return Err(error.to_string()),
            _ => return Err("KHR_texture_basisu expects a KTX2 image".into()),
        };
        let reader = Reader::new(bytes.as_slice()).map_err(|error| format!("invalid KTX2: {error:?}"))?;
        let header = reader.header();
        let size = UVec2::new(header.pixel_width, header.pixel_height);
        if header.format.is_some()
            || header.pixel_depth != 0
            || header.layer_count != 0
            || header.face_count != 1
            || size.min_element() == 0
            || size.x.checked_mul(size.y).is_none()
            || !size.x.is_multiple_of(4)
            || !size.y.is_multiple_of(4)
            || !(1..=size.max_element().ilog2() + 1).contains(&header.level_count)
        {
            return Err("KHR_texture_basisu expects a 2D Basis texture with valid dimensions and mip count".into());
        }

        match (reader.color_model(), header.supercompression_scheme) {
            (Some(ColorModel::ETC1S), Some(SupercompressionScheme::BasisLZ))
            | (Some(ColorModel::UASTC), None | Some(SupercompressionScheme::Zstandard)) => (),
            _ => return Err("KHR_texture_basisu expects ETC1S/BasisLZ or UASTC with optional Zstandard".into()),
        }
        let srgb = match reader.transfer_function() {
            Some(TransferFunction::SRGB) => true,
            Some(TransferFunction::Linear) => false,
            _ => return Err("KTX2 texture must use the sRGB or linear transfer function".into()),
        };
        if expected_srgb.is_some_and(|expected| expected != srgb) {
            return Err("KTX2 transfer function does not match the glTF material slot".into());
        }
        if reader.is_alpha_premultiplied() == Some(true) {
            return Err("glTF material textures require straight alpha".into());
        }
        for (key, bytes) in reader.key_value_data() {
            let value = bytes.strip_suffix(&[0]).unwrap_or(bytes);
            match key {
                "KTXorientation" if value != b"rd" => return Err("glTF KTX2 orientation must be rd".into()),
                "KTXswizzle" if value != b"rgba" => return Err("glTF KTX2 swizzle must be rgba".into()),
                _ => (),
            }
        }
        if reader.color_model() == Some(ColorModel::UASTC) {
            for (level, data) in reader.levels().enumerate() {
                let width = (size.x >> level).max(1).div_ceil(4);
                let height = (size.y >> level).max(1).div_ceil(4);
                let expected = u64::from(width) * u64::from(height) * 16;
                if data.uncompressed_byte_length != expected
                    || (header.supercompression_scheme.is_none() && data.data.len() as u64 != expected)
                {
                    return Err(format!("UASTC mip {level} byte length does not match its dimensions"));
                }
            }
        }

        let transcoder = Transcoder::new(bytes).map_err(|error| format!("Basis Universal: {error:?}"))?;
        if !matches!(transcoder.source_format(), SourceFormat::Etc1s | SourceFormat::UastcLdr) || transcoder.is_video() {
            return Err("unsupported Basis Universal image".into());
        }
        Ok(Self { transcoder, size, srgb })
    }

    pub fn target(&self, device: &VulkanDevice) -> Result<(TargetFormat, vk::Format), String> {
        let features = vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        select_target(
            self.srgb,
            device.dev_info.texture_compression_bc,
            device.dev_info.texture_compression_astc_ldr,
            |target, format| {
                self.transcoder.supports(target)
                    && device.find_supported_format(&[format], vk::ImageTiling::OPTIMAL, features).is_ok()
                    && device.supports_sampled_mips(self.size, format, self.transcoder.level_count())
            },
        )
        .ok_or_else(|| "no supported Vulkan texture format for this texture's dimensions and mip levels".into())
    }

    pub fn transcode(&self, target: TargetFormat) -> Result<Vec<Vec<u8>>, String> {
        (0..self.transcoder.level_count())
            .map(|level| {
                self.transcoder
                    .transcode(level, target, DecodeFlags::NONE)
                    .map_err(|error| format!("Basis Universal mip {level}: {error:?}"))
            })
            .collect()
    }
}

fn select_target(
    srgb: bool, bc: bool, astc: bool, mut supported: impl FnMut(TargetFormat, vk::Format) -> bool,
) -> Option<(TargetFormat, vk::Format)> {
    use vk::Format;
    let color = |linear, gamma| if srgb { gamma } else { linear };
    [
        (bc, TargetFormat::Bc7Rgba, color(Format::BC7_UNORM_BLOCK, Format::BC7_SRGB_BLOCK)),
        (
            astc,
            TargetFormat::Astc4x4Rgba,
            color(Format::ASTC_4X4_UNORM_BLOCK, Format::ASTC_4X4_SRGB_BLOCK),
        ),
        (true, TargetFormat::Rgba32, color(Format::R8G8B8A8_UNORM, Format::R8G8B8A8_SRGB)),
    ]
    .into_iter()
    .find_map(|(enabled, target, format)| (enabled && supported(target, format)).then_some((target, format)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn selects_only_enabled_supported_formats_and_preserves_transfer_function() {
        assert_eq!(
            select_target(true, true, true, |_, _| true),
            Some((TargetFormat::Bc7Rgba, vk::Format::BC7_SRGB_BLOCK)),
        );
        assert_eq!(
            select_target(false, false, true, |_, _| true),
            Some((TargetFormat::Astc4x4Rgba, vk::Format::ASTC_4X4_UNORM_BLOCK)),
        );
        assert_eq!(
            select_target(true, true, false, |target, _| target != TargetFormat::Bc7Rgba),
            Some((TargetFormat::Rgba32, vk::Format::R8G8B8A8_SRGB)),
        );
        assert_eq!(select_target(true, true, true, |_, _| false), None);
    }
}
