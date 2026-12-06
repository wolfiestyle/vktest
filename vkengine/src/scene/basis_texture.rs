use crate::device::VulkanDevice;
use crate::{SamplerOptions, Texture, VulkanResult};
use ash::vk;
use basisu::{DecodeFlags, SourceFormat, TargetFormat, Transcoder};
use glam::UVec2;
use ktx2::{ColorModel, Reader, SupercompressionScheme, TransferFunction};

struct BasisTexture<'a> {
    transcoder: Transcoder<'a>,
    size: UVec2,
    srgb: bool,
    channels: Channels,
}

pub(crate) struct BasisUpload {
    pub(super) source_format: SourceFormat,
    size: UVec2,
    format: vk::Format,
    levels: Vec<Vec<u8>>,
    swizzle: Option<vk::ComponentMapping>,
}

impl BasisUpload {
    pub(crate) fn prepare(device: &VulkanDevice, bytes: &[u8], expected_srgb: Option<bool>) -> Result<Self, String> {
        let texture = BasisTexture::read(bytes, expected_srgb)?;
        let (target, format) = texture.target(device)?;
        Ok(Self {
            source_format: texture.transcoder.source_format(),
            size: texture.size,
            format,
            levels: texture.transcode(target)?,
            swizzle: texture.swizzle(target),
        })
    }

    pub(crate) fn upload(&self, device: &std::sync::Arc<VulkanDevice>, sampler: SamplerOptions) -> VulkanResult<Texture> {
        let levels: Vec<_> = self.levels.iter().map(Vec::as_slice).collect();
        Texture::from_mip_levels_with_swizzle(device, self.size, self.format, &levels, Some(sampler), self.swizzle)
    }
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Channels {
    R,
    Rg,
    Rgb,
    Rgba,
}

impl Channels {
    fn from_dfd(model: ColorModel, samples: &[ktx2::dfd::SampleInformation]) -> Option<Self> {
        // These channel IDs are scoped to their respective KTX2 DFD color models.
        match (model, samples) {
            (ColorModel::ETC1S, [rgb]) if rgb.channel_type == 0 => Some(Self::Rgb),
            (ColorModel::ETC1S, [red]) if red.channel_type == 3 => Some(Self::R),
            (ColorModel::ETC1S, [rgb, alpha]) if (rgb.channel_type, alpha.channel_type) == (0, 15) => Some(Self::Rgba),
            (ColorModel::ETC1S, [red, green]) if (red.channel_type, green.channel_type) == (3, 4) => Some(Self::Rg),
            (ColorModel::UASTC, [sample]) => match sample.channel_type {
                0 => Some(Self::Rgb),
                3 => Some(Self::Rgba),
                4 => Some(Self::R),
                6 => Some(Self::Rg),
                _ => None,
            },
            _ => None,
        }
    }
}

impl<'a> BasisTexture<'a> {
    fn read(bytes: &'a [u8], expected_srgb: Option<bool>) -> Result<Self, String> {
        let reader = Reader::new(bytes).map_err(|error| format!("invalid KTX2: {error:?}"))?;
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
            return Err("expected a 2D Basis texture with valid dimensions and mip count".into());
        }

        let dfd = reader
            .basic_dfd()
            .ok_or("KTX2 texture is missing its basic data format descriptor")?;
        let model = match (dfd.color_model, header.supercompression_scheme) {
            (Some(model @ ColorModel::ETC1S), Some(SupercompressionScheme::BasisLZ))
            | (Some(model @ ColorModel::UASTC), None | Some(SupercompressionScheme::Zstandard)) => model,
            _ => return Err("expected ETC1S/BasisLZ or UASTC with optional Zstandard".into()),
        };
        let channels = Channels::from_dfd(model, &dfd.sample_information).ok_or("unsupported KHR_texture_basisu channel layout")?;
        let srgb = match dfd.transfer_function {
            Some(TransferFunction::SRGB) => true,
            Some(TransferFunction::Linear) => false,
            _ => return Err("KTX2 texture must use the sRGB or linear transfer function".into()),
        };
        if srgb && channels == Channels::Rg {
            return Err("Basis red-green textures require a linear transfer function".into());
        }
        if expected_srgb.is_some_and(|expected| expected != srgb) {
            return Err("KTX2 transfer function does not match the expected transfer function".into());
        }
        if reader.is_alpha_premultiplied() == Some(true) {
            return Err("material textures require straight alpha".into());
        }
        for (key, bytes) in reader.key_value_data() {
            let value = bytes.strip_suffix(&[0]).unwrap_or(bytes);
            match key {
                "KTXorientation" if value != b"rd" => return Err("KTX2 orientation must be rd".into()),
                "KTXswizzle" if value != b"rgba" => return Err("KTX2 swizzle must be rgba".into()),
                _ => (),
            }
        }
        if model == ColorModel::UASTC {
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
        Ok(Self {
            transcoder,
            size,
            srgb,
            channels,
        })
    }

    pub fn target(&self, device: &VulkanDevice) -> Result<(TargetFormat, vk::Format), String> {
        let features = vk::FormatFeatureFlags::SAMPLED_IMAGE_FILTER_LINEAR;
        let info = device.dev_info();
        select_target(self.transcoder.source_format(), self.channels, self.srgb, |target, format| {
            let enabled = match target {
                TargetFormat::Etc1Rgb | TargetFormat::Etc2Rgba | TargetFormat::EacR11 | TargetFormat::EacRg11 => {
                    info.texture_compression_etc2
                }
                TargetFormat::Bc1Rgb | TargetFormat::Bc3Rgba | TargetFormat::Bc4R | TargetFormat::Bc5Rg | TargetFormat::Bc7Rgba => {
                    info.texture_compression_bc
                }
                TargetFormat::Astc4x4Rgba => info.texture_compression_astc_ldr,
                _ => true,
            };
            enabled
                && self.transcoder.supports(target)
                && device.find_supported_format(&[format], vk::ImageTiling::OPTIMAL, features).is_ok()
                && device.supports_sampled_mips(self.size, format, self.transcoder.level_count())
        })
        .ok_or_else(|| "no supported Vulkan texture format for this texture's dimensions and mip levels".into())
    }

    pub fn swizzle(&self, target: TargetFormat) -> Option<vk::ComponentMapping> {
        if self.transcoder.source_format() == SourceFormat::Etc1s
            && self.channels == Channels::Rg
            && !matches!(target, TargetFormat::EacRg11 | TargetFormat::Bc5Rg)
        {
            // RGBA targets put the second ETC1S slice in alpha.
            return Some(vk::ComponentMapping {
                r: vk::ComponentSwizzle::R,
                g: vk::ComponentSwizzle::A,
                b: vk::ComponentSwizzle::ZERO,
                a: vk::ComponentSwizzle::ONE,
            });
        }
        None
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
    source: SourceFormat, channels: Channels, srgb: bool, mut supported: impl FnMut(TargetFormat, vk::Format) -> bool,
) -> Option<(TargetFormat, vk::Format)> {
    use TargetFormat::*;
    use vk::Format;
    let color = |linear, gamma| if srgb { gamma } else { linear };
    let astc = (Astc4x4Rgba, color(Format::ASTC_4X4_UNORM_BLOCK, Format::ASTC_4X4_SRGB_BLOCK));
    let bc7 = (Bc7Rgba, color(Format::BC7_UNORM_BLOCK, Format::BC7_SRGB_BLOCK));
    let rgba = (Rgba32, color(Format::R8G8B8A8_UNORM, Format::R8G8B8A8_SRGB));
    let etc_rgb = (Etc1Rgb, color(Format::ETC2_R8G8B8_UNORM_BLOCK, Format::ETC2_R8G8B8_SRGB_BLOCK));
    let etc_rgba = (Etc2Rgba, color(Format::ETC2_R8G8B8A8_UNORM_BLOCK, Format::ETC2_R8G8B8A8_SRGB_BLOCK));
    let bc1 = (Bc1Rgb, color(Format::BC1_RGB_UNORM_BLOCK, Format::BC1_RGB_SRGB_BLOCK));
    let bc3 = (Bc3Rgba, color(Format::BC3_UNORM_BLOCK, Format::BC3_SRGB_BLOCK));

    let targets: &[_] = match (source, channels) {
        (SourceFormat::UastcLdr, _) => &[astc, bc7, rgba],
        (SourceFormat::Etc1s, Channels::R) if !srgb => &[
            etc_rgb,
            (EacR11, Format::EAC_R11_UNORM_BLOCK),
            (Bc4R, Format::BC4_UNORM_BLOCK),
            bc7,
            astc,
            bc1,
            rgba,
        ],
        (SourceFormat::Etc1s, Channels::Rg) => &[
            (EacRg11, Format::EAC_R11G11_UNORM_BLOCK),
            (Bc5Rg, Format::BC5_UNORM_BLOCK),
            bc7,
            astc,
            rgba,
        ],
        // Some exporters mark grayscale color textures as RRR. Keep their sRGB sampling and RGB replication.
        (SourceFormat::Etc1s, Channels::Rgb | Channels::R) => &[etc_rgb, bc7, astc, bc1, rgba],
        (SourceFormat::Etc1s, Channels::Rgba) => &[etc_rgba, bc7, astc, bc3, rgba],
        _ => &[],
    };
    targets.iter().copied().find(|&(target, format)| supported(target, format))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn prefers_each_codec_native_format_and_preserves_transfer_function() {
        use SourceFormat::{Etc1s, UastcLdr};
        use TargetFormat::{Astc4x4Rgba, Bc7Rgba, Etc1Rgb, Etc2Rgba, Rgba32};

        assert_eq!(
            select_target(UastcLdr, Channels::Rgba, true, |_, _| true),
            Some((Astc4x4Rgba, vk::Format::ASTC_4X4_SRGB_BLOCK)),
        );
        assert_eq!(
            select_target(UastcLdr, Channels::Rg, false, |target, _| target != Astc4x4Rgba),
            Some((Bc7Rgba, vk::Format::BC7_UNORM_BLOCK)),
        );
        assert_eq!(
            select_target(UastcLdr, Channels::Rgb, false, |target, _| target == Rgba32),
            Some((Rgba32, vk::Format::R8G8B8A8_UNORM)),
        );
        assert_eq!(
            select_target(Etc1s, Channels::Rgb, true, |_, _| true),
            Some((Etc1Rgb, vk::Format::ETC2_R8G8B8_SRGB_BLOCK)),
        );
        assert_eq!(
            select_target(Etc1s, Channels::Rgba, true, |_, _| true),
            Some((Etc2Rgba, vk::Format::ETC2_R8G8B8A8_SRGB_BLOCK)),
        );
        assert_eq!(
            select_target(Etc1s, Channels::Rgba, true, |target, _| target != Etc2Rgba),
            Some((Bc7Rgba, vk::Format::BC7_SRGB_BLOCK)),
        );
        assert_eq!(select_target(Etc1s, Channels::Rgba, true, |_, _| false), None);
    }

    #[test]
    fn uses_specialized_targets_for_etc1s_red_and_red_green() {
        use SourceFormat::Etc1s;
        use TargetFormat::{Bc4R, Bc5Rg, Bc7Rgba, EacR11, EacRg11, Etc1Rgb};

        assert_eq!(
            select_target(Etc1s, Channels::R, false, |target, _| !matches!(target, Etc1Rgb | EacR11)),
            Some((Bc4R, vk::Format::BC4_UNORM_BLOCK)),
        );
        assert_eq!(
            select_target(Etc1s, Channels::R, true, |target, _| target != Etc1Rgb),
            Some((Bc7Rgba, vk::Format::BC7_SRGB_BLOCK)),
        );
        assert_eq!(
            select_target(Etc1s, Channels::Rg, false, |_, _| true),
            Some((EacRg11, vk::Format::EAC_R11G11_UNORM_BLOCK)),
        );
        assert_eq!(
            select_target(Etc1s, Channels::Rg, false, |target, _| target != EacRg11),
            Some((Bc5Rg, vk::Format::BC5_UNORM_BLOCK)),
        );
    }
}
