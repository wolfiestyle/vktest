use std::fs::File;
use std::io::{BufRead, BufReader, Seek};
use std::path::Path;
use std::sync::Arc;

use ash::vk;
use exr::meta::attribute::{Chromaticities, EnvironmentMap, SampleType};
use exr::prelude::{ReadChannels, ReadLayers, RgbaChannels, Sample, Vec2, read};
use glam::UVec2;
use image::error::DecodingError;

use crate::{ImageData, Texture, VkError, VulkanDevice, VulkanResult};

/// A decoded environment image that can be loaded without access to the renderer.
pub struct EnvironmentData(EnvironmentPixels);

enum EnvironmentPixels {
    Image(image::DynamicImage),
    Exr(ExrImage),
}

struct ExrImage {
    image: PackedExr,
    projection: Option<EnvironmentMap>,
    chromaticities: Option<Chromaticities>,
}

struct PackedExr {
    size: UVec2,
    pixels: ExrPixels,
}

enum ExrPixels {
    Half(Vec<[u16; 4]>),
    Float(Vec<[f32; 4]>),
}

impl EnvironmentData {
    /// Decode an environment file. OpenEXR retains its native floating-point sample precision.
    pub fn from_file(path: impl AsRef<Path>) -> VulkanResult<Self> {
        let path = path.as_ref();
        let result = if path.extension().is_some_and(|extension| extension.eq_ignore_ascii_case("exr")) {
            File::open(path)
                .map(BufReader::new)
                .map_err(image::ImageError::IoError)
                .and_then(ExrImage::decode)
                .map(EnvironmentPixels::Exr)
        } else {
            image::open(path).map(EnvironmentPixels::Image)
        };
        result.map(Self).map_err(|source| VkError::EnvironmentImage {
            path: path.to_owned(),
            source,
        })
    }

    pub(super) fn upload_panorama(self, device: &Arc<VulkanDevice>) -> VulkanResult<Texture> {
        match self.0 {
            EnvironmentPixels::Image(image) => Texture::from_dynamicimage(device, &image, false, false, None),
            EnvironmentPixels::Exr(exr) => {
                if exr.projection == Some(EnvironmentMap::Cube) {
                    return Err(VkError::invalid_argument(
                        "SceneRenderer::create_environment_from_data",
                        "environment",
                        "tagged OpenEXR cubemaps require cubemap import",
                    ));
                }
                let (format, bytes) = exr.image.pixels.texture_data();
                tracing::debug!(?exr.projection, ?exr.chromaticities, ?format, "Uploading OpenEXR environment");
                Texture::new(device, exr.image.size, format, ImageData::Single(bytes), None, Default::default())
            }
        }
    }
}

impl ExrImage {
    fn decode(reader: impl BufRead + Seek) -> image::ImageResult<Self> {
        let decoded = read()
            .no_deep_data()
            .largest_resolution_level()
            .rgba_channels(
                PackedExr::allocate,
                |image, position, (r, g, b, a): (Sample, Sample, Sample, Sample)| {
                    if let Ok(image) = image {
                        let index = position.flat_index_for_size(Vec2(image.size.x as usize, image.size.y as usize));
                        match &mut image.pixels {
                            ExrPixels::Half(pixels) => pixels[index] = [r, g, b, a].map(|sample| sample.to_f16().to_bits()),
                            ExrPixels::Float(pixels) => pixels[index] = [r, g, b, a].map(Sample::to_f32),
                        }
                    }
                },
            )
            .first_valid_layer()
            .all_attributes()
            .from_buffered(reader)
            .map_err(decode_error)?;
        Ok(Self {
            image: decoded.layer_data.channel_data.pixels?,
            projection: decoded.layer_data.attributes.environment_map,
            chromaticities: decoded.attributes.chromaticities,
        })
    }
}

impl PackedExr {
    fn allocate(size: Vec2<usize>, channels: &RgbaChannels) -> image::ImageResult<Self> {
        let Vec2(width, height) = size;
        let size = UVec2::new(width.try_into().map_err(decode_error)?, height.try_into().map_err(decode_error)?);
        let count = width
            .checked_mul(height)
            .ok_or_else(|| decode_error("OpenEXR pixel count overflowed"))?;
        let all_half = [&channels.0, &channels.1, &channels.2]
            .into_iter()
            .chain(channels.3.as_ref())
            .all(|channel| channel.sample_type == SampleType::F16);
        let pixels = if all_half {
            ExrPixels::Half(allocate_pixels(count)?)
        } else {
            ExrPixels::Float(allocate_pixels(count)?)
        };
        Ok(Self { size, pixels })
    }
}

impl ExrPixels {
    fn texture_data(&self) -> (vk::Format, &[u8]) {
        match self {
            Self::Half(pixels) => (vk::Format::R16G16B16A16_SFLOAT, bytemuck::cast_slice(pixels)),
            Self::Float(pixels) => (vk::Format::R32G32B32A32_SFLOAT, bytemuck::cast_slice(pixels)),
        }
    }
}

fn allocate_pixels<T: Default + Clone>(count: usize) -> image::ImageResult<Vec<T>> {
    let bytes = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| decode_error("OpenEXR pixel buffer size overflowed"))?;
    image::Limits::default().reserve_usize(bytes)?;
    let mut pixels = Vec::new();
    pixels.try_reserve_exact(count).map_err(decode_error)?;
    pixels.resize(count, T::default());
    Ok(pixels)
}

fn decode_error(error: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> image::ImageError {
    image::ImageError::Decoding(DecodingError::new(image::ImageFormat::OpenExr.into(), error))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use exr::prelude::{Image, IntegerBounds, SpecificChannels, WritableImage, f16};

    use super::*;

    #[test]
    fn reads_the_data_window_and_keeps_half_samples() {
        let values = [f16::from_f32(16.0), f16::from_f32(-0.125), f16::from_f32(0.5)];
        let mut source = Image::from_channels((2, 1), SpecificChannels::rgb(|_: Vec2<usize>| values.into()));
        source.attributes.display_window = IntegerBounds {
            position: Vec2(-1, -1),
            size: Vec2(4, 3),
        };
        source.layer_data.attributes.environment_map = Some(EnvironmentMap::LatitudeLongitude);
        let mut encoded = Cursor::new(Vec::new());
        source.write().to_buffered(&mut encoded).unwrap();
        encoded.set_position(0);

        let exr = ExrImage::decode(encoded).unwrap();
        assert_eq!(exr.image.size, UVec2::new(2, 1));
        assert_eq!(exr.projection, Some(EnvironmentMap::LatitudeLongitude));
        let ExrPixels::Half(pixels) = exr.image.pixels else {
            panic!("expected HALF pixels");
        };
        assert_eq!(pixels, vec![[values[0], values[1], values[2], f16::ONE].map(f16::to_bits); 2]);
    }

    #[test]
    fn widens_mixed_channels_without_rounding_float_samples_to_half() {
        let color = (f16::from_f32(0.25), -0.125_1_f32, 16.001_f32, 0.531_23_f32);
        let source = Image::from_channels((2, 1), SpecificChannels::rgba(|_: Vec2<usize>| color));
        let mut encoded = Cursor::new(Vec::new());
        source.write().to_buffered(&mut encoded).unwrap();
        encoded.set_position(0);

        let exr = ExrImage::decode(encoded).unwrap();
        let ExrPixels::Float(pixels) = exr.image.pixels else {
            panic!("expected FLOAT pixels");
        };
        assert_eq!(pixels, vec![[0.25, color.1, color.2, color.3]; 2]);
    }
}
