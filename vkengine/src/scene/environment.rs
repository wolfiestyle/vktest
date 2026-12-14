use std::fs::File;
use std::io::{BufRead, BufReader, Seek};
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use ash::vk;
use exr::block::reader::Reader;
use exr::meta::attribute::{Chromaticities, EnvironmentMap, SampleType};
use exr::prelude::{ReadChannels, ReadLayers, RgbaChannels, Sample, Vec2, f16, read};
use glam::{UVec2, Vec4};
use image::error::DecodingError;

use crate::baker::PanoramaProjection;
use crate::device::upload::TextureBatch;
use crate::{CubeData, ImageData, Texture, TextureOptions, VkError, VulkanDevice, VulkanResult};

mod radiance;

/// A decoded environment image that can be loaded without access to the renderer.
pub struct EnvironmentData(EnvironmentPixels);

enum EnvironmentPixels {
    Image(image::DynamicImage),
    Exr(ExrImage),
}

pub(super) enum UploadedEnvironment {
    Panorama(Texture, PanoramaProjection),
    Cubemap(Texture),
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
    /// Decode an environment file. OpenEXR retains its native sample precision and Radiance HDR decodes to linear RGB32F.
    pub fn from_file(path: impl AsRef<Path>) -> VulkanResult<Self> {
        Self::from_file_with_worker_limit(path, usize::MAX)
    }

    /// Limit parallel EXR block and HDR scanline decoding when sharing the pool
    /// with other asset loads. A limit of zero requests one worker.
    pub fn from_file_with_worker_limit(path: impl AsRef<Path>, workers: usize) -> VulkanResult<Self> {
        let started = Instant::now();
        let workers = workers.max(1);
        let path = path.as_ref();
        let extension = path.extension().unwrap_or_default();
        let open = || File::open(path).map(BufReader::new).map_err(image::ImageError::IoError);
        let result = if extension.eq_ignore_ascii_case("exr") {
            open()
                .and_then(|reader| ExrImage::decode(reader, workers))
                .map(EnvironmentPixels::Exr)
        } else if extension.eq_ignore_ascii_case("hdr") {
            open()
                .and_then(|reader| radiance::decode(reader, workers))
                .map(EnvironmentPixels::Image)
        } else {
            image::open(path).map(EnvironmentPixels::Image)
        };
        let pixels = result.map_err(|source| VkError::EnvironmentImage {
            path: path.to_owned(),
            source,
        })?;
        tracing::info!(path = %path.display(), elapsed = ?started.elapsed(), "Decoded environment image");
        Ok(Self(pixels))
    }

    pub(super) fn cube_format(&self) -> vk::Format {
        if let EnvironmentPixels::Exr(exr) = &self.0
            && exr.projection == Some(EnvironmentMap::Cube)
        {
            exr.image.pixels.texture_data().0
        } else {
            crate::baker::CUBEMAP_FORMAT
        }
    }

    pub(super) fn upload(
        self, device: &Arc<VulkanDevice>, max_size: Option<u32>, batch: Option<&mut TextureBatch>,
    ) -> VulkanResult<UploadedEnvironment> {
        match self.0 {
            EnvironmentPixels::Image(image) => {
                let texture = Texture::from_dynamicimage_in(device, &image, false, false, None, batch)?;
                Ok(UploadedEnvironment::Panorama(texture, PanoramaProjection::Legacy))
            }
            EnvironmentPixels::Exr(exr) => exr.upload(device, max_size, batch),
        }
    }
}

impl ExrImage {
    fn decode(reader: impl BufRead + Seek + Send, worker_limit: usize) -> image::ImageResult<Self> {
        let chunks = Reader::read_from_buffered(reader, false).map_err(decode_error)?;
        let Some((sample, alpha)) = Self::block_layout(chunks.headers()) else {
            tracing::debug!("Using generic OpenEXR channel reader");
            return Self::decode_generic(chunks);
        };
        let header = &chunks.headers()[0];
        let projection = header.own_attributes.environment_map;
        let chromaticities = header.shared_attributes.chromaticities;
        let mut image = PackedExr::with_size(header.layer_size, sample == SampleType::F16)?;
        let size = image.size;
        let started = Instant::now();
        use rayon::prelude::*;
        // exr's parallel reader creates a private pool. Stream chunks through the
        // current pool and serialize writes since malformed blocks can overlap.
        let metadata = chunks.meta_data().clone();
        let pixels = std::sync::Mutex::new(&mut image.pixels);
        // Like largest_resolution_level(), only consume level zero for tiled files.
        let chunks = chunks
            .filter_chunks(false, |_, _, block| block.level == Vec2(0, 0))
            .map_err(decode_error)?;
        // Limit simultaneous block buffers and leave workers for model imports.
        let workers = chunks.len().min(rayon::current_num_threads().min(worker_limit));
        let chunks = std::sync::Mutex::new(chunks);
        (0..workers)
            .into_par_iter()
            .try_for_each(|_| -> exr::error::UnitResult {
                loop {
                    let Some(chunk) = chunks.lock().unwrap().next() else {
                        return Ok(());
                    };
                    let block = exr::block::UncompressedBlock::decompress_chunk(chunk?, &metadata, false)?;
                    match &mut **pixels.lock().unwrap() {
                        ExrPixels::Half(pixels) => pack_block(pixels, size, &block, alpha, f16::ONE.to_bits()),
                        ExrPixels::Float(pixels) => pack_block(pixels, size, &block, alpha, 1.0),
                    }?;
                }
            })
            .map_err(decode_error)?;
        tracing::debug!(?size, ?sample, alpha, workers, elapsed = ?started.elapsed(), "Decoded OpenEXR blocks");
        Self::from_pixels(image, projection, chromaticities)
    }

    fn block_layout(headers: &[exr::meta::header::Header]) -> Option<(SampleType, bool)> {
        let [header] = headers else { return None };
        if header.deep || header.channels.list.iter().any(|channel| channel.sampling != Vec2(1, 1)) {
            return None;
        }
        let sample = header.channels.uniform_sample_type?;
        if !matches!(sample, SampleType::F16 | SampleType::F32) {
            return None;
        }
        // OpenEXR stores channels alphabetically. Leave other channel sets to
        // the generic reader, including files with auxiliary or named layers.
        let (alpha, b, g, r) = match header.channels.list.as_slice() {
            [a, b, g, r] if a.name.eq("A") => (true, b, g, r),
            [b, g, r] => (false, b, g, r),
            _ => return None,
        };
        (b.name.eq("B") && g.name.eq("G") && r.name.eq("R")).then_some((sample, alpha))
    }

    fn decode_generic(chunks: Reader<impl BufRead + Seek>) -> image::ImageResult<Self> {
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
            .non_parallel()
            .from_chunks(chunks)
            .map_err(decode_error)?;
        let image = decoded.layer_data.channel_data.pixels?;
        let projection = decoded.layer_data.attributes.environment_map;
        Self::from_pixels(image, projection, decoded.attributes.chromaticities)
    }

    fn from_pixels(
        image: PackedExr, projection: Option<EnvironmentMap>, chromaticities: Option<Chromaticities>,
    ) -> image::ImageResult<Self> {
        match projection {
            Some(EnvironmentMap::Cube) if image.size.x.checked_mul(6) != Some(image.size.y) => {
                return Err(decode_error("OpenEXR CUBE data window must be N pixels wide and 6*N pixels high"));
            }
            Some(EnvironmentMap::LatitudeLongitude) if image.size.y.checked_mul(2) != Some(image.size.x) => {
                return Err(decode_error("OpenEXR LATLONG data window must be twice as wide as it is high"));
            }
            _ => {}
        }
        Ok(Self {
            image,
            projection,
            chromaticities,
        })
    }

    fn upload(
        self, device: &Arc<VulkanDevice>, max_size: Option<u32>, batch: Option<&mut TextureBatch>,
    ) -> VulkanResult<UploadedEnvironment> {
        let Self {
            image,
            projection,
            chromaticities,
        } = self;
        tracing::debug!(?projection, ?chromaticities, size = ?image.size, "Uploading OpenEXR environment");
        if projection == Some(EnvironmentMap::Cube) {
            let face_size = image.size.x.min(max_size.unwrap_or(image.size.x));
            if face_size == 0 {
                return Err(VkError::invalid_argument(
                    "SceneRenderer::create_environment_from_data",
                    "max_size",
                    "cubemap face size must be nonzero",
                ));
            }
            let pixels = image.pixels.into_cube_faces(image.size.x as usize, face_size as usize)?;
            let (format, bytes) = pixels.texture_data();
            let face_bytes = bytes.len() / 6;
            let faces = std::array::from_fn(|face| &bytes[face * face_bytes..(face + 1) * face_bytes]);
            let cubemap = Texture::new_in(
                device,
                UVec2::splat(face_size),
                format,
                ImageData::Cube(CubeData::from_array(faces)),
                None,
                TextureOptions {
                    gen_mipmaps: true,
                    ..Default::default()
                },
                batch,
            )?;
            tracing::debug!(face_size, ?format, "Uploaded OpenEXR cubemap");
            return Ok(UploadedEnvironment::Cubemap(cubemap));
        }
        let (format, bytes) = image.pixels.texture_data();
        let texture = Texture::new_in(
            device,
            image.size,
            format,
            ImageData::Single(bytes),
            None,
            Default::default(),
            batch,
        )?;
        let mapping = if projection == Some(EnvironmentMap::LatitudeLongitude) {
            PanoramaProjection::OpenExr
        } else {
            PanoramaProjection::Legacy
        };
        Ok(UploadedEnvironment::Panorama(texture, mapping))
    }
}

impl PackedExr {
    fn allocate(size: Vec2<usize>, channels: &RgbaChannels) -> image::ImageResult<Self> {
        let all_half = [&channels.0, &channels.1, &channels.2]
            .into_iter()
            .chain(channels.3.as_ref())
            .all(|channel| channel.sample_type == SampleType::F16);
        Self::with_size(size, all_half)
    }

    fn with_size(size: Vec2<usize>, all_half: bool) -> image::ImageResult<Self> {
        let Vec2(width, height) = size;
        let size = UVec2::new(width.try_into().map_err(decode_error)?, height.try_into().map_err(decode_error)?);
        let count = width
            .checked_mul(height)
            .ok_or_else(|| decode_error("OpenEXR pixel count overflowed"))?;
        let pixels = if all_half {
            ExrPixels::Half(allocate_pixels(count)?)
        } else {
            ExrPixels::Float(allocate_pixels(count)?)
        };
        Ok(Self { size, pixels })
    }
}

impl ExrPixels {
    fn into_cube_faces(self, source_size: usize, face_size: usize) -> VulkanResult<Self> {
        fn prepare<T: Copy>(
            mut pixels: Vec<T>, source_size: usize, face_size: usize, unpack: impl Fn(T) -> Vec4, pack: impl Fn(Vec4) -> T,
        ) -> VulkanResult<Vec<T>> {
            for (face, pixels) in pixels.chunks_exact_mut(source_size * source_size).enumerate() {
                // OpenEXR stores layers in Vulkan order with X/Z faces mirrored in X
                // and Y faces mirrored in Y. See OpenEXR's ImfEnvmap.h cube diagram.
                if matches!(face, 2 | 3) {
                    for row in 0..source_size / 2 {
                        let top = row * source_size;
                        let bottom = (source_size - 1 - row) * source_size;
                        let (before_bottom, from_bottom) = pixels.split_at_mut(bottom);
                        before_bottom[top..top + source_size].swap_with_slice(&mut from_bottom[..source_size]);
                    }
                } else {
                    for row in pixels.chunks_exact_mut(source_size) {
                        row.reverse();
                    }
                }
            }
            if source_size == face_size {
                return Ok(pixels);
            }

            let mut resized = Vec::new();
            let count = 6 * face_size * face_size;
            resized
                .try_reserve_exact(count)
                .map_err(|source| VkError::TextureConversionAllocation {
                    bytes: count * std::mem::size_of::<T>(),
                    source,
                })?;
            let scale = (source_size - 1) as f32 / face_size as f32;
            let source_coord = |coord: usize| {
                let pos = (coord as f32 + 0.5) * scale;
                let low = pos as usize;
                (low, (low + 1).min(source_size - 1), pos.fract())
            };
            for face in pixels.chunks_exact(source_size * source_size) {
                for y in 0..face_size {
                    let (top, bottom, ty) = source_coord(y);
                    for x in 0..face_size {
                        let (left, right, tx) = source_coord(x);
                        let sample = |y, x| unpack(face[y * source_size + x]);
                        let upper = sample(top, left).lerp(sample(top, right), tx);
                        let lower = sample(bottom, left).lerp(sample(bottom, right), tx);
                        resized.push(pack(upper.lerp(lower, ty)));
                    }
                }
            }
            Ok(resized)
        }

        match self {
            Self::Half(pixels) => prepare(
                pixels,
                source_size,
                face_size,
                |pixel| Vec4::from_array(pixel.map(|value| f16::from_bits(value).to_f32())),
                |pixel| pixel.to_array().map(|value| f16::from_f32(value).to_bits()),
            )
            .map(Self::Half),
            Self::Float(pixels) => prepare(pixels, source_size, face_size, Vec4::from_array, |pixel| pixel.to_array()).map(Self::Float),
        }
    }

    fn texture_data(&self) -> (vk::Format, &[u8]) {
        match self {
            Self::Half(pixels) => (vk::Format::R16G16B16A16_SFLOAT, bytemuck::cast_slice(pixels)),
            Self::Float(pixels) => (vk::Format::R32G32B32A32_SFLOAT, bytemuck::cast_slice(pixels)),
        }
    }
}

// Each native-endian row contains contiguous [A,] B, G, R planes. Block
// coordinates are relative to the data window, even for nonzero layer origins.
fn pack_block<T: bytemuck::Pod>(
    pixels: &mut [[T; 4]], size: UVec2, block: &exr::block::UncompressedBlock, alpha: bool, opaque: T,
) -> exr::error::UnitResult {
    let Vec2(x, y) = block.index.pixel_position;
    let Vec2(w, h) = block.index.pixel_size;
    let width = size.x as usize;
    let height = size.y as usize;
    // The full RGBA allocation has already passed checked byte-size limits.
    if w == 0 || h == 0 || w > width || h > height || x > width - w || y > height - h || block.index.level != Vec2(0, 0) {
        return Err(exr::error::Error::Invalid("invalid OpenEXR block bounds".into()));
    }
    let stride = w * if alpha { 4 } else { 3 };
    if block.data.len() != stride * h * size_of::<T>() {
        return Err(exr::error::Error::Invalid("invalid OpenEXR block length".into()));
    }
    // A byte allocation need not satisfy the alignment of the sample type.
    let aligned;
    let samples: &[T] = match bytemuck::try_cast_slice(&block.data) {
        Ok(samples) => samples,
        Err(_) => {
            aligned = bytemuck::allocation::pod_collect_to_vec(&block.data);
            &aligned
        }
    };
    for (dy, row) in samples.chunks_exact(stride).enumerate() {
        let offset = (y + dy) * width + x;
        let dest = &mut pixels[offset..offset + w];
        let (a, bgr) = row.split_at(stride - 3 * w);
        let (b, gr) = bgr.split_at(w);
        let (g, r) = gr.split_at(w);
        for i in 0..w {
            dest[i] = [r[i], g[i], b[i], if alpha { a[i] } else { opaque }];
        }
    }
    Ok(())
}

fn allocate_pixels<T: bytemuck::Zeroable>(count: usize) -> image::ImageResult<Vec<T>> {
    let bytes = count
        .checked_mul(std::mem::size_of::<T>())
        .ok_or_else(|| decode_error("OpenEXR pixel buffer size overflowed"))?;
    image::Limits::default().reserve_usize(bytes)?;
    bytemuck::allocation::try_zeroed_vec(count).map_err(|_| decode_error("OpenEXR pixel allocation failed"))
}

fn decode_error(error: impl Into<Box<dyn std::error::Error + Send + Sync>>) -> image::ImageError {
    image::ImageError::Decoding(DecodingError::new(image::ImageFormat::OpenExr.into(), error))
}

#[cfg(test)]
mod tests {
    use std::io::Cursor;

    use exr::prelude::{Image, IntegerBounds, SpecificChannels, WritableImage};

    use super::*;

    #[cfg(all(feature = "winit", any(target_os = "windows", target_os = "linux")))]
    #[test]
    #[ignore = "requires Vulkan and a window system"]
    #[allow(deprecated)]
    fn async_environment_readback() -> Result<(), Box<dyn std::error::Error>> {
        use crate::device::upload::readback;
        use crate::scene::{DiffuseIrradiance, EnvironmentOptions, SceneRenderer};
        #[cfg(target_os = "windows")]
        use winit::platform::windows::EventLoopBuilderExtWindows;
        #[cfg(target_os = "linux")]
        use winit::platform::x11::EventLoopBuilderExtX11;
        use winit::{event_loop::EventLoop, window::Window};
        let _ = tracing_subscriber::fmt().with_max_level(tracing::Level::WARN).try_init();
        let events = EventLoop::builder().with_any_thread(true).build()?;
        let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
        let mut renderer = SceneRenderer::new(window, "Environment readback", Default::default())?;
        renderer.set_bake_diffuse_irradiance_variants(true);
        let options = EnvironmentOptions { max_size: Some(31) };
        let input = |cube| {
            if cube {
                let pixels = (0..6 * 16 * 16).map(|i| [i as f32 / 100.0, (i % 17) as f32, 1.0, 1.0]).collect();
                EnvironmentData(EnvironmentPixels::Exr(ExrImage {
                    projection: Some(EnvironmentMap::Cube),
                    chromaticities: None,
                    image: PackedExr {
                        size: UVec2::new(16, 96),
                        pixels: ExrPixels::Float(pixels),
                    },
                }))
            } else {
                EnvironmentData(EnvironmentPixels::Image(image::DynamicImage::ImageRgb32F(
                    image::ImageBuffer::from_fn(91, 47, |x, y| image::Rgb([x as f32 / 20.0, y as f32 / 12.0, ((x + y) % 17) as f32])),
                )))
            }
        };
        let read = |renderer: &SceneRenderer, id: crate::scene::EnvironmentId| -> VulkanResult<Vec<Vec<u8>>> {
            let env = &renderer.environments[&id.index];
            let mut outputs = vec![
                readback(env.skybox.image())?,
                readback(env.prefiltered.image())?,
                readback(renderer.brdf_lut.as_ref().unwrap().image())?,
            ];
            for mode in DiffuseIrradiance::ALL {
                outputs.push(readback(env.irradiance(mode).texture().image())?);
            }
            Ok(outputs)
        };
        for cube in [false, true] {
            let reference = renderer.create_environment_from_data(input(cube), options)?;
            let expected = read(&renderer, reference)?;
            renderer.unload_environment(reference)?;
            renderer.brdf_lut = None;
            for allow_compute in [true, false] {
                let mut bake = renderer.environment_bake()?.submit_inner(input(cube), options, allow_compute)?;
                let id = loop {
                    if let Some(id) = renderer.poll_environment_bake(&mut bake)? {
                        break id;
                    }
                    std::thread::yield_now();
                };
                assert!(renderer.poll_environment_bake(&mut bake).is_err());
                let actual = read(&renderer, id)?;
                for (name, (a, b)) in ["sky", "prefilter", "BRDF", "irradiance", "SH2", "SH4"]
                    .into_iter()
                    .zip(expected.iter().zip(&actual))
                {
                    assert_eq!(a.len(), b.len());
                    let differences = a.iter().zip(b).filter(|(x, y)| x != y).count();
                    println!(
                        "cube={cube} allow_compute={allow_compute} {name}: {differences} differing bytes of {}",
                        a.len()
                    );
                    assert_eq!(differences, 0);
                }
                renderer.unload_environment(id)?;
                renderer.brdf_lut = None;
            }
        }
        drop(renderer.environment_bake()?.submit(input(false), options)?);
        Ok(())
    }

    #[test]
    fn decodes_both_radiance_signatures_as_linear_float_pixels() {
        for signature in ["#?RADIANCE", "#?RGBE"] {
            let mut encoded = format!("{signature}\nFORMAT=32-bit_rle_rgbe\n\n-Y 1 +X 2\n").into_bytes();
            encoded.extend_from_slice(&[128, 8, 1, 133, 0, 0, 0, 0]);
            let image::DynamicImage::ImageRgb32F(pixels) = radiance::decode(Cursor::new(encoded), 4).unwrap() else {
                panic!("expected linear RGB32F pixels");
            };
            assert_eq!(pixels.dimensions(), (2, 1));
            assert_eq!(pixels.into_raw(), [16.0, 1.0, 0.125, 0.0, 0.0, 0.0]);
        }
    }

    #[test]
    fn rejects_invalid_and_unsupported_radiance_headers() {
        for (signature, format) in [("#?INVALID", "32-bit_rle_rgbe"), ("#?RGBE", "32-bit_rle_xyze")] {
            let encoded = format!("{signature}\nFORMAT={format}\n\n-Y 1 +X 1\n\0\0\0\0");
            assert!(radiance::decode(Cursor::new(encoded), 4).is_err());
        }
    }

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

        let exr = ExrImage::decode(encoded, 4).unwrap();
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

        let reader = Reader::read_from_buffered(Cursor::new(encoded.get_ref()), false).unwrap();
        assert!(ExrImage::block_layout(reader.headers()).is_none());
        let exr = ExrImage::decode(encoded, 4).unwrap();
        let ExrPixels::Float(pixels) = exr.image.pixels else {
            panic!("expected FLOAT pixels");
        };
        assert_eq!(pixels, vec![[0.25, color.1, color.2, color.3]; 2]);
    }

    #[test]
    fn repacks_tagged_cube_faces_with_native_samples_and_orientation() {
        let mut source = Image::from_channels(
            (2, 12),
            SpecificChannels::rgb(|Vec2(x, y): Vec2<usize>| (f16::from_f32((y * 2 + x) as f32), f16::ONE, f16::ZERO)),
        );
        source.layer_data.attributes.environment_map = Some(EnvironmentMap::Cube);
        source.layer_data.attributes.layer_position = Vec2(-3, 7);
        source.attributes.display_window = IntegerBounds {
            position: Vec2(-4, 6),
            size: Vec2(4, 14),
        };
        let mut encoded = Cursor::new(Vec::new());
        source.write().to_buffered(&mut encoded).unwrap();
        encoded.set_position(0);

        let exr = ExrImage::decode(encoded, 4).unwrap();
        assert_eq!(exr.projection, Some(EnvironmentMap::Cube));
        assert_eq!(exr.image.size, UVec2::new(2, 12));
        let ExrPixels::Half(faces) = exr.image.pixels.into_cube_faces(2, 2).unwrap() else {
            panic!("expected HALF pixels");
        };
        let labels: Vec<_> = faces.iter().map(|pixel| f16::from_bits(pixel[0]).to_f32() as u32).collect();
        assert_eq!(
            labels,
            [1, 0, 3, 2, 5, 4, 7, 6, 10, 11, 8, 9, 14, 15, 12, 13, 17, 16, 19, 18, 21, 20, 23, 22]
        );
    }

    #[test]
    fn downsampling_a_cube_preserves_hdr_values_and_face_boundaries() {
        let source = (0..24)
            .map(|index| [(index / 4) as f32 * 32.0 + (index % 4) as f32, -0.25, 2.001, 1.0])
            .collect();
        let ExrPixels::Float(faces) = ExrPixels::Float(source).into_cube_faces(2, 1).unwrap() else {
            panic!("expected FLOAT pixels");
        };
        assert_eq!(
            faces,
            (0..6).map(|face| [face as f32 * 32.0 + 1.5, -0.25, 2.001, 1.0]).collect::<Vec<_>>()
        );
    }

    #[test]
    fn validates_tagged_data_windows_and_accepts_untagged_images() {
        for (projection, error) in [
            (Some(EnvironmentMap::Cube), "OpenEXR CUBE data window"),
            (Some(EnvironmentMap::LatitudeLongitude), "OpenEXR LATLONG data window"),
            (None, ""),
        ] {
            let mut source = Image::from_channels((2, 2), SpecificChannels::rgb(|_: Vec2<usize>| (0.0_f32, 0.0_f32, 0.0_f32)));
            source.layer_data.attributes.environment_map = projection;
            let mut encoded = Cursor::new(Vec::new());
            source.write().to_buffered(&mut encoded).unwrap();
            encoded.set_position(0);
            match ExrImage::decode(encoded, 4) {
                Ok(exr) => assert!(exr.projection.is_none() && projection.is_none()),
                Err(err) => assert!(!error.is_empty() && err.to_string().contains(error), "{err}"),
            }
        }
    }
}

#[cfg(test)]
mod profile;
