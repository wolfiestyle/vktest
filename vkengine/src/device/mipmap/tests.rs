use super::super::upload::readback;
use super::*;
use crate::window_surface::Surface;
use std::time::Instant;
use vk::Format as F;
use winit::{event_loop::EventLoop, window::Window};

fn pixels(params: ImageParams) -> Vec<u8> {
    let mut seed = 42u32;
    let mut bytes = Vec::new();
    for _ in 0..params.width * params.height * 4 {
        seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
        let value = seed as f32 / u32::MAX as f32 * 8.0 - 2.0;
        match params.format {
            F::R16G16B16A16_UNORM => bytes.extend_from_slice(&((seed >> 16) as u16).to_ne_bytes()),
            F::R16G16B16A16_SFLOAT => bytes.extend_from_slice(&half::f16::from_f32(value).to_ne_bytes()),
            F::R32G32B32A32_SFLOAT => bytes.extend_from_slice(&value.to_ne_bytes()),
            _ => bytes.push((seed >> 24) as u8),
        }
    }
    bytes
}

// Compare in code values for UNORM, absolute linear units for HDR.
fn check(params: ImageParams, expected: &[u8], actual: &[u8]) -> (f32, usize) {
    let stride = FormatInfo::try_from(params.format).unwrap().size / 4;
    let base = params.width as usize * params.height as usize * 4 * stride;
    assert_eq!(expected.len(), actual.len());
    assert!(expected[..base] == actual[..base]);
    let decode = |v: &[u8]| match params.format {
        F::R16G16B16A16_UNORM => u16::from_ne_bytes(v.try_into().unwrap()) as f32,
        F::R16G16B16A16_SFLOAT => half::f16::from_ne_bytes(v.try_into().unwrap()).to_f32(),
        F::R32G32B32A32_SFLOAT => f32::from_ne_bytes(v.try_into().unwrap()),
        _ => v[0] as f32,
    };
    let mut max = 0.0f32;
    let mut different = 0;
    for (a, b) in expected[base..].chunks_exact(stride).zip(actual[base..].chunks_exact(stride)) {
        let error = (decode(a) - decode(b)).abs();
        assert!(error.is_finite());
        max = max.max(error);
        different += usize::from(a != b);
    }
    (max, different)
}

// Regenerate the chain after a completed upload. Discard all but the base
// level. Timestamp just the mip commands, excluding upload and submission.
fn gpu_time(image: &VkImage, compute: bool) -> VulkanResult<u64> {
    let device = image.device();
    let info = vk::QueryPoolCreateInfo::default()
        .query_type(vk::QueryType::TIMESTAMP)
        .query_count(2);
    let pool = unsafe { info.create_owned(device) }?;
    let commands = device.begin_one_time_commands()?;
    let cmd = commands.buffer();
    let mut batch = TextureBatch::new(cmd);
    let chain = device.mip_kernel(image.props).and_then(|kernel| MipChain::prepare(image, kernel));
    assert_eq!(chain.is_some(), compute);
    let mut ticks = [0u64; 2];
    // SAFETY: The preceding upload finished, and the image and query pool
    // remain private to this test through the blocking submission.
    unsafe {
        pool.cmd_reset(cmd, 0, 2);
        let range = image.props.subresource_range();
        let base = ImageState {
            access: vk::AccessFlags2::MEMORY_WRITE,
            ..ImageState::SAMPLED
        };
        if !compute {
            let rest = range.base_mip_level(1).level_count(image.props.mip_levels - 1);
            device.transition_image_layout(cmd, **image, rest, ImageState::UNDEFINED, ImageState::BLIT_DST);
        }
        pool.cmd_write_timestamp(cmd, vk::PipelineStageFlags2::ALL_COMMANDS, 0);
        if let Some(chain) = chain {
            chain.record(image, &mut batch, base);
        } else {
            image.cmd_generate_mipmaps(cmd, base);
        }
        pool.cmd_write_timestamp(cmd, vk::PipelineStageFlags2::BOTTOM_OF_PIPE, 1);
        commands.submit_and_wait()?;
        pool.get_results(0, &mut ticks, vk::QueryResultFlags::TYPE_64 | vk::QueryResultFlags::WAIT)?;
    }
    Ok(
        (crate::engine::elapsed_timestamp_ticks(ticks, device.dev_info.timestamp_valid_bits) as f64
            * device.dev_info.timestamp_period as f64) as u64,
    )
}

#[test]
#[ignore = "requires a Vulkan GPU with timestamps and a window system"]
fn compute_mipmaps() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "windows")]
    use winit::platform::windows::EventLoopBuilderExtWindows;
    #[cfg(target_os = "linux")]
    use winit::platform::x11::EventLoopBuilderExtX11;
    let _ = tracing_subscriber::fmt().with_max_level(tracing::Level::WARN).try_init();
    let events = EventLoop::builder().with_any_thread(true).build()?;
    #[allow(deprecated)]
    let window = events.create_window(Window::default_attributes().with_visible(false))?;
    let surface = Surface::new(Arc::new(window), "Compute mipmaps")?;
    let blit = Arc::new(VulkanDevice::new(&surface, DeviceSelection::default())?);
    let compute = Arc::new(VulkanDevice::new(&surface, DeviceSelection::default())?);
    assert_ne!(compute.dev_info.timestamp_valid_bits, 0);
    for slot in &blit.mip_pipelines {
        assert!(slot.set(None).is_ok());
    }
    let devices = [&blit, &compute];
    let upload =
        |i: usize, params, data: &[u8]| devices[i].create_image_from_data(params, ImageData::Single(data), vk::ImageCreateFlags::empty());
    for format in [
        F::R8G8B8A8_UNORM,
        F::R16G16B16A16_UNORM,
        F::R16G16B16A16_SFLOAT,
        F::R32G32B32A32_SFLOAT,
        F::R8G8B8A8_SRGB,
    ] {
        let params = |width: u32, height: u32| ImageParams {
            width,
            height,
            mip_levels: width.max(height).ilog2() + 1,
            format,
            ..Default::default()
        };
        let mut max = 0.0f32;
        let mut different = 0;
        for (w, h) in [(1, 1), (1, 257), (63, 1), (3, 5), (256, 256), (255, 257), (513, 341)] {
            let p = params(w, h);
            let data = pixels(p);
            let reference = upload(0, p, &data)?;
            let actual = upload(1, p, &data)?;
            assert!(!reference.usage().contains(vk::ImageUsageFlags::STORAGE));
            assert_eq!(actual.usage().contains(vk::ImageUsageFlags::STORAGE), p.mip_levels > 1);
            if w == 1 && h == 1 && format == F::R8G8B8A8_UNORM {
                assert!(compute.mip_pipelines.iter().all(|s| s.get().is_none()));
            }
            let (error, count) = check(p, &readback(&reference)?, &readback(&actual)?);
            max = max.max(error);
            different += count;
        }
        println!("{format:?} max error={max}, differing channels={different}");
        let tolerance = match format {
            F::R32G32B32A32_SFLOAT => 0.00001,
            F::R16G16B16A16_SFLOAT => 0.008,
            _ => 1.0,
        };
        assert!(max <= tolerance);
        let p = params(2048, 2048);
        let data = pixels(p);
        let mut wall = [Vec::new(), Vec::new()];
        let mut gpu = [Vec::new(), Vec::new()];
        for round in 0..17 {
            for i in [round % 2, 1 - round % 2] {
                let start = Instant::now();
                let image = upload(i, p, &data)?;
                let elapsed = start.elapsed();
                let ns = gpu_time(&image, i == 1)?;
                if round >= 2 {
                    wall[i].push(elapsed);
                    gpu[i].push(std::time::Duration::from_nanos(ns));
                }
            }
        }
        for t in wall.iter_mut().chain(gpu.iter_mut()) {
            t.sort();
        }
        println!(
            "{format:?} 2048x2048 blit/compute GPU {:?}/{:?} upload {:?}/{:?}",
            gpu[0][7], gpu[1][7], wall[0][7], wall[1][7]
        );
    }
    assert!(compute.mip_pipelines.iter().all(|slot| matches!(slot.get(), Some(Some(_)))));
    Ok(())
}
