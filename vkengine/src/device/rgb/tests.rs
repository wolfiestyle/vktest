use super::*;
use crate::Texture;
use crate::window_surface::Surface;
use image::{DynamicImage, ImageBuffer, Rgb};
use std::time::Instant;
use winit::{event_loop::EventLoop, window::Window};

fn readback(image: &VkImage) -> VulkanResult<Vec<u8>> {
    let device = image.device();
    let params = image.props();
    let mut len = 0;
    let mut regions = Vec::new();
    for mip in 0..params.mip_levels {
        let width = (params.width >> mip).max(1);
        let height = (params.height >> mip).max(1);
        regions.push(
            vk::BufferImageCopy::default()
                .buffer_offset(len as u64)
                .image_extent(vk::Extent3D { width, height, depth: 1 })
                .image_subresource(
                    vk::ImageSubresourceLayers::default()
                        .aspect_mask(vk::ImageAspectFlags::COLOR)
                        .mip_level(mip)
                        .layer_count(1),
                ),
        );
        len += width as usize * height as usize * FormatInfo::try_from(params.format)?.size;
    }
    let mut output = device.allocate_cpu_buffer(len as u64, vk::BufferUsageFlags::TRANSFER_DST)?;
    assert!(output.memory.memory_properties().contains(vk::MemoryPropertyFlags::HOST_COHERENT));
    let commands = device.begin_one_time_commands()?;
    let cmd = commands.buffer();
    // SAFETY: Freshly uploaded textures have no other users. All levels are
    // shader-readable and each region writes a disjoint part of the buffer.
    unsafe {
        device.transition_image_layout_with_src_scope(
            cmd,
            **image,
            params.subresource_range(),
            vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            (vk::AccessFlags::MEMORY_WRITE, vk::PipelineStageFlags::ALL_COMMANDS),
        );
        device.cmd_copy_image_to_buffer(cmd, **image, vk::ImageLayout::TRANSFER_SRC_OPTIMAL, *output, &regions);
        let barrier = vk::MemoryBarrier::default()
            .src_access_mask(vk::AccessFlags::TRANSFER_WRITE)
            .dst_access_mask(vk::AccessFlags::HOST_READ);
        device.cmd_pipeline_barrier(
            cmd,
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[barrier],
            &[],
            &[],
        );
    }
    commands.submit_and_wait()?;
    let mut bytes = vec![0; len];
    // SAFETY: Host-coherent memory, synchronized above and written in full.
    unsafe { output.map()?.read_bytes(&mut bytes, 0) };
    Ok(bytes)
}

fn input(bits: u32, w: u32, h: u32) -> DynamicImage {
    let mut state = 42u32;
    let mut next = || {
        state = state.wrapping_mul(1664525).wrapping_add(1013904223);
        state
    };
    match bits {
        8 => DynamicImage::ImageRgb8(ImageBuffer::from_fn(w, h, |_, _| Rgb(std::array::from_fn(|_| next() as u8)))),
        16 => DynamicImage::ImageRgb16(ImageBuffer::from_fn(w, h, |_, _| Rgb(std::array::from_fn(|_| next() as u16)))),
        _ => DynamicImage::ImageRgb32F(ImageBuffer::from_fn(w, h, |x, y| {
            if x == 0 && y == 0 && w == 1 {
                Rgb([-0.0, f32::from_bits(0x7fc01234), f32::INFINITY])
            } else {
                Rgb(std::array::from_fn(|_| next() as f32 / 1e8 - 10.0))
            }
        })),
    }
}

// cargo test -p vkengine --features winit rgb_upload -- --ignored --nocapture
#[test]
#[ignore = "requires a Vulkan device and a window system"]
fn rgb_upload() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "windows")]
    use winit::platform::windows::EventLoopBuilderExtWindows;
    #[cfg(target_os = "linux")]
    use winit::platform::x11::EventLoopBuilderExtX11;
    let _ = tracing_subscriber::fmt().with_max_level(tracing::Level::WARN).try_init();
    let events = EventLoop::builder().with_any_thread(true).build()?;
    #[allow(deprecated)]
    let window = events.create_window(Window::default_attributes().with_visible(false))?;
    let surface = Surface::new(Arc::new(window), "RGB upload test")?;
    let mut gpu = Arc::new(VulkanDevice::new(&surface, DeviceSelection::default())?);
    assert!(gpu.rgb_pipelines.iter().all(|slot| slot.get().is_none()));
    let max_x = gpu.dev_info.max_compute_work_group_count[0];
    let cpu = Arc::new(VulkanDevice::new(&surface, DeviceSelection::default())?);
    // Simulate pipeline creation failure without changing the CPU reference conversion.
    for slot in &cpu.rgb_pipelines {
        assert!(slot.set(None).is_ok());
    }
    for (bits, srgb) in [(8, false), (8, true), (16, false), (32, false)] {
        let upload = |device: &Arc<VulkanDevice>, image: &DynamicImage, mips| Texture::from_dynamicimage(device, image, srgb, mips, None);
        // Force the large-image dispatch path on small test images.
        Arc::get_mut(&mut gpu).unwrap().dev_info.max_compute_work_group_count[0] = 3;
        for (w, h, mips) in [(1, 1, false), (2, 1, false), (3, 1, true), (255, 257, true), (257, 259, false)] {
            let image = input(bits, w, h);
            let reference = upload(&cpu, &image, mips)?;
            let actual = upload(&gpu, &image, mips)?;
            assert!(actual.image().usage().contains(vk::ImageUsageFlags::STORAGE));
            assert!(!reference.image().usage().contains(vk::ImageUsageFlags::STORAGE));
            assert_eq!(reference.image().props(), actual.image().props());
            let expected = readback(reference.image())?;
            let result = readback(actual.image())?;
            if let Some(i) = result.iter().zip(&expected).position(|(a, b)| a != b) {
                panic!("RGB{bits} srgb={srgb} {w}x{h} byte {i}: {} != {}", result[i], expected[i]);
            }
        }
        Arc::get_mut(&mut gpu).unwrap().dev_info.max_compute_work_group_count[0] = max_x;
        // Both RGB8 color spaces must share the same pipeline.
        let initialized = gpu.rgb_pipelines.iter().filter(|slot| slot.get().is_some()).count();
        assert_eq!(initialized, (bits / 8).ilog2() as usize + 1);
        let image = input(bits, 2048, 2048);
        let mut times = [Vec::new(), Vec::new()];
        for round in 0..8 {
            for (i, device) in [&cpu, &gpu].into_iter().enumerate() {
                let start = Instant::now();
                let texture = upload(device, &image, true)?;
                let elapsed = start.elapsed();
                assert_eq!(texture.image().usage().contains(vk::ImageUsageFlags::STORAGE), i == 1);
                if round > 0 {
                    times[i].push(elapsed);
                }
            }
        }
        for t in &mut times {
            t.sort();
        }
        println!(
            "RGB{bits} srgb={srgb} 2048x2048 with mips: CPU {:?}, GPU {:?}",
            times[0][3], times[1][3]
        );
    }
    #[cfg(feature = "gltf")]
    check_batch_uploads(&gpu)?;
    Ok(())
}

#[cfg(feature = "gltf")]
fn check_batch_uploads(device: &Arc<VulkanDevice>) -> VulkanResult<()> {
    use crate::device::upload::UploadRing;
    use crate::engine::QUEUE_DEPTH;

    let mut images = Vec::new();
    let mut ring = UploadRing::new(device)?;
    // Exceed the ring depth twice, varying the source data on every wrap.
    let count = 2 * QUEUE_DEPTH + 1;
    for index in 0..count {
        let params = ImageParams {
            width: 257,
            height: 129,
            mip_levels: 9,
            format: vk::Format::R8G8B8A8_SRGB,
            ..Default::default()
        };
        let mut rgb = input(8, params.width, params.height).into_rgb8();
        rgb.as_mut()[0] = index as u8;
        let rgba = DynamicImage::ImageRgb8(rgb.clone()).into_rgba8();
        // SAFETY: images outlives the ring, including on failure.
        while !unsafe {
            ring.record(|batch| {
                let expanded = device.record_rgb(params, rgb.as_raw(), batch)?.expect("RGB8 expansion");
                let copied = device.record_image(params, ImageData::Single(rgba.as_raw()), vk::ImageCreateFlags::empty(), batch)?;
                images.push((expanded, copied, rgba.clone()));
                Ok(())
            })?
        } {
            std::thread::yield_now();
        }
    }
    assert_eq!(ring.submissions(), count as u64);
    while !ring.poll()? {
        std::thread::yield_now();
    }
    for (expanded, copied, rgba) in &images {
        let result = readback(expanded)?;
        assert_eq!(&result[..rgba.as_raw().len()], rgba.as_raw());
        assert!(result == readback(copied)?, "batched mip chain differs");
    }
    // Drop a pending ring without polling, as on cancellation.
    let mut last = None;
    {
        let mut cancelled = UploadRing::new(device)?;
        let params = ImageParams {
            format: vk::Format::R8G8B8A8_UNORM,
            ..Default::default()
        };
        // SAFETY: last outlives cancelled.
        unsafe {
            cancelled.record(|batch| {
                last = device.record_rgb(params, &[7, 13, 29], batch)?;
                Ok(())
            })?;
        }
    }
    assert_eq!(readback(&last.unwrap())?, [7, 13, 29, 255]);
    Ok(())
}
