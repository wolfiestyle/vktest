#![cfg(all(feature = "winit", any(target_os = "windows", target_os = "linux")))]

use ash::vk;
use std::sync::{Arc, Barrier};
use vkengine::{CubeData, SkyboxRenderer, VulkanEngine, VulkanResult};
#[cfg(target_os = "windows")]
use winit::platform::windows::EventLoopBuilderExtWindows as _;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;
use winit::{event_loop::EventLoop, window::Window};

#[test]
#[ignore = "requires a Vulkan device, validation layers and a window system"]
#[allow(deprecated)]
fn concurrent_uploads_and_presentation() -> Result<(), Box<dyn std::error::Error>> {
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    let retained_window = Arc::downgrade(&window);
    let mut engine = VulkanEngine::new(window, "Concurrent upload test", Default::default())?;
    let cube = engine.create_cubemap(1, 1, CubeData::from_array([&[255; 4]; 6]))?;
    let mut renderer = SkyboxRenderer::new(&engine)?;
    let start = Barrier::new(4);

    std::thread::scope(|scope| -> VulkanResult<()> {
        let mut workers = Vec::new();
        for worker in 0..3u32 {
            let device = Arc::clone(engine.device());
            let start = &start;
            workers.push(scope.spawn(move || -> VulkanResult<()> {
                let data = [worker; 1024];
                start.wait();
                for _ in 0..64 {
                    device.create_buffer_from_data(&data, vk::BufferUsageFlags::VERTEX_BUFFER)?;
                }
                Ok(())
            }));
        }
        start.wait();
        for frame in 0..16 {
            if frame == 4 {
                engine.set_vsync(!engine.is_vsync_on())?;
            }
            let draw = renderer.render(&engine, &cube)?;
            assert!(engine.submit_draw_commands([draw])?);
        }
        for worker in workers {
            worker.join().unwrap()?;
        }
        Ok(())
    })?;
    let device = Arc::clone(engine.device());
    assert!(retained_window.upgrade().is_some());
    drop(engine);
    assert!(retained_window.upgrade().is_none());
    drop(device);
    Ok(())
}
