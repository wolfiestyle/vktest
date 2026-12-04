#![cfg(all(feature = "egui", any(target_os = "windows", target_os = "linux")))]

use std::sync::Arc;
use vkengine::gui::UiRenderer;
use vkengine::{CubeData, SkyboxRenderer, VulkanEngine};
#[cfg(target_os = "windows")]
use winit::platform::windows::EventLoopBuilderExtWindows as _;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;
use winit::{event_loop::EventLoop, window::Window};

#[test]
#[ignore = "requires a Vulkan device, validation layers and a window system"]
#[allow(deprecated)]
fn standalone_skybox_and_ui_draw_after_msaa_changes() -> Result<(), Box<dyn std::error::Error>> {
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    let mut engine = VulkanEngine::new(Arc::clone(&window), "Standalone pipeline recreation", Default::default())?;
    let initial_samples = engine.get_msaa_samples();
    assert_ne!(initial_samples, 1);
    let cube = engine.create_cubemap(1, 1, CubeData::from_array([&[255; 4]; 6]))?;
    let mut skybox = SkyboxRenderer::new(&engine)?;
    let mut ui = UiRenderer::new(&window, &engine)?;
    ui.run(&window, |ui| {
        ui.label("Pipeline recreation");
    });

    for samples in [initial_samples, 1, initial_samples] {
        engine.set_msaa_samples(samples)?;
        let skybox_draw = skybox.render(&engine, &cube)?;
        let ui_draw = ui.draw(&engine)?;
        assert!(engine.submit_draw_commands([skybox_draw, ui_draw])?);
    }
    Ok(())
}
