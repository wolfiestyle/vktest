#![cfg(any(target_os = "windows", target_os = "linux"))]

use std::sync::Arc;
use vkengine::model::{ModelData, SceneData};
use vkengine::scene::{Frame, FrameOutcome, Overlay, OverlayContext, SceneRenderer};
use vkengine::{Camera, CubeData, DrawPayload, SkyboxRenderer, VulkanEngine, VulkanResult};
use vkengine_egui::EguiOverlay;
#[cfg(target_os = "windows")]
use winit::platform::windows::EventLoopBuilderExtWindows as _;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;
use winit::{event_loop::EventLoop, window::Window};

#[test]
#[ignore = "requires a Vulkan device, validation layers and a window system"]
#[allow(deprecated)]
fn standalone_and_scene_overlays_survive_msaa_changes() -> Result<(), Box<dyn std::error::Error>> {
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    let mut engine = VulkanEngine::new(Arc::clone(&window), "Standalone pipeline recreation", Default::default())?;
    let initial_samples = engine.get_msaa_samples();
    assert_ne!(initial_samples, 1);
    let cube = engine.create_cubemap(1, 1, CubeData::from_array([&[255; 4]; 6]))?;
    let mut skybox = SkyboxRenderer::new(&engine)?;
    let mut ui = EguiOverlay::new(&window, engine.device())?;
    ui.run(&window, |ui| {
        ui.label("Pipeline recreation");
    });

    for samples in [initial_samples, 1, initial_samples] {
        engine.set_msaa_samples(samples)?;
        let skybox_draw = skybox.render(&engine, &cube)?;
        let ui_draw = ui.draw(&engine.overlay_context())?;
        assert!(engine.submit_draw_commands([skybox_draw, ui_draw])?);
    }
    drop((ui, skybox, cube, engine));
    check_scene_overlay(&window)
}

struct CheckedOverlay {
    ui: EguiOverlay,
    recorded_samples: Vec<u32>,
}

impl Overlay for CheckedOverlay {
    fn record(&mut self, context: &OverlayContext<'_>) -> VulkanResult<Option<DrawPayload>> {
        let draw = self.ui.record(context)?;
        assert!(draw.is_some());
        self.recorded_samples.push(context.target().samples().as_raw());
        Ok(draw)
    }
}

fn check_scene_overlay(window: &Arc<Window>) -> Result<(), Box<dyn std::error::Error>> {
    let mut renderer = SceneRenderer::new(Arc::clone(window), "Scene overlay recreation", Default::default())?;
    let model = renderer.upload_model(&ModelData {
        scenes: vec![SceneData::default()],
        ..ModelData::default()
    })?;
    let scene = renderer.scene_id(model, 0)?;
    let mut overlay = CheckedOverlay {
        ui: EguiOverlay::new(window, renderer.device())?,
        recorded_samples: Vec::new(),
    };
    overlay.ui.run(window, |ui| {
        ui.label("External overlay");
    });

    let mut settings = renderer.settings();
    let samples = [settings.msaa_samples, 1, settings.msaa_samples];
    for msaa_samples in samples {
        settings.msaa_samples = msaa_samples;
        renderer.set_settings(settings)?;
        assert_eq!(
            renderer.render(Frame {
                scene,
                camera: &Camera::default(),
                lights: &[],
                environment: None,
                background: Default::default(),
                overlay: Some(&mut overlay),
            })?,
            FrameOutcome::Presented
        );
    }
    assert_eq!(overlay.recorded_samples, samples);
    Ok(())
}
