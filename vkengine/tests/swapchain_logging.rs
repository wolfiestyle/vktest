#![cfg(all(feature = "winit", any(target_os = "windows", target_os = "linux")))]

use std::io;
use std::sync::{Arc, Mutex};
use vkengine::VulkanEngine;
use winit::dpi::PhysicalSize;
use winit::event_loop::EventLoop;
#[cfg(target_os = "windows")]
use winit::platform::windows::EventLoopBuilderExtWindows as _;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;
use winit::window::Window;

#[derive(Default)]
struct CapturedLogs(Mutex<Vec<u8>>);

impl io::Write for &CapturedLogs {
    fn write(&mut self, bytes: &[u8]) -> io::Result<usize> {
        self.0.lock().unwrap().extend_from_slice(bytes);
        Ok(bytes.len())
    }

    fn flush(&mut self) -> io::Result<()> {
        Ok(())
    }
}

#[test]
#[ignore = "requires a Vulkan device, validation layers and a window system"]
#[allow(deprecated)]
fn logs_rebuild_causes_and_skips_only_on_reason_changes_or_after_presentation() -> Result<(), Box<dyn std::error::Error>> {
    let captured = Arc::new(CapturedLogs::default());
    let _subscriber = tracing::subscriber::set_default(
        tracing_subscriber::fmt()
            .with_env_filter("vkengine::engine=debug")
            .with_writer(Arc::clone(&captured))
            .with_ansi(false)
            .finish(),
    );
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(
        events.create_window(
            Window::default_attributes()
                .with_visible(false)
                .with_inner_size(PhysicalSize::new(320, 240)),
        )?,
    );
    let size = window.inner_size();
    let mut engine = VulkanEngine::new(window, "Swapchain logging test", Default::default())?;

    engine.resize(0, 0);
    assert!(!engine.prepare_frame()?);
    assert!(!engine.prepare_frame()?);
    engine.resize(size.width, size.height);
    engine.set_vsync(!engine.is_vsync_on())?;
    assert!(engine.submit_draw_commands([])?);

    engine.resize(0, 0);
    assert!(!engine.prepare_frame()?);
    assert!(!engine.prepare_frame()?);
    engine.resize(size.width, size.height);
    assert!(!engine.submit_draw_commands([])?);

    let output = captured.0.lock().unwrap();
    let output = std::str::from_utf8(&output)?;
    let skips: Vec<_> = output.lines().filter(|line| line.contains("Skipped frame")).collect();
    assert_eq!(skips.len(), 3, "{output}");
    assert!(skips[0].contains("reason=SurfaceNotDrawable"), "{output}");
    assert!(skips[1].contains("reason=SurfaceNotDrawable"), "{output}");
    assert!(skips[2].contains("reason=SwapchainRebuiltBeforeSubmission"), "{output}");
    let rebuilds: Vec<_> = output.lines().filter(|line| line.contains("Rebuilt swapchain")).collect();
    assert_eq!(rebuilds.len(), 2, "{output}");
    assert!(rebuilds[0].contains("reasons=[WindowResized, VsyncChangeRequested]"), "{output}");
    assert!(rebuilds[1].contains("WindowResized"), "{output}");
    Ok(())
}
