#![cfg(all(feature = "gltf", feature = "winit", any(target_os = "windows", target_os = "linux")))]

use std::sync::Arc;
use vkengine::VkError;
use vkengine::gltf::GltfImagePolicy;
use vkengine::gltf::import::GltfData;
use vkengine::scene::{Frame, FrameOutcome, SceneRenderer};
#[cfg(target_os = "windows")]
use winit::platform::windows::EventLoopBuilderExtWindows as _;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;
use winit::{event_loop::EventLoop, window::Window};

const SCENE: &[u8] = include_bytes!("fixtures/missing-images.gltf");

#[test]
#[ignore = "requires a Vulkan device, validation layers and a window system"]
#[allow(deprecated)]
fn scene_renders_with_missing_images_but_strict_loading_rejects_them() -> Result<(), Box<dyn std::error::Error>> {
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    let mut renderer = SceneRenderer::new(window, "glTF image fallback", Default::default())?;
    let mut gltf = GltfData::from_memory(SCENE)?;
    assert!(matches!(
        renderer.upload_gltf_with_image_policy(&gltf, GltfImagePolicy::Strict),
        Err(VkError::GltfImage { image: 0, .. })
    ));
    let model = renderer.upload_gltf(&gltf)?;
    let scene = renderer.default_scene(model)?;
    let camera = renderer.initial_camera(scene)?;
    let lights = renderer.scene(scene)?.lights.clone();
    assert_eq!(
        renderer.render(Frame {
            scene,
            camera: &camera,
            lights: &lights,
            environment: None,
            background: Default::default(),
            overlay: None,
        })?,
        FrameOutcome::Presented
    );
    assert_eq!(renderer.primitive_visibility(scene).unwrap().visible, 3);

    gltf.images[0].data = vkengine::gltf::import::ImageData::Decoded(image::DynamicImage::new_rgba8(1, 1));
    assert!(matches!(
        renderer.upload_gltf_with_image_policy(&gltf, GltfImagePolicy::Strict),
        Err(VkError::ModelTexture { reason, .. }) if reason.contains("invalid KTX2")
    ));
    Ok(())
}
