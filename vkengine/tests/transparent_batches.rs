#![cfg(all(feature = "scene", feature = "winit", any(target_os = "windows", target_os = "linux")))]

use glam::{Affine3A, Vec3};
use std::sync::Arc;
use vkengine::model::{Indices, MaterialDesc, MaterialId, MeshData, MeshId, MeshInstance, MeshPrimitive, ModelData, SceneData, Vertex};
use vkengine::scene::{Frame, FrameOutcome, SceneRenderer, TransmissionPasses};
use vkengine::{Camera, MeshAlphaMode};
#[cfg(target_os = "windows")]
use winit::platform::windows::EventLoopBuilderExtWindows as _;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;
use winit::{event_loop::EventLoop, window::Window};

#[test]
#[ignore = "requires a Vulkan device with HDR compositing, validation layers and a window system"]
#[allow(deprecated)]
fn direct_and_indirect_transparency_submit_the_same_passes() -> Result<(), Box<dyn std::error::Error>> {
    let _ = tracing_subscriber::fmt()
        .with_test_writer()
        .with_max_level(tracing::Level::WARN)
        .try_init();
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    let mut renderer = SceneRenderer::new(window, "Transparent indirect draws", Default::default())?;
    renderer.set_hdr_compositing(true)?;
    let material = |alpha_mode, transmission_factor| MaterialDesc {
        alpha_mode,
        transmission_factor,
        ..Default::default()
    };
    let model = renderer.upload_model(&ModelData {
        meshes: vec![MeshData {
            vertices: [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]]
                .map(|position| Vertex {
                    position,
                    normal: [0, 0, i16::MAX, 0],
                    ..Vertex::default()
                })
                .into(),
            indices: Indices::U16(vec![0, 1, 2, 0, 1, 2, 0, 1, 2, 0, 1, 2]),
            primitives: (0..4)
                .map(|index| MeshPrimitive {
                    indices: index * 3..(index + 1) * 3,
                    vertices: 0..3,
                    material: Some(MaterialId((index % 3) as usize)),
                    has_normals: true,
                    ..Default::default()
                })
                .collect(),
            ..Default::default()
        }],
        materials: vec![
            material(MeshAlphaMode::Blend, 0.0),
            material(MeshAlphaMode::Blend, 0.6),
            material(MeshAlphaMode::Opaque, 0.8),
        ],
        scenes: vec![SceneData {
            instances: [-2.0, -3.0]
                .map(|z| MeshInstance {
                    mesh: MeshId(0),
                    transform: Affine3A::from_translation(Vec3::new(0.0, 0.0, z)),
                    name: None,
                    enabled: true,
                })
                .into(),
            ..Default::default()
        }],
        ..Default::default()
    })?;
    let scene = renderer.scene_id(model, 0)?;
    let camera = Camera::default();
    let frame = || Frame {
        scene,
        camera: &camera,
        lights: &[],
        environment: None,
        background: Default::default(),
        overlay: None,
    };

    for msaa_samples in [4, 1] {
        renderer.set_settings(vkengine::scene::RenderSettings {
            msaa_samples,
            ..renderer.settings()
        })?;
        renderer.set_transparent_indirect_draws(false);
        assert_eq!(renderer.render(frame())?, FrameOutcome::Presented);
        let direct = renderer.transmission_passes(scene).unwrap();
        assert!(
            matches!(direct, TransmissionPasses::Snapshot { msaa_resolve, .. } if msaa_resolve == (msaa_samples > 1)),
            "expected a snapshot at {msaa_samples} samples, got {direct:?}"
        );
        if msaa_samples == 1 {
            assert!(matches!(direct, TransmissionPasses::Snapshot { blend_redraw: true, .. }));
        }
        renderer.set_transparent_indirect_draws(true);
        assert_eq!(renderer.render(frame())?, FrameOutcome::Presented);
        assert_eq!(renderer.transmission_passes(scene), Some(direct));
    }

    renderer.set_hdr_compositing(false)?;
    assert_eq!(renderer.render(frame())?, FrameOutcome::Presented);
    assert_eq!(renderer.transmission_passes(scene), Some(TransmissionPasses::AlphaFallback));
    Ok(())
}
