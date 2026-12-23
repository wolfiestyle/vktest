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
fn batched_transparency_submits_transmission_passes() -> Result<(), Box<dyn std::error::Error>> {
    let _ = tracing_subscriber::fmt()
        .with_test_writer()
        .with_max_level(tracing::Level::WARN)
        .try_init();
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    let mut renderer = SceneRenderer::new_with_settings(
        window,
        "Transparent indirect draws",
        Default::default(),
        vkengine::scene::RenderSettings {
            msaa_samples: 1,
            hdr_compositing: Some(true),
            ..Default::default()
        },
    )?;
    let material = |alpha_mode, transmission_factor| MaterialDesc {
        alpha_mode,
        transmission_factor,
        ..Default::default()
    };
    let mut data = ModelData {
        meshes: vec![MeshData {
            vertices: [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]]
                .map(|position| Vertex {
                    position,
                    normal_tangent: [0, 0, i16::MAX, 0],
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
            instances: [(0, -2.0), (1, -3.0)]
                .map(|(index, z)| MeshInstance {
                    mesh: MeshId(index),
                    transform: Affine3A::from_translation(Vec3::new(0.0, 0.0, z)),
                    name: None,
                    enabled: true,
                })
                .into(),
            ..Default::default()
        }],
        ..Default::default()
    };
    // Separate meshes share packed buffers but have distinct geometry objects.
    data.meshes.push(data.meshes[0].clone());
    let model = renderer.upload_model(&data)?;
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

    for msaa_samples in renderer.supported_msaa_samples() {
        renderer.set_settings(vkengine::scene::RenderSettings {
            msaa_samples,
            ..renderer.settings()
        })?;
        // Even an all-transparent scene now retires a GPU visibility sample.
        for _ in 0..8 {
            assert_eq!(renderer.render(frame())?, FrameOutcome::Presented);
            if matches!(renderer.transmission_passes(scene),
                Some(TransmissionPasses::Snapshot { msaa_resolve, .. }) if msaa_resolve == (msaa_samples > 1))
            {
                break;
            }
        }
        let counts = renderer.primitive_visibility(scene).unwrap();
        assert_eq!(counts.opaque_batches, 0);
        assert_eq!(counts.transparent_draws, 8);
        assert!(counts.transparent_batches > 0);
        assert!(counts.transparent_pipeline_binds > 0);
        let passes = renderer.transmission_passes(scene).unwrap();
        assert!(
            matches!(passes, TransmissionPasses::Snapshot { msaa_resolve, .. } if msaa_resolve == (msaa_samples > 1)),
            "expected a snapshot at {msaa_samples} samples, got {passes:?}"
        );
        assert_eq!(counts.snapshot_blend_draws, 4);
        assert_eq!(counts.snapshot_blend_batches, 1);
        assert_eq!(counts.snapshot_blend_pipeline_binds, 1);
        assert!(matches!(passes, TransmissionPasses::Snapshot { blend_redraw: true, .. }));
    }

    renderer.set_hdr_compositing(false)?;
    assert_eq!(renderer.render(frame())?, FrameOutcome::Presented);
    assert_eq!(renderer.transmission_passes(scene), Some(TransmissionPasses::AlphaFallback));
    let counts = renderer.primitive_visibility(scene).unwrap();
    assert_eq!(counts.transparent_draws, 8);
    assert_eq!(counts.transparent_batches, 1);
    assert_eq!(counts.transparent_pipeline_binds, 1);
    assert_eq!(counts.snapshot_blend_batches, 0);
    assert_eq!(counts.snapshot_blend_pipeline_binds, 0);

    // Separate uploads force a binding change even when the draw state matches.
    let world = renderer.create_scene();
    let other = renderer.upload_prefabs(&data)?;
    renderer.instantiate(world, renderer.default_prefab(model)?, Affine3A::IDENTITY)?;
    renderer.instantiate(world, renderer.default_prefab(other)?, Affine3A::from_translation(-2.0 * Vec3::Z))?;
    for hdr in [false, true, false] {
        renderer.set_hdr_compositing(hdr)?;
        for _ in 0..8 {
            assert_eq!(renderer.render(Frame { scene: world, ..frame() })?, FrameOutcome::Presented);
            if !hdr || matches!(renderer.transmission_passes(world), Some(TransmissionPasses::Snapshot { .. })) {
                break;
            }
        }
        let counts = renderer.primitive_visibility(world).unwrap();
        assert_eq!(counts.transparent_draws, 16);
        if hdr {
            assert_eq!(counts.snapshot_blend_batches, 2);
            assert_eq!(counts.snapshot_blend_pipeline_binds, 1);
            // Glass spans both groups, as does the ordinary blend at their boundary.
            assert_eq!(counts.transparent_batches, 12);
            assert_eq!(counts.transparent_pipeline_binds, 10);
        } else {
            assert_eq!(counts.transparent_batches, 2);
            assert_eq!(counts.transparent_pipeline_binds, 1);
        }
    }
    Ok(())
}
