use crate::engine::QUEUE_DEPTH;
use crate::model::{
    Aabb, Indices, LodGroup, LodLevel, MaterialDesc, MaterialId, MeshData, MeshId, MeshInstance, MeshPrimitive, ModelData, SceneData,
    Vertex,
};
use crate::scene::{Frame, FrameOutcome, SceneRenderer};
use crate::{Camera, MeshAlphaMode, MeshShading};
use glam::{Affine3A, Vec3};
use std::{error::Error, sync::Arc};
use winit::{event_loop::EventLoop, window::Window};

#[cfg(target_os = "windows")]
use winit::platform::windows::EventLoopBuilderExtWindows as _;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;

#[test]
#[ignore = "requires a Vulkan device, validation layers and a window system"]
#[allow(deprecated)]
fn lod_switches_and_instance_edits_preserve_in_flight_frames() -> Result<(), Box<dyn Error>> {
    let _ = tracing_subscriber::fmt()
        .with_test_writer()
        .with_max_level(tracing::Level::WARN)
        .try_init();
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    let mut r = SceneRenderer::new(window, "LOD test", Default::default())?;
    let mut data = ModelData::default();
    for (index, alpha_mode) in [MeshAlphaMode::Blend, MeshAlphaMode::Opaque, MeshAlphaMode::Mask]
        .into_iter()
        .enumerate()
    {
        data.materials.push(MaterialDesc {
            shading: MeshShading::Unlit,
            double_sided: true,
            alpha_mode,
            ..Default::default()
        });
        data.meshes.push(MeshData {
            vertices: [[-0.4, -0.4, 0.], [0.4, -0.4, 0.], [0., 0.4, 0.]]
                .map(|position| Vertex {
                    position,
                    ..Default::default()
                })
                .into(),
            indices: Indices::U16(vec![0, 1, 2]),
            primitives: vec![MeshPrimitive {
                indices: 0..3,
                vertices: 0..3,
                material: Some(MaterialId(index)),
                bounds: Some(Aabb {
                    min: Vec3::new(-0.4, -0.4, 0.),
                    max: Vec3::new(0.4, 0.4, 0.),
                }),
                ..Default::default()
            }],
            ..Default::default()
        });
    }
    let mut source = SceneData::default();
    let mut levels = Vec::new();
    // Each level has a distinct triangle count. Put a blend before opaque
    // records so the scene and transform indices differ.
    for (level, count) in [2, 1, 3, 4, 5].into_iter().enumerate() {
        let start = source.instances.len();
        for i in 0..count {
            source.instances.push(MeshInstance {
                mesh: MeshId(match (level, i) {
                    (0, 0) => 0,
                    (1, _) => 2,
                    _ => 1,
                }),
                transform: Affine3A::IDENTITY,
                enabled: true,
                name: None,
            });
        }
        levels.push(LodLevel {
            min_coverage: 0.4 / (1 << level) as f32,
            instances: (start..start + count).collect(),
        });
    }
    source.lod_groups.push(LodGroup { levels });
    data.scenes.push(source);
    let model = r.upload_model(&data)?;
    let scene = r.scene_id(model, 0)?;
    let env = r.create_uniform_environment([128; 3])?;
    let mut expected = std::collections::VecDeque::new();
    let mut step = |r: &mut SceneRenderer, z: f32, count: usize| -> Result<(), Box<dyn Error>> {
        let camera = Camera {
            position: Vec3::Z * z,
            ..Default::default()
        };
        assert_eq!(
            r.render(Frame {
                scene,
                camera: &camera,
                lights: &[],
                environment: Some(env),
                background: Default::default(),
                overlay: None
            })?,
            FrameOutcome::Presented
        );
        expected.push_back(count);
        if expected.len() > QUEUE_DEPTH {
            let actual = r.primitive_visibility(scene).unwrap();
            assert_eq!(actual.visible, expected.pop_front().unwrap(), "frame {}", r.stats().frame_count);
            assert_eq!(actual.triangles, actual.visible as u64);
        }
        Ok(())
    };
    for sort in [false, true] {
        r.set_settings(crate::scene::RenderSettings {
            front_to_back: sort,
            ..r.settings()
        })?;
        r.set_probes_enabled(true);
        let mut base = None;
        for _ in 0..3 {
            for (z, n) in [(2., 2), (4., 1), (8., 3), (16., 4), (32., 5), (64., 0), (4., 1), (4., 1)] {
                step(&mut r, z, n)?;
                let opaque = r.models[&scene.model.index].opaque_scenes[scene.index].as_ref().unwrap();
                let layout = opaque.layout.as_ref().unwrap();
                let original = base.get_or_insert_with(|| layout.records.clone());
                assert!(Arc::ptr_eq(original, &layout.records));
                assert!(layout.lod.as_ref().unwrap().slots.len() <= QUEUE_DEPTH + 1);
            }
        }
        assert!(r.probe_status().is_some());
        r.set_probes_enabled(false);
        *r.scene_meshes_mut(scene)?.nth(2).unwrap().visible = false;
        step(&mut r, 4., 0)?;
        *r.scene_meshes_mut(scene)?.nth(2).unwrap().visible = true;
        step(&mut r, 4., 1)?;
        for (transform, n) in [
            (Affine3A::from_translation(Vec3::X * 100.), 0),
            (Affine3A::from_scale(Vec3::new(-1., 1., 1.)), 1),
            (Affine3A::IDENTITY, 1),
        ] {
            *r.scene_meshes_mut(scene)?.nth(2).unwrap().transform = transform;
            step(&mut r, 4., n)?;
        }
        let place = r.place_scene(scene, scene, Affine3A::IDENTITY)?;
        step(&mut r, 4., 2)?;
        r.set_placement_transform(place, Affine3A::from_translation(Vec3::X * 100.))?;
        step(&mut r, 4., 1)?;
        r.remove_placement(place)?;
        for _ in 0..=QUEUE_DEPTH {
            step(&mut r, 4., 1)?;
        }
    }

    Ok(())
}
