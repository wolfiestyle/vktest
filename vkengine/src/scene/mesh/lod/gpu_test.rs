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

#[cfg(feature = "gltf")]
#[test]
#[ignore = "requires a Vulkan device, validation layers and a window system"]
#[allow(deprecated)]
fn node_visibility_survives_lod_switches() -> Result<(), Box<dyn Error>> {
    use crate::scene::{NodeId, NodeRef, mesh::RECORD_UPLOADS, nodes::EVALUATED};
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    let mut r = SceneRenderer::new(window, "Node visibility", Default::default())?;
    let data = ModelData::try_from(gltf_import::GltfData::from_memory(br#"{
        "asset":{"version":"2.0"},
        "extensionsUsed":["MSFT_lod","KHR_node_visibility"],
        "buffers":[{"byteLength":36,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}],
        "bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
        "materials":[{"alphaMode":"BLEND"},{"alphaMode":"MASK"}],
        "meshes":[
            {"primitives":[{"attributes":{"POSITION":0}},{"attributes":{"POSITION":0},"material":0},{"attributes":{"POSITION":0},"material":1}]},
            {"primitives":[{"attributes":{"POSITION":0}},{"attributes":{"POSITION":0},"material":0}]}
        ],
        "nodes":[{"children":[1],"translation":[-0.5,-0.5,0]},
                 {"mesh":0,"extensions":{"MSFT_lod":{"ids":[2]},"KHR_node_visibility":{"visible":false}}},
                 {"mesh":1}],
        "scenes":[{"nodes":[0]}]
    }"#)?)?;
    let model = r.upload_prefabs(&data)?;
    let scene = r.create_scene();
    let instance = r.instantiate(scene, r.default_prefab(model)?, Affine3A::IDENTITY)?;
    let high = NodeRef { instance, node: NodeId(1) };
    let root = NodeRef { instance, node: NodeId(0) };
    let mut expected = std::collections::VecDeque::new();
    let mut draw = |r: &mut SceneRenderer, z: f32, count: usize| -> Result<(), Box<dyn Error>> {
        let camera = Camera {
            position: Vec3::Z * z,
            ..Default::default()
        };
        assert_eq!(
            r.render(Frame {
                scene,
                camera: &camera,
                lights: &[],
                environment: None,
                background: Default::default(),
                overlay: None
            })?,
            FrameOutcome::Presented
        );
        expected.push_back(count);
        if expected.len() > QUEUE_DEPTH {
            let sample = r.primitive_visibility(scene).unwrap();
            let visible = expected.pop_front().unwrap();
            assert_eq!(sample.visible, visible);
            // Both LODs have one blend whenever the node is visible.
            assert_eq!(sample.transparent_batches, usize::from(visible > 0));
        }
        Ok(())
    };
    assert!(r.scene(scene)?.visible_bounds().is_none());
    draw(&mut r, 2., 0)?;
    draw(&mut r, 40., 0)?;
    r.set_node_visible(high, true)?;
    draw(&mut r, 2., 3)?;
    EVALUATED.set(0);
    RECORD_UPLOADS.set(0);
    for z in [2.1, 2.2, 2.3] {
        draw(&mut r, z, 3)?;
    }
    assert_eq!((EVALUATED.get(), RECORD_UPLOADS.get()), (0, 0));
    draw(&mut r, 40., 2)?;
    r.set_node_visible(root, false)?;
    draw(&mut r, 40., 0)?;
    r.set_node_visible(root, true)?;
    draw(&mut r, 40., 2)?;
    r.set_node_enabled(high, false)?;
    draw(&mut r, 2., 0)?;
    r.set_node_enabled(high, true)?;
    for _ in 0..=QUEUE_DEPTH {
        draw(&mut r, 2., 3)?;
    }
    Ok(())
}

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
                let opaque = r.models[&model.index].opaque_scenes[scene.index].as_ref().unwrap();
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
