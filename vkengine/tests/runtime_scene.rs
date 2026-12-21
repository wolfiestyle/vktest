#![cfg(all(feature = "winit", feature = "gltf", any(target_os = "windows", target_os = "linux")))]

use glam::{Affine3A, Vec3};
use std::sync::Arc;
use vkengine::Camera;
use vkengine::gltf::import::GltfData;
use vkengine::model::{MeshId, ModelData};
use vkengine::scene::{Frame, FrameOutcome, LocalTransform, NodeId, NodeRef, SceneRenderer};
#[cfg(target_os = "windows")]
use winit::platform::windows::EventLoopBuilderExtWindows as _;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;
use winit::{event_loop::EventLoop, window::Window};

#[test]
#[ignore = "requires Vulkan, validation layers and a window system"]
#[allow(deprecated)]
fn independent_worlds_retain_prefabs_after_unload() -> Result<(), Box<dyn std::error::Error>> {
    let _ = tracing_subscriber::fmt().with_test_writer().try_init();
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    let mut renderer = SceneRenderer::new(window, "Runtime scene test", Default::default())?;
    let a = renderer.create_scene();
    let b = renderer.create_scene();
    assert!(renderer.scene(a)?.meshes.is_empty());
    let data = ModelData::try_from(GltfData::from_memory(
        br#"{
        "asset":{"version":"2.0"},
        "extensionsUsed":["KHR_lights_punctual"],
        "extensions":{"KHR_lights_punctual":{"lights":[{"type":"directional"}]}},
        "cameras":[{"type":"perspective","perspective":{"yfov":1,"znear":0.1}}],
        "buffers":[{"byteLength":36,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}],
        "bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "nodes":[{"mesh":0,"translation":[0,0,-3],"children":[1]},
                 {"camera":0,"translation":[0,0,1],"extensions":{"KHR_lights_punctual":{"light":0}}}],
        "scenes":[{"nodes":[1]},{"name":"Triangle","nodes":[0]}],"scene":1
    }"#,
    )?)?;
    let model = renderer.upload_prefabs(&data)?;
    let other = renderer.upload_model(&data)?;
    let hidden = ModelData::try_from(GltfData::from_memory(
        br#"{
        "asset":{"version":"2.0"},
        "extensionsUsed":["KHR_node_visibility"],
        "buffers":[{"byteLength":36,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}],
        "bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "nodes":[{"mesh":0,"extensions":{"KHR_node_visibility":{"visible":false}}}],
        "scenes":[{"nodes":[0]}]
    }"#,
    )?)?;
    let hidden = renderer.upload_model(&hidden)?;
    let copy = renderer.place_scene(a, renderer.default_scene(hidden)?, Affine3A::IDENTITY)?;
    renderer.set_instance_transform(copy, Affine3A::from_translation(Vec3::X))?;
    renderer.set_instance_visible(copy, false)?;
    renderer.set_instance_visible(copy, true)?;
    assert!(!renderer.scene(a)?.meshes[0].is_visible());
    renderer.remove_instance(copy)?;
    renderer.unload_models(&[hidden])?;
    drop(data);
    let template = renderer.default_prefab(model)?;
    assert_eq!(template.index(), 1);
    assert_eq!(renderer.prefab_count(model)?, 2);
    assert!(renderer.prefab(model, 2).is_err());
    let first = renderer.instantiate(a, template, Affine3A::IDENTITY)?;
    let camera_only = renderer.instantiate(a, renderer.prefab(model, 0)?, Affine3A::IDENTITY)?;
    let second = renderer.instantiate(a, template, Affine3A::from_translation(Vec3::X))?;
    let third = renderer.instantiate(b, template, Affine3A::IDENTITY)?;
    let bare = renderer.place_mesh(a, other, MeshId(0), Affine3A::IDENTITY)?;
    let legacy = renderer.place_scene(b, renderer.default_scene(other)?, Affine3A::IDENTITY)?;
    assert_eq!(renderer.scene(b)?.cameras.len(), 1);
    assert_eq!(renderer.scene(b)?.lights.len(), 1);
    assert_eq!(renderer.scene(a)?.cameras[1].position.z, 1.);
    assert_eq!(renderer.scene(a)?.meshes.len(), 3);
    assert_eq!(renderer.scene(a)?.lights[2].pos.x, 1.);
    let camera = Camera::default();
    let draw = |r: &mut SceneRenderer, scene| -> vkengine::VulkanResult<_> {
        let lights = r.scene(scene)?.lights.clone();
        r.render(Frame {
            scene,
            camera: &camera,
            lights: &lights,
            environment: None,
            background: Default::default(),
            overlay: None,
        })
    };
    assert_eq!(draw(&mut renderer, a)?, FrameOutcome::Presented);
    let parent = NodeRef {
        instance: first,
        node: NodeId(0),
    };
    let child = NodeRef {
        instance: first,
        node: NodeId(1),
    };
    assert!(
        renderer
            .node_state(NodeRef {
                instance: camera_only,
                ..parent
            })
            .is_err()
    );
    renderer.set_node_visible(parent, false)?;
    assert!(!renderer.scene(a)?.meshes[0].is_visible());
    assert!(renderer.scene(a)?.meshes[1].is_visible());
    assert_eq!(renderer.scene(a)?.lights.len(), 2);
    assert_eq!(renderer.scene(a)?.cameras.len(), 3);
    assert!(renderer.node_state(child)?.visible);
    assert!(!renderer.node_state(child)?.effective_visible);
    assert_eq!(draw(&mut renderer, a)?, FrameOutcome::Presented);
    renderer.set_node_visible(child, false)?;
    renderer.set_node_visible(parent, true)?;
    assert!(!renderer.node_state(child)?.effective_visible);
    renderer.set_node_enabled(parent, false)?;
    renderer.set_node_visible(child, true)?;
    assert_eq!(renderer.scene(a)?.lights.len(), 2);
    assert_eq!(renderer.scene(a)?.cameras.len(), 2);
    renderer.set_node_enabled(parent, true)?;
    assert_eq!(renderer.scene(a)?.lights.len(), 3);
    assert_eq!(renderer.scene(a)?.cameras.len(), 3);
    let reflected = Affine3A::from_translation(Vec3::NEG_Z * 4.) * Affine3A::from_scale(Vec3::new(-1., 1., 1.));
    renderer.set_node_transform(parent, LocalTransform::Matrix(reflected))?;
    assert_eq!(renderer.scene(a)?.cameras[0].position.z, -3.);
    assert_eq!(renderer.scene(a)?.lights[0].pos.z, -3.);
    assert_eq!(renderer.scene(a)?.meshes[0].renderer.model, reflected);
    assert_eq!(draw(&mut renderer, a)?, FrameOutcome::Presented);
    assert!(
        renderer
            .set_node_transform(parent, LocalTransform::Matrix(Affine3A::from_scale(Vec3::ZERO)))
            .is_err()
    );
    assert_eq!(renderer.node_state(parent)?.world, reflected);
    *renderer.scene_meshes_mut(a)?.next().unwrap().visible = false;
    renderer.set_node_visible(parent, false)?;
    renderer.set_node_visible(parent, true)?;
    assert!(!renderer.scene(a)?.meshes[0].is_visible());
    renderer.set_node_enabled(parent, false)?;
    renderer.remove_instance(camera_only)?;
    renderer.remove_instance(first)?;
    assert!(renderer.node_state(parent).is_err());
    assert!(renderer.remove_instance(first).is_err());
    use vkengine::scene::{Attachment, DetachMode, RemovalPolicy};
    let world = renderer.create_scene();
    let identity = Affine3A::IDENTITY;
    let x = |amount| Affine3A::from_translation(Vec3::X * amount);
    assert!(renderer.define_prefab(model, &[NodeId(0), NodeId(1)]).is_err());
    assert!(renderer.define_prefab(model, &[NodeId(42)]).is_err());
    let lamp = renderer.define_prefab(model, &[NodeId(1)])?;
    assert_eq!(lamp.index(), 2);
    // Create children first so updating the parent must handle earlier view ranges.
    let torch = renderer.instantiate(world, lamp, identity)?;
    let sword = renderer.place_mesh(world, model, MeshId(0), identity)?;
    let actor = renderer.instantiate(world, template, identity)?;
    let group = renderer.create_group(world, x(2.))?;
    let hand = NodeRef {
        instance: actor,
        node: NodeId(0),
    };
    renderer.attach(actor, group, x(1.))?;
    renderer.attach(sword, hand, x(4.))?;
    renderer.attach(torch, sword, x(5.))?;
    assert_eq!(renderer.instance_parent(sword)?, Some(Attachment::Node(hand)));
    assert_eq!(renderer.instance_prefab(torch)?.unwrap().roots(), &[NodeId(1)]);
    assert_eq!(renderer.scene(world)?.lights[0].pos, Vec3::new(12., 0., -2.));
    assert!(renderer.attach(group, torch, identity).is_err());
    assert!(renderer.attach(actor, hand, identity).is_err());
    assert!(renderer.attach(torch, second, identity).is_err());
    assert!(
        renderer
            .attach(
                torch,
                NodeRef {
                    instance: sword,
                    node: NodeId(0)
                },
                identity
            )
            .is_err()
    );
    renderer.set_node_transform(hand, LocalTransform::Matrix(x(6.)))?;
    assert_eq!(renderer.scene(world)?.lights[0].pos, Vec3::new(18., 0., 1.));
    assert_eq!(renderer.scene(world)?.meshes[0].renderer.model, x(13.));
    assert!(renderer.set_instance_transform(sword, Affine3A::from_scale(Vec3::ZERO)).is_err());
    assert_eq!(renderer.instance_state(sword)?.world, x(13.));
    assert_eq!(renderer.scene(world)?.lights[0].pos.x, 18.);
    renderer.set_node_visible(hand, false)?;
    assert!(renderer.scene(world)?.lights.is_empty());
    assert_eq!(renderer.scene(world)?.cameras.len(), 2);
    assert!(!renderer.scene(world)?.meshes[0].is_visible());
    renderer.set_node_enabled(hand, false)?;
    renderer.set_node_visible(hand, true)?;
    assert!(renderer.scene(world)?.cameras.is_empty());
    // Replacement beside the disabled original.
    renderer.attach(sword, actor, x(4.))?;
    assert!(renderer.scene(world)?.meshes[0].is_visible());
    assert!(!renderer.scene(world)?.meshes[1].is_visible());
    assert_eq!(renderer.scene(world)?.lights[0].pos.x, 12.);
    renderer.set_instance_enabled(group, false)?;
    assert!(renderer.scene(world)?.cameras.is_empty());
    renderer.set_instance_enabled(group, true)?;
    renderer.set_instance_visible(group, false)?;
    assert!(renderer.scene(world)?.lights.is_empty());
    renderer.set_instance_visible(group, true)?;
    renderer.detach(sword, DetachMode::KeepWorld)?;
    assert_eq!(renderer.instance_transform(sword)?, x(7.));
    renderer.attach(sword, actor, x(4.))?;
    renderer.detach(sword, DetachMode::KeepLocal)?;
    assert_eq!(renderer.instance_state(sword)?.world, x(4.));
    renderer.attach(sword, actor, x(4.))?;
    renderer.remove_instance_with_policy(actor, RemovalPolicy::DetachChildren)?;
    assert_eq!(renderer.instance_parent(sword)?, None);
    assert_eq!(renderer.instance_state(sword)?.world, x(7.));
    assert_eq!(renderer.instance_state(torch)?.world, x(12.));
    assert!(renderer.attach(sword, hand, identity).is_err());
    renderer.attach(sword, group, Affine3A::from_translation(Vec3::new(-2., 0., -3.)))?;
    renderer.unload_models(&[model])?;
    assert_eq!(renderer.instance_prefab(torch)?.unwrap().roots(), &[NodeId(1)]);
    assert_eq!(draw(&mut renderer, world)?, FrameOutcome::Presented);
    renderer.remove_instance(group)?;
    assert_eq!(renderer.instances(world)?.count(), 0);
    assert!(renderer.scene(world)?.meshes.is_empty());
    assert!(renderer.scene(world)?.lights.is_empty());
    assert!(renderer.scene(world)?.cameras.is_empty());
    renderer.destroy_scene(world)?;
    assert!(renderer.instantiate(a, template, Affine3A::IDENTITY).is_err());
    assert_eq!(renderer.instance_prefab(second)?.unwrap().name, Some("Triangle"));
    let light = NodeRef {
        instance: second,
        node: NodeId(1),
    };
    renderer.set_node_visible(light, false)?;
    assert!(renderer.scene(a)?.lights.is_empty());
    renderer.set_node_visible(light, true)?;
    let rotated = Affine3A::from_rotation_y(std::f32::consts::FRAC_PI_2);
    renderer.set_instance_transform(second, rotated)?;
    assert!(renderer.set_instance_transform(second, Affine3A::from_scale(Vec3::ZERO)).is_err());
    assert_eq!(renderer.instance_transform(second)?, rotated);
    assert_eq!(renderer.instance_transform(third)?, Affine3A::IDENTITY);
    let scene = renderer.scene(a)?;
    assert!((scene.cameras[0].position.x + 2.).abs() < 1e-5);
    assert!((scene.lights[0].direction.x + 1.).abs() < 1e-5);
    assert!((scene.meshes[0].renderer.model.translation.x + 3.).abs() < 1e-5);
    assert_eq!(renderer.scene(b)?.lights[0].pos.z, -2.);
    renderer.remove_instance(second)?;
    assert_eq!(renderer.scene(a)?.meshes.len(), 1);
    assert!(renderer.scene(a)?.lights.is_empty());
    renderer.set_instance_transform(bare, Affine3A::from_translation(Vec3::NEG_Z))?;
    renderer.unload_models(&[other])?;
    renderer.remove_instance(legacy)?;
    renderer.set_settings(vkengine::scene::RenderSettings {
        front_to_back: true,
        ..renderer.settings()
    })?;
    assert_eq!(draw(&mut renderer, b)?, FrameOutcome::Presented);
    renderer.destroy_scene(b)?;
    assert!(renderer.scene(b).is_err());
    assert!(renderer.remove_instance(third).is_err());
    let c = renderer.create_scene();
    assert_ne!(b, c);
    assert_eq!(draw(&mut renderer, a)?, FrameOutcome::Presented);
    renderer.destroy_scenes(&[a, c])?;
    Ok(())
}
