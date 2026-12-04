//! Run with `cargo run -p vkengine --example native_scene --features winit`.

use ash::vk;
use glam::{Affine2, Affine3A, Quat, Vec3};
use std::error::Error;
use vkengine::model::{
    Aabb, Indices, MaterialDesc, MaterialId, MeshData, MeshId, MeshInstance, MeshPrimitive, ModelData, SceneData, TextureBinding,
    TextureData, TextureId, TexturePixels, TextureSource, Vertex,
};
use vkengine::scene::{Background, Frame, FrameOutcome, SceneRenderer};
use vkengine::{Camera, MeshShading};
use winit::event::{ElementState, Event, KeyEvent, WindowEvent};
use winit::event_loop::EventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::Window;

fn triangle_asset() -> ModelData {
    let corners = [
        ([-0.4, -0.4, 0.0], [0, 255, 0, 255]),
        ([0.4, -0.4, 0.0], [0, 0, 255, 255]),
        ([0.0, 0.4, 0.0], [255, 0, 0, 255]),
    ];
    ModelData {
        meshes: vec![MeshData {
            name: Some("Triangle".into()),
            vertices: corners
                .map(|(position, color)| Vertex {
                    position,
                    color,
                    ..Vertex::default()
                })
                .into(),
            indices: Indices::U16(vec![0, 1, 2]),
            primitives: vec![MeshPrimitive {
                indices: 0..3,
                vertices: 0..3,
                bounds: Some(Aabb {
                    min: Vec3::new(-0.4, -0.4, 0.0),
                    max: Vec3::new(0.4, 0.4, 0.0),
                }),
                material: Some(MaterialId(0)),
                ..MeshPrimitive::default()
            }],
            ..MeshData::default()
        }],
        materials: vec![MaterialDesc {
            shading: MeshShading::Unlit,
            base_color_texture: Some(TextureBinding {
                texture: TextureId(0),
                transform: Affine2::IDENTITY,
            }),
            double_sided: true,
            ..MaterialDesc::default()
        }],
        textures: vec![TextureData {
            name: Some("White".into()),
            sampler: Default::default(),
            source: TextureSource::Pixels(TexturePixels {
                size: [1, 1],
                format: vk::Format::R8G8B8A8_SRGB,
                bytes: vec![255; 4],
                options: Default::default(),
            }),
        }],
        scenes: vec![SceneData {
            instances: vec![MeshInstance {
                mesh: MeshId(0),
                transform: Affine3A::IDENTITY,
                name: None,
                enabled: true,
            }],
            ..SceneData::default()
        }],
        default_scene: Some(0),
    }
}

fn root_scene() -> ModelData {
    ModelData {
        scenes: vec![SceneData {
            cameras: vec![Camera {
                position: Vec3::new(0.0, 0.0, 3.0),
                ..Camera::default()
            }],
            ..SceneData::default()
        }],
        default_scene: Some(0),
        ..ModelData::default()
    }
}

fn second_transform(raised: bool) -> Affine3A {
    Affine3A::from_scale_rotation_translation(
        Vec3::splat(0.85),
        Quat::from_rotation_z(15.0_f32.to_radians()),
        Vec3::new(0.6, if raised { 0.4 } else { 0.0 }, 0.0),
    )
}

// Use the same winit entry points as vktest.
#[allow(deprecated)]
fn main() -> Result<(), Box<dyn Error>> {
    let event_loop = EventLoop::new()?;
    let window =
        event_loop.create_window(Window::default_attributes().with_title("vkengine native scene (Space: move, Delete: toggle)"))?;
    let window = std::sync::Arc::new(window);
    let mut renderer = SceneRenderer::new(window.clone(), "vkengine native scene", Default::default())?;
    let root = renderer.upload_model(&root_scene())?;
    let scene = renderer.default_scene(root)?;
    let camera = renderer.initial_camera(scene)?;
    let asset = renderer.upload_model(&triangle_asset())?;
    let template = renderer.default_scene(asset)?;
    renderer.place_mesh(scene, asset, MeshId(0), Affine3A::from_translation(Vec3::new(-0.6, 0.0, 0.0)))?;
    let mut raised = false;
    let mut second = Some(renderer.place_scene(scene, template, second_transform(raised))?);

    let mut render_error = None;
    let mut last_counts = None;
    window.request_redraw();
    event_loop.run(|event, event_loop| match event {
        Event::WindowEvent {
            event: WindowEvent::CloseRequested,
            ..
        } => event_loop.exit(),
        Event::WindowEvent {
            event: WindowEvent::Resized(size),
            ..
        } => {
            renderer.resize(size.width, size.height);
            window.request_redraw();
        }
        Event::WindowEvent {
            event:
                WindowEvent::KeyboardInput {
                    event:
                        KeyEvent {
                            physical_key: PhysicalKey::Code(key),
                            state: ElementState::Pressed,
                            repeat: false,
                            ..
                        },
                    ..
                },
            ..
        } => {
            let result = match (key, second) {
                (KeyCode::Space, Some(id)) => {
                    raised = !raised;
                    renderer.set_placement_transform(id, second_transform(raised))
                }
                (KeyCode::Delete, Some(id)) => renderer.remove_placement(id).map(|()| second = None),
                (KeyCode::Delete, None) => renderer
                    .place_scene(scene, template, second_transform(raised))
                    .map(|id| second = Some(id)),
                _ => return,
            };
            if let Err(error) = result {
                render_error = Some(error);
                event_loop.exit();
                return;
            }
            window.request_redraw();
        }
        Event::WindowEvent {
            event: WindowEvent::RedrawRequested,
            ..
        } => {
            match renderer.render(Frame {
                scene,
                camera: &camera,
                lights: &[],
                environment: None,
                background: Background::default(),
                #[cfg(feature = "egui")]
                overlay: None,
            }) {
                Ok(FrameOutcome::Presented) => {
                    let counts = renderer.primitive_visibility(scene).expect("presented frame counts");
                    let pair = (counts.visible, counts.total);
                    if last_counts != Some(pair) {
                        last_counts = Some(pair);
                        println!("Visible primitives {} / {}", counts.visible, counts.total);
                    }
                }
                Ok(FrameOutcome::Skipped) if !renderer.is_window_hidden() => window.request_redraw(),
                Ok(_) => (),
                Err(error) => {
                    render_error = Some(error);
                    event_loop.exit();
                }
            }
        }
        _ => (),
    })?;
    if let Some(error) = render_error {
        return Err(error.into());
    }
    Ok(())
}
