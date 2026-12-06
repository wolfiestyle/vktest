#![cfg(all(feature = "scene", feature = "winit", any(target_os = "windows", target_os = "linux")))]

use ash::vk;
use glam::{Affine3A, UVec2};
use std::sync::Arc;
use vkengine::model::{Indices, MaterialDesc, MaterialId, MeshData, MeshId, MeshInstance, MeshPrimitive, ModelData, SceneData, Vertex};
use vkengine::scene::{BlendRenderer, SceneModel};
use vkengine::{CubeData, ImageData, MeshAlphaMode, Texture, VkError, VulkanEngine};
#[cfg(target_os = "windows")]
use winit::platform::windows::EventLoopBuilderExtWindows as _;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;
use winit::{event_loop::EventLoop, window::Window};

#[test]
#[ignore = "requires a Vulkan device, validation layers and a window system"]
#[allow(deprecated)]
fn blended_draws_require_preparation_for_the_frame_and_renderer() -> Result<(), Box<dyn std::error::Error>> {
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    let mut engine = VulkanEngine::new(window, "Blended draw preparation", Default::default())?;
    let mut blend = BlendRenderer::new(&engine)?;
    let pixels = &[255; 4];
    let cube = engine.create_cubemap(1, 1, CubeData::from_array([pixels; 6]))?;
    let lut = Texture::new(
        engine.device(),
        UVec2::ONE,
        vk::Format::R8G8B8A8_UNORM,
        ImageData::Single(pixels),
        None,
        Default::default(),
    )?;
    let data = ModelData {
        meshes: vec![MeshData {
            vertices: [[-0.5, -0.5, 0.0], [0.5, -0.5, 0.0], [0.0, 0.5, 0.0]]
                .map(|position| Vertex {
                    position,
                    ..Vertex::default()
                })
                .into(),
            indices: Indices::U16(vec![0, 1, 2]),
            primitives: vec![MeshPrimitive {
                indices: 0..3,
                vertices: 0..3,
                material: Some(MaterialId(0)),
                ..Default::default()
            }],
            ..Default::default()
        }],
        materials: vec![MaterialDesc {
            alpha_mode: MeshAlphaMode::Blend,
            ..Default::default()
        }],
        scenes: vec![SceneData {
            instances: vec![
                MeshInstance {
                    mesh: MeshId(0),
                    transform: Affine3A::IDENTITY,
                    name: None,
                    enabled: true,
                };
                2
            ],
            ..Default::default()
        }],
        ..Default::default()
    };
    let mut model = SceneModel::from_model(&engine, &data)?;
    let [mesh, other] = model.scenes[0].meshes.as_mut_slice() else {
        unreachable!("the model has two instances")
    };

    let empty = mesh.render(&engine, &cube, &cube, &lut)?;
    let draw = blend.render(&engine, [&*mesh], &cube, &cube, &lut)?.unwrap();
    assert!(engine.submit_draw_commands([empty, draw])?);
    assert!(matches!(
        blend.render(&engine, [&*mesh], &cube, &cube, &lut),
        Err(VkError::InvalidArgument {
            operation: "BlendRenderer::render",
            argument: "meshes",
            ..
        })
    ));

    mesh.render(&engine, &cube, &cube, &lut)?;
    std::mem::swap(&mut mesh.renderer, &mut other.renderer);
    assert!(matches!(
        blend.render(&engine, [&*mesh], &cube, &cube, &lut),
        Err(VkError::InvalidArgument {
            operation: "BlendRenderer::render",
            argument: "meshes",
            ..
        })
    ));
    std::mem::swap(&mut mesh.renderer, &mut other.renderer);
    assert!(blend.render(&engine, [&*mesh], &cube, &cube, &lut)?.is_some());

    engine.set_vsync(!engine.is_vsync_on())?;
    assert!(matches!(
        blend.render(&engine, [&*mesh], &cube, &cube, &lut),
        Err(VkError::InvalidArgument {
            operation: "BlendRenderer::render",
            argument: "meshes",
            ..
        })
    ));
    Ok(())
}
