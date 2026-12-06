#![cfg(feature = "gltf")]

use vkengine::VkError;
use vkengine::gltf::import::{GltfData, ImageData, ImportError, NodeId};
use vkengine::model::{ModelData, ModelError, TextureId};

#[test]
fn malformed_image_view_is_recorded_as_missing_during_import() {
    let document = br#"{
        "asset":{"version":"2.0"},
        "buffers":[{"byteLength":1,"uri":"data:application/octet-stream;base64,AA=="}],
        "bufferViews":[{"buffer":0,"byteOffset":4,"byteLength":1}],
        "images":[{"bufferView":0,"mimeType":"image/png"}],
        "scenes":[{"nodes":[]}],"scene":0
    }"#;
    let data = GltfData::from_memory(document).expect("the model should import with a missing image");
    let [image] = data.images.as_slice() else {
        panic!("expected exactly one imported image");
    };
    assert!(matches!(
        &image.data,
        ImageData::Missing(error) if matches!(error.as_ref(), ImportError::BufferViewRange { id: 0 })
    ));
}

#[test]
fn model_conversion_rejects_a_mutated_scene_root() {
    let document = br#"{"asset":{"version":"2.0"},"nodes":[{}],"scenes":[{"nodes":[0]}],"scene":0}"#;
    let mut data = GltfData::from_memory(document).unwrap();
    data.scenes[0].root_nodes[0] = NodeId(1);
    assert!(matches!(
        ModelData::from_gltf(&data),
        Err(VkError::GltfImport(ImportError::InvalidSceneRoot { scene: 0, node: 1 }))
    ));
    assert!(matches!(
        ModelData::try_from(data),
        Err(VkError::GltfImport(ImportError::InvalidSceneRoot { scene: 0, node: 1 }))
    ));
}

#[test]
fn import_rejects_cyclic_scene_nodes() {
    let document = br#"{"asset":{"version":"2.0"},"nodes":[{"children":[0]}],"scenes":[{"nodes":[0]}],"scene":0}"#;
    assert!(matches!(GltfData::from_memory(document), Err(ImportError::NodeCycle)));
}

#[test]
fn native_material_rejects_integer_texture() {
    assert_eq!(
        integer_texture_model().validate(),
        Err(ModelError::Texture {
            texture: TextureId(0),
            reason: "material textures must use a format sampled as floating-point color",
        })
    );
}

fn integer_texture_model() -> ModelData {
    use ash::vk;
    use vkengine::model::{MaterialDesc, TextureBinding, TextureData, TextureId, TexturePixels, TextureSource};

    ModelData {
        textures: vec![TextureData {
            name: None,
            sampler: vk::Filter::NEAREST.into(),
            source: TextureSource::Pixels(TexturePixels {
                size: [1, 1],
                format: vk::Format::R8_UINT,
                bytes: vec![255],
                options: Default::default(),
            }),
        }],
        materials: vec![MaterialDesc {
            base_color_texture: Some(TextureBinding { texture: TextureId(0), transform: glam::Affine2::IDENTITY }),
            ..Default::default()
        }],
        ..Default::default()
    }
}

#[cfg(all(feature = "winit", target_os = "windows"))]
#[test]
#[ignore = "requires Vulkan and a window"]
#[allow(deprecated)]
fn renderer_rejects_invalid_application_names_and_material_textures() -> Result<(), Box<dyn std::error::Error>> {
    use std::sync::Arc;
    use vkengine::scene::SceneRenderer;
    use winit::{event_loop::EventLoop, platform::windows::EventLoopBuilderExtWindows as _, window::Window};

    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    assert!(matches!(
        SceneRenderer::new(window.clone(), "invalid\0name", Default::default()),
        Err(VkError::InvalidArgument {
            operation: "VulkanEngine::new",
            argument: "app_name",
            ..
        })
    ));
    let mut renderer = SceneRenderer::new(window, "scene safety audit", Default::default())?;
    assert!(matches!(
        renderer.upload_model(&integer_texture_model()),
        Err(VkError::Model(ModelError::Texture { texture: TextureId(0), .. }))
    ));
    Ok(())
}
