#![cfg(all(feature = "gltf", feature = "winit", any(target_os = "windows", target_os = "linux")))]

use std::sync::Arc;
use vkengine::VkError;
use vkengine::gltf::GltfImagePolicy;
use vkengine::gltf::import::GltfData;
use vkengine::model::ModelData;
use vkengine::scene::{Frame, FrameOutcome, SceneRenderer};
#[cfg(target_os = "windows")]
use winit::platform::windows::EventLoopBuilderExtWindows as _;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;
use winit::{event_loop::EventLoop, window::Window};

const SCENE: &[u8] = include_bytes!("fixtures/missing-images.gltf");

fn check_decoded_texture_mip_levels(window: Arc<Window>) -> Result<(), Box<dyn std::error::Error>> {
    use vkengine::VulkanEngine;
    use vkengine::gltf::import::{ImageData, MinFilter};

    let engine = VulkanEngine::new(window, "glTF mip levels", Default::default())?;
    let mut gltf = GltfData::from_memory(
        br#"{"asset":{"version":"2.0"},"images":[{"uri":"data:application/octet-stream;base64,AA=="}],"textures":[{"source":0}]}"#,
    )?;
    gltf.images[0].data = ImageData::Decoded(image::DynamicImage::new_rgba8(4, 2));
    for (filter, expected_levels) in [(MinFilter::Linear, 1), (MinFilter::LinearMipmapLinear, 3)] {
        gltf.textures[0].min_filter = filter;
        let texture = engine.create_gltf_texture(&gltf.textures[0], &gltf)?;
        assert_eq!(texture.image().props().mip_levels, expected_levels);
    }

    let mut gltf = GltfData::from_memory(
        br#"{
            "asset":{"version":"2.0"},
            "images":[{"uri":"data:application/octet-stream;base64,AA=="}],
            "samplers":[{"minFilter":9729},{"minFilter":9729,"wrapS":33071},{"minFilter":9987}],
            "textures":[{"source":0,"sampler":0},{"source":0,"sampler":1},{"source":0,"sampler":2},{"source":0,"sampler":0}],
            "materials":[{
                "pbrMetallicRoughness":{"baseColorTexture":{"index":0},"metallicRoughnessTexture":{"index":3}},
                "emissiveTexture":{"index":1}
            },{
                "pbrMetallicRoughness":{"baseColorTexture":{"index":2}}
            }]
        }"#,
    )?;
    gltf.images[0].data = ImageData::Decoded(image::DynamicImage::new_rgba8(4, 2));
    let resources = engine.create_resources_for_model(&gltf)?;
    let [base_color, emissive, mipmapped, linear] = resources.textures.as_slice() else {
        panic!("expected four texture entries")
    };
    assert_eq!(base_color.image().handle(), emissive.image().handle());
    assert_eq!(base_color.info().image_view, emissive.info().image_view);
    assert_ne!(base_color.info().sampler, emissive.info().sampler);
    assert_ne!(base_color.image().handle(), mipmapped.image().handle());
    assert_eq!(mipmapped.image().props().mip_levels, 3);
    assert_ne!(base_color.image().handle(), linear.image().handle());
    assert_ne!(base_color.image().props().format, linear.image().props().format);

    let mut gltf = GltfData::from_memory(
        br#"{
            "asset":{"version":"2.0"},
            "extensionsUsed":["KHR_texture_basisu"],
            "images":[{"uri":"data:image/ktx2;base64,AQID"},{"uri":"data:application/octet-stream;base64,AA=="}],
            "textures":[{"source":1,"extensions":{"KHR_texture_basisu":{"source":0}}}]
        }"#,
    )?;
    gltf.images[1].data = ImageData::Decoded(image::DynamicImage::new_rgba8(4, 2));
    let resources = engine.create_resources_for_model(&gltf)?;
    assert_eq!(resources.textures[0].image().props().width, 4);
    Ok(())
}

#[test]
#[ignore = "requires a Vulkan device, validation layers and a window system"]
#[allow(deprecated)]
fn scene_renders_with_missing_images_but_strict_loading_rejects_them() -> Result<(), Box<dyn std::error::Error>> {
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    check_decoded_texture_mip_levels(window.clone())?;
    let mut renderer = SceneRenderer::new(window, "glTF image fallback", Default::default())?;
    let mut gltf = GltfData::from_memory(SCENE)?;
    assert!(matches!(
        renderer.upload_gltf_with_image_policy(&gltf, GltfImagePolicy::Strict),
        Err(VkError::GltfImage { image: 0, .. })
    ));
    let mut model_data = ModelData::from_gltf(&gltf)?;
    model_data.gltf_image_policy = GltfImagePolicy::Strict;
    assert!(matches!(
        renderer.upload_model(&model_data),
        Err(VkError::GltfImage { image: 0, .. })
    ));
    model_data.gltf_image_policy = GltfImagePolicy::Fallback;
    let model = renderer.upload_model(&model_data)?;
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
