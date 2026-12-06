#![cfg(all(feature = "winit", any(target_os = "windows", target_os = "linux")))]

use ash::vk;
use glam::UVec2;
use std::sync::Arc;
use vkengine::{Baker, CubeData, ImageData, SkyboxRenderer, Texture, VkError, VulkanEngine};
#[cfg(target_os = "windows")]
use winit::platform::windows::EventLoopBuilderExtWindows as _;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;
use winit::{event_loop::EventLoop, window::Window};

#[test]
#[ignore = "requires a Vulkan device, validation layers and a window system"]
#[allow(deprecated)]
fn rejects_incompatible_baker_and_skybox_textures() -> Result<(), Box<dyn std::error::Error>> {
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    let engine = VulkanEngine::new(window, "Sampled texture validation", Default::default())?;
    let baker = Baker::new(&engine)?;
    let mut skybox = SkyboxRenderer::new(&engine)?;
    let pixels = &[255; 4];
    let faces = CubeData::from_array([pixels; 6]);
    let panorama = Texture::new(
        engine.device(),
        UVec2::splat(2),
        vk::Format::R8G8B8A8_UNORM,
        ImageData::Single(&[255; 16]),
        None,
        Default::default(),
    )?;
    assert_eq!(panorama.info().sampler, vk::Sampler::null());
    let cube = baker.equirect_to_cubemap(&panorama, true, None)?;
    assert_eq!(cube.image().props().mip_levels, 2);
    let irradiance = baker.generate_irradiance_map(&cube)?;
    assert_eq!(irradiance.info().image_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let prefiltered = baker.generate_prefilter_map(&cube)?;
    assert_eq!(prefiltered.info().image_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    let brdf_lut = baker.generate_brdf_lut()?;
    assert_eq!(brdf_lut.info().image_layout, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL);
    skybox.render(&engine, &cube)?;

    assert!(matches!(
        baker.generate_irradiance_map(&panorama),
        Err(VkError::InvalidArgument { .. })
    ));
    assert!(matches!(
        baker.generate_prefilter_map(&panorama),
        Err(VkError::InvalidArgument { .. })
    ));
    assert!(matches!(
        baker.equirect_to_cubemap(&cube, false, None),
        Err(VkError::InvalidArgument { .. })
    ));
    assert!(matches!(skybox.render(&engine, &panorama), Err(VkError::InvalidArgument { .. })));

    let empty = Texture::new_empty(engine.device(), *cube.image().props(), vk::ImageCreateFlags::CUBE_COMPATIBLE, None)?;
    assert!(matches!(skybox.render(&engine, &empty), Err(VkError::InvalidArgument { .. })));
    let integer_cube = Texture::new(
        engine.device(),
        UVec2::ONE,
        vk::Format::R8G8B8A8_UINT,
        ImageData::Cube(faces),
        None,
        Default::default(),
    )?;
    assert!(matches!(
        skybox.render(&engine, &integer_cube),
        Err(VkError::InvalidArgument { .. })
    ));

    let other_window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    let other_engine = VulkanEngine::new(other_window, "Foreign texture device", Default::default())?;
    let foreign_cube = other_engine.create_cubemap(1, 1, faces)?;
    assert_eq!(
        foreign_cube.info().sampler,
        other_engine.get_sampler(vk::SamplerAddressMode::CLAMP_TO_EDGE.into())?
    );
    assert!(matches!(
        baker.generate_irradiance_map(&foreign_cube),
        Err(VkError::InvalidArgument { .. })
    ));
    assert!(matches!(
        skybox.render(&engine, &foreign_cube),
        Err(VkError::InvalidArgument { .. })
    ));
    Ok(())
}
