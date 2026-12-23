//! Exercise the GPU patch through scene submission, including frame-slot reuse.
use crate::device::VkBuffer;
use crate::model::{Indices, MaterialDesc, MaterialId, MeshData, MeshId, MeshInstance, MeshPrimitive, ModelData, SceneData, Vertex};
use crate::scene::{Frame, FrameOutcome, RenderSettings, SceneRenderer};
use crate::{Camera, MeshAlphaMode};
use ash::vk;
use glam::{Affine3A, Vec3};
use std::sync::Arc;
use winit::window::Window;

fn layers() -> ModelData {
    let mut model = ModelData::default();
    let mut scene = SceneData::default();
    // Ordinary blends straddle glass in the sorted list. The opaque blocker
    // covers the glass but leaves the foreground blend visible.
    for (index, z) in [-4., -3., -2., -2.5].into_iter().enumerate() {
        let blocker = index == 3;
        model.materials.push(MaterialDesc {
            alpha_mode: if blocker { MeshAlphaMode::Opaque } else { MeshAlphaMode::Blend },
            transmission_factor: if index == 1 { 0.8 } else { 0. },
            double_sided: true,
            ..Default::default()
        });
        let h = if blocker { 2. } else { 0.5 };
        model.meshes.push(MeshData {
            vertices: [[-h, -h, 0.], [h, -h, 0.], [0., h, 0.]]
                .map(|position| Vertex {
                    position,
                    normal_tangent: [0, 0, i16::MAX, 0],
                    color: [255; 4],
                    ..Default::default()
                })
                .into(),
            indices: Indices::U16(vec![0, 1, 2]),
            primitives: vec![MeshPrimitive {
                indices: 0..3,
                vertices: 0..3,
                material: Some(MaterialId(index)),
                has_normals: true,
                ..Default::default()
            }],
            ..Default::default()
        });
        scene.instances.push(MeshInstance {
            mesh: MeshId(index),
            transform: Affine3A::from_translation(Vec3::Z * z),
            name: None,
            enabled: true,
        });
    }
    for (blocked, blends) in [(true, true), (false, true), (true, false), (false, false)] {
        scene.instances[0].enabled = blends;
        scene.instances[2].enabled = blends;
        scene.instances[3].enabled = blocked;
        model.scenes.push(scene.clone());
    }
    model
}

#[test]
#[ignore = "requires a Vulkan device with HDR compositing, validation layers and a window system"]
#[allow(deprecated)]
fn transmission_visibility_reuses_slots() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "windows")]
    use winit::platform::windows::EventLoopBuilderExtWindows as _;
    #[cfg(target_os = "linux")]
    use winit::platform::x11::EventLoopBuilderExtX11 as _;
    let events = winit::event_loop::EventLoop::builder().with_any_thread(true).build()?;
    let window = events.create_window(Window::default_attributes().with_visible(false))?;
    check_frames(window)
}

fn check_frames(window: Window) -> Result<(), Box<dyn std::error::Error>> {
    let mut renderer = SceneRenderer::new_with_settings(
        Arc::new(window),
        "Transmission visibility",
        Default::default(),
        RenderSettings {
            msaa_samples: 1,
            hdr_compositing: Some(true),
            vsync: false,
            ..Default::default()
        },
    )?;
    let model = renderer.upload_model(&layers())?;
    let mut checks = Vec::new();
    for samples in renderer.supported_msaa_samples() {
        renderer.set_settings(RenderSettings {
            msaa_samples: samples,
            ..renderer.settings()
        })?;
        // Revisit a visible scene after a hidden one. Advance past the upload
        // ring length so the retained samples come from different slots.
        for index in [0, 1, 2, 3, 0] {
            let scene = renderer.scene_id(model, index)?;
            let visible = (index % 2) as u32;
            let blends = index < 2;
            for _ in 0..crate::engine::QUEUE_DEPTH + 2 {
                assert_eq!(
                    renderer.render(Frame {
                        scene,
                        camera: &Camera::default(),
                        lights: &[],
                        environment: None,
                        background: Default::default(),
                        overlay: None,
                    })?,
                    FrameOutcome::Presented
                );
            }
            let frame = renderer.stats().frame_count - 1;
            let blends_renderer = &renderer.blend_renderer;
            let late = &blends_renderer.scene_pass.indirect;
            let expected = if blends { vec![1, visible, 1] } else { vec![visible] };
            assert_eq!(late.counts().0, expected.len());
            checks.push((samples, index, late.uploaded_commands(frame).clone(), expected));
            use crate::scene::TransmissionPasses;
            let sample = renderer.primitive_visibility(scene).unwrap();
            assert_eq!(sample.snapshot_blend_draws, if blends { 2 } else { 0 });
            if visible == 0 {
                assert_eq!(sample.transmission, TransmissionPasses::Culled);
            } else {
                assert!(matches!(sample.transmission, TransmissionPasses::Snapshot { blend_redraw, .. } if blend_redraw == blends));
            }
            if blends {
                let redraw = &blends_renderer.snapshot_pass.as_ref().unwrap().indirect;
                assert_eq!(redraw.counts().0, 2);
                checks.push((samples, index, redraw.uploaded_commands(frame).clone(), vec![visible; 2]));
            }
        }
    }

    // Publish the GPU writes once, after all submissions. Holding each checked
    // upload keeps later frames from reusing it while the test reads the results.
    let commands = renderer.device().begin_one_time_commands()?;
    let host = vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_STORAGE_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
        .dst_access_mask(vk::AccessFlags2::HOST_READ);
    // SAFETY: The command buffer is recording on the same graphics queue.
    unsafe {
        renderer
            .device()
            .cmd_pipeline_barrier2(commands.buffer(), &vk::DependencyInfo::default().memory_barriers(&[host]))
    };
    commands.submit_and_wait()?;
    drop(renderer);
    for (samples, scene, buffer, expected) in checks {
        let mut buffer: VkBuffer = Arc::into_inner(buffer).expect("frame still owns the upload");
        let map = buffer.map()?;
        for (i, count) in expected.into_iter().enumerate() {
            let offset =
                i * size_of::<vk::DrawIndexedIndirectCommand>() + std::mem::offset_of!(vk::DrawIndexedIndirectCommand, instance_count);
            let mut bytes = [0; 4];
            // SAFETY: The initialized coherent upload is idle and host-visible.
            unsafe { map.read_bytes(&mut bytes, offset) };
            assert_eq!(u32::from_ne_bytes(bytes), count, "{samples}x MSAA, scene {scene}, command {i}");
        }
    }
    Ok(())
}
