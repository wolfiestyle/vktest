use super::*;
use crate::MeshAlphaMode;
use crate::model::{MaterialDesc, MeshPrimitive};
use crate::renderer::{IndirectDraw, IndirectDraws, MeshFrameUpload};
use crate::scene::upload::resolve_draw;
use glam::{Affine3A, Vec3};

#[test]
#[ignore = "requires a Vulkan device, validation layers and a window system"]
#[allow(deprecated)]
fn stable_gpu_sort_across_blocks() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "windows")]
    use winit::platform::windows::EventLoopBuilderExtWindows as _;
    #[cfg(target_os = "linux")]
    use winit::platform::x11::EventLoopBuilderExtX11 as _;
    use winit::{event_loop::EventLoop, window::Window};
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    let mut engine = VulkanEngine::new(window, "Opaque sort test", Default::default())?;
    assert!(engine.prepare_frame()?);
    engine.camera = crate::Camera::default();
    engine.projection = engine.camera.get_projection(1.0, true);
    engine.view_proj = engine.projection;
    let device = engine.device().clone();
    let culling = SceneCulling::new(&engine)?;
    let pipelines = SortPipelines::new(&engine, **culling.layout)?;
    let mut ring = CmdBufferRing::new(&device)?;
    let mut frame = MeshFrameUpload::default();
    frame.push_instance(Affine3A::IDENTITY, true)?;
    frame.push_draw(0, 0)?;
    let records = frame.upload_static_records(&engine)?;

    // A partial final block beyond the old 2048 limit, then masked draws.
    // Wide boxes have far centers, but their sampled surface is nearest.
    const N: u32 = 2051;
    let mut candidates = Vec::new();
    let mut input = Vec::new();
    let mut draws = Vec::new();
    for id in 0..N + 2 {
        let (mut draw, _) = resolve_draw(&MeshPrimitive::default(), &MaterialDesc::default())?;
        draw.index_offset = id * 3;
        draw.index_count = 3;
        draw.vertex_offset = id;
        if id >= N {
            draw.alpha_mode = MeshAlphaMode::Mask;
        }
        let (near, far) = match id % 3 {
            0 => (40., 40.),
            1 => (1., 100.),
            _ => (8., 8.),
        };
        let mut c = CullCandidate::new(
            draw,
            Some(Aabb {
                min: Vec3::new(0., 0., -far),
                max: Vec3::new(0., 0., -near),
            }),
            0,
        );
        c.set_samples(0);
        candidates.push(c);
        input.push([3, u32::from(id % 7 != 0), id * 3, id, id]);
        draws.push(IndirectDraw {
            draw,
            frame_index: id,
            group: 0,
            front_face: vk::FrontFace::COUNTER_CLOCKWISE,
        });
    }
    let mut indirect = IndirectDraws::default();
    indirect.build(draws, std::num::NonZeroU32::MAX, false);
    let plan = SortPlan::new(&engine, &indirect.batches, input.len(), |_| Ok(vec![[[0, u32::MAX]; 32]]))?.unwrap();
    let candidates = CullCandidate::upload(&engine, &candidates)?;
    let mut buffer = device.allocate_cpu_buffer(input.len() as u64 * 20 + plan.scratch_bytes(), vk::BufferUsageFlags::STORAGE_BUFFER)?;
    buffer.map()?.write_slice(&input, 0);
    let mut commands = engine.compute_context().begin_compute(&mut ring)?;
    pipelines.record(
        &engine,
        &mut commands,
        [
            candidates.descriptor(),
            records.descriptor(),
            buffer.descriptor(),
            vk::DescriptorBufferInfo::default(),
        ],
        &plan,
    )?;
    let barrier = vk::MemoryBarrier2::default()
        .src_stage_mask(vk::PipelineStageFlags2::COMPUTE_SHADER)
        .src_access_mask(vk::AccessFlags2::SHADER_WRITE)
        .dst_stage_mask(vk::PipelineStageFlags2::HOST)
        .dst_access_mask(vk::AccessFlags2::HOST_READ);
    // SAFETY: All bindings live through the wait, and the host reads only after completion.
    unsafe {
        device.cmd_pipeline_barrier2(
            commands.command_buffer(),
            &vk::DependencyInfo::default().memory_barriers(&[barrier]),
        )
    };
    assert!(engine.submit_frame_with_compute([commands.finish()?], [], None)?);
    device.device_wait_idle()?;
    let mut output = vec![[0u32; 5]; input.len()];
    // SAFETY: The entire command prefix was initialized and the queue is idle.
    unsafe { buffer.map()?.read_bytes(bytemuck::cast_slice_mut(&mut output), 0) };
    input[..N as usize].sort_by_key(|c| if c[1] == 0 { 3 } else { (c[4] + 2) % 3 });
    assert_eq!(output, input);
    Ok(())
}
