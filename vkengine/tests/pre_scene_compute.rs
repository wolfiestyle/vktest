#![cfg(all(feature = "scene", feature = "winit", any(target_os = "windows", target_os = "linux")))]

use ash::vk;
use inline_spirv::inline_spirv;
use std::slice;
use std::sync::Arc;
use vkengine::model::{ModelData, SceneData};
use vkengine::scene::{Frame, FrameOutcome, SceneRenderer};
use vkengine::{Camera, CmdBufferRing, CreateFromInfo, Pipeline, VkError};
#[cfg(target_os = "windows")]
use winit::platform::windows::EventLoopBuilderExtWindows as _;
#[cfg(target_os = "linux")]
use winit::platform::x11::EventLoopBuilderExtX11 as _;
use winit::{event_loop::EventLoop, window::Window};

#[test]
#[ignore = "requires a Vulkan device, validation layers and a window system"]
#[allow(deprecated)]
fn pre_scene_dispatches_execute_and_retain_resources() -> Result<(), Box<dyn std::error::Error>> {
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false))?);
    let mut renderer = SceneRenderer::new(window, "Pre-scene compute", Default::default())?;
    let model = renderer.upload_model(&ModelData {
        scenes: vec![SceneData::default()],
        ..ModelData::default()
    })?;
    let scene = renderer.scene_id(model, 0)?;
    let camera = Camera::default();
    let frame = || Frame {
        scene,
        camera: &camera,
        lights: &[],
        environment: None,
        background: Default::default(),
        overlay: None,
    };

    let context = renderer.compute_context();
    let device = context.device();
    let shader_code = inline_spirv!(
        "#version 450
        layout(local_size_x = 1) in;
        layout(set = 0, binding = 0, std430) buffer Output { uint value; };
        layout(set = 1, binding = 0, std140) uniform Input { uint addend; };
        layout(push_constant) uniform Params { layout(offset = 16) uint increment; };
        void main() { value += increment + addend; }",
        comp,
        glsl
    );
    let binding = vk::DescriptorSetLayoutBinding::default()
        .binding(0)
        .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
        .descriptor_count(1)
        .stage_flags(vk::ShaderStageFlags::COMPUTE);
    let layout_info = vk::DescriptorSetLayoutCreateInfo::default()
        .flags(vk::DescriptorSetLayoutCreateFlags::PUSH_DESCRIPTOR_KHR)
        .bindings(slice::from_ref(&binding));
    let input_binding = binding.descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC);
    let input_layout_info = vk::DescriptorSetLayoutCreateInfo::default().bindings(slice::from_ref(&input_binding));
    let range = vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(16)
        .size(size_of::<u32>() as u32);
    // SAFETY: The descriptor layout and push constant range match the shader's bindings.
    let (layout, input_layout, pipeline) = unsafe {
        let shader = vk::ShaderModuleCreateInfo::default().code(shader_code).create_owned(device)?;
        let layout = layout_info.create_owned(device)?;
        let input_layout = input_layout_info.create_owned(device)?;
        let layouts = [*layout, *input_layout];
        let builder = Pipeline::builder_compute(*shader)
            .descriptor_layouts(&layouts)
            .push_constants(slice::from_ref(&range));
        let pipeline = context.build_pipeline(builder)?;
        (Arc::new(layout), Arc::new(input_layout), Arc::new(pipeline))
    };
    let word_size = size_of::<u32>() as u64;
    let input_offset = u32::try_from(device.dev_info().min_uniform_buffer_offset_alignment.max(word_size))?;
    let mut input = device.allocate_cpu_buffer(u64::from(input_offset) + word_size, vk::BufferUsageFlags::UNIFORM_BUFFER)?;
    {
        let mut mapped = input.map()?;
        mapped.write_object(&0_u32, 0);
        mapped.write_object(&20_u32, input_offset as usize / size_of::<u32>());
    }
    let pool_size = vk::DescriptorPoolSize::default()
        .ty(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
        .descriptor_count(1);
    let pool_info = vk::DescriptorPoolCreateInfo::default()
        .max_sets(1)
        .pool_sizes(slice::from_ref(&pool_size));
    // SAFETY: The pool has space for the layout's single dynamic uniform descriptor.
    // The descriptor's base offset and range are valid for the buffer.
    let (input_pool, input_set) = unsafe {
        let pool = pool_info.create_owned(device)?;
        let info = vk::DescriptorSetAllocateInfo::default()
            .descriptor_pool(*pool)
            .set_layouts(slice::from_ref(&**input_layout));
        let set = info.create(device)?[0];
        let input_descriptor = input.descriptor_slice(0, word_size);
        let write = vk::WriteDescriptorSet::default()
            .dst_set(set)
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::UNIFORM_BUFFER_DYNAMIC)
            .buffer_info(slice::from_ref(&input_descriptor));
        device.update_descriptor_sets(&[write], &[]);
        (Arc::new(pool), set)
    };
    let input = Arc::new(input);
    let retained_input_pool = Arc::downgrade(&input_pool);
    let mut buffer = device.allocate_cpu_buffer(size_of::<u32>() as u64, vk::BufferUsageFlags::STORAGE_BUFFER)?;
    buffer.map()?.write_object(&0_u32, 0);
    let buffer = Arc::new(buffer);
    let retained_buffer = Arc::downgrade(&buffer);
    let retained_pipeline = Arc::downgrade(&pipeline);
    let queries = if device.dev_info().timestamp_valid_bits != 0 {
        let info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2);
        // SAFETY: The queue supports timestamps and the pool has a nonzero count.
        Some(Arc::new(unsafe { info.create_owned(device) }?))
    } else {
        None
    };
    let mut ring = CmdBufferRing::new(device)?;
    let mut passes = Vec::new();
    for query in 0..2 {
        let mut commands = context.begin_compute(&mut ring)?;
        commands.keep_alive(layout.clone());
        commands.keep_alive(input_layout.clone());
        commands.keep_alive(input_pool.clone());
        commands.keep_alive(input.clone());
        commands.keep_alive(buffer.clone());
        let command_buffer = commands.command_buffer();
        let descriptor = buffer.descriptor();
        let write = vk::WriteDescriptorSet::default()
            .dst_binding(0)
            .descriptor_type(vk::DescriptorType::STORAGE_BUFFER)
            .buffer_info(slice::from_ref(&descriptor));
        // SAFETY: Both sets match the bound layout. The dynamic offset selects the second
        // initialized uniform value. Frame submission synchronizes both passes' storage writes.
        unsafe {
            assert!(matches!(
                commands.push_descriptor_set(0, &[write]),
                Err(VkError::InvalidArgument { .. })
            ));
            assert!(matches!(
                commands.bind_descriptor_sets(1, &[input_set], &[input_offset]),
                Err(VkError::InvalidArgument {
                    operation: "ComputeCommands::bind_descriptor_sets",
                    argument: "self",
                    ..
                })
            ));
            commands.bind_pipeline(&pipeline)?;
            assert!(matches!(
                commands.push_constant_block(&1_u64),
                Err(VkError::InvalidArgument {
                    operation: "ComputeCommands::push_constant_block",
                    argument: "value",
                    ..
                })
            ));
            commands.push_constant_block(&1_u32)?;
            commands.push_descriptor_set(0, &[write])?;
            commands.bind_descriptor_sets(1, &[input_set], &[input_offset])?;
            commands.dispatch([1, 1, 1])?;
            if query == 1 {
                let barrier = vk::MemoryBarrier::default()
                    .src_access_mask(vk::AccessFlags::SHADER_WRITE)
                    .dst_access_mask(vk::AccessFlags::HOST_READ);
                device.cmd_pipeline_barrier(
                    command_buffer,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::PipelineStageFlags::HOST,
                    vk::DependencyFlags::empty(),
                    &[barrier],
                    &[],
                    &[],
                );
            }
            if let Some(pool) = &queries {
                commands.keep_alive(pool.clone());
                pool.cmd_reset(command_buffer, query, 1);
                pool.cmd_write_timestamp(command_buffer, vk::PipelineStageFlags::BOTTOM_OF_PIPE, query);
            }
        }
        passes.push(commands.finish()?);
    }
    drop((ring, pipeline, layout, buffer, input_layout, input_pool, input));

    assert_eq!(renderer.render_with_compute(frame(), passes)?, FrameOutcome::Presented);
    let buffer = retained_buffer.upgrade().expect("the submitted frame retains the storage buffer");
    assert!(retained_pipeline.upgrade().is_some());
    assert!(retained_input_pool.upgrade().is_some());
    if let Some(pool) = &queries {
        renderer.device().device_wait_idle()?;
        let mut timestamps = [0_u64; 2];
        // SAFETY: The idle wait completed both timestamp writes. An unexecuted pass would
        // leave its query unavailable, so read without WAIT to avoid blocking on a regression.
        unsafe { pool.get_results(0, &mut timestamps, vk::QueryResultFlags::TYPE_64) }?;
    }
    // Submit enough frames to recycle the slot that retained these passes.
    for _ in 0..8 {
        assert_eq!(renderer.render(frame())?, FrameOutcome::Presented);
    }
    assert!(retained_pipeline.upgrade().is_none());
    assert!(retained_input_pool.upgrade().is_none());
    let mut buffer = Arc::try_unwrap(buffer).expect("the completed frame released the storage buffer");
    let mut result = [0; size_of::<u32>()];
    // SAFETY: The buffer was initialized in host-coherent memory. The second pass made its
    // writes visible to the host, and the frame waited for both dispatches before releasing it.
    unsafe { buffer.map()?.read_bytes(&mut result, 0) };
    assert_eq!(u32::from_ne_bytes(result), 42, "both compute passes should increment the buffer");
    Ok(())
}
