use super::*;
use crate::window_surface::Surface;
use std::time::Instant;

#[test]
#[ignore = "requires Vulkan and a window system"]
#[allow(deprecated)]
fn graphics_timeline_completion() -> Result<(), Box<dyn std::error::Error>> {
    #[cfg(target_os = "windows")]
    use winit::platform::windows::EventLoopBuilderExtWindows;
    #[cfg(target_os = "linux")]
    use winit::platform::x11::EventLoopBuilderExtX11;
    use winit::{event_loop::EventLoop, window::Window};
    let _ = tracing_subscriber::fmt().with_max_level(tracing::Level::WARN).try_init();
    let events = EventLoop::builder().with_any_thread(true).build()?;
    let window = events.create_window(Window::default_attributes().with_visible(false))?;
    let surface = Surface::new(Arc::new(window), "Submission tests")?;
    let mut device = Arc::new(VulkanDevice::new(&surface, DeviceSelection::default())?);
    println!(
        "Families: graphics={} compute={} transfer={}",
        device.dev_info.graphics_idx, device.dev_info.compute_idx, device.dev_info.transfer_idx
    );

    // Keep the queue behind a host-controlled wait to test a guaranteed
    // pending point, even on drivers that finish empty submissions immediately.
    let gate = device.make_timeline_semaphore()?;
    let gate_wait = [vk::SemaphoreSubmitInfo::default()
        .semaphore(gate.handle())
        .value(1)
        .stage_mask(vk::PipelineStageFlags2::ALL_COMMANDS)];
    let wait = vk::SubmitInfo2::default().wait_semaphore_infos(&gate_wait);
    // SAFETY: The externally synchronized queue waits on the live gate below.
    device.with_queues(|queue, _| unsafe { device.queue_submit2(queue, &[wait], vk::Fence::null()) })?;
    let mut retirements = GpuRetirementQueue::default();
    let resource = Arc::new(());
    let weak = Arc::downgrade(&resource);
    let pending = (|| -> VulkanResult<_> {
        // SAFETY: Empty submissions reference only the device's queue timeline.
        let first = unsafe { device.submit_graphics(&[], &[]) }?;
        let second = unsafe { device.submit_graphics(&[], &[]) }?;
        let transfer = unsafe { device.submit(GpuQueue::Transfer, &[], &[first.at(vk::PipelineStageFlags2::ALL_COMMANDS)]) }?;
        let compute = unsafe { device.submit(GpuQueue::Compute, &[], &[transfer.at(vk::PipelineStageFlags2::ALL_COMMANDS)]) }?;
        let joined = unsafe {
            device.submit_graphics(
                &[],
                &[
                    first.at(vk::PipelineStageFlags2::TRANSFER),
                    second.at(vk::PipelineStageFlags2::COMPUTE_SHADER),
                    compute.at(vk::PipelineStageFlags2::ALL_COMMANDS),
                    transfer.at(vk::PipelineStageFlags2::ALL_COMMANDS),
                ],
            )
        }?;
        retirements.retain_until(&second, resource);
        drop(second);
        Ok((
            first.is_complete()?,
            transfer.wait_timeout(Duration::ZERO)?,
            compute.wait_timeout(Duration::ZERO)?,
            transfer,
            compute,
            joined.wait_timeout(Duration::ZERO)?,
            retirements.collect()?,
            weak.upgrade().is_some(),
            joined,
        ))
    })();
    // Unblock before any assertions or error returns, including on slow hardware.
    let signal = vk::SemaphoreSignalInfo::default().semaphore(gate.handle()).value(1);
    unsafe { device.signal_semaphore(&signal) }?;
    device.device_wait_idle()?;
    let (ready, copied, computed, transfer, compute, waited, collected, retained, joined) = pending?;
    assert!(!ready && !copied && !computed && !waited && retained);
    for (role, point) in [(GpuQueue::Transfer, &transfer), (GpuQueue::Compute, &compute)] {
        assert_eq!(point.queue_family(), device.queue_family(role));
        assert!(point.is_complete()?);
        if point.queue_family() != joined.queue_family() {
            assert_eq!(point.value(), 1);
            assert!(unsafe { device.submit(role, &[], &[joined.at(vk::PipelineStageFlags2::FRAGMENT_SHADER)]) }.is_err());
        }
    }
    drop((compute, transfer));
    assert_eq!(collected, 0);
    assert!(joined.wait_timeout(Duration::ZERO)?);
    assert_eq!(retirements.collect()?, 1);
    assert!(weak.upgrade().is_none());
    for invalid in [vk::PipelineStageFlags2::empty(), vk::PipelineStageFlags2::HOST] {
        assert!(unsafe { device.submit_graphics(&[], &[joined.at(invalid)]) }.is_err());
    }

    let mut points = std::thread::scope(|scope| {
        let producers: Vec<_> = (0..4)
            .map(|_| {
                scope.spawn(|| {
                    (0..32)
                        .map(|_| unsafe { device.submit_graphics(&[], &[]) }.unwrap())
                        .collect::<Vec<_>>()
                })
            })
            .collect();
        producers.into_iter().flat_map(|worker| worker.join().unwrap()).collect::<Vec<_>>()
    });
    points.sort_by_key(GpuCompletion::value);
    assert_eq!(points[0].value(), joined.value() + 1);
    assert!(points.windows(2).all(|pair| pair[1].value() == pair[0].value() + 1));
    points.last().unwrap().wait()?;
    assert!(points[0].is_complete()?);
    for role in [GpuQueue::Transfer, GpuQueue::Compute] {
        verify_worker_copy(&device, role)?;
    }
    benchmark(&device)?;
    drop((points, joined, retirements, gate));
    // Force both worker roles onto graphics even on a multi-family GPU.
    let info = &mut Arc::get_mut(&mut device).unwrap().dev_info;
    info.transfer_idx = info.graphics_idx;
    info.compute_idx = info.graphics_idx;
    let a = unsafe { device.submit(GpuQueue::Transfer, &[], &[]) }?;
    let b = unsafe { device.submit(GpuQueue::Compute, &[], &[a.at(vk::PipelineStageFlags2::COMPUTE_SHADER)]) }?;
    let c = unsafe {
        device.submit_graphics(
            &[],
            &[a.at(vk::PipelineStageFlags2::COPY), b.at(vk::PipelineStageFlags2::FRAGMENT_SHADER)],
        )
    }?;
    c.wait()?;
    assert_eq!(a.queue_family(), c.queue_family());
    assert_eq!(a.value() + 1, b.value());
    assert_eq!(b.value() + 1, c.value());
    Ok(())
}

// Exercise real command buffers from each worker family's own pool. Keep
// buffers private to that family, then wait on graphics before host readback.
fn verify_worker_copy(device: &Arc<VulkanDevice>, role: GpuQueue) -> VulkanResult<()> {
    let info = vk::CommandPoolCreateInfo::default().queue_family_index(device.queue_family(role));
    let mut src = device.allocate_cpu_buffer(4, vk::BufferUsageFlags::TRANSFER_SRC)?;
    let mut dst = device.allocate_cpu_buffer(4, vk::BufferUsageFlags::TRANSFER_DST)?;
    for buffer in [&src, &dst] {
        assert!(buffer.memory.memory_properties().contains(vk::MemoryPropertyFlags::HOST_COHERENT));
    }
    let expected = [5, 9, 7, 3];
    src.map()?.write_bytes(&expected, 0);
    dst.map()?.write_bytes(&[0; 4], 0);
    // SAFETY: Private pool, coherent mappings, disjoint allocations. Keep all
    // resources alive until the worker has retired, including on submit error.
    unsafe {
        let pool = info.create_owned(device)?;
        let cmd = pool.allocate_buffers(vk::CommandBufferLevel::PRIMARY, 1)?[0];
        device.begin_command_buffer(cmd, &vk::CommandBufferBeginInfo::default())?;
        device.cmd_copy_buffer(cmd, *src, *dst, &[vk::BufferCopy::default().size(4)]);
        let host = vk::MemoryBarrier2::default()
            .src_stage_mask(vk::PipelineStageFlags2::COPY)
            .src_access_mask(vk::AccessFlags2::TRANSFER_WRITE)
            .dst_stage_mask(vk::PipelineStageFlags2::HOST)
            .dst_access_mask(vk::AccessFlags2::HOST_READ);
        device.cmd_pipeline_barrier2(cmd, &vk::DependencyInfo::default().memory_barriers(&[host]));
        device.end_command_buffer(cmd)?;
        let worker = device.submit(role, &[cmd], &[])?;
        let joined = device
            .submit_graphics(&[], &[worker.at(vk::PipelineStageFlags2::ALL_COMMANDS)])
            .and_then(|p| p.retire());
        worker.retire()?;
        joined?;
        let mut actual = [0; 4];
        dst.map()?.read_bytes(&mut actual, 0);
        assert_eq!(actual, expected);
    }
    Ok(())
}

// Compare the old reusable binary fence path with the queue timeline using
// identical empty primary commands. Alternate run order to reduce thermal bias.
fn benchmark(device: &Arc<VulkanDevice>) -> VulkanResult<()> {
    let info = vk::CommandPoolCreateInfo::default().queue_family_index(device.dev_info().graphics_idx);
    // SAFETY: Private pool. Each submission finishes before the next use.
    let pool = unsafe { info.create_owned(device) }?;
    let commands = unsafe { pool.allocate_buffers(vk::CommandBufferLevel::PRIMARY, 1) }?;
    let fence = unsafe { vk::FenceCreateInfo::default().create_owned(device) }?;
    unsafe {
        device.begin_command_buffer(commands[0], &vk::CommandBufferBeginInfo::default())?;
        device.end_command_buffer(commands[0])?;
    }
    let mut samples = [Vec::new(), Vec::new()];
    for round in 0..10 {
        for index in [round % 2, 1 - round % 2] {
            let start = Instant::now();
            for _ in 0..128 {
                if index == 0 {
                    let infos = [vk::CommandBufferSubmitInfo::default().command_buffer(commands[0])];
                    let submit = vk::SubmitInfo2::default().command_buffer_infos(&infos);
                    device.with_queues(|q, _| unsafe { device.queue_submit2(q, &[submit], *fence) })?;
                    let result = unsafe { device.wait_for_fences(&[*fence], true, u64::MAX) };
                    wait_for_transfer(result, || device.with_queues(|q, _| unsafe { device.queue_wait_idle(q) }))?;
                    unsafe { device.reset_fences(&[*fence]) }?;
                } else {
                    unsafe { device.submit_graphics(&commands, &[]) }?.retire()?;
                }
            }
            if round > 0 {
                samples[index].push(start.elapsed() / 128);
            }
        }
    }
    for sample in &mut samples {
        sample.sort();
    }
    println!("Median submit + wait: fence {:?}, timeline {:?}", samples[0][4], samples[1][4]);
    Ok(())
}
