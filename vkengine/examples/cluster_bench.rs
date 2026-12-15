//! Compare spatial clustering budgets with identical camera poses and no depth sorting.
use glam::Vec3;
use std::{path::PathBuf, sync::Arc};
use vkengine::gltf::import::GltfData;
use vkengine::model::ModelData;
use vkengine::scene::{Frame, FrameOutcome, RenderSettings, SceneRenderer};
use vkengine::{Camera, DeviceSelection};
use winit::{dpi::PhysicalSize, event_loop::EventLoop, window::Window};

fn median_us(samples: &mut [u128]) -> f64 {
    samples.sort_unstable();
    samples[samples.len() / 2] as f64 / 1000.0
}

#[allow(deprecated)]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut args = std::env::args_os().skip(1);
    let root = PathBuf::from(
        args.next()
            .ok_or("usage: cluster_bench <glTF-Sample-Assets/Models> [GPU name substring]")?,
    );
    let gpu = args.next().map(|s| s.to_string_lossy().into_owned());
    let events = EventLoop::new()?;
    #[cfg(target_os = "windows")]
    let mut events = events;
    let size = PhysicalSize::new(1920, 1080);
    let window = Arc::new(events.create_window(Window::default_attributes().with_visible(false).with_inner_size(size))?);
    assert_eq!(window.inner_size(), size);
    let mut renderer = SceneRenderer::new_with_settings(
        window,
        "Cluster benchmark",
        gpu.as_deref().map(DeviceSelection::from).unwrap_or_default(),
        RenderSettings {
            msaa_samples: 1,
            vsync: false,
            hdr_compositing: Some(false),
            ..Default::default()
        },
    )?;
    let device = renderer.device().dev_info();
    eprintln!("{} / {} / {size:?}", device.name, device.driver);
    println!("scene,view,run,mode,cluster_limit,cluster_ms,draws,visible,triangles,batches,binds,cpu_us,cull_us,render_us,combined_us");
    for name in ["Sponza", "VirtualCity"] {
        let path = root.join(name).join("glTF").join(format!("{name}.gltf"));
        let data = ModelData::try_from(GltfData::from_file(path)?)?;
        let cases = [0, 256, 128, 64];
        let mut models = Vec::new();
        for limit in cases {
            if limit == 0 {
                renderer.disable_meshlets();
            } else {
                renderer.set_meshlet_size(limit, limit)?;
            }
            let model = renderer.upload_model(&data)?;
            models.push(model);
            eprintln!("{name}, limit {limit}, clustering {:?}", renderer.clustering_time(model)?);
        }
        let scene = renderer.scene(renderer.default_scene(models[0])?)?;
        let lights = scene.lights.clone();
        let mut views = scene.cameras.iter().take(4).copied().collect::<Vec<_>>();
        if name == "Sponza" {
            views.clear();
            for (x, z, dx, dz) in [(-8., 0., 1., 0.), (-6., 1.8, 1., 0.6), (0., -2., 0.2, -1.), (0., 0., 1., 1.)] {
                let mut camera = Camera {
                    position: Vec3::new(x, 1.6, z),
                    ..Camera::default()
                };
                camera.look_at(camera.position + Vec3::new(dx, 0., dz));
                views.push(camera);
            }
        }
        assert_eq!(views.len(), 4);
        for (view, camera) in views.iter().enumerate() {
            for (run, order) in [[0, 1, 2, 3], [3, 2, 1, 0], [2, 0, 3, 1]].into_iter().enumerate() {
                for i in order {
                    #[cfg(target_os = "windows")]
                    {
                        use winit::platform::pump_events::EventLoopExtPumpEvents;
                        events.pump_events(Some(std::time::Duration::ZERO), |_, _| {});
                    }
                    let scene = renderer.default_scene(models[i])?;
                    let mut cpu = Vec::new();
                    let mut gpu = Vec::new();
                    let mut cull = Vec::new();
                    let mut combined = Vec::new();
                    for f in 0..128 {
                        let frame = Frame {
                            scene,
                            camera,
                            lights: &lights,
                            environment: None,
                            background: Default::default(),
                            overlay: None,
                        };
                        assert_eq!(renderer.render(frame)?, FrameOutcome::Presented);
                        if f >= 16 {
                            let stats = renderer.stats();
                            let vis = renderer.primitive_visibility(scene).ok_or("missing completed sample")?;
                            let Some(time) = vis.cull_time else { continue };
                            if stats.gpu_time.is_zero() || time.is_zero() {
                                continue;
                            }
                            let ns = time.as_nanos();
                            cpu.push(stats.cpu_time.as_nanos());
                            gpu.push(stats.gpu_time.as_nanos());
                            cull.push(ns);
                            combined.push(stats.gpu_time.as_nanos() + ns);
                            if combined.len() == 48 {
                                break;
                            }
                        }
                    }
                    if combined.len() < 48 {
                        return Err("Insufficient GPU timestamp samples".into());
                    }
                    let v = renderer.primitive_visibility(scene).unwrap();
                    println!(
                        "{name},{},{},{},{},{:.3},{},{},{},{},{},{:.3},{:.3},{:.3},{:.3}",
                        view + 1,
                        run + 1,
                        if cases[i] == 0 { "off" } else { "meshlet" },
                        cases[i],
                        renderer.clustering_time(models[i])?.as_secs_f64() * 1000.,
                        v.total,
                        v.visible,
                        v.triangles,
                        v.opaque_batches,
                        v.opaque_pipeline_binds,
                        median_us(&mut cpu),
                        median_us(&mut cull),
                        median_us(&mut gpu),
                        median_us(&mut combined)
                    );
                }
            }
        }
        renderer.unload_models(&models)?;
    }
    Ok(())
}
