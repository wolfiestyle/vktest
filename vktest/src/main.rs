use clap::Parser;
use gltf_import::{GltfData, Indices, LightType, Material, Vertex};
use std::collections::HashSet;
use std::error::Error;
use std::path::PathBuf;
use std::time::{Duration, Instant};
use vkengine::gui::{UiRenderer, egui};
use vkengine::{Baker, Camera, CameraController, LightData, MeshRenderData, MeshRenderer, SkyboxRenderer, Texture, VkError, VulkanEngine};
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, Event, KeyEvent, MouseButton, WindowEvent};
use winit::event_loop::EventLoop;
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window};

#[derive(Parser)]
struct Arguments {
    #[arg(short, long, help = "glTF model file")]
    model: Option<PathBuf>,
    #[arg(short, long, help = "File with the HDR panorama skybox")]
    skybox: Option<PathBuf>,
    #[arg(long, help = "Max skybox size for IBL (default: 1024, 0 = unlimited)")]
    skybox_size: Option<u32>,
}

#[derive(Debug)]
pub struct MeshNode {
    renderer: MeshRenderer<Vertex>,
    slices: Vec<MeshRenderData>,
    name: String,
    enabled: bool,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Arguments::parse();

    let gltf = GltfData::from_file(args.model.unwrap_or_else(|| "data/model.glb".into()))?;
    println!(
        "loaded model: meshes: {} images: {}, materials: {} cameras: {}, lights: {}",
        gltf.meshes.len(),
        gltf.images.len(),
        gltf.materials.len(),
        gltf.cameras.len(),
        gltf.lights.len(),
    );

    let skybox_img = image::open(args.skybox.unwrap_or_else(|| "data/skybox.exr".into())).unwrap();

    let event_loop = EventLoop::new()?;
    #[allow(deprecated)]
    let window = event_loop
        .create_window(
            Window::default_attributes()
                .with_title("vulkan test")
                .with_inner_size(PhysicalSize::new(1657, 1024)),
        )
        .unwrap();

    let mut vk_app = VulkanEngine::new(&window, "vulkan test", Default::default())?;

    let resources = vk_app.create_resources_for_model(&gltf)?;

    let mut scenes = gltf
        .scenes
        .iter()
        .map(|scene| {
            scene
                .nodes(&gltf)
                .filter_map(|node| node.mesh.map(|mesh_id| (&gltf[mesh_id], node)))
                .map(|(mesh, node)| {
                    let slices: Vec<_> = mesh
                        .primitives
                        .iter()
                        .map(|prims| {
                            let material = prims.material.map(|mat| &gltf[mat]).unwrap_or(&Material::DEFAULT);
                            let desc_id = prims.material.map(|mat| mat.0 + 1).unwrap_or_default();
                            MeshRenderData::from_gltf(prims, material, resources.material_desc[desc_id])
                        })
                        .collect();
                    let renderer = match &mesh.indices {
                        Indices::U16(indices) => MeshRenderer::new(&vk_app, &mesh.vertices, indices, node.transform),
                        Indices::U32(indices) => MeshRenderer::new(&vk_app, &mesh.vertices, indices, node.transform),
                    }
                    .unwrap();
                    let name = mesh.name.clone().unwrap_or_else(|| format!("Node {}", node.id.0));
                    MeshNode {
                        renderer,
                        slices,
                        name,
                        enabled: true,
                    }
                })
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();

    let mut cur_scene = 0;

    let camera_node = gltf
        .scenes
        .iter()
        .find_map(|scene| scene.nodes(&gltf).find(|&node| node.camera.is_some()));
    if let Some(node) = camera_node {
        let camera = &gltf[node.camera.unwrap()];
        vk_app.camera = Camera::from_gltf(camera, node);
    } else {
        vk_app.camera.position = [0.0, 1.0, 2.0].into();
        vk_app.camera.look_at([0.0; 3].into());
    }
    let mut controller = CameraController::new(&vk_app.camera);

    let lights = gltf
        .scenes
        .iter()
        .map(|scene| {
            scene
                .nodes(&gltf)
                .filter_map(|node| node.light.map(|light_id| (&gltf[light_id], node)))
                .map(|(light, node)| LightData::from_gltf(light, node))
                .collect::<Vec<_>>()
        })
        .collect::<Vec<_>>();
    vk_app.lights = lights[cur_scene].clone();

    let mut skybox = SkyboxRenderer::new(&vk_app)?;
    let skybox_equirect = Texture::from_dynamicimage(vk_app.device(), &skybox_img, false, false, Default::default())?;

    let mut gui = UiRenderer::new(&window, &vk_app)?;
    let mut show_gui = true;

    let baker = Baker::new(&vk_app)?;
    let skybox_max_size = match args.skybox_size {
        Some(0) => None,
        Some(size) => Some(size),
        None => Some(1024),
    };
    let skybox_tex = baker.equirect_to_cubemap(&skybox_equirect, true, skybox_max_size)?;
    let irr_map = baker.generate_irradiance_map(&skybox_tex)?;
    let pref_map = baker.generate_prefilter_map(&skybox_tex)?;
    let brdf_lut = baker.generate_brdf_lut()?;
    drop(baker);

    let thread_pool = yastl::Pool::new(16);
    let mut draw_buffer = vec![];

    let mut prev_time = Instant::now();
    let mut prev_frame_count = 0;
    let mut fps = 0;
    let mut cpu_time = Default::default();
    let mut gpu_time = Default::default();

    let mut fullscreen = false;
    let mut msaa_samples = vk_app.get_msaa_samples();
    let mut vsync = vk_app.is_vsync_on();
    let mut num_lights = vk_app.lights.len();
    let mut fov = vk_app.camera.fov.to_degrees();
    let mut debug_mode = DebugMode::None;
    let mut should_exit = false;
    let mut camera_input = CameraInput::default();

    #[allow(deprecated)]
    event_loop.run(move |event, elwt| match event {
        Event::WindowEvent { event, .. } => {
            if let WindowEvent::Resized(size) = &event {
                vk_app.resize(size.width, size.height);
                window.request_redraw();
            }
            let consumed = gui.event_input(&window, &event).consumed;
            camera_input.handle_window_event(&mut controller, &event, consumed);
            if consumed {
                return;
            }

            match event {
                WindowEvent::CloseRequested => {
                    should_exit = true;
                }
                WindowEvent::KeyboardInput {
                    event:
                        KeyEvent {
                            state: ElementState::Pressed,
                            physical_key: PhysicalKey::Code(keycode),
                            ..
                        },
                    ..
                } => match keycode {
                    KeyCode::Escape => show_gui = !show_gui,
                    KeyCode::F1 => {
                        eprintln!("{}", vk_app.device().get_memory_info());
                    }
                    KeyCode::F11 => {
                        fullscreen = !fullscreen;
                        window.set_fullscreen(fullscreen.then_some(Fullscreen::Borderless(None)));
                    }
                    _ => (),
                },
                WindowEvent::Resized(_) => {}
                WindowEvent::RedrawRequested => {
                    if !vk_app.prepare_frame().unwrap() {
                        return;
                    }
                    vk_app.update();

                    let objects = &mut scenes[cur_scene];
                    draw_buffer.resize_with(objects.len(), || VkError::UnfinishedJob.into());
                    let mut skybox_cmds = VkError::UnfinishedJob.into();
                    let gui_cmds = thread_pool.scoped(|scope| {
                        for (obj, draw_ret) in objects.iter_mut().zip(draw_buffer.iter_mut()) {
                            if obj.enabled {
                                scope.execute(|| {
                                    *draw_ret = obj.renderer.render(&vk_app, &obj.slices, &irr_map, &pref_map, &brdf_lut);
                                });
                            }
                        }
                        let cubemap = match debug_mode {
                            DebugMode::ShowIrradiance => &irr_map,
                            DebugMode::ShowPrefilter => &pref_map,
                            _ => &skybox_tex,
                        };
                        scope.execute(|| skybox_cmds = skybox.render(&vk_app, cubemap));
                        // The GUI owns an AppKit event monitor on macOS, so keep it on the event-loop thread.
                        gui.draw(&vk_app)
                    });

                    let draw_cmds = draw_buffer.drain(..).chain([skybox_cmds, gui_cmds]).filter_map(|res| match res {
                        Ok(payload) => Some(payload),
                        Err(err) => {
                            eprintln!("Skipping draw commands: {err}");
                            None
                        }
                    });

                    vk_app.submit_draw_commands(draw_cmds).unwrap();

                    let cur_time = vk_app.get_frame_timestamp();
                    let dt = cur_time - prev_time;
                    if dt >= Duration::from_millis(500) {
                        let frame_count = vk_app.get_current_frame();
                        fps = (frame_count - prev_frame_count) * 1000 / dt.as_millis() as u64;
                        gpu_time = vk_app.get_gpu_time();
                        cpu_time = vk_app.get_cpu_time();
                        prev_time = cur_time;
                        prev_frame_count = frame_count;
                    }
                }
                _ => (),
            }
        }
        Event::DeviceEvent { event, .. } => controller.update_from_device_event(&event),
        Event::AboutToWait => {
            if should_exit {
                // Wait for GPU to finish, resources will be dropped when the closure ends
                unsafe { vk_app.device().device_wait_idle().unwrap() };
                elwt.exit();
                return;
            }
            if vk_app.is_window_hidden() {
                return;
            }

            let dt = (vk_app.get_frame_time().as_micros() as f64 / 1e6) as f32;
            controller.update_camera(&mut vk_app.camera, dt);

            gui.run(&window, |ui| {
                egui::Panel::left("main")
                    .frame(egui::Frame::default().fill(egui::Color32::from_black_alpha(225)))
                    .resizable(false)
                    .show_collapsible(ui, &mut show_gui, |ui| {
                        ui.heading("VKtest 3D engine");
                        ui.label(format!("{fps} fps"));
                        ui.label(format!("cpu time: {:?}", cpu_time));
                        ui.label(format!("gpu time: {:?}", gpu_time));
                        ui.add_space(10.0);
                        egui::ComboBox::from_label("MSAA")
                            .selected_text(format!("{msaa_samples}x"))
                            .show_ui(ui, |ui| {
                                let supp = vk_app.device().dev_info.msaa_support.as_raw();
                                for i in 0..=6 {
                                    let val = 1 << i;
                                    if val & supp != 0 {
                                        ui.selectable_value(&mut msaa_samples, val, format!("{val}x"));
                                    }
                                }
                            });
                        ui.checkbox(&mut vsync, "VSync");
                        ui.add_space(10.0);
                        egui::ComboBox::from_label("Scene")
                            .selected_text(format!("Scene {cur_scene}"))
                            .show_ui(ui, |ui| {
                                let mut s = cur_scene;
                                for i in 0..scenes.len() {
                                    ui.selectable_value(&mut s, i, format!("Scene {i}"));
                                }
                                if s != cur_scene {
                                    cur_scene = s;
                                    vk_app.lights = lights[s].clone();
                                }
                            });
                        ui.label("Camera:");
                        ui.horizontal(|ui| {
                            ui.label("X");
                            ui.add(
                                egui::DragValue::new(&mut vk_app.camera.position.x)
                                    .speed(0.1)
                                    .range(-10000.0..=10000.0),
                            );
                            ui.label("Y");
                            ui.add(
                                egui::DragValue::new(&mut vk_app.camera.position.y)
                                    .speed(0.1)
                                    .range(-10000.0..=10000.0),
                            );
                            ui.label("Z");
                            ui.add(
                                egui::DragValue::new(&mut vk_app.camera.position.z)
                                    .speed(0.1)
                                    .range(-10000.0..=10000.0),
                            );
                        });
                        ui.horizontal(|ui| {
                            ui.label("Roll");
                            ui.add(egui::DragValue::new(&mut controller.roll).range(-360.0..=360.0));
                            ui.checkbox(&mut controller.flying, "Flying");
                        });
                        ui.horizontal(|ui| {
                            ui.label("fov: ");
                            ui.add(egui::Slider::new(&mut fov, 1.0..=120.0));
                            vk_app.camera.fov = fov.to_radians();
                        });
                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            ui.label("Lights:");
                            ui.add(egui::DragValue::new(&mut num_lights).range(0..=vkengine::MAX_LIGHTS - 1));
                            if num_lights != vk_app.lights.len() {
                                vk_app.lights.resize_with(num_lights, Default::default);
                            }
                        });
                        egui::ScrollArea::vertical().max_height(500.0).show(ui, |ui| {
                            for (i, light) in vk_app.lights.iter_mut().enumerate() {
                                let is_dir = light.is_directional();
                                let is_point = light.is_point();
                                let is_spot = light.is_spot();
                                ui.label(format!("Light {i}:"));
                                if !is_dir {
                                    ui.horizontal(|ui| {
                                        ui.label("X");
                                        ui.add(egui::DragValue::new(&mut light.pos.x).speed(0.1).range(-10000.0..=10000.0));
                                        ui.label("Y");
                                        ui.add(egui::DragValue::new(&mut light.pos.y).speed(0.1).range(-10000.0..=10000.0));
                                        ui.label("Z");
                                        ui.add(egui::DragValue::new(&mut light.pos.z).speed(0.1).range(-10000.0..=10000.0));
                                    });
                                }
                                if !is_point {
                                    ui.horizontal(|ui| {
                                        ui.label("DX");
                                        ui.add(egui::DragValue::new(&mut light.direction.x).speed(0.01).range(-1.0..=1.0));
                                        ui.label("DY");
                                        ui.add(egui::DragValue::new(&mut light.direction.y).speed(0.01).range(-1.0..=1.0));
                                        ui.label("DZ");
                                        ui.add(egui::DragValue::new(&mut light.direction.z).speed(0.01).range(-1.0..=1.0));
                                    });
                                }
                                ui.horizontal(|ui| {
                                    ui.label("R");
                                    ui.add(egui::DragValue::new(&mut light.color.x).speed(0.1).range(0.0..=100.0));
                                    ui.label("G");
                                    ui.add(egui::DragValue::new(&mut light.color.y).speed(0.1).range(0.0..=100.0));
                                    ui.label("B");
                                    ui.add(egui::DragValue::new(&mut light.color.z).speed(0.1).range(0.0..=100.0));
                                });
                                ui.horizontal(|ui| {
                                    if ui.radio(is_dir, "Dir").clicked() {
                                        light.set_type(LightType::Directional);
                                    }
                                    if ui.radio(is_point, "Point").clicked() {
                                        light.set_type(LightType::Point);
                                    }
                                    if ui.radio(is_spot, "Spot").clicked() {
                                        light.set_type(LightType::Spot {
                                            inner_angle: 15.0f32.to_radians(),
                                            outer_angle: 20.0f32.to_radians(),
                                        });
                                    }
                                });
                            }
                        });
                        ui.add_space(10.0);
                        ui.collapsing(format!("{} Meshes", scenes[cur_scene].len()), |ui| {
                            egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
                                for node in &mut scenes[cur_scene] {
                                    ui.add(egui::Checkbox::new(&mut node.enabled, &node.name));
                                }
                            });
                        });
                        ui.add_space(10.0);
                        ui.collapsing("Debug", |ui| {
                            ui.radio_value(&mut debug_mode, DebugMode::None, "None");
                            ui.radio_value(&mut debug_mode, DebugMode::ShowIrradiance, "Show irradiance map");
                            ui.radio_value(&mut debug_mode, DebugMode::ShowPrefilter, "Show prefiltered map");
                            ui.label("Skybox LOD:");
                            ui.add(egui::Slider::new(&mut skybox.lod, 0.0..=10.0));
                        });
                        if ui.button("Exit").clicked() {
                            should_exit = true;
                        }
                    });
            });
            gui.event_output(&window);

            if msaa_samples != vk_app.get_msaa_samples() {
                match vk_app.set_msaa_samples(msaa_samples) {
                    Ok(()) => {
                        for scene in &mut scenes {
                            for mesh in scene {
                                mesh.renderer.rebuild_pipeline(&vk_app).unwrap();
                            }
                        }
                        skybox.rebuild_pipeline(&vk_app).unwrap();
                        gui.rebuild_pipeline(&vk_app).unwrap();
                    }
                    Err(VkError::SurfaceNotDrawable) => (),
                    Err(err) => panic!("Failed to change MSAA samples: {err}"),
                }
            }

            if vsync != vk_app.is_vsync_on() {
                match vk_app.set_vsync(vsync) {
                    Ok(()) | Err(VkError::SurfaceNotDrawable) => (),
                    Err(err) => panic!("Failed to change VSync: {err}"),
                }
            }

            window.request_redraw();
        }
        _ => (),
    })?;
    Ok(())
}

#[derive(Default)]
struct CameraInput {
    held_keys: HashSet<KeyCode>,
}

impl CameraInput {
    fn handle_window_event(&mut self, controller: &mut CameraController, event: &WindowEvent, consumed: bool) {
        match event {
            WindowEvent::KeyboardInput {
                event:
                    KeyEvent {
                        physical_key: PhysicalKey::Code(key),
                        state,
                        repeat,
                        ..
                    },
                is_synthetic: false,
                ..
            } => {
                if self.route_key(*key, *state, *repeat, consumed) {
                    controller.update_from_window_event(event);
                }
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } if !consumed || *state == ElementState::Released => {
                controller.update_from_window_event(event);
            }
            WindowEvent::Focused(false) => {
                self.held_keys.clear();
                controller.update_from_window_event(event);
            }
            _ => (),
        }
    }

    fn route_key(&mut self, key: KeyCode, state: ElementState, repeat: bool, consumed: bool) -> bool {
        match state {
            ElementState::Pressed => !consumed && !repeat && self.held_keys.insert(key),
            // egui can take keyboard focus while a camera key is held.
            ElementState::Released => self.held_keys.remove(&key),
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DebugMode {
    None,
    ShowIrradiance,
    ShowPrefilter,
}

#[cfg(test)]
mod tests {
    use super::{Arguments, Camera, CameraController, CameraInput};
    use clap::{Parser, error::ErrorKind};
    use std::path::Path;
    use winit::event::{DeviceId, ElementState, MouseButton, WindowEvent};
    use winit::keyboard::KeyCode;

    #[test]
    fn camera_receives_only_releases_for_keys_it_accepted() {
        use ElementState::{Pressed, Released};

        let mut input = CameraInput::default();
        assert!(input.route_key(KeyCode::KeyW, Pressed, false, false));
        assert!(!input.route_key(KeyCode::KeyS, Pressed, false, true));
        assert!(!input.route_key(KeyCode::KeyS, Pressed, true, false));
        assert!(!input.route_key(KeyCode::KeyS, Released, false, false));
        assert!(input.route_key(KeyCode::KeyW, Released, false, true));
        assert!(!input.route_key(KeyCode::KeyW, Released, false, false));
    }

    #[test]
    fn camera_mouse_look_ends_on_a_consumed_release() {
        let mut input = CameraInput::default();
        let mut controller = CameraController::new(&Camera::default());
        let left_button = |state| WindowEvent::MouseInput {
            device_id: DeviceId::dummy(),
            state,
            button: MouseButton::Left,
        };

        input.handle_window_event(&mut controller, &left_button(ElementState::Pressed), true);
        assert!(!controller.mouse_look);
        input.handle_window_event(&mut controller, &left_button(ElementState::Pressed), false);
        assert!(controller.mouse_look);
        input.handle_window_event(&mut controller, &left_button(ElementState::Released), true);
        assert!(!controller.mouse_look);
    }

    #[test]
    fn camera_clears_held_input_on_window_focus_loss() {
        let mut input = CameraInput::default();
        let mut controller = CameraController::new(&Camera::default());
        controller.forward_speed = 1.0;
        controller.right_speed = 2.0;
        controller.up_speed = 3.0;
        controller.mouse_look = true;
        assert!(input.route_key(KeyCode::KeyF, ElementState::Pressed, false, false));

        input.handle_window_event(&mut controller, &WindowEvent::Focused(false), true);

        assert_eq!(
            (controller.forward_speed, controller.right_speed, controller.up_speed),
            (0.0, 0.0, 0.0)
        );
        assert!(!controller.mouse_look);
        assert!(!input.route_key(KeyCode::KeyF, ElementState::Released, false, false));
    }

    #[test]
    fn leaves_unspecified_options_unset() {
        let args = Arguments::try_parse_from(["vktest"]).unwrap();

        assert_eq!(args.model, None);
        assert_eq!(args.skybox, None);
        assert_eq!(args.skybox_size, None);
    }

    #[test]
    fn accepts_short_and_long_paths_and_a_zero_skybox_limit() {
        for (model_flag, skybox_flag, size, expected_size) in [("-m", "-s", "0", 0), ("--model", "--skybox", "512", 512)] {
            let args = Arguments::try_parse_from([
                "vktest",
                model_flag,
                "example scene.glb",
                skybox_flag,
                "panorama.exr",
                "--skybox-size",
                size,
            ])
            .unwrap();

            assert_eq!(args.model.as_deref(), Some(Path::new("example scene.glb")));
            assert_eq!(args.skybox.as_deref(), Some(Path::new("panorama.exr")));
            assert_eq!(args.skybox_size, Some(expected_size));
        }
    }

    #[test]
    fn rejects_invalid_skybox_sizes() {
        for option in ["--skybox-size=invalid", "--skybox-size=-1", "--skybox-size=4294967296"] {
            let error = Arguments::try_parse_from(["vktest", option])
                .err()
                .expect("expected an invalid size error");
            assert_eq!(error.kind(), ErrorKind::ValueValidation, "{option}");
        }
    }
}
