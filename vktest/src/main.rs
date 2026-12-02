use clap::Parser;
use std::collections::HashSet;
use std::error::Error;
use std::path::PathBuf;
use std::time::Duration;
use vkengine::gltf::import::GltfData;
use vkengine::gui::egui;
use vkengine::scene::{Background, EnvironmentOptions, Frame, SceneRenderer, SkyboxView};
use vkengine::{CameraController, LightType, VkError};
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
    #[arg(long, conflicts_with_all = ["skybox", "skybox_size"], help = "Render without HDR environment lighting")]
    no_environment: bool,
    #[arg(long, help = "Start with a solid background")]
    solid_background: bool,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Arguments::parse();

    let gltf = GltfData::from_file(args.model.unwrap_or_else(|| "data/model.glb".into()))?;
    if gltf.scenes.is_empty() {
        return Err(VkError::EngineError("glTF model has no scenes").into());
    }
    println!(
        "loaded model: meshes: {} images: {}, materials: {} cameras: {}, lights: {}",
        gltf.meshes.len(),
        gltf.images.len(),
        gltf.materials.len(),
        gltf.cameras.len(),
        gltf.lights.len(),
    );

    let event_loop = EventLoop::new()?;
    #[allow(deprecated)]
    let window = event_loop.create_window(
        Window::default_attributes()
            .with_title("vulkan test")
            .with_visible(false)
            .with_inner_size(PhysicalSize::new(1657, 1024)),
    )?;

    let mut renderer = SceneRenderer::new(&window, "vulkan test", Default::default())?;
    let model = renderer.upload_gltf(&gltf)?;
    println!("mesh pipeline variants: {}", renderer.cached_mesh_pipeline_count());
    drop(gltf);

    let mut cur_scene = renderer.default_scene(model)?;
    let mut camera = renderer.initial_camera(cur_scene)?;
    let mut controller = CameraController::new(&camera);
    let mut lights = renderer.scene(cur_scene)?.lights.clone();

    let environment = if args.no_environment {
        None
    } else {
        let mut options = EnvironmentOptions::default();
        if let Some(size) = args.skybox_size {
            options.max_size = (size != 0).then_some(size);
        }
        Some(renderer.load_environment(args.skybox.unwrap_or_else(|| "data/skybox.exr".into()), options)?)
    };
    let mut gui = renderer.create_egui_overlay(&window)?;
    let mut show_gui = true;

    let mut prev_time = renderer.stats().timestamp;
    let mut prev_frame_count = 0;
    let mut fps = 0;
    let mut cpu_time = Default::default();
    let mut gpu_time = Default::default();

    let mut fullscreen = false;
    let mut settings = renderer.settings();
    let mut num_lights = lights.len();
    let mut fov = camera.fov.to_degrees();
    let mut debug_mode = DebugMode::None;
    let mut solid_background = args.solid_background || environment.is_none();
    let mut clear_rgb = [0.02; 3];
    let mut skybox_lod = 0.0;
    let mut should_exit = false;
    let mut render_error = None;
    let mut camera_input = CameraInput::default();

    // Vulkan needs a window handle during setup. Show the window once loading
    // is complete, before trying to present to its surface.
    window.set_visible(true);
    window.request_redraw();

    #[allow(deprecated)]
    event_loop.run(|event, elwt| match event {
        Event::WindowEvent { event, .. } => {
            if let WindowEvent::Resized(size) = &event {
                renderer.resize(size.width, size.height);
                window.request_redraw();
            }
            let consumed = gui.event_input(&window, &event);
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
                        eprintln!("{}", renderer.memory_info());
                    }
                    KeyCode::F11 => {
                        fullscreen = !fullscreen;
                        window.set_fullscreen(fullscreen.then_some(Fullscreen::Borderless(None)));
                    }
                    _ => (),
                },
                WindowEvent::Resized(_) => {}
                WindowEvent::RedrawRequested => {
                    let background = if solid_background {
                        let [r, g, b] = clear_rgb;
                        Background::Clear([r, g, b, 1.0])
                    } else {
                        Background::Skybox(match debug_mode {
                            DebugMode::None => SkyboxView::Environment { lod: skybox_lod },
                            DebugMode::ShowIrradiance => SkyboxView::Irradiance,
                            DebugMode::ShowPrefilter => SkyboxView::Prefiltered { lod: skybox_lod },
                        })
                    };
                    let frame = Frame {
                        scene: cur_scene,
                        camera: &camera,
                        lights: &lights,
                        environment,
                        background,
                        overlay: Some(&mut gui),
                    };
                    if let Err(err) = renderer.render(frame) {
                        render_error = Some(err);
                        elwt.exit();
                        return;
                    }

                    let stats = renderer.stats();
                    let dt = stats.timestamp - prev_time;
                    if dt >= Duration::from_millis(500) {
                        fps = (stats.frame_count - prev_frame_count) * 1000 / dt.as_millis() as u64;
                        gpu_time = stats.gpu_time;
                        cpu_time = stats.cpu_time;
                        prev_time = stats.timestamp;
                        prev_frame_count = stats.frame_count;
                    }
                }
                _ => (),
            }
        }
        Event::DeviceEvent { event, .. } => controller.update_from_device_event(&event),
        Event::AboutToWait => {
            if should_exit {
                elwt.exit();
                return;
            }
            if renderer.is_window_hidden() {
                return;
            }

            let dt = renderer.stats().frame_time.as_secs_f32();
            controller.update_camera(&mut camera, dt);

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
                            .selected_text(format!("{}x", settings.msaa_samples))
                            .show_ui(ui, |ui| {
                                for samples in renderer.supported_msaa_samples() {
                                    ui.selectable_value(&mut settings.msaa_samples, samples, format!("{samples}x"));
                                }
                            });
                        ui.checkbox(&mut settings.vsync, "VSync");
                        ui.add_space(10.0);
                        egui::ComboBox::from_label("Scene")
                            .selected_text(format!("Scene {}", cur_scene.index()))
                            .show_ui(ui, |ui| {
                                let mut s = cur_scene.index();
                                for i in 0..renderer.scenes(model).unwrap().len() {
                                    ui.selectable_value(&mut s, i, format!("Scene {i}"));
                                }
                                if s != cur_scene.index() {
                                    cur_scene = renderer.scene_id(model, s).unwrap();
                                    lights.clone_from(&renderer.scene(cur_scene).unwrap().lights);
                                    num_lights = lights.len();
                                }
                            });
                        ui.label("Camera:");
                        ui.horizontal(|ui| {
                            ui.label("X");
                            ui.add(egui::DragValue::new(&mut camera.position.x).speed(0.1).range(-10000.0..=10000.0));
                            ui.label("Y");
                            ui.add(egui::DragValue::new(&mut camera.position.y).speed(0.1).range(-10000.0..=10000.0));
                            ui.label("Z");
                            ui.add(egui::DragValue::new(&mut camera.position.z).speed(0.1).range(-10000.0..=10000.0));
                        });
                        ui.horizontal(|ui| {
                            ui.label("Roll");
                            ui.add(egui::DragValue::new(&mut controller.roll).range(-360.0..=360.0));
                            ui.checkbox(&mut controller.flying, "Flying");
                        });
                        ui.horizontal(|ui| {
                            ui.label("fov: ");
                            ui.add(egui::Slider::new(&mut fov, 1.0..=120.0));
                            camera.fov = fov.to_radians();
                        });
                        ui.add_space(10.0);
                        ui.horizontal(|ui| {
                            ui.label("Lights:");
                            ui.add(egui::DragValue::new(&mut num_lights).range(0..=vkengine::MAX_LIGHTS - 1));
                            if num_lights != lights.len() {
                                lights.resize_with(num_lights, Default::default);
                            }
                        });
                        egui::ScrollArea::vertical().max_height(500.0).show(ui, |ui| {
                            for (i, light) in lights.iter_mut().enumerate() {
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
                        let meshes = renderer.scene_meshes_mut(cur_scene).unwrap();
                        ui.collapsing(format!("{} Meshes", meshes.len()), |ui| {
                            egui::ScrollArea::vertical().max_height(300.0).show(ui, |ui| {
                                for mesh in meshes {
                                    ui.add(egui::Checkbox::new(mesh.visible, mesh.name));
                                }
                            });
                        });
                        ui.add_space(10.0);
                        ui.collapsing("Background", |ui| {
                            if environment.is_some() {
                                ui.checkbox(&mut solid_background, "Solid background");
                            }
                            if solid_background {
                                ui.horizontal(|ui| {
                                    ui.label("Background color");
                                    ui.color_edit_button_rgb(&mut clear_rgb);
                                });
                            } else {
                                ui.radio_value(&mut debug_mode, DebugMode::None, "Skybox");
                                ui.radio_value(&mut debug_mode, DebugMode::ShowIrradiance, "Show irradiance map");
                                ui.radio_value(&mut debug_mode, DebugMode::ShowPrefilter, "Show prefiltered map");
                                ui.label("Skybox LOD:");
                                ui.add(egui::Slider::new(&mut skybox_lod, 0.0..=10.0));
                            }
                        });
                        if ui.button("Exit").clicked() {
                            should_exit = true;
                        }
                    });
            });
            if let Err(err) = renderer.set_settings(settings) {
                render_error = Some(err);
                elwt.exit();
                return;
            }

            window.request_redraw();
        }
        _ => (),
    })?;
    if let Some(err) = render_error {
        return Err(err.into());
    }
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
    use super::{Arguments, CameraController, CameraInput};
    use clap::{Parser, error::ErrorKind};
    use std::path::Path;
    use vkengine::Camera;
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
        assert!(!args.no_environment);
        assert!(!args.solid_background);
    }

    #[test]
    fn solid_background_can_use_hdr_lighting_or_run_without_it() {
        let lit = Arguments::try_parse_from(["vktest", "--solid-background", "--skybox", "studio.exr"]).unwrap();
        assert!(lit.solid_background);
        assert!(!lit.no_environment);

        let unlit_environment = Arguments::try_parse_from(["vktest", "--no-environment"]).unwrap();
        assert!(unlit_environment.no_environment);
        let conflict = Arguments::try_parse_from(["vktest", "--no-environment", "--skybox", "studio.exr"])
            .err()
            .unwrap();
        assert_eq!(conflict.kind(), ErrorKind::ArgumentConflict);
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
