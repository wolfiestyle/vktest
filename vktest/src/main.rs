mod args;
mod logging;

use args::{Arguments, Placement};
use clap::Parser;
use glam::Affine3A;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::{Duration, Instant};
use vkengine::gltf::GltfImagePolicy;
use vkengine::gltf::import::GltfData;
use vkengine::model::ModelData;
use vkengine::scene::{Background, EnvironmentOptions, Frame, FrameOutcome, Overlay, SceneRenderer, SkyboxView, TransmissionPasses};
use vkengine::{Camera, CameraController, CameraInput, CameraProjection, LightType, VkError, VulkanResult};
use vkengine_egui::{EguiOverlay, egui};
use winit::dpi::PhysicalSize;
use winit::event::{ElementState, Event, KeyEvent, WindowEvent};
use winit::event_loop::{ActiveEventLoop, EventLoop};
use winit::keyboard::{KeyCode, PhysicalKey};
use winit::window::{Fullscreen, Window};

fn main() -> ExitCode {
    logging::init();

    match run() {
        Ok(()) => ExitCode::SUCCESS,
        Err(error) => {
            if let Some(model_error) = error.downcast_ref::<ModelFileError>() {
                tracing::error!(
                    operation = model_error.operation,
                    path = %model_error.path.display(),
                    error = %model_error.source,
                    "Model operation failed"
                );
            } else {
                tracing::error!(error = %error, "vktest failed");
            }
            ExitCode::FAILURE
        }
    }
}

#[derive(Debug, thiserror::Error)]
#[error("Failed to {operation} {}: {source}", path.display())]
struct ModelFileError {
    operation: &'static str,
    path: PathBuf,
    #[source]
    source: VkError,
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Arguments::parse();
    let placements = args.placements().unwrap_or_else(|error| error.exit());

    let image_policy = if args.strict_images {
        GltfImagePolicy::Strict
    } else {
        GltfImagePolicy::Fallback
    };
    let model_path = args.model.as_deref().unwrap_or(Path::new("data/model.glb"));
    let data = load_model(model_path, "primary", image_policy).map_err(|source| ModelFileError {
        operation: "load model",
        path: model_path.to_owned(),
        source,
    })?;

    let event_loop = EventLoop::new()?;
    let mut initialize = Some(|elwt: &ActiveEventLoop| initialize_renderer(elwt, &args, placements, model_path, image_policy, data));
    let mut handle_event = None;
    let mut error = None;

    #[allow(deprecated)]
    event_loop.run(|event, elwt| match event {
        Event::Resumed => {
            if let Some(initialize) = initialize.take() {
                match initialize(elwt) {
                    Ok(handler) => handle_event = Some(handler),
                    Err(err) => {
                        error = Some(err);
                        elwt.exit();
                    }
                }
            }
        }
        Event::LoopExiting => {
            // Drop the renderer and window while winit can still handle AppKit events.
            handle_event = None;
        }
        _ if !elwt.exiting() => {
            if let Some(handle_event) = &mut handle_event {
                handle_event(event, elwt, &mut error);
            }
        }
        _ => (),
    })?;
    error.map_or(Ok(()), Err)
}

fn initialize_renderer<'a>(
    event_loop: &ActiveEventLoop, args: &'a Arguments, placements: Vec<Placement<'_>>, model_path: &Path, image_policy: GltfImagePolicy,
    data: ModelData,
) -> Result<impl FnMut(Event<()>, &ActiveEventLoop, &mut Option<Box<dyn Error>>) + use<'a>, Box<dyn Error>> {
    let window = Arc::new(
        event_loop.create_window(
            Window::default_attributes()
                .with_title("vulkan test")
                .with_visible(false)
                .with_inner_size(args.window_size.unwrap_or(PhysicalSize::new(1657, 1024))),
        )?,
    );

    let mut settings = args.render_settings();
    let mut renderer = SceneRenderer::new_with_settings(Arc::clone(&window), "vulkan test", Default::default(), settings)?;
    if args.no_hdr_composite {
        renderer.set_hdr_compositing(false)?;
    } else if args.hdr_composite {
        renderer.set_hdr_compositing(true)?;
    }
    let model = renderer.upload_model(&data).map_err(|source| ModelFileError {
        operation: "upload model",
        path: model_path.to_owned(),
        source,
    })?;
    drop(data);

    let mut cur_scene = match args.scene {
        Some(index) => renderer.scene_id(model, index)?,
        None => renderer.default_scene(model)?,
    };
    for placement in placements {
        load_model(placement.path, "placement", image_policy)
            .and_then(|data| renderer.upload_model(&data))
            .and_then(|model| renderer.default_scene(model))
            .and_then(|source| renderer.place_scene(cur_scene, source, Affine3A::from_translation(placement.translation)))
            .map_err(|source| ModelFileError {
                operation: "place model",
                path: placement.path.to_owned(),
                source,
            })?;
    }
    tracing::info!(variants = renderer.cached_mesh_pipeline_count(), "Cached mesh pipeline variants");

    let scene = renderer.scene(cur_scene)?;
    let mut camera_index = args.camera.map_or(0, |number| (number - 1) as usize);
    let initial_camera = if args.camera.is_some() {
        scene.cameras.get(camera_index).copied().ok_or(VkError::invalid_argument(
            "camera selection",
            "--camera",
            "does not identify a camera in the selected scene",
        ))?
    } else {
        renderer.initial_camera(cur_scene)?
    };
    let mut camera = args.configure_camera(initial_camera)?;
    let mut clip_planes = ClipPlaneInputs::new(camera.projection);
    let mut controller = CameraController::new(&camera);
    let mut lights = scene.lights.clone();

    let environment = if args.no_environment {
        None
    } else {
        let mut options = EnvironmentOptions::default();
        if let Some(size) = args.skybox_size {
            options.max_size = (size != 0).then_some(size);
        }
        Some(renderer.load_environment(args.skybox.as_deref().unwrap_or(Path::new("data/skybox.exr")), options)?)
    };
    let mut gui = (!args.no_gui).then(|| EguiOverlay::new(&window, renderer.device())).transpose()?;
    let mut show_gui = true;

    let mut sample_start = None;
    let mut timings = None;

    let mut fullscreen = false;
    let mut remaining_frames = args.frame_limit;
    let mut num_lights = lights.len();
    let mut debug_mode = DebugMode::None;
    let mut solid_background = args.solid_background || environment.is_none();
    let mut clear_rgb = [0.02; 3];
    let mut skybox_lod = 0.0;
    let mut should_exit = false;
    let mut camera_input = CameraInput::default();

    // Vulkan needs a window handle during setup. Show the window once loading
    // is complete, before trying to present to its surface.
    window.set_visible(true);
    window.request_redraw();

    let handle_event = move |event, elwt: &ActiveEventLoop, error: &mut Option<Box<dyn Error>>| match event {
        Event::WindowEvent { event, .. } => {
            if let WindowEvent::Resized(size) = &event {
                renderer.resize(size.width, size.height);
                window.request_redraw();
            }
            let consumed = gui.as_mut().is_some_and(|gui| gui.event_input(&window, &event).consumed);
            if !args.lock_camera {
                camera_input.handle_window_event(&mut controller, &event, consumed);
            }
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
                        tracing::info!(report = %renderer.memory_info(), "Vulkan memory report");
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
                        overlay: gui.as_mut().map(|overlay| overlay as &mut dyn Overlay),
                    };
                    match renderer.render(frame) {
                        Ok(FrameOutcome::Presented) => {
                            if let Some(remaining) = &mut remaining_frames {
                                *remaining -= 1;
                                if *remaining == 0 {
                                    elwt.exit();
                                    return;
                                }
                            }
                        }
                        Ok(FrameOutcome::Skipped) => return,
                        Err(err) => {
                            *error = Some(err.into());
                            elwt.exit();
                            return;
                        }
                    }

                    let stats = renderer.stats();
                    let start = sample_start.get_or_insert(stats);
                    let elapsed = stats.timestamp - start.timestamp;
                    let frames = stats.frame_count - start.frame_count;
                    if elapsed >= Duration::from_millis(500) && frames > 0 {
                        let elapsed_secs = elapsed.as_secs_f64();
                        let fps = frames as f64 / elapsed_secs;
                        let frame_ms = elapsed_secs * 1000.0 / frames as f64;
                        timings = Some((fps, frame_ms, stats.cpu_time.as_secs_f64() * 1000.0, stats.gpu_time));
                        *start = stats;
                    }
                }
                _ => (),
            }
        }
        Event::DeviceEvent { event, .. } if !args.lock_camera => controller.update_from_device_event(&event),
        Event::AboutToWait => {
            if should_exit {
                elwt.exit();
                return;
            }
            if renderer.is_window_hidden() {
                return;
            }

            if !args.lock_camera {
                let dt = renderer.stats().frame_time.as_secs_f32();
                controller.update_camera(&mut camera, dt);
            }

            let Some(gui) = gui.as_mut() else {
                window.request_redraw();
                return;
            };

            gui.run(&window, |ui| {
                egui::Window::new("VKtest 3D engine")
                    .open(&mut show_gui)
                    .default_pos([12.0, 12.0])
                    .frame(egui::Frame::window(ui.style()).fill(egui::Color32::from_black_alpha(225)))
                    .auto_sized()
                    .vscroll(true)
                    .show(ui.ctx(), |ui| {
                        if let Some((fps, frame_ms, cpu_ms, gpu_time)) = timings {
                            ui.label(format!("{fps:.1} FPS · {frame_ms:.3} ms/frame"));
                            let gpu = if gpu_time.is_zero() {
                                "—".to_owned()
                            } else {
                                format!("{:.3} ms", gpu_time.as_secs_f64() * 1000.0)
                            };
                            ui.label(format!("CPU {cpu_ms:.3} ms · GPU {gpu}"));
                        } else {
                            ui.label("Collecting timing…");
                        }
                        if let Some(visibility) = renderer.primitive_visibility(cur_scene) {
                            ui.label(format!("Visible primitives {} / {}", visibility.visible, visibility.total));
                        }
                        if let Some(transmission) = renderer.transmission_passes(cur_scene) {
                            let label = match transmission {
                                TransmissionPasses::Inactive => "Transmission: inactive".into(),
                                TransmissionPasses::AlphaFallback => "Transmission: fallback".into(),
                                TransmissionPasses::Snapshot {
                                    msaa_resolve,
                                    blend_redraw,
                                    mip_levels,
                                } => {
                                    let capture = match (msaa_resolve, blend_redraw) {
                                        (false, false) => "copy",
                                        (true, false) => "resolve",
                                        (false, true) => "copy blend",
                                        (true, true) => "copy blend resolve",
                                    };
                                    let mips = if mip_levels > 1 { " mips" } else { "" };
                                    format!("Transmission: {capture}{mips}")
                                }
                            };
                            ui.label(label);
                        }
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
                        let previous_scene = cur_scene;
                        egui::ComboBox::from_label("Scene")
                            .selected_text(format!("Scene {}", cur_scene.index()))
                            .show_ui(ui, |ui| {
                                let mut s = cur_scene.index();
                                for i in 0..renderer.scenes(model).unwrap().len() {
                                    ui.selectable_value(&mut s, i, format!("Scene {i}"));
                                }
                                if s != cur_scene.index() {
                                    cur_scene = renderer.scene_id(model, s).unwrap();
                                }
                            });
                        let scene = renderer.scene(cur_scene).unwrap();
                        let scene_changed = cur_scene != previous_scene;
                        if scene_changed {
                            lights.clone_from(&scene.lights);
                            num_lights = lights.len();
                            camera_index = 0;
                        }
                        let selected_camera = camera_picker(ui, &scene.cameras, camera_index);
                        if scene_changed || selected_camera.is_some() {
                            camera_index = selected_camera.unwrap_or(camera_index);
                            camera = scene
                                .cameras
                                .get(camera_index)
                                .copied()
                                .unwrap_or_else(|| renderer.initial_camera(cur_scene).unwrap());
                            clip_planes = ClipPlaneInputs::new(camera.projection);
                            controller = CameraController {
                                flying: controller.flying,
                                ..CameraController::new(&camera)
                            };
                            camera_input = CameraInput::default();
                        }
                        camera_controls(ui, &mut camera, &mut controller);
                        clip_planes.show(ui, &mut camera.projection);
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
                *error = Some(err.into());
                elwt.exit();
                return;
            }

            window.request_redraw();
        }
        _ => (),
    };
    Ok(handle_event)
}

fn load_model(path: &Path, model_role: &str, image_policy: GltfImagePolicy) -> VulkanResult<ModelData> {
    let started = Instant::now();
    let gltf = GltfData::from_file(path)?;
    if gltf.scenes.is_empty() {
        return Err(VkError::GltfNoScenes);
    }
    tracing::info!(
        path = %path.display(),
        model_role,
        meshes = gltf.meshes.len(),
        images = gltf.images.len(),
        materials = gltf.materials.len(),
        cameras = gltf.cameras.len(),
        lights = gltf.lights.len(),
        elapsed = ?started.elapsed(),
        "Imported glTF model"
    );
    ModelData::from_owned_gltf_with_image_policy(gltf, image_policy)
}

fn camera_picker(ui: &mut egui::Ui, cameras: &[Camera], index: usize) -> Option<usize> {
    let label = |index: usize| {
        let Some(camera) = cameras.get(index) else {
            return "Default camera".to_owned();
        };
        let projection = match camera.projection {
            CameraProjection::Perspective { .. } => "Perspective",
            CameraProjection::Orthographic { .. } => "Orthographic",
        };
        format!("Camera {} ({projection})", index + 1)
    };
    egui::ComboBox::from_id_salt("scene_camera")
        .selected_text(label(index))
        .show_ui(ui, |ui| {
            let mut picked = None;
            for i in 0..cameras.len().max(1) {
                if ui.selectable_label(index == i, label(i)).clicked() {
                    picked = Some(i);
                }
            }
            picked
        })
        .inner
        .flatten()
}

fn camera_controls(ui: &mut egui::Ui, camera: &mut Camera, controller: &mut CameraController) {
    ui.horizontal(|ui| {
        for (axis, coord) in [
            ("X", &mut camera.position.x),
            ("Y", &mut camera.position.y),
            ("Z", &mut camera.position.z),
        ] {
            ui.label(axis);
            ui.add(egui::DragValue::new(coord).speed(0.1).range(-10000.0..=10000.0));
        }
    });
    ui.horizontal(|ui| {
        ui.label("Roll");
        ui.add(egui::DragValue::new(&mut controller.roll).range(-360.0..=360.0));
        ui.checkbox(&mut controller.flying, "Flying");
    });
    match &mut camera.projection {
        CameraProjection::Perspective { fov, .. } => {
            ui.horizontal(|ui| {
                ui.label("Vertical FOV");
                let mut degrees = fov.to_degrees();
                if ui
                    .add(
                        egui::Slider::new(&mut degrees, 1.0..=179.9)
                            .clamping(egui::SliderClamping::Edits)
                            .suffix("°"),
                    )
                    .changed()
                {
                    *fov = degrees.to_radians();
                }
            });
        }
        CameraProjection::Orthographic {
            half_width, half_height, ..
        } => {
            for (label, extent, editable) in [
                ("Half-width", half_width, !camera.use_window_aspect_ratio),
                ("Half-height", half_height, true),
            ] {
                ui.horizontal(|ui| {
                    ui.label(label);
                    if editable {
                        ui.add(
                            egui::DragValue::new(extent)
                                .speed(0.01)
                                .range(f32::MIN_POSITIVE..=f32::MAX)
                                .clamp_existing_to_range(false),
                        );
                    } else {
                        ui.label("Fits window");
                    }
                });
            }
        }
    }
    ui.horizontal(|ui| {
        ui.label("Aspect ratio");
        if let Some(ratio) = camera.projection.aspect_ratio() {
            let ratio = format!("{ratio:.3}");
            let ratio = ratio.trim_end_matches('0').trim_end_matches('.');
            ui.radio_value(&mut camera.use_window_aspect_ratio, false, format!("{ratio}:1"));
            ui.radio_value(&mut camera.use_window_aspect_ratio, true, "window");
        } else {
            ui.label("window");
        }
    });
}

struct ClipPlaneInputs {
    near: f32,
    far: f32,
    infinite_far: bool,
}

impl ClipPlaneInputs {
    fn new(projection: CameraProjection) -> Self {
        let (near, far) = match projection {
            CameraProjection::Perspective { near, far, .. } => (near, far),
            CameraProjection::Orthographic { near, far, .. } => (near, Some(far)),
        };
        Self {
            near,
            far: far.unwrap_or(1000.0),
            infinite_far: far.is_none(),
        }
    }

    fn show(&mut self, ui: &mut egui::Ui, projection: &mut CameraProjection) {
        let perspective = matches!(projection, CameraProjection::Perspective { .. });
        ui.horizontal(|ui| {
            ui.label("Near");
            ui.add(egui::DragValue::new(&mut self.near).speed(0.01));
            ui.label("Far");
            ui.add_enabled(!self.infinite_far, egui::DragValue::new(&mut self.far).speed(0.1));
            if perspective
                && ui
                    .checkbox(&mut self.infinite_far, "∞")
                    .on_hover_text("Infinite far plane")
                    .changed()
                && !self.infinite_far
                && (!self.far.is_finite() || self.far <= self.near)
            {
                self.far = (self.near * 2.0).clamp(1000.0, f32::MAX);
            }
        });
        if let Err(message) = self.apply(projection) {
            ui.colored_label(ui.visuals().error_fg_color, message);
        }
    }

    fn apply(&self, projection: &mut CameraProjection) -> Result<(), &'static str> {
        let perspective = matches!(projection, CameraProjection::Perspective { .. });
        let near = self.near;
        if !near.is_finite() || near < 0.0 || (perspective && near == 0.0) {
            return Err(if perspective {
                "Near must be positive and finite."
            } else {
                "Near must be finite and at least zero."
            });
        }

        let infinite_far = perspective && self.infinite_far;
        if !infinite_far && (!self.far.is_finite() || self.far <= near) {
            return Err("Far must be finite and greater than near.");
        }

        match projection {
            CameraProjection::Perspective {
                near: camera_near,
                far: camera_far,
                ..
            } => {
                *camera_near = near;
                *camera_far = (!infinite_far).then_some(self.far);
            }
            CameraProjection::Orthographic {
                near: camera_near,
                far: camera_far,
                ..
            } => {
                *camera_near = near;
                *camera_far = self.far;
            }
        }
        Ok(())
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
    use super::{Arguments, Camera, CameraProjection, ClipPlaneInputs};
    use clap::{Parser, error::ErrorKind};
    use std::path::Path;

    #[test]
    fn clip_plane_inputs_update_only_valid_projections() {
        let mut projection = Camera::default().projection;
        let mut inputs = ClipPlaneInputs::new(projection);
        assert!(inputs.infinite_far);
        inputs.near = 0.5;
        inputs.far = 25.0;
        inputs.infinite_far = false;
        inputs.apply(&mut projection).unwrap();
        assert!(matches!(
            projection,
            CameraProjection::Perspective {
                near: 0.5,
                far: Some(25.0),
                ..
            }
        ));

        let valid = projection;
        for invalid_far in [f32::NAN, 0.25, f32::INFINITY] {
            inputs.far = invalid_far;
            assert!(inputs.apply(&mut projection).is_err());
            assert_eq!(projection, valid);
        }
        inputs.far = 25.0;
        inputs.infinite_far = true;
        inputs.apply(&mut projection).unwrap();
        assert!(matches!(projection, CameraProjection::Perspective { near: 0.5, far: None, .. }));
        inputs.infinite_far = false;
        inputs.apply(&mut projection).unwrap();
        assert_eq!(projection, valid);
        inputs.near = 0.0;
        assert!(inputs.apply(&mut projection).is_err());

        let mut orthographic = CameraProjection::Orthographic {
            half_width: 1.0,
            half_height: 1.0,
            near: 0.5,
            far: 10.0,
        };
        let mut inputs = ClipPlaneInputs::new(orthographic);
        assert!(!inputs.infinite_far);
        inputs.near = 0.0;
        inputs.far = f32::INFINITY;
        assert!(inputs.apply(&mut orthographic).is_err());
        inputs.far = 20.0;
        inputs.apply(&mut orthographic).unwrap();
        assert!(matches!(orthographic, CameraProjection::Orthographic { near: 0.0, far: 20.0, .. }));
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
