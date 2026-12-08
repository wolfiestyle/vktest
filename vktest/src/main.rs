mod args;
mod gui;
mod logging;

use args::{Arguments, Placement};
use clap::Parser;
use glam::{Affine3A, Vec3};
use gui::{BackgroundControls, Gui, GuiFrame};
use image::{DynamicImage, Rgb, Rgb32FImage};
use std::error::Error;
use std::f32::consts::{PI, TAU};
use std::path::{Path, PathBuf};
use std::process::ExitCode;
use std::sync::Arc;
use std::time::Instant;
use vkengine::gltf::GltfImagePolicy;
use vkengine::gltf::import::GltfData;
use vkengine::model::{ModelData, SceneData};
use vkengine::scene::{EnvironmentId, EnvironmentOptions, Frame, FrameOutcome, ModelId, SceneId, SceneRenderer};
use vkengine::{Camera, CameraController, CameraInput, LightData, VkError, VulkanResult};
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
    let primary_model = args
        .model
        .as_deref()
        .map(|path| {
            load_model(path, "primary", image_policy)
                .map(|data| (path, data))
                .map_err(|source| ModelFileError {
                    operation: "load model",
                    path: path.to_owned(),
                    source,
                })
        })
        .transpose()?;

    let event_loop = EventLoop::new()?;
    let mut initialize = Some(|elwt: &ActiveEventLoop| initialize_renderer(elwt, &args, placements, image_policy, primary_model));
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
    event_loop: &ActiveEventLoop, args: &'a Arguments, placements: Vec<Placement<'_>>, image_policy: GltfImagePolicy,
    primary_model: Option<(&Path, ModelData)>,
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
    let (mut model, mut cur_scene, backing_model) = if let Some((path, data)) = primary_model {
        let model = renderer.upload_model(&data).map_err(|source| ModelFileError {
            operation: "upload model",
            path: path.to_owned(),
            source,
        })?;
        let scene = match args.scene {
            Some(index) => renderer.scene_id(model, index)?,
            None => renderer.default_scene(model)?,
        };
        (Some(model), scene, model)
    } else {
        let empty = renderer.upload_model(&ModelData {
            scenes: vec![SceneData::default()],
            ..ModelData::default()
        })?;
        (None, renderer.default_scene(empty)?, empty)
    };
    let mut scene_models = vec![backing_model];
    for placement in placements {
        load_model(placement.path, "placement", image_policy)
            .and_then(|data| renderer.upload_model(&data))
            .and_then(|model| {
                let source = renderer.default_scene(model)?;
                renderer.place_scene(cur_scene, source, Affine3A::from_translation(placement.translation))?;
                scene_models.push(model);
                Ok(())
            })
            .map_err(|source| ModelFileError {
                operation: "place model",
                path: placement.path.to_owned(),
                source,
            })?;
    }
    tracing::info!(variants = renderer.cached_mesh_pipeline_count(), "Cached mesh pipeline variants");

    let scene = renderer.scene(cur_scene)?;
    let camera_index = args.camera.map_or(0, |number| (number - 1) as usize);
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
    let mut controller = CameraController::new(&camera);
    let mut lights = scene.lights.clone();
    let has_geometry = !scene.meshes.is_empty();

    let mut environment_options = EnvironmentOptions::default();
    if let Some(size) = args.skybox_size {
        environment_options.max_size = (size != 0).then_some(size);
    }
    let mut environment = args
        .skybox
        .as_deref()
        .map(|path| renderer.load_environment(path, environment_options))
        .transpose()?;
    let mut preview_lighting = if has_geometry && environment.is_none() && !args.no_environment {
        create_preview_lighting(&mut renderer)
    } else {
        None
    };
    let mut gui = (!args.no_gui)
        .then(|| Gui::new(&window, renderer.device(), camera.projection, camera_index, lights.len()))
        .transpose()?;

    let mut fullscreen = false;
    let mut remaining_frames = args.frame_limit;
    let mut background = BackgroundControls::new(args.solid_background);
    let mut should_exit = false;
    let mut camera_input = CameraInput::default();
    let mut dropped_files = Vec::new();
    let mut load_error = None;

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
            let consumed = gui.as_mut().is_some_and(|gui| gui.handle_event(&window, &event));
            if let WindowEvent::DroppedFile(path) = event {
                dropped_files.push(path);
                return;
            }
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
                    KeyCode::Escape => {
                        if let Some(gui) = &mut gui {
                            gui.toggle();
                        }
                    }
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
                    let frame = Frame {
                        scene: cur_scene,
                        camera: &camera,
                        lights: &lights,
                        environment: environment.or(preview_lighting),
                        background: background.background(environment.is_some()),
                        overlay: gui.as_mut().map(Gui::overlay),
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

                    if let Some(gui) = &mut gui {
                        gui.record_frame(renderer.stats());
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

            if !dropped_files.is_empty() {
                load_error = None;
            }
            for path in dropped_files.drain(..) {
                let result = match AssetKind::from_path(&path) {
                    Some(AssetKind::Model) => match load_dropped_model(&mut renderer, &path, image_policy) {
                        Ok(loaded) => {
                            if let Err(err) = renderer.unload_models(&scene_models) {
                                *error = Some(err.into());
                                elwt.exit();
                                return;
                            }
                            scene_models.clear();
                            scene_models.push(loaded.model);
                            model = Some(loaded.model);
                            cur_scene = loaded.scene;
                            camera = loaded.camera;
                            lights = loaded.lights;
                            if environment.is_none() && preview_lighting.is_none() && !args.no_environment {
                                preview_lighting = create_preview_lighting(&mut renderer);
                            }
                            controller = CameraController {
                                flying: controller.flying,
                                ..CameraController::new(&camera)
                            };
                            camera_input = CameraInput::default();
                            if let Some(gui) = &mut gui {
                                gui.reset_scene_controls(&camera, lights.len());
                            }
                            Ok(())
                        }
                        Err(err) => Err(err),
                    },
                    Some(AssetKind::Environment) if !args.no_environment => match renderer.load_environment(&path, environment_options) {
                        Ok(loaded) => {
                            if let Some(previous) = environment.or(preview_lighting) {
                                if let Err(err) = renderer.unload_environment(previous) {
                                    *error = Some(err.into());
                                    elwt.exit();
                                    return;
                                }
                            }
                            preview_lighting = None;
                            environment = Some(loaded);
                            Ok(())
                        }
                        Err(err) => Err(err),
                    },
                    Some(AssetKind::Environment) => Err(VkError::invalid_argument(
                        "Load skybox",
                        "file",
                        "environment lighting is disabled by --no-environment",
                    )),
                    None => Err(VkError::invalid_argument("Load asset", "file", "expected .gltf, .glb, or .exr")),
                };
                match result {
                    Ok(()) => tracing::info!(path = %path.display(), "Loaded dropped asset"),
                    Err(err) => {
                        tracing::warn!(path = %path.display(), error = %err, "Failed to load dropped asset");
                        load_error = Some(format!("Could not load {}. {err}", path.display()));
                    }
                }
            }

            if !args.lock_camera {
                let dt = renderer.stats().frame_time.as_secs_f32();
                controller.update_camera(&mut camera, dt);
            }

            let Some(gui) = gui.as_mut() else {
                window.request_redraw();
                return;
            };

            should_exit = gui.run(
                &window,
                GuiFrame {
                    renderer: &mut renderer,
                    model,
                    cur_scene: &mut cur_scene,
                    settings: &mut settings,
                    camera: &mut camera,
                    controller: &mut controller,
                    camera_input: &mut camera_input,
                    lights: &mut lights,
                    background: &mut background,
                    has_environment: environment.is_some(),
                    load_error: load_error.as_deref(),
                },
            );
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

#[derive(Debug, PartialEq, Eq)]
enum AssetKind {
    Model,
    Environment,
}

impl AssetKind {
    fn from_path(path: &Path) -> Option<Self> {
        let extension = path.extension()?.to_str()?;
        if extension.eq_ignore_ascii_case("gltf") || extension.eq_ignore_ascii_case("glb") {
            Some(Self::Model)
        } else if extension.eq_ignore_ascii_case("exr") {
            Some(Self::Environment)
        } else {
            None
        }
    }
}

struct LoadedModel {
    model: ModelId,
    scene: SceneId,
    camera: Camera,
    lights: Vec<LightData>,
}

fn load_dropped_model(renderer: &mut SceneRenderer, path: &Path, image_policy: GltfImagePolicy) -> VulkanResult<LoadedModel> {
    let data = load_model(path, "dropped", image_policy)?;
    let model = renderer.upload_model(&data)?;
    let scene = renderer.default_scene(model)?;
    Ok(LoadedModel {
        model,
        scene,
        camera: renderer.initial_camera(scene)?,
        lights: renderer.scene(scene)?.lights.clone(),
    })
}

fn create_preview_lighting(renderer: &mut SceneRenderer) -> Option<EnvironmentId> {
    const WIDTH: u32 = 64;
    const HEIGHT: u32 = WIDTH / 2;
    let key_direction = Vec3::new(-0.5, 0.7, 0.6).normalize();
    let panorama = Rgb32FImage::from_fn(WIDTH, HEIGHT, |x, y| {
        let longitude = (x as f32 + 0.5) / WIDTH as f32 * TAU - PI;
        let polar_angle = (y as f32 + 0.5) / HEIGHT as f32 * PI;
        let (sin_longitude, cos_longitude) = longitude.sin_cos();
        let (sin_polar, cos_polar) = polar_angle.sin_cos();
        let direction = Vec3::new(sin_polar * cos_longitude, cos_polar, sin_polar * sin_longitude);
        let ambient = 0.18 + 0.18 * direction.y.max(0.0);
        let key = 1.4 * direction.dot(key_direction).max(0.0).powi(16);
        Rgb([ambient + key; 3])
    });
    let options = EnvironmentOptions { max_size: Some(HEIGHT) };
    match renderer.create_environment(&DynamicImage::ImageRgb32F(panorama), options) {
        Ok(environment) => {
            tracing::info!("Generated preview lighting");
            Some(environment)
        }
        Err(error) => {
            tracing::warn!(%error, "Could not generate preview lighting");
            None
        }
    }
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

#[cfg(test)]
mod tests {
    use super::{Arguments, AssetKind};
    use clap::{Parser, error::ErrorKind};
    use std::path::Path;

    #[test]
    fn routes_dropped_assets_by_case_insensitive_extension() {
        for path in ["scene.gltf", "Scene.GLB"] {
            assert_eq!(AssetKind::from_path(Path::new(path)), Some(AssetKind::Model));
        }
        assert_eq!(AssetKind::from_path(Path::new("studio.EXR")), Some(AssetKind::Environment));
        for path in ["scene", "scene.glb.zip", "scene.exr/texture.png"] {
            assert_eq!(AssetKind::from_path(Path::new(path)), None);
        }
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
