mod args;
mod asset_loading;
mod axis_gizmo;
mod file_picker;
mod gui;
mod logging;
mod navigation;
mod preferences;

use args::{Arguments, Placement};
use asset_loading::{AssetLoads, AssetRequest, AssetSource, ReadyAsset};
use clap::Parser;
use file_picker::FilePicker;
use glam::Affine3A;
use gui::{BackgroundControls, Gui, GuiFrame};
use navigation::Navigation;
use preferences::{PreferenceStore, supported_msaa};
use std::error::Error;
use std::path::PathBuf;
use std::process::ExitCode;
use std::sync::Arc;
use vkengine::gltf::GltfImagePolicy;
use vkengine::model::ModelData;
use vkengine::scene::{EnvironmentId, EnvironmentOptions, Frame, FrameOutcome, ModelId, ModelUploads, SceneId, SceneRenderer};
use vkengine::{Camera, ProceduralSky, VkError, VulkanResult};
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
    source: Box<dyn Error>,
}

fn run() -> Result<(), Box<dyn Error>> {
    let args = Arguments::parse();
    let placements = args.placements().unwrap_or_else(|error| error.exit());

    let image_policy = if args.strict_images {
        GltfImagePolicy::Strict
    } else {
        GltfImagePolicy::Fallback
    };
    let event_loop = EventLoop::new()?;
    let file_picker = FilePicker::new(event_loop.create_proxy());
    let mut initialize = Some(|elwt: &ActiveEventLoop| initialize_renderer(elwt, &args, placements, image_policy, file_picker));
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
            if let Some(handle_event) = &mut handle_event {
                handle_event(Event::LoopExiting, elwt, &mut error);
            }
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
    mut file_picker: FilePicker,
) -> Result<impl FnMut(Event<()>, &ActiveEventLoop, &mut Option<Box<dyn Error>>) + use<'a>, Box<dyn Error>> {
    let window = Arc::new(
        event_loop.create_window(
            Window::default_attributes()
                .with_title("vulkan test")
                .with_visible(false)
                .with_inner_size(args.window_size.unwrap_or(PhysicalSize::new(1657, 1024))),
        )?,
    );

    let mut preferences = PreferenceStore::load();
    let mut settings = args.render_settings(preferences.preferences().graphics.render_settings());
    // Explicit CLI sample counts keep the renderer's strict validation. For saved
    // preferences and defaults, query the active render path before choosing samples.
    let mut startup_settings = settings;
    startup_settings.msaa_samples = args.msaa.unwrap_or(1);
    let prefer_hdr = settings.hdr_compositing == Some(true) && !args.hdr_composite;
    if prefer_hdr {
        startup_settings.hdr_compositing = None;
    }
    let mut renderer = SceneRenderer::new_with_settings(Arc::clone(&window), "vulkan test", Default::default(), startup_settings)?;
    if args.no_meshlets {
        renderer.disable_meshlets();
    } else if let Some((vertices, triangles)) = args.meshlet_size {
        renderer.set_meshlet_size(vertices, triangles)?;
    }
    renderer.set_cluster_colors(args.cluster_colors);
    let mut graphics_message = None;
    if prefer_hdr && !renderer.hdr_compositing_enabled() {
        settings.hdr_compositing = None;
        graphics_message = Some("Preferred HDR compositing is unavailable at startup.".to_owned());
    }
    if args.msaa.is_none() {
        let samples = supported_msaa(settings.msaa_samples, renderer.supported_msaa_samples());
        if samples != settings.msaa_samples {
            tracing::info!(requested = settings.msaa_samples, samples, "Using a supported MSAA sample count");
            settings.msaa_samples = samples;
        }
    }
    renderer.set_settings(settings)?;
    let mut cur_scene = renderer.create_scene();
    let mut worlds = vec![cur_scene];
    let mut startup_scene = cur_scene;
    let mut scene_models = Vec::new();
    let mut camera = renderer.initial_camera(cur_scene)?;
    camera.set_rotation(0.0, 0.0, 0.0);
    if args.model.is_none() && placements.is_empty() {
        camera = args.configure_camera(camera)?;
    }
    let mut navigation = Navigation::default();
    navigation.set_mouse_sensitivity(preferences.preferences().input.mouse_sensitivity);
    navigation.load_view(&camera, None);
    let mut lights = Vec::new();

    renderer.set_diffuse_irradiance(args.diffuse_irradiance.into());
    renderer.set_bake_diffuse_irradiance_variants(!args.no_gui);
    let mut environment_options = EnvironmentOptions::default();
    if let Some(size) = args.skybox_size {
        environment_options.max_size = (size != 0).then_some(size);
    }
    let mut environment = create_default_environment(&mut renderer, environment_options, args.solid_background);
    let mut gui = (!args.no_gui)
        .then(|| Gui::new(&window, renderer.device(), camera.projection, 0, lights.len()))
        .transpose()?;

    let mut fullscreen = false;
    let mut remaining_frames = args.frame_limit;
    let mut background = BackgroundControls::new(args.solid_background);
    let mut should_exit = false;
    let mut asset_loads = AssetLoads::new()?;
    if let Some(path) = &args.model {
        asset_loads.enqueue(path.clone(), AssetSource::PrimaryModel);
    }
    for placement in placements {
        asset_loads.enqueue(placement.path.to_owned(), AssetSource::Placement(placement.translation));
    }
    if let Some(path) = &args.skybox {
        asset_loads.enqueue(path.clone(), AssetSource::Skybox);
    }

    // Vulkan needs a window handle during setup. Show the empty scene before
    // the event loop starts loading the requested assets.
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
                asset_loads.enqueue(path, AssetSource::Interactive);
                return;
            }
            if !args.lock_camera {
                navigation.handle_window_event(&event, consumed);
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
                        environment,
                        background: background.background(environment.is_some()),
                        overlay: gui.as_mut().map(Gui::overlay),
                    };
                    match renderer.render(frame) {
                        Ok(FrameOutcome::Presented) => {
                            asset_loads.frame_presented();
                            if !asset_loads.startup_pending()
                                && let Some(remaining) = &mut remaining_frames
                            {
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
        Event::DeviceEvent { event, .. } if !args.lock_camera => navigation.handle_device_event(&event),
        Event::LoopExiting => preferences.flush(),
        Event::AboutToWait => {
            preferences.save_if_due();
            if should_exit {
                elwt.exit();
                return;
            }
            if let Some(paths) = file_picker.poll() {
                for path in paths {
                    asset_loads.enqueue(path, AssetSource::Interactive);
                }
            }
            if renderer.is_window_hidden() {
                return;
            }

            asset_loads.upload_ready(&renderer);
            if let Some((AssetRequest { path, source, uploads }, mut decoded)) =
                asset_loads.poll_ready(&mut renderer, environment_options, image_policy, gui.is_some())
            {
                if let (Some(scale), Ok(ReadyAsset::Model(data))) = (args.gltf_light_scale, &mut decoded) {
                    for light in data.scenes.iter_mut().flat_map(|scene| &mut scene.lights) {
                        light.color *= scale;
                    }
                }
                let mut operation = if matches!(source, AssetSource::Placement(_)) {
                    "place model"
                } else {
                    "load model"
                };
                let mut new_view = None;
                let result: Result<(), Box<dyn Error>> = match (source, decoded) {
                    (AssetSource::Placement(translation), Ok(ReadyAsset::Model(data))) => (|| {
                        let placed = renderer.upload_prefabs_with_textures(&data, uploads)?;
                        let result = renderer
                            .default_prefab(placed)
                            .and_then(|prefab| renderer.instantiate(startup_scene, prefab, Affine3A::from_translation(translation)));
                        if let Err(err) = result {
                            renderer.unload_models(&[placed])?;
                            return Err(err.into());
                        }
                        scene_models.push(placed);
                        if cur_scene == startup_scene {
                            new_view = Some(startup_camera(&renderer, startup_scene, args)?);
                        }
                        Ok(())
                    })(),
                    (_, Ok(ReadyAsset::Model(data))) => {
                        operation = "upload model";
                        let startup = source.is_startup().then_some(args);
                        match upload_loaded_model(&mut renderer, &data, uploads, startup) {
                            Ok(loaded) => {
                                if let Err(err) = renderer
                                    .destroy_scenes(&worlds)
                                    .and_then(|()| renderer.unload_models(&scene_models))
                                {
                                    *error = Some(err.into());
                                    elwt.exit();
                                    return;
                                }
                                scene_models.clear();
                                scene_models.push(loaded.model);
                                worlds = loaded.worlds;
                                cur_scene = loaded.scene;
                                startup_scene = cur_scene;
                                new_view = Some((loaded.camera, loaded.camera_index));
                                if environment.is_none() && !source.is_startup() {
                                    environment = create_default_environment(&mut renderer, environment_options, args.solid_background);
                                }
                                Ok(())
                            }
                            Err(err) => Err(err.into()),
                        }
                    }
                    (_, Ok(ReadyAsset::Environment(loaded))) => {
                        if let Some(previous) = environment
                            && let Err(err) = renderer.unload_environment(previous)
                        {
                            *error = Some(err.into());
                            elwt.exit();
                            return;
                        }
                        environment = Some(loaded);
                        Ok(())
                    }
                    (_, Err(err)) => Err(err),
                };
                match result {
                    Ok(()) => {
                        if let Some((loaded_camera, camera_index)) = new_view {
                            let scene = renderer.scene(cur_scene).unwrap();
                            camera = loaded_camera;
                            lights.clone_from(&scene.lights);
                            let bounds = scene.visible_bounds();
                            navigation.load_view(&camera, bounds);
                            if scene.cameras.is_empty()
                                && !(source.is_startup() && args.has_camera_pose())
                                && let Some(bounds) = bounds
                            {
                                navigation.frame_scene(&mut camera, bounds, window.inner_size());
                            }
                            if let Some(gui) = &mut gui {
                                gui.reset_scene_controls(&camera, camera_index, lights.len());
                            }
                        }
                        if source.is_startup() && !asset_loads.startup_pending() {
                            tracing::info!(variants = renderer.cached_mesh_pipeline_count(), "Cached mesh pipeline variants");
                        }
                        tracing::info!(path = %path.display(), "Loaded asset");
                    }
                    Err(err) if source.is_startup() => {
                        *error = Some(match source {
                            AssetSource::PrimaryModel | AssetSource::Placement(_) => ModelFileError {
                                operation,
                                path,
                                source: err,
                            }
                            .into(),
                            _ => err,
                        });
                        elwt.exit();
                        return;
                    }
                    Err(err) => {
                        tracing::warn!(path = %path.display(), error = %err, "Failed to load asset");
                        if let Some(gui) = &mut gui {
                            gui.report_load_error(&path, &err.to_string());
                        }
                    }
                }
            }

            if !args.lock_camera {
                let dt = renderer.stats().frame_time.as_secs_f32();
                navigation.update(&mut camera, dt, window.inner_size());
            }

            let Some(gui) = gui.as_mut() else {
                window.request_redraw();
                return;
            };

            let mut edited_preferences = preferences.preferences();
            let output = gui.run(
                &window,
                GuiFrame {
                    renderer: &mut renderer,
                    worlds: &worlds,
                    has_model: !scene_models.is_empty(),
                    cur_scene: &mut cur_scene,
                    settings: &mut settings,
                    preferences: &mut edited_preferences,
                    preferences_message: preferences.message(),
                    graphics_message: graphics_message.as_deref(),
                    camera: &mut camera,
                    navigation: &mut navigation,
                    lock_camera: args.lock_camera,
                    lights: &mut lights,
                    background: &mut background,
                    has_environment: environment.is_some(),
                    loading_path: asset_loads.loading_path(),
                },
            );
            should_exit |= output.should_exit;
            if output.open_files {
                file_picker.open(&window);
            }
            if output.loading_indicator_visible {
                asset_loads.indicator_built();
            }
            if renderer.settings() != settings || preferences.preferences().graphics != edited_preferences.graphics {
                match renderer.set_settings(settings) {
                    Ok(()) => graphics_message = None,
                    Err(err) => {
                        graphics_message = Some(err.to_string());
                        settings = renderer.settings();
                        edited_preferences.graphics = preferences.preferences().graphics;
                    }
                }
            }
            navigation.set_mouse_sensitivity(edited_preferences.input.mouse_sensitivity);
            preferences.update(edited_preferences);

            window.request_redraw();
        }
        _ => (),
    };
    Ok(handle_event)
}

struct LoadedModel {
    model: ModelId,
    worlds: Vec<SceneId>,
    scene: SceneId,
    camera: Camera,
    camera_index: usize,
}

fn upload_loaded_model(
    renderer: &mut SceneRenderer, data: &ModelData, uploads: ModelUploads, startup: Option<&Arguments>,
) -> VulkanResult<LoadedModel> {
    let model = renderer.upload_prefabs_with_textures(data, uploads)?;
    let mut worlds = Vec::with_capacity(data.scenes.len());
    // Build the replacement completely before retiring the current worlds.
    let result = (|| -> VulkanResult<_> {
        let selected = match startup.and_then(|args| args.scene) {
            Some(index) => renderer.prefab(model, index)?,
            None => renderer.default_prefab(model)?,
        };
        for index in 0..data.scenes.len() {
            let scene = renderer.create_scene();
            worlds.push(scene);
            renderer.instantiate(scene, renderer.prefab(model, index)?, Affine3A::IDENTITY)?;
        }
        let scene = worlds[selected.index()];
        let view = match startup {
            Some(args) => startup_camera(renderer, scene, args)?,
            None => (renderer.initial_camera(scene)?, 0),
        };
        Ok((scene, view))
    })();
    let (scene, (camera, camera_index)) = match result {
        Ok(loaded) => loaded,
        Err(err) => {
            renderer.destroy_scenes(&worlds)?;
            renderer.unload_models(&[model])?;
            return Err(err);
        }
    };
    Ok(LoadedModel {
        model,
        worlds,
        scene,
        camera,
        camera_index,
    })
}

fn startup_camera(renderer: &SceneRenderer, scene: SceneId, args: &Arguments) -> VulkanResult<(Camera, usize)> {
    let scene_data = renderer.scene(scene)?;
    let index = args.camera.map_or(0, |number| (number - 1) as usize);
    let camera = if args.camera.is_some() {
        scene_data.cameras.get(index).copied().ok_or(VkError::invalid_argument(
            "camera selection",
            "--camera",
            "does not identify a camera in the selected scene",
        ))?
    } else {
        renderer.initial_camera(scene)?
    };
    Ok((args.configure_camera(camera)?, index))
}

fn create_default_environment(
    renderer: &mut SceneRenderer, options: EnvironmentOptions, solid_color: Option<[u8; 3]>,
) -> Option<EnvironmentId> {
    const DEFAULT_FACE_SIZE: u32 = 256;
    let result = match solid_color {
        Some(srgb) => renderer.create_uniform_environment(srgb),
        None => {
            let face_size = options.max_size.unwrap_or(DEFAULT_FACE_SIZE).min(DEFAULT_FACE_SIZE);
            renderer.create_procedural_environment(face_size, ProceduralSky::default())
        }
    };
    match result {
        Ok(environment) => Some(environment),
        Err(error) => {
            tracing::warn!(%error, "Could not generate the default environment");
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::Arguments;
    use clap::{Parser, error::ErrorKind};
    use std::path::Path;

    #[test]
    fn leaves_unspecified_options_unset() {
        let args = Arguments::try_parse_from(["vktest"]).unwrap();

        assert_eq!(args.model, None);
        assert_eq!(args.skybox, None);
        assert_eq!(args.skybox_size, None);
        assert_eq!(args.solid_background, None);
    }

    #[test]
    fn solid_background_accepts_a_default_or_explicit_color_alongside_a_skybox() {
        for (flag, expected) in [
            ("--solid-background", [0x80; 3]),
            ("--solid-background=708090", [0x70, 0x80, 0x90]),
            ("--solid-background=#F0a023", [0xf0, 0xa0, 0x23]),
            ("--solid-background=000000", [0; 3]),
        ] {
            let args = Arguments::try_parse_from(["vktest", flag, "--skybox", "studio.exr"]).unwrap();
            assert_eq!(args.solid_background, Some(expected));
            assert_eq!(args.skybox.as_deref(), Some(Path::new("studio.exr")));
        }
    }

    #[test]
    fn rejects_invalid_solid_background_colors() {
        for color in ["", "abc", "12345678", "12345g", "+12345", "１２３", "0.1,0.2,1.0"] {
            let option = format!("--solid-background={color}");
            let error = Arguments::try_parse_from(["vktest", &option]).err().unwrap();
            assert_eq!(error.kind(), ErrorKind::ValueValidation, "{option}");
        }
    }

    #[test]
    fn accepts_a_positional_model_with_either_skybox_flag() {
        for (skybox_flag, size, expected_size) in [("-s", "0", 0), ("--skybox", "512", 512)] {
            let args =
                Arguments::try_parse_from(["vktest", "example scene.glb", skybox_flag, "panorama.exr", "--skybox-size", size]).unwrap();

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
