use crate::axis_gizmo;
use crate::navigation::{CameraMode, Navigation};
use crate::preferences::{GraphicsPreferences, InputPreferences, MOUSE_SENSITIVITY_RANGE, Preferences, supported_msaa};
use std::borrow::Cow;
use std::path::Path;
use std::sync::Arc;
use std::time::{Duration, Instant};
use vkengine::scene::{
    Background, DiffuseIrradiance, EXPOSURE_EV_RANGE, FrameStats, HDR_HEADROOM_RANGE, Overlay, RenderSettings, SceneId, SceneRenderer,
    SkyboxView, ToneMapper, TransmissionPasses,
};
use vkengine::{Camera, CameraProjection, LightData, LightType, VulkanDevice, VulkanResult};
use vkengine_egui::{EguiOverlay, egui};
use winit::{event::WindowEvent, window::Window};

const TOAST_DURATION: Duration = Duration::from_secs(5);
const TOAST_FADE: Duration = Duration::from_millis(750);

pub(crate) struct Gui {
    overlay: EguiOverlay,
    open: bool,
    settings_open: bool,
    camera_index: usize,
    clip_planes: ClipPlaneInputs,
    num_lights: usize,
    sample_start: Option<FrameStats>,
    timings: Option<(f64, f64, f64, Duration)>,
    load_error: Option<LoadErrorToast>,
}

pub(crate) struct GuiFrame<'a> {
    pub renderer: &'a mut SceneRenderer,
    pub worlds: &'a [SceneId],
    pub has_model: bool,
    pub cur_scene: &'a mut SceneId,
    pub settings: &'a mut RenderSettings,
    pub preferences: &'a mut Preferences,
    pub preferences_message: Option<&'a str>,
    pub graphics_message: Option<&'a str>,
    pub camera: &'a mut Camera,
    pub navigation: &'a mut Navigation,
    pub lock_camera: bool,
    pub lights: &'a mut Vec<LightData>,
    pub background: &'a mut BackgroundControls,
    pub has_environment: bool,
    pub loading_path: Option<&'a Path>,
}

#[derive(Default)]
pub(crate) struct GuiOutput {
    pub should_exit: bool,
    pub open_files: bool,
    pub loading_indicator_visible: bool,
}

impl Gui {
    pub(crate) fn new(
        window: &Window, device: &Arc<VulkanDevice>, projection: CameraProjection, camera_index: usize, num_lights: usize,
    ) -> VulkanResult<Self> {
        Ok(Self {
            overlay: EguiOverlay::new(window, device)?,
            open: true,
            settings_open: false,
            camera_index,
            clip_planes: ClipPlaneInputs::new(projection),
            num_lights,
            sample_start: None,
            timings: None,
            load_error: None,
        })
    }

    pub(crate) fn handle_event(&mut self, window: &Window, event: &WindowEvent) -> bool {
        self.overlay.event_input(window, event).consumed
    }

    pub(crate) fn toggle(&mut self) {
        self.open = !self.open;
    }

    pub(crate) fn reset_scene_controls(&mut self, camera: &Camera, camera_index: usize, num_lights: usize) {
        self.camera_index = camera_index;
        self.clip_planes = ClipPlaneInputs::new(camera.projection);
        self.num_lights = num_lights;
    }

    pub(crate) fn report_load_error(&mut self, path: &Path, error: &str) {
        let mut chars = error.lines().next().unwrap_or_default().chars();
        let mut detail: String = chars.by_ref().take(160).collect();
        if chars.next().is_some() {
            detail.push('…');
        }
        self.load_error = Some(LoadErrorToast {
            title: format!("Could not load {}", file_name(path)),
            detail,
            shown_at: Instant::now(),
        });
    }

    pub(crate) fn overlay(&mut self) -> &mut dyn Overlay {
        &mut self.overlay
    }

    pub(crate) fn record_frame(&mut self, stats: FrameStats) {
        let start = self.sample_start.get_or_insert(stats);
        let elapsed = stats.timestamp - start.timestamp;
        let frames = stats.frame_count - start.frame_count;
        if elapsed >= Duration::from_millis(500) && frames > 0 {
            let elapsed_secs = elapsed.as_secs_f64();
            let fps = frames as f64 / elapsed_secs;
            let frame_ms = elapsed_secs * 1000.0 / frames as f64;
            self.timings = Some((fps, frame_ms, stats.cpu_time.as_secs_f64() * 1000.0, stats.gpu_time));
            *start = stats;
        }
    }

    pub(crate) fn run(&mut self, window: &Window, frame: GuiFrame<'_>) -> GuiOutput {
        let GuiFrame {
            renderer,
            worlds,
            has_model,
            cur_scene,
            settings,
            preferences,
            preferences_message,
            graphics_message,
            camera,
            navigation,
            lock_camera,
            lights,
            background,
            has_environment,
            loading_path,
        } = frame;
        if self
            .load_error
            .as_ref()
            .is_some_and(|error| error.shown_at.elapsed() >= TOAST_DURATION)
        {
            self.load_error = None;
        }
        let Self {
            overlay,
            open,
            settings_open,
            camera_index,
            clip_planes,
            num_lights,
            timings,
            load_error,
            ..
        } = self;
        let timings = *timings;
        let mut output = GuiOutput::default();
        overlay.run(window, |ui| {
            let ctx = ui.ctx();
            if loading_path.is_some() || !has_model {
                output.loading_indicator_visible |= show_asset_prompt(ctx, loading_path);
            }
            if let Some(error) = load_error.as_ref() {
                error.show(ctx);
            }
            egui::Window::new("VKtest 3D engine")
                .open(open)
                .default_pos([12.0, 12.0])
                .frame(egui::Frame::window(ui.style()).fill(egui::Color32::from_black_alpha(225)))
                .auto_sized()
                .vscroll(true)
                .show(ui.ctx(), |ui| {
                    show_stats(ui, renderer, *cur_scene, timings);
                    ui.add_space(10.0);
                    if has_model {
                        let previous_scene = *cur_scene;
                        let selected = worlds.iter().position(|&id| id == previous_scene).unwrap();
                        egui::ComboBox::from_label("Scene")
                            .selected_text(format!("Scene {selected}"))
                            .show_ui(ui, |ui| {
                                for (i, &id) in worlds.iter().enumerate() {
                                    ui.selectable_value(cur_scene, id, format!("Scene {i}"));
                                }
                            });
                        let scene = renderer.scene(*cur_scene).unwrap();
                        let scene_changed = *cur_scene != previous_scene;
                        if scene_changed {
                            lights.clone_from(&scene.lights);
                            *num_lights = lights.len();
                            *camera_index = 0;
                        }
                        let selected_camera = camera_picker(ui, &scene.cameras, *camera_index);
                        if scene_changed || selected_camera.is_some() {
                            *camera_index = selected_camera.unwrap_or(*camera_index);
                            *camera = scene
                                .cameras
                                .get(*camera_index)
                                .copied()
                                .unwrap_or_else(|| renderer.initial_camera(*cur_scene).unwrap());
                            let bounds = scene.visible_bounds();
                            navigation.load_view(camera, bounds);
                            if scene.cameras.is_empty()
                                && let Some(bounds) = bounds
                            {
                                navigation.frame_scene(camera, bounds, window.inner_size());
                            }
                            *clip_planes = ClipPlaneInputs::new(camera.projection);
                        }
                    }
                    let projection_before_navigation = camera.projection;
                    ui.add_enabled_ui(!lock_camera, |ui| {
                        let mut mode = navigation.mode();
                        egui::ComboBox::from_label("Camera mode")
                            .selected_text(mode.label())
                            .show_ui(ui, |ui| {
                                for option in CameraMode::ALL {
                                    ui.selectable_value(&mut mode, option, option.label());
                                }
                            })
                            .response
                            .on_hover_text(mode.controls());
                        if mode != navigation.mode() {
                            let bounds = renderer.scene(*cur_scene).unwrap().visible_bounds();
                            navigation.switch_mode(camera, mode, bounds, window.inner_size());
                        }
                        if let Some(mut speed) = navigation.movement_speed() {
                            ui.horizontal(|ui| {
                                ui.label("Move speed");
                                if ui
                                    .add(egui::DragValue::new(&mut speed).range(0.0..=f32::MAX).speed(0.1).suffix(" units/s"))
                                    .changed()
                                {
                                    navigation.set_movement_speed(speed);
                                }
                            });
                        }
                        if ui
                            .button("Frame scene")
                            .on_hover_text("Fit the visible meshes and center the orbit on their bounds.")
                            .clicked()
                            && let Some(bounds) = renderer.scene(*cur_scene).unwrap().visible_bounds()
                        {
                            navigation.frame_scene(camera, bounds, window.inner_size());
                        }
                        if navigation.mode() == CameraMode::FreeFlight
                            && ui
                                .button("Reset roll")
                                .on_hover_text("Align the view with the horizon. Use Q/E to roll.")
                                .clicked()
                        {
                            navigation.reset_roll(camera);
                        }
                    });
                    if camera.projection != projection_before_navigation {
                        *clip_planes = ClipPlaneInputs::new(camera.projection);
                    }
                    camera_controls(ui, camera);
                    clip_planes.show(ui, &mut camera.projection);
                    ui.add_space(10.0);
                    light_controls(ui, lights, num_lights);
                    ui.add_space(10.0);
                    if has_model {
                        node_controls(ui, renderer, *cur_scene, lights, num_lights);
                        ui.add_space(10.0);
                    }
                    background.show(ui, renderer, has_environment);
                    ui.horizontal(|ui| {
                        output.open_files |= ui.button("Open files…").clicked();
                        if ui.button("Settings…").clicked() {
                            *settings_open = true;
                        }
                        output.should_exit |= ui.button("Exit").clicked();
                    });
                });
            if *open && *settings_open {
                egui::Window::new("Settings")
                    .open(settings_open)
                    .default_pos([350.0, 24.0])
                    .frame(egui::Frame::window(ui.style()).fill(egui::Color32::from_black_alpha(225)))
                    .auto_sized()
                    .show(ctx, |ui| {
                        show_settings(ui, renderer, settings, preferences, preferences_message, graphics_message);
                    });
            }
            axis_gizmo::show(ctx, camera, navigation, *open, lock_camera);
        });
        output
    }
}

fn show_settings(
    ui: &mut egui::Ui, renderer: &SceneRenderer, settings: &mut RenderSettings, preferences: &mut Preferences, message: Option<&str>,
    graphics_message: Option<&str>,
) {
    ui.set_min_width(260.0);
    ui.group(|ui| {
        ui.heading("Input");
        ui.add(
            egui::Slider::new(&mut preferences.input.mouse_sensitivity, MOUSE_SENSITIVITY_RANGE)
                .logarithmic(true)
                .max_decimals(3)
                .text("Mouse sensitivity"),
        )
        .on_hover_text("Degrees of rotation per unit of mouse motion");
        if ui.button("Restore defaults").clicked() {
            preferences.input = InputPreferences::default();
        }
    });
    ui.add_space(8.0);
    ui.push_id("graphics", |ui| {
        ui.group(|ui| {
            ui.heading("Graphics");
            egui::ComboBox::from_label("MSAA")
                .selected_text(format!("{}×", settings.msaa_samples))
                .show_ui(ui, |ui| {
                    for samples in renderer.supported_msaa_samples() {
                        if ui
                            .selectable_label(settings.msaa_samples == samples, format!("{samples}×"))
                            .clicked()
                        {
                            settings.msaa_samples = samples;
                            preferences.graphics.msaa_samples = Some(samples);
                        }
                    }
                });
            let preferred = preferences.graphics.render_settings();
            if settings.msaa_samples != preferred.msaa_samples {
                ui.small(format!("Preferred MSAA is {}×", preferred.msaa_samples));
            }
            if ui.checkbox(&mut settings.vsync, "VSync").changed() {
                preferences.graphics.vsync = Some(settings.vsync);
            } else if settings.vsync != preferred.vsync {
                ui.small(if preferred.vsync {
                    "Preferred VSync is on"
                } else {
                    "Preferred VSync is off"
                });
            }
            if ui
                .checkbox(&mut settings.front_to_back, "Front-to-back sorting")
                .on_hover_text("Sort opaque draws on the GPU to reduce overdraw. Enabling on loaded models may pause briefly.")
                .changed()
            {
                preferences.graphics.front_to_back = settings.front_to_back;
            }
            let hdr_output_active = renderer.hdr_display_output_enabled();
            ui.add_enabled_ui(!hdr_output_active, |ui| {
                egui::ComboBox::from_label("Tone mapping")
                    .selected_text(tone_mapper_label(settings.tone_mapper))
                    .show_ui(ui, |ui| {
                        for mode in [
                            ToneMapper::KhronosPbrNeutral,
                            ToneMapper::Reinhard,
                            ToneMapper::UnityNeutral,
                            ToneMapper::AcesHill,
                        ] {
                            if ui
                                .selectable_value(&mut settings.tone_mapper, mode, tone_mapper_label(mode))
                                .changed()
                            {
                                preferences.graphics.tone_mapper = mode;
                            }
                        }
                    });
            });
            if ui
                .add(
                    egui::Slider::new(&mut settings.exposure_ev, EXPOSURE_EV_RANGE)
                        .step_by(0.1)
                        .suffix(" EV")
                        .text("Exposure"),
                )
                .changed()
            {
                preferences.graphics.exposure_ev = settings.exposure_ev;
            }
            let mut hdr_enabled = renderer.hdr_compositing_enabled();
            if ui
                .checkbox(&mut hdr_enabled, "HDR compositing")
                .on_hover_text("Blend the scene in HDR before tone mapping. Turning this off uses alpha blending for transmission.")
                .changed()
            {
                settings.hdr_compositing = Some(hdr_enabled);
                preferences.graphics.hdr_compositing = Some(hdr_enabled);
            }
            if ui
                .checkbox(&mut settings.hdr_display_output, "HDR display output")
                .on_hover_text("Use extended-linear output when Vulkan supports it and HDR compositing is enabled.")
                .changed()
            {
                preferences.graphics.hdr_display_output = settings.hdr_display_output;
            }
            if settings.hdr_display_output {
                if ui
                    .add(
                        egui::Slider::new(&mut settings.hdr_headroom, HDR_HEADROOM_RANGE)
                            .step_by(0.1)
                            .suffix("×")
                            .text("HDR headroom"),
                    )
                    .on_hover_text("Set the peak brightness relative to reference white on your display.")
                    .changed()
                {
                    preferences.graphics.hdr_headroom = Some(settings.hdr_headroom);
                }
                if hdr_output_active {
                    ui.small("HDR output active");
                } else if !hdr_enabled {
                    ui.small("SDR output active. Enable HDR compositing to use HDR output.");
                } else {
                    ui.small("SDR output active");
                }
            }
            if let Some(message) = graphics_message {
                ui.label(message);
            }
            if ui.button("Restore defaults").clicked() {
                preferences.graphics = GraphicsPreferences::default();
                *settings = preferences.graphics.render_settings();
                settings.msaa_samples = supported_msaa(settings.msaa_samples, renderer.supported_msaa_samples());
            }
        });
    });
    if let Some(message) = message {
        ui.label(message);
    }
}

fn tone_mapper_label(mode: ToneMapper) -> &'static str {
    match mode {
        ToneMapper::KhronosPbrNeutral => "Khronos PBR Neutral",
        ToneMapper::Reinhard => "Reinhard",
        ToneMapper::UnityNeutral => "Unity Neutral",
        ToneMapper::AcesHill => "ACES (Hill)",
    }
}

fn show_asset_prompt(ctx: &egui::Context, path: Option<&Path>) -> bool {
    let loading = path.is_some();
    let message = match path {
        Some(path) => format!("Loading {}…", file_name(path)),
        None => "Drop a .gltf or .glb file, or choose Open files…".to_owned(),
    };
    egui::Area::new(egui::Id::unique(if loading { "asset_loading" } else { "drop_hint" }))
        .anchor(egui::Align2::CENTER_CENTER, [0.0, 0.0])
        .order(if loading { egui::Order::Foreground } else { egui::Order::Middle })
        .interactable(false)
        .fade_in(false)
        .show(ctx, |ui| {
            ui.set_max_width((ctx.content_rect().width() - 32.0).clamp(1.0, 420.0));
            let visible = ui.is_visible();
            egui::Frame::popup(ui.style()).inner_margin(12).show(ui, |ui| {
                if loading {
                    ui.horizontal(|ui| {
                        ui.spinner();
                        ui.add(egui::Label::new(message).truncate());
                    });
                } else {
                    ui.add(egui::Label::new(message).wrap());
                }
            });
            loading && visible
        })
        .inner
}

struct LoadErrorToast {
    title: String,
    detail: String,
    shown_at: Instant,
}

impl LoadErrorToast {
    fn show(&self, ctx: &egui::Context) {
        let remaining = TOAST_DURATION.saturating_sub(self.shown_at.elapsed());
        let opacity = (remaining.as_secs_f32() / TOAST_FADE.as_secs_f32()).min(1.0);
        egui::Area::new(egui::Id::unique("asset_load_error"))
            .anchor(egui::Align2::RIGHT_BOTTOM, [-16.0, -16.0])
            .order(egui::Order::Foreground)
            .interactable(false)
            .fade_in(false)
            .show(ctx, |ui| {
                ui.set_max_width((ctx.content_rect().width() - 32.0).clamp(1.0, 400.0));
                ui.multiply_opacity(opacity);
                egui::Frame::popup(ui.style()).inner_margin(12).show(ui, |ui| {
                    let title = egui::RichText::new(&self.title).strong().color(ui.visuals().error_fg_color);
                    ui.add(egui::Label::new(title).truncate());
                    ui.add(egui::Label::new(&self.detail).wrap());
                });
            });
    }
}

fn file_name(path: &Path) -> Cow<'_, str> {
    path.file_name().unwrap_or(path.as_os_str()).to_string_lossy()
}

pub(crate) struct BackgroundControls {
    solid_background: bool,
    clear_rgb: [f32; 3],
    debug_mode: DebugMode,
    skybox_lod: f32,
}

impl BackgroundControls {
    pub(crate) fn new(solid_color: Option<[u8; 3]>) -> Self {
        Self {
            solid_background: solid_color.is_some(),
            clear_rgb: solid_color.map_or([0.02; 3], |rgb| rgb.map(egui::ecolor::linear_f32_from_gamma_u8)),
            debug_mode: DebugMode::None,
            skybox_lod: 0.0,
        }
    }

    pub(crate) fn background(&self, has_environment: bool) -> Background {
        if self.solid_background || !has_environment {
            let [r, g, b] = self.clear_rgb;
            Background::Clear([r, g, b, 1.0])
        } else {
            Background::Skybox(match self.debug_mode {
                DebugMode::None => SkyboxView::Environment { lod: self.skybox_lod },
                DebugMode::ShowIrradiance => SkyboxView::Irradiance,
                DebugMode::ShowPrefilter => SkyboxView::Prefiltered { lod: self.skybox_lod },
            })
        }
    }

    fn show(&mut self, ui: &mut egui::Ui, renderer: &mut SceneRenderer, has_environment: bool) {
        ui.collapsing("Background", |ui| {
            if has_environment {
                let mut mode = renderer.diffuse_irradiance();
                egui::ComboBox::from_label("Diffuse irradiance")
                    .selected_text(diffuse_irradiance_label(mode))
                    .show_ui(ui, |ui| {
                        for option in DiffuseIrradiance::ALL {
                            ui.selectable_value(&mut mode, option, diffuse_irradiance_label(option));
                        }
                    });
                if mode != renderer.diffuse_irradiance() {
                    renderer.set_diffuse_irradiance(mode);
                }
                let mut probes = renderer.probes_enabled();
                if ui.checkbox(&mut probes, "Irradiance probes (experimental)").changed() {
                    renderer.set_probes_enabled(probes);
                }
                if let Some(status) = renderer.probe_status() {
                    ui.label(status);
                }
                ui.checkbox(&mut self.solid_background, "Solid background");
            }
            if self.solid_background || !has_environment {
                ui.horizontal(|ui| {
                    ui.label("Background color");
                    ui.color_edit_button_rgb(&mut self.clear_rgb);
                });
            } else {
                ui.radio_value(&mut self.debug_mode, DebugMode::None, "Skybox");
                ui.radio_value(&mut self.debug_mode, DebugMode::ShowIrradiance, "Show irradiance map");
                ui.radio_value(&mut self.debug_mode, DebugMode::ShowPrefilter, "Show prefiltered map");
                ui.label("Skybox LOD:");
                ui.add(egui::Slider::new(&mut self.skybox_lod, 0.0..=10.0));
            }
        });
    }
}

fn diffuse_irradiance_label(mode: DiffuseIrradiance) -> &'static str {
    match mode {
        DiffuseIrradiance::Cubemap => "Cubemap",
        DiffuseIrradiance::Sh2 => "SH2",
        DiffuseIrradiance::Sh4 => "SH4",
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum DebugMode {
    None,
    ShowIrradiance,
    ShowPrefilter,
}

fn show_stats(ui: &mut egui::Ui, renderer: &SceneRenderer, scene: SceneId, timings: Option<(f64, f64, f64, Duration)>) {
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
    if let Some(visibility) = renderer.primitive_visibility(scene) {
        ui.label(format!(
            "Visible {}/{} · Triangles {}",
            visibility.visible, visibility.total, visibility.triangles
        ));
        ui.label(format!(
            "Batches: opaque {} · transparent {}",
            visibility.opaque_batches, visibility.transparent_batches
        ));
        ui.label(transmission_label(visibility.transmission))
            .on_hover_text("GPU depth test from the latest completed frame. Recorded batches include culled draws.");
        if matches!(visibility.transmission, TransmissionPasses::Snapshot { blend_redraw: true, .. }) {
            ui.label(format!("Snapshot redraw batches {}", visibility.snapshot_blend_batches));
        }
    }
}

fn transmission_label(transmission: TransmissionPasses) -> String {
    let status = match transmission {
        TransmissionPasses::Inactive => "inactive".into(),
        TransmissionPasses::AlphaFallback => "alpha fallback".into(),
        TransmissionPasses::Culled => "culled".into(),
        TransmissionPasses::Snapshot {
            msaa_resolve,
            blend_redraw,
            mip_levels,
        } => {
            let blend = if blend_redraw { " + blends" } else { "" };
            let resolve = if msaa_resolve { " + resolve" } else { "" };
            let mips = if mip_levels > 1 { " + mips" } else { "" };
            format!("snapshot{blend}{resolve}{mips}")
        }
    };
    format!("Transmission: {status}")
}

fn node_controls(ui: &mut egui::Ui, renderer: &mut SceneRenderer, scene: SceneId, lights: &mut Vec<LightData>, num_lights: &mut usize) {
    let mut edit = None;
    ui.collapsing("Node visibility", |ui| {
        for (index, instance) in renderer.instances(scene).unwrap().enumerate() {
            let Some(prefab) = renderer.instance_prefab(instance).unwrap() else {
                continue;
            };
            let nodes = renderer.instance_nodes(instance).unwrap();
            ui.push_id(index, |ui| {
                ui.label(format!("{} · {}", index + 1, prefab.name.unwrap_or("Prefab")));
                egui::ScrollArea::vertical()
                    .max_height(250.)
                    .show_rows(ui, ui.spacing().interact_size.y, nodes.len(), |ui, rows| {
                        for (target, depth, state) in nodes.skip(rows.start).take(rows.len()) {
                            let node = &prefab.hierarchy().nodes()[target.node.0];
                            let mut visible = state.visible;
                            ui.horizontal(|ui| {
                                ui.add_space(depth.min(20) as f32 * 10.);
                                let name = node.data.name.as_deref().unwrap_or("Node");
                                if ui.checkbox(&mut visible, format!("{name} [{}]", node.source.0)).changed() {
                                    edit = Some((target, visible));
                                }
                                if visible && !state.effective_visible {
                                    ui.weak("Hidden by parent");
                                }
                            });
                        }
                    });
            });
        }
    });
    if let Some((target, visible)) = edit {
        let count = renderer.scene(scene).unwrap().lights.len();
        if let Err(err) = renderer.set_node_visible(target, visible) {
            tracing::warn!(%err, "Could not update node visibility");
        } else {
            let active = &renderer.scene(scene).unwrap().lights;
            if count != active.len() {
                lights.clone_from(active);
                *num_lights = lights.len();
            }
        }
    }
}

fn light_controls(ui: &mut egui::Ui, lights: &mut Vec<LightData>, num_lights: &mut usize) {
    ui.horizontal(|ui| {
        ui.label("Lights:");
        ui.add(egui::DragValue::new(num_lights).range(0..=vkengine::MAX_LIGHTS - 1));
        if *num_lights != lights.len() {
            lights.resize_with(*num_lights, Default::default);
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
                // Imported glTF intensities can exceed 100 even for a single channel.
                ui.label("R");
                ui.add(egui::DragValue::new(&mut light.color.x).speed(0.1).range(0.0..=f32::MAX));
                ui.label("G");
                ui.add(egui::DragValue::new(&mut light.color.y).speed(0.1).range(0.0..=f32::MAX));
                ui.label("B");
                ui.add(egui::DragValue::new(&mut light.color.z).speed(0.1).range(0.0..=f32::MAX));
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

fn camera_controls(ui: &mut egui::Ui, camera: &mut Camera) {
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

#[cfg(test)]
mod tests {
    use super::{Camera, CameraProjection, ClipPlaneInputs};

    #[test]
    fn transmission_label_reports_completed_work() {
        use super::{TransmissionPasses, transmission_label};
        assert_eq!(transmission_label(TransmissionPasses::Culled), "Transmission: culled");
        let snapshot = TransmissionPasses::Snapshot {
            msaa_resolve: true,
            blend_redraw: true,
            mip_levels: 10,
        };
        assert_eq!(transmission_label(snapshot), "Transmission: snapshot + blends + resolve + mips");
        let base = TransmissionPasses::Snapshot {
            msaa_resolve: false,
            blend_redraw: false,
            mip_levels: 1,
        };
        assert_eq!(transmission_label(base), "Transmission: snapshot");
    }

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
}
