use clap::{CommandFactory, Parser, ValueEnum, error::ErrorKind, value_parser};
use glam::Vec3;
use std::ffi::OsString;
use std::path::{Path, PathBuf};
use vkengine::scene::{DiffuseIrradiance, RenderSettings};
use vkengine::{Camera, CameraProjection, VkError, VulkanResult};
use winit::dpi::PhysicalSize;

#[derive(Parser)]
pub(crate) struct Arguments {
    #[arg(value_name = "MODEL", help = "glTF model file (.gltf or .glb)")]
    pub model: Option<PathBuf>,
    #[arg(long, help = "Fail to load glTF models with unusable image sources")]
    pub strict_images: bool,
    #[arg(
        long,
        value_name = "VERTICESxTRIANGLES",
        value_parser = parse_meshlet_size,
        help = "Override meshlet limits (3–256 vertices, 1–512 triangles, default 256x256)"
    )]
    pub meshlet_size: Option<(usize, usize)>,
    #[arg(long, conflicts_with = "meshlet_size", help = "Keep original primitive ranges without meshlet clustering")]
    pub no_meshlets: bool,
    #[arg(long, help = "Assign untextured colors per opaque or masked draw at model load")]
    pub cluster_colors: bool,
    #[arg(long, value_name = "FACTOR", value_parser = parse_gltf_light_scale, help = "Scale imported glTF lights independently of the sky and exposure (0 to 1, default: 1)")]
    pub gltf_light_scale: Option<f32>,
    #[arg(long, num_args = 2, value_names = ["FILE", "X,Y,Z"], allow_hyphen_values = true, help = "Place a glTF model at a translation in the initial scene (repeatable)")]
    place: Vec<OsString>,
    #[arg(short, long, help = "Skybox panorama (.exr or .hdr) or tagged OpenEXR cubemap")]
    pub skybox: Option<PathBuf>,
    #[arg(long, help = "Max skybox size for IBL (default: 1024, 0 = unlimited)")]
    pub skybox_size: Option<u32>,
    #[arg(long, value_enum, default_value = "sh2", help = "Diffuse IBL representation (SH modes detect compact hotspots)")]
    pub diffuse_irradiance: IrradianceMode,
    #[arg(
        long,
        value_name = "RRGGBB",
        num_args = 0..=1,
        require_equals = true,
        default_missing_value = "808080",
        value_parser = parse_srgb,
        help = "Use a solid sRGB background (default 808080) and matching lighting unless a skybox is supplied"
    )]
    pub solid_background: Option<[u8; 3]>,
    #[arg(long, value_name = "WIDTHxHEIGHT", value_parser = parse_window_size, help = "Initial window size in physical pixels")]
    pub window_size: Option<PhysicalSize<u32>>,
    #[arg(long, value_name = "SAMPLES", value_parser = parse_msaa, help = "MSAA samples (1 disables multisampling)")]
    pub msaa: Option<u32>,
    #[arg(long, value_enum, help = "Set VSync at startup")]
    vsync: Option<Toggle>,
    #[arg(long, value_enum, help = "Sort opaque draws front to back on the GPU")]
    front_to_back: Option<Toggle>,
    #[arg(long, help = "Disable the egui overlay for the run")]
    pub no_gui: bool,
    #[arg(
        long,
        conflicts_with = "no_hdr_composite",
        help = "Require HDR compositing, which is enabled by default when supported"
    )]
    pub hdr_composite: bool,
    #[arg(long, help = "Render directly to the swapchain without HDR compositing")]
    pub no_hdr_composite: bool,
    #[arg(long, requires = "model", help = "Initial glTF scene index (zero-based)")]
    pub scene: Option<usize>,
    #[arg(long, requires = "model", value_parser = value_parser!(u32).range(1..), help = "Initial camera number in the selected scene (one-based)")]
    pub camera: Option<u32>,
    #[arg(long, value_name = "X,Y,Z", value_parser = parse_vec3, allow_hyphen_values = true, help = "Initial camera position in world coordinates")]
    camera_position: Option<Vec3>,
    #[arg(long, value_name = "X,Y,Z", value_parser = parse_vec3, allow_hyphen_values = true, help = "World-space point the camera looks at")]
    camera_target: Option<Vec3>,
    #[arg(long, value_name = "X,Y,Z", value_parser = parse_vec3, allow_hyphen_values = true, conflicts_with = "camera_target", help = "World-space direction the camera looks along")]
    camera_direction: Option<Vec3>,
    #[arg(long, value_name = "DEGREES", value_parser = parse_fov, help = "Override the perspective camera's vertical field of view")]
    camera_fov: Option<f32>,
    #[arg(long, help = "Ignore keyboard camera movement and mouse look")]
    pub lock_camera: bool,
    #[arg(long, value_parser = value_parser!(u64).range(1..), help = "Exit after presenting this many frames once startup assets are ready")]
    pub frame_limit: Option<u64>,
}

#[derive(Debug)]
pub(crate) struct Placement<'a> {
    pub path: &'a Path,
    pub translation: Vec3,
}

impl Arguments {
    pub fn placements(&self) -> Result<Vec<Placement<'_>>, clap::Error> {
        // Clap guarantees exactly two values for each occurrence of --place.
        let (pairs, remainder) = self.place.as_chunks::<2>();
        debug_assert!(remainder.is_empty());
        pairs
            .iter()
            .map(|[file, xyz]| {
                let path = Path::new(file);
                let translation = xyz.to_str().and_then(|value| parse_vec3(value).ok()).ok_or_else(|| {
                    Self::command().error(
                        ErrorKind::ValueValidation,
                        format!(
                            "invalid --place translation {:?} for {:?} (expected three finite numbers separated by commas)",
                            xyz, file
                        ),
                    )
                })?;
                Ok(Placement { path, translation })
            })
            .collect()
    }

    pub fn render_settings(&self, mut settings: RenderSettings) -> RenderSettings {
        if let Some(msaa) = self.msaa {
            settings.msaa_samples = msaa;
        }
        if let Some(vsync) = self.vsync {
            settings.vsync = matches!(vsync, Toggle::On);
        }
        if let Some(sort) = self.front_to_back {
            settings.front_to_back = matches!(sort, Toggle::On);
        }
        if self.hdr_composite || self.no_hdr_composite {
            settings.hdr_compositing = Some(self.hdr_composite);
        }
        settings
    }

    pub fn has_camera_pose(&self) -> bool {
        self.camera_position.is_some() || self.camera_direction.is_some() || self.camera_target.is_some()
    }

    pub fn configure_camera(&self, mut camera: Camera) -> VulkanResult<Camera> {
        if let Some(position) = self.camera_position {
            camera.position = position;
        }
        if let Some(direction) = self
            .camera_direction
            .or_else(|| self.camera_target.map(|target| target - camera.position))
        {
            let direction = direction.try_normalize().ok_or(VkError::invalid_argument(
                "Args::configure_camera",
                "camera_direction / camera_target",
                "camera direction must be nonzero and finite, and target must differ from position",
            ))?;
            let pitch = direction.y.clamp(-1.0, 1.0).asin();
            let yaw = (-direction.x).atan2(-direction.z);
            camera.set_rotation(pitch, yaw, 0.0);
        }
        if let Some(degrees) = self.camera_fov {
            let CameraProjection::Perspective { fov, .. } = &mut camera.projection else {
                return Err(VkError::invalid_argument(
                    "Args::configure_camera",
                    "camera_fov",
                    "requires a perspective camera",
                ));
            };
            *fov = degrees.to_radians();
        }
        Ok(camera)
    }
}

#[derive(Clone, Copy, ValueEnum)]
pub(crate) enum IrradianceMode {
    Cubemap,
    Sh2,
    Sh4,
}

impl From<IrradianceMode> for DiffuseIrradiance {
    fn from(mode: IrradianceMode) -> Self {
        match mode {
            IrradianceMode::Cubemap => Self::Cubemap,
            IrradianceMode::Sh2 => Self::Sh2,
            IrradianceMode::Sh4 => Self::Sh4,
        }
    }
}

#[derive(Clone, Copy, ValueEnum)]
enum Toggle {
    On,
    Off,
}

fn parse_meshlet_size(value: &str) -> Result<(usize, usize), &'static str> {
    const ERROR: &str = "expected VERTICESxTRIANGLES with 3–256 vertices and 1–512 triangles";
    let (vertices, triangles) = value.split_once(['x', 'X']).ok_or(ERROR)?;
    let vertices = vertices.parse().map_err(|_| ERROR)?;
    let triangles = triangles.parse().map_err(|_| ERROR)?;
    if !(3..=256).contains(&vertices) || !(1..=512).contains(&triangles) {
        return Err(ERROR);
    }
    Ok((vertices, triangles))
}

fn parse_window_size(value: &str) -> Result<PhysicalSize<u32>, &'static str> {
    const ERROR: &str = "expected WIDTHxHEIGHT with positive integer dimensions";
    let (width, height) = value.split_once(['x', 'X']).ok_or(ERROR)?;
    let width = width.parse::<u32>().map_err(|_| ERROR)?;
    let height = height.parse::<u32>().map_err(|_| ERROR)?;
    if width == 0 || height == 0 {
        return Err(ERROR);
    }
    Ok(PhysicalSize::new(width, height))
}

fn parse_msaa(value: &str) -> Result<u32, &'static str> {
    const ERROR: &str = "expected one of 1, 2, 4, 8, 16, 32, or 64";
    let samples = value.parse::<u32>().map_err(|_| ERROR)?;
    if !samples.is_power_of_two() || samples > 64 {
        return Err(ERROR);
    }
    Ok(samples)
}

fn parse_srgb(value: &str) -> Result<[u8; 3], &'static str> {
    const ERROR: &str = "expected six hexadecimal RGB digits, for example 708090";
    let hex = value.strip_prefix('#').unwrap_or(value);
    if hex.len() != 6 || !hex.bytes().all(|digit| digit.is_ascii_hexdigit()) {
        return Err(ERROR);
    }
    let [_, r, g, b] = u32::from_str_radix(hex, 16).map_err(|_| ERROR)?.to_be_bytes();
    Ok([r, g, b])
}

fn parse_vec3(value: &str) -> Result<Vec3, &'static str> {
    const ERROR: &str = "expected three finite numbers separated by commas";
    let mut components = value.split(',');
    let mut next = || {
        components
            .next()
            .and_then(|component| component.trim().parse::<f32>().ok())
            .filter(|component| component.is_finite())
            .ok_or(ERROR)
    };
    let vector = Vec3::new(next()?, next()?, next()?);
    if components.next().is_some() {
        return Err(ERROR);
    }
    Ok(vector)
}

fn parse_fov(value: &str) -> Result<f32, &'static str> {
    const ERROR: &str = "expected a vertical field of view from 1 to 179.9 degrees";
    let degrees = value.parse::<f32>().map_err(|_| ERROR)?;
    if !(1.0..=179.9).contains(&degrees) {
        return Err(ERROR);
    }
    Ok(degrees)
}

fn parse_gltf_light_scale(value: &str) -> Result<f32, &'static str> {
    const ERROR: &str = "expected a light scale between 0 and 1";
    let scale = value.parse::<f32>().map_err(|_| ERROR)?;
    if !(0.0..=1.0).contains(&scale) {
        return Err(ERROR);
    }
    Ok(scale)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn meshlet_limits_are_optional_and_independent() {
        let args = Arguments::try_parse_from(["vktest", "--meshlet-size", "64x124", "--cluster-colors"]).unwrap();
        assert_eq!(args.meshlet_size, Some((64, 124)));
        for invalid in ["2x64", "257x128", "64x0", "64x513", "128"] {
            assert!(Arguments::try_parse_from(["vktest", "--meshlet-size", invalid]).is_err());
        }
        let defaults = Arguments::try_parse_from(["vktest"]).unwrap();
        assert_eq!(defaults.meshlet_size, None);
        assert!(!defaults.no_meshlets);
        let original = Arguments::try_parse_from(["vktest", "--no-meshlets", "--front-to-back", "on"]).unwrap();
        assert!(original.no_meshlets);
        assert!(Arguments::try_parse_from(["vktest", "--no-meshlets", "--meshlet-size", "256x256"]).is_err());
    }

    #[test]
    fn parses_repeatable_placements_with_signed_translations() {
        let args = Arguments::try_parse_from([
            "vktest",
            "Sponza.gltf",
            "--place",
            "teapot model.glb",
            "-1, 0.5, 2",
            "--place",
            "box.gltf",
            "3,0,-2",
            "--scene",
            "1",
        ])
        .unwrap();
        let placements = args.placements().unwrap();
        assert_eq!(args.model.as_deref(), Some(Path::new("Sponza.gltf")));
        assert_eq!(args.scene, Some(1));
        assert_eq!(placements.len(), 2);
        assert_eq!(placements[0].path, Path::new("teapot model.glb"));
        assert_eq!(placements[0].translation, Vec3::new(-1.0, 0.5, 2.0));
        assert_eq!(placements[1].path, Path::new("box.gltf"));
        assert_eq!(placements[1].translation, Vec3::new(3.0, 0.0, -2.0));
    }

    #[test]
    fn rejects_incomplete_and_invalid_placement_pairs() {
        assert!(Arguments::try_parse_from(["vktest", "--place", "teapot.glb"]).is_err());
        for position in ["1,2", "1,2,3,4", "1,NaN,3", "1,2,-inf"] {
            let args = Arguments::try_parse_from(["vktest", "--place", "teapot.glb", position]).unwrap();
            let error = args.placements().unwrap_err();
            assert_eq!(error.kind(), ErrorKind::ValueValidation);
            assert!(error.to_string().contains("teapot.glb"));
        }
    }

    #[test]
    fn accepts_an_explicit_direct_rendering_override() {
        let args = Arguments::try_parse_from(["vktest", "--no-hdr-composite"]).unwrap();
        assert!(args.no_hdr_composite);
        let conflict = Arguments::try_parse_from(["vktest", "--hdr-composite", "--no-hdr-composite"])
            .err()
            .unwrap();
        assert_eq!(conflict.kind(), ErrorKind::ArgumentConflict);
    }

    #[test]
    fn parses_gltf_light_scale() {
        assert_eq!(Arguments::try_parse_from(["vktest"]).unwrap().gltf_light_scale, None);
        for scale in ["0", "0.0014641288", "1"] {
            let args = Arguments::try_parse_from(["vktest", "--gltf-light-scale", scale]).unwrap();
            assert_eq!(args.gltf_light_scale, Some(scale.parse::<f32>().unwrap()));
        }
        for scale in ["--gltf-light-scale=-0.1", "--gltf-light-scale=1.1", "--gltf-light-scale=NaN"] {
            assert_eq!(
                Arguments::try_parse_from(["vktest", scale]).err().unwrap().kind(),
                ErrorKind::ValueValidation
            );
        }
    }

    #[test]
    fn applies_benchmark_settings_and_aims_from_the_overridden_position() {
        let args = Arguments::try_parse_from([
            "vktest",
            "--window-size",
            "1920x1080",
            "--msaa",
            "1",
            "--front-to-back",
            "on",
            "--vsync",
            "off",
            "--no-gui",
            "--hdr-composite",
            "scene.glb",
            "--scene",
            "2",
            "--camera",
            "3",
            "--cluster-colors",
            "--camera-position",
            "-8, 1.6, 0",
            "--camera-target",
            "8,1.6,0",
            "--camera-fov",
            "65",
            "--lock-camera",
            "--frame-limit",
            "600",
        ])
        .unwrap();

        assert_eq!(args.window_size, Some(PhysicalSize::new(1920, 1080)));
        assert_eq!(
            args.render_settings(RenderSettings {
                msaa_samples: 8,
                vsync: true,
                ..RenderSettings::default()
            }),
            RenderSettings {
                msaa_samples: 1,
                vsync: false,
                front_to_back: true,
                hdr_compositing: Some(true),
                ..RenderSettings::default()
            }
        );
        assert!(args.no_gui && args.hdr_composite && args.lock_camera);
        assert!(args.cluster_colors);
        assert_eq!((args.scene, args.camera, args.frame_limit), (Some(2), Some(3), Some(600)));
        let camera = args.configure_camera(Camera::default()).unwrap();
        assert_eq!(camera.position, Vec3::new(-8.0, 1.6, 0.0));
        assert!((camera.rotation * Vec3::NEG_Z).abs_diff_eq(Vec3::X, 1e-6));
        let CameraProjection::Perspective { fov, .. } = camera.projection else {
            panic!("expected a perspective camera");
        };
        assert_eq!(fov, 65.0_f32.to_radians());
    }

    #[test]
    fn direct_camera_direction_preserves_the_base_position() {
        let mut base = Camera::default();
        base.position = Vec3::splat(f32::MAX);
        let args = Arguments::try_parse_from(["vktest", "--camera-direction=0,0,-2"]).unwrap();
        let camera = args.configure_camera(base).unwrap();
        assert_eq!(camera.position, base.position);
        assert!((camera.rotation * Vec3::NEG_Z).abs_diff_eq(Vec3::NEG_Z, 1e-6));
    }

    #[test]
    fn rejects_invalid_benchmark_arguments() {
        for option in [
            "--window-size=0x720",
            "--window-size=1920,1080",
            "--msaa=3",
            "--msaa=128",
            "--camera=0",
            "--camera-position=1,2",
            "--camera-position=1,2,3,4",
            "--camera-position=NaN,2,3",
            "--camera-fov=180",
            "--frame-limit=0",
        ] {
            let err = Arguments::try_parse_from(["vktest", option]).err().unwrap();
            assert_eq!(err.kind(), ErrorKind::ValueValidation, "{option}");
        }
        let err = Arguments::try_parse_from(["vktest", "--camera-target=1,0,0", "--camera-direction=1,0,0"])
            .err()
            .unwrap();
        assert_eq!(err.kind(), ErrorKind::ArgumentConflict);
    }

    #[test]
    fn requires_a_model_for_scene_and_camera_selection() {
        for option in ["--scene=0", "--camera=1"] {
            let error = Arguments::try_parse_from(["vktest", option]).err().unwrap();
            assert_eq!(error.kind(), ErrorKind::MissingRequiredArgument, "{option}");
            assert!(error.to_string().contains("<MODEL>"));
        }
    }

    #[test]
    fn rejects_a_second_positional_model() {
        let error = Arguments::try_parse_from(["vktest", "scene.glb", "extra.gltf"]).err().unwrap();
        assert_eq!(error.kind(), ErrorKind::UnknownArgument);
    }

    #[test]
    fn rejects_degenerate_aim_and_perspective_fov_on_an_orthographic_camera() {
        let args = Arguments::try_parse_from(["vktest", "--camera-position=1,2,3", "--camera-target=1,2,3"]).unwrap();
        assert!(args.configure_camera(Camera::default()).is_err());

        let args = Arguments::try_parse_from(["vktest", "--camera-direction=0,0,0"]).unwrap();
        assert!(args.configure_camera(Camera::default()).is_err());

        let args = Arguments::try_parse_from(["vktest", "--camera-fov=60"]).unwrap();
        let mut camera = Camera::default();
        camera.projection = CameraProjection::Orthographic {
            half_width: 1.0,
            half_height: 1.0,
            near: 0.1,
            far: 10.0,
        };
        assert!(args.configure_camera(camera).is_err());
    }
}
