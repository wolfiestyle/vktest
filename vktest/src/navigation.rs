use glam::{Mat3, Quat, Vec2, Vec3};
use vkengine::model::Aabb;
use vkengine::{Camera, CameraController, CameraInput, CameraProjection};
use winit::dpi::PhysicalSize;
use winit::event::{DeviceEvent, ElementState, MouseButton, MouseScrollDelta, WindowEvent};

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub(crate) enum CameraMode {
    #[default]
    Orbit,
    FirstPerson,
    FreeFlight,
    Orthographic,
}

impl CameraMode {
    pub(crate) const ALL: [Self; 4] = [Self::Orbit, Self::FirstPerson, Self::FreeFlight, Self::Orthographic];

    pub(crate) fn label(self) -> &'static str {
        match self {
            Self::Orbit => "Orbit",
            Self::FirstPerson => "First-person",
            Self::FreeFlight => "Free flight",
            Self::Orthographic => "Orthographic",
        }
    }

    pub(crate) fn controls(self) -> &'static str {
        match self {
            Self::Orbit => "Left-drag to orbit, middle-drag to pan, scroll to zoom.",
            Self::FirstPerson => "Left-drag to look, WASD to move, Space/C to move vertically.",
            Self::FreeFlight => "Left-drag to look, WASD and Space/C to move, Q/E to roll.",
            Self::Orthographic => "Left-drag to orbit, middle-drag to pan, scroll to zoom. Right-click an axis label for 45° steps.",
        }
    }
}

pub(crate) struct Navigation {
    mode: CameraMode,
    perspective_mode: CameraMode,
    perspective: CameraProjection,
    // The pivot is this far along local -Z. Panning translates the camera and pivot together.
    distance: f32,
    controller: CameraController,
    input: CameraInput,
    panning: bool,
    look: Vec2,
    pan: Vec2,
    zoom: f32,
}

impl Default for Navigation {
    fn default() -> Self {
        Self {
            mode: CameraMode::Orbit,
            perspective_mode: CameraMode::Orbit,
            perspective: Camera::default().projection,
            distance: 2.0,
            controller: CameraController::default(),
            input: CameraInput::default(),
            panning: false,
            look: Vec2::ZERO,
            pan: Vec2::ZERO,
            zoom: 0.0,
        }
    }
}

impl Navigation {
    pub(crate) fn mode(&self) -> CameraMode {
        self.mode
    }

    pub(crate) fn movement_speed(&self) -> Option<f32> {
        match self.mode {
            CameraMode::FirstPerson | CameraMode::FreeFlight => Some(self.controller.speed),
            CameraMode::Orbit | CameraMode::Orthographic => None,
        }
    }

    pub(crate) fn set_movement_speed(&mut self, speed: f32) {
        if speed.is_finite() && speed >= 0.0 && self.movement_speed().is_some() {
            self.input.set_speed(&mut self.controller, speed);
        }
    }

    pub(crate) fn set_mouse_sensitivity(&mut self, sensitivity: f32) {
        self.controller.sensitivity = sensitivity;
    }

    /// Adopt the selected camera's pose and projection exactly.
    pub(crate) fn load_view(&mut self, camera: &Camera, bounds: Option<Aabb>) {
        self.seed_pivot(camera, bounds);
        self.mode = match camera.projection {
            CameraProjection::Perspective { .. } => {
                self.perspective = camera.projection;
                self.perspective_mode
            }
            CameraProjection::Orthographic { .. } => CameraMode::Orthographic,
        };
        self.clear_input();
    }

    pub(crate) fn switch_mode(&mut self, camera: &mut Camera, mode: CameraMode, bounds: Option<Aabb>, viewport: PhysicalSize<u32>) {
        if self.mode == mode {
            return;
        }
        if matches!(self.mode, CameraMode::FirstPerson | CameraMode::FreeFlight) {
            self.seed_pivot(camera, bounds);
        }

        let aspect = effective_aspect(camera, viewport);
        match camera.projection {
            CameraProjection::Perspective { fov, near, far, .. } if mode == CameraMode::Orthographic => {
                self.perspective = camera.projection;
                let half_height = self.distance * (fov * 0.5).tan();
                let (_, radius) = bounds.map(center_and_radius).unwrap_or((Vec3::ZERO, self.distance));
                let far_limit = self.distance + radius * 2.0;
                camera.projection = CameraProjection::Orthographic {
                    half_width: half_height * aspect,
                    half_height,
                    near: near.min((self.distance - radius).max(0.0)),
                    far: far.map_or(far_limit, |far| far.max(far_limit)),
                };
                camera.use_window_aspect_ratio |= self.perspective.aspect_ratio().is_none();
            }
            CameraProjection::Orthographic { half_height, .. } => {
                let CameraProjection::Perspective { fov, near, far, .. } = self.perspective else {
                    unreachable!("saved projection is perspective");
                };
                let distance = half_height.abs() / (fov * 0.5).tan();
                let pivot = self.pivot(camera);
                self.distance = distance.max(1e-6);
                camera.position = pivot + camera.rotation * Vec3::Z * self.distance;
                camera.projection = CameraProjection::Perspective {
                    fov,
                    aspect_ratio: Some(aspect),
                    near: near.min(self.distance * 0.5),
                    far: far.map(|far| far.max(self.distance * 2.0)),
                };
            }
            _ => (),
        }
        if mode != CameraMode::Orthographic {
            self.perspective_mode = mode;
        }
        self.mode = mode;
        self.clear_input();
    }

    pub(crate) fn frame_scene(&mut self, camera: &mut Camera, bounds: Aabb, viewport: PhysicalSize<u32>) {
        self.clear_input();
        let (center, radius) = center_and_radius(bounds);
        let aspect = effective_aspect(camera, viewport);
        let stored_aspect = camera.projection.aspect_ratio().unwrap_or(aspect);
        let padded = radius * 1.15;
        self.distance = match &mut camera.projection {
            CameraProjection::Perspective { fov, near, far, .. } => {
                let limiting_half_fov = ((0.5 * *fov).tan() * aspect.min(1.0)).atan();
                let distance = padded / limiting_half_fov.sin();
                *near = near.min(distance - radius);
                if let Some(far) = far {
                    *far = far.max(distance + padded);
                }
                distance
            }
            CameraProjection::Orthographic {
                half_width,
                half_height,
                near,
                far,
            } => {
                let distance = self.distance.max(padded * 2.0);
                *half_height = (padded / aspect.min(1.0)).copysign(*half_height);
                *half_width = (half_height.abs() * stored_aspect).copysign(*half_width);
                *near = near.min(distance - radius);
                *far = far.max(distance + padded);
                distance
            }
        };
        camera.position = center + camera.rotation * Vec3::Z * self.distance;
    }

    /// Look from a cardinal world direction toward the orbit pivot or along the matching sightline.
    pub(crate) fn snap_to_axis(&self, camera: &mut Camera, direction: Vec3) {
        let up = if direction.y == 0.0 { Vec3::Y } else { -Vec3::Z * direction.y };
        let rotation = Quat::from_mat3(&Mat3::from_cols(up.cross(direction), up, direction));
        self.apply_view_rotation(camera, rotation);
    }

    fn apply_view_rotation(&self, camera: &mut Camera, rotation: Quat) {
        if matches!(self.mode, CameraMode::Orbit | CameraMode::Orthographic) {
            let pivot = self.pivot(camera);
            camera.position = pivot + rotation * Vec3::Z * self.distance;
        }
        camera.rotation = rotation;
    }

    pub(crate) fn step_axis(&self, camera: &mut Camera, axis: Vec3, direction: f32) {
        use std::f32::consts::FRAC_PI_4;

        // Measure a camera basis direction in the plane perpendicular to the selected world axis.
        let reference = if axis == Vec3::Z { Vec3::X } else { Vec3::Z };
        let tangent = axis.cross(reference);
        let facing = camera.rotation * reference;
        let projected = Vec2::new(facing.dot(reference), facing.dot(tangent));
        let angle = if projected.length_squared() > 1e-6 {
            projected.y.atan2(projected.x)
        } else {
            let sideways = camera.rotation * tangent;
            (-sideways.dot(reference)).atan2(sideways.dot(tangent))
        };

        let steps = angle / FRAC_PI_4;
        let nearest = steps.round();
        let target = if (steps - nearest).abs() < 1e-4 {
            nearest + direction
        } else if direction > 0.0 {
            steps.ceil()
        } else {
            steps.floor()
        };
        let step = Quat::from_axis_angle(axis, target * FRAC_PI_4 - angle);
        self.apply_view_rotation(camera, (step * camera.rotation).normalize());
    }

    pub(crate) fn reset_roll(&mut self, camera: &Camera) {
        self.controller.reset_roll(camera);
    }

    pub(crate) fn handle_window_event(&mut self, event: &WindowEvent, consumed: bool) {
        self.input.handle_window_event(&mut self.controller, event, consumed);
        match event {
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Middle,
                ..
            } if !consumed || *state == ElementState::Released => {
                self.panning = *state == ElementState::Pressed;
            }
            WindowEvent::MouseWheel { delta, .. } if !consumed => {
                self.zoom += match delta {
                    MouseScrollDelta::LineDelta(_, y) => *y,
                    MouseScrollDelta::PixelDelta(delta) => delta.y as f32 / 40.0,
                };
            }
            WindowEvent::Focused(false) => self.clear_input(),
            _ => (),
        }
    }

    pub(crate) fn handle_device_event(&mut self, event: &DeviceEvent) {
        if self.mode == CameraMode::FreeFlight {
            self.controller.update_from_device_event(event);
        } else if let &DeviceEvent::MouseMotion { delta: (x, y) } = event {
            let motion = Vec2::new(x as f32, y as f32);
            match self.mode {
                CameraMode::Orbit | CameraMode::Orthographic if self.panning => self.pan += motion,
                CameraMode::Orbit | CameraMode::Orthographic | CameraMode::FirstPerson if self.controller.mouse_look => {
                    self.look += motion;
                }
                _ => (),
            }
        }
    }

    pub(crate) fn update(&mut self, camera: &mut Camera, dt: f32, viewport: PhysicalSize<u32>) {
        let look = std::mem::take(&mut self.look) * -self.controller.sensitivity.to_radians();
        let pan = std::mem::take(&mut self.pan);
        let zoom = std::mem::take(&mut self.zoom);
        match self.mode {
            CameraMode::FreeFlight => self.controller.update_camera(camera, dt),
            CameraMode::FirstPerson => {
                if look != Vec2::ZERO {
                    level_look(camera, look);
                }
                let movement = Vec3::new(self.controller.right_speed, self.controller.up_speed, self.controller.forward_speed);
                if movement != Vec3::ZERO {
                    camera.position += Quat::from_rotation_y(heading(camera)) * (movement * dt);
                }
            }
            CameraMode::Orbit | CameraMode::Orthographic => {
                if look != Vec2::ZERO {
                    let pivot = self.pivot(camera);
                    level_look(camera, look);
                    camera.position = pivot + camera.rotation * Vec3::Z * self.distance;
                }
                let sensitivity = if self.mode == CameraMode::Orbit { 0.08 } else { 0.16 };
                let factor = (-zoom * sensitivity).clamp(-4.0, 4.0).exp();
                let half_height = match &mut camera.projection {
                    CameraProjection::Perspective { fov, near, .. } => {
                        if zoom != 0.0 {
                            let back = camera.rotation * Vec3::Z;
                            let pivot = camera.position - back * self.distance;
                            self.distance = (self.distance * factor).max(*near * 1.05);
                            camera.position = pivot + back * self.distance;
                        }
                        self.distance * (*fov * 0.5).tan()
                    }
                    CameraProjection::Orthographic {
                        half_width, half_height, ..
                    } => {
                        if zoom != 0.0 {
                            let zoomed = (half_height.abs() * factor).clamp(1e-6, 1e20);
                            *half_width *= zoomed / half_height.abs();
                            *half_height = zoomed.copysign(*half_height);
                        }
                        half_height.abs()
                    }
                };
                if pan != Vec2::ZERO {
                    let height = (viewport.height as f32)
                        .min(viewport.width as f32 / effective_aspect(camera, viewport))
                        .max(1.0);
                    camera.position += camera.rotation * Vec3::new(-pan.x, pan.y, 0.0) * (2.0 * half_height / height);
                }
            }
        }
    }

    fn pivot(&self, camera: &Camera) -> Vec3 {
        camera.position + camera.rotation * Vec3::NEG_Z * self.distance
    }

    fn seed_pivot(&mut self, camera: &Camera, bounds: Option<Aabb>) {
        self.distance = if let Some(bounds) = bounds {
            let (center, radius) = center_and_radius(bounds);
            ((center - camera.position).dot(camera.rotation * Vec3::NEG_Z)).max(radius)
        } else if let CameraProjection::Orthographic { half_height, .. } = camera.projection {
            half_height.abs().max(1e-6)
        } else {
            2.0
        };
    }

    fn clear_input(&mut self) {
        let speed = self.controller.speed;
        let sensitivity = self.controller.sensitivity;
        self.controller = CameraController::default();
        self.controller.speed = speed;
        self.controller.sensitivity = sensitivity;
        self.input = CameraInput::default();
        self.panning = false;
        self.look = Vec2::ZERO;
        self.pan = Vec2::ZERO;
        self.zoom = 0.0;
    }
}

fn effective_aspect(camera: &Camera, viewport: PhysicalSize<u32>) -> f32 {
    let window = viewport.width.max(1) as f32 / viewport.height.max(1) as f32;
    match (camera.use_window_aspect_ratio, camera.projection.aspect_ratio()) {
        (false, Some(aspect)) if aspect.is_finite() && aspect > 0.0 => aspect,
        _ => window,
    }
}

fn center_and_radius(bounds: Aabb) -> (Vec3, f32) {
    let center = bounds.min * 0.5 + bounds.max * 0.5;
    let radius = (bounds.max * 0.5 - bounds.min * 0.5).length().max(1e-4);
    (center, radius)
}

fn heading(camera: &Camera) -> f32 {
    let back = camera.rotation * Vec3::Z;
    if back.x.hypot(back.z) > 1e-5 {
        back.x.atan2(back.z)
    } else {
        let right = camera.rotation * Vec3::X;
        (-right.z).atan2(right.x)
    }
}

fn level_look(camera: &mut Camera, look: Vec2) {
    let yaw = heading(camera) + look.x;
    let pitch = (camera.rotation * Vec3::NEG_Z).y.clamp(-1.0, 1.0).asin() + look.y;
    let limit = 89.0_f32.to_radians();
    camera.set_rotation(pitch.clamp(-limit, limit), yaw, 0.0);
}

#[cfg(test)]
mod tests {
    use super::*;

    const VIEWPORT: PhysicalSize<u32> = PhysicalSize::new(600, 800);
    const EPSILON: f32 = 1e-4;

    fn authored_camera(projection: CameraProjection) -> Camera {
        Camera {
            position: Vec3::new(1.0, 2.0, 6.0),
            rotation: Quat::from_rotation_x(0.3) * Quat::from_rotation_z(0.7),
            projection,
            ..Camera::default()
        }
    }

    fn orthographic() -> CameraProjection {
        CameraProjection::Orthographic {
            half_width: 3.0,
            half_height: 2.0,
            near: 0.2,
            far: 50.0,
        }
    }

    fn drag(navigation: &mut Navigation, button: MouseButton, delta: (f64, f64)) {
        let device_id = winit::event::DeviceId::dummy();
        navigation.handle_window_event(
            &WindowEvent::MouseInput {
                device_id,
                state: ElementState::Pressed,
                button,
            },
            false,
        );
        navigation.handle_device_event(&DeviceEvent::MouseMotion { delta });
        navigation.handle_window_event(
            &WindowEvent::MouseInput {
                device_id,
                state: ElementState::Released,
                button,
            },
            true,
        );
    }

    #[test]
    fn mouse_sensitivity_applies_in_all_modes_after_input_resets() {
        let mut navigation = Navigation::default();
        navigation.set_mouse_sensitivity(0.25);
        for mode in CameraMode::ALL {
            let mut camera = Camera {
                rotation: Quat::IDENTITY,
                ..Camera::default()
            };
            navigation.load_view(&camera, None);
            navigation.switch_mode(&mut camera, mode, None, VIEWPORT);
            navigation.handle_window_event(&WindowEvent::Focused(false), false);
            drag(&mut navigation, MouseButton::Left, (120.0, 0.0));
            navigation.update(&mut camera, 0.0, VIEWPORT);
            assert!(
                camera.rotation.dot(Quat::from_rotation_y(-30.0_f32.to_radians())).abs() > 0.99999,
                "{mode:?}"
            );
        }
    }

    #[test]
    fn authored_views_stay_intact_and_remember_the_perspective_mode() {
        let mut navigation = Navigation::default();
        let perspective = authored_camera(Camera::default().projection);
        let mut camera = perspective;
        navigation.load_view(&camera, None);
        assert_eq!(navigation.mode(), CameraMode::Orbit);
        navigation.switch_mode(&mut camera, CameraMode::FirstPerson, None, VIEWPORT);
        navigation.update(&mut camera, 1.0, VIEWPORT);
        assert_eq!(camera, perspective);

        let ortho = authored_camera(orthographic());
        camera = ortho;
        navigation.load_view(&camera, None);
        navigation.update(&mut camera, 1.0, VIEWPORT);
        assert_eq!(navigation.mode(), CameraMode::Orthographic);
        assert_eq!(camera, ortho);

        camera = perspective;
        navigation.load_view(&camera, None);
        navigation.update(&mut camera, 1.0, VIEWPORT);
        assert_eq!(navigation.mode(), CameraMode::FirstPerson);
        assert_eq!(camera, perspective);
    }

    #[test]
    fn only_world_up_modes_level_the_view_on_look_input() {
        for mode in CameraMode::ALL {
            let projection = if mode == CameraMode::Orthographic {
                orthographic()
            } else {
                Camera::default().projection
            };
            let initial = authored_camera(projection);
            let mut camera = initial;
            let mut navigation = Navigation::default();
            navigation.load_view(&camera, None);
            navigation.switch_mode(&mut camera, mode, None, VIEWPORT);

            let pivot = navigation.pivot(&camera);
            drag(&mut navigation, MouseButton::Left, (50.0, 10.0));
            navigation.update(&mut camera, 0.0, VIEWPORT);
            if mode == CameraMode::FreeFlight {
                let motion = Vec3::new(-1.0_f32.to_radians(), -5.0_f32.to_radians(), 0.0);
                assert!(
                    camera
                        .rotation
                        .abs_diff_eq(initial.rotation * Quat::from_scaled_axis(motion), EPSILON)
                );
            } else {
                assert!((camera.rotation * Vec3::X).y.abs() < EPSILON);
                if matches!(mode, CameraMode::Orbit | CameraMode::Orthographic) {
                    assert!(navigation.pivot(&camera).abs_diff_eq(pivot, EPSILON));
                } else {
                    assert_eq!(camera.position, initial.position);
                }
            }
        }
    }

    #[test]
    fn first_person_movement_uses_world_up_and_level_forward() {
        let mut navigation = Navigation::default();
        let mut camera = authored_camera(Camera::default().projection);
        navigation.switch_mode(&mut camera, CameraMode::FirstPerson, None, VIEWPORT);
        drag(&mut navigation, MouseButton::Left, (0.0, -5000.0));
        navigation.controller.forward_speed = -2.0;
        let initial_position = camera.position;
        navigation.update(&mut camera, 1.0, VIEWPORT);

        assert!(camera.position.abs_diff_eq(initial_position + Vec3::NEG_Z * 2.0, EPSILON));
        assert!(((camera.rotation * Vec3::NEG_Z).y - 89.0_f32.to_radians().sin()).abs() < EPSILON);

        navigation.controller.forward_speed = 0.0;
        navigation.controller.up_speed = 1.0;
        navigation.update(&mut camera, 1.0, VIEWPORT);
        assert!(camera.position.abs_diff_eq(initial_position + Vec3::NEG_Z * 2.0 + Vec3::Y, EPSILON));
        navigation.controller.up_speed = -1.0;
        navigation.update(&mut camera, 1.0, VIEWPORT);
        assert!(camera.position.abs_diff_eq(initial_position + Vec3::NEG_Z * 2.0, EPSILON));
    }

    #[test]
    fn projection_switch_preserves_scale_at_the_pivot() {
        let mut navigation = Navigation::default();
        let mut camera = authored_camera(Camera::default().projection);
        let initial = camera;
        let pivot = navigation.pivot(&camera);
        let aspect = effective_aspect(&camera, VIEWPORT);
        let half_height_at_pivot = navigation.distance * (30.0_f32.to_radians()).tan();
        navigation.switch_mode(&mut camera, CameraMode::Orthographic, None, VIEWPORT);
        let CameraProjection::Orthographic {
            half_width, half_height, ..
        } = camera.projection
        else {
            panic!("expected orthographic projection");
        };
        assert!((half_height_at_pivot - half_height).abs() < EPSILON);
        assert!((half_height * aspect - half_width).abs() < EPSILON);
        assert_eq!(camera.position, initial.position);
        assert_eq!(camera.rotation, initial.rotation);

        navigation.switch_mode(&mut camera, CameraMode::Orbit, None, VIEWPORT);
        assert!(camera.position.abs_diff_eq(initial.position, EPSILON));
        assert!(navigation.pivot(&camera).abs_diff_eq(pivot, EPSILON));
        assert_eq!(camera.rotation, initial.rotation);
    }

    #[test]
    fn entering_orbit_seeds_the_pivot_on_the_current_sightline() {
        let bounds = Aabb {
            min: Vec3::new(4.0, 6.0, -11.0),
            max: Vec3::new(6.0, 8.0, -9.0),
        };
        let mut navigation = Navigation::default();
        let mut camera = Camera::default();
        navigation.switch_mode(&mut camera, CameraMode::FirstPerson, None, VIEWPORT);
        navigation.switch_mode(&mut camera, CameraMode::Orbit, Some(bounds), VIEWPORT);
        assert_eq!(camera, Camera::default());
        assert_eq!(navigation.pivot(&camera), Vec3::new(0.0, 0.0, -10.0));

        drag(&mut navigation, MouseButton::Middle, (60.0, 0.0));
        navigation.update(&mut camera, 0.0, VIEWPORT);
        assert!(navigation.pivot(&camera).abs_diff_eq(camera.position + Vec3::NEG_Z * 10.0, EPSILON));
        assert!(camera.position.x < 0.0);
    }

    #[test]
    fn orbit_scroll_uses_the_reduced_step_and_preserves_the_pivot() {
        let mut navigation = Navigation::default();
        let mut camera = Camera::default();
        let pivot = navigation.pivot(&camera);
        navigation.handle_window_event(
            &WindowEvent::MouseWheel {
                device_id: winit::event::DeviceId::dummy(),
                delta: MouseScrollDelta::LineDelta(0.0, 1.0),
                phase: winit::event::TouchPhase::Moved,
            },
            false,
        );
        navigation.update(&mut camera, 0.0, VIEWPORT);
        assert!((navigation.distance - 2.0 * (-0.08_f32).exp()).abs() < EPSILON);
        assert!(navigation.pivot(&camera).abs_diff_eq(pivot, EPSILON));
    }

    #[test]
    fn movement_modes_share_speed_when_input_is_reset() {
        let mut navigation = Navigation::default();
        let mut camera = Camera::default();
        navigation.switch_mode(&mut camera, CameraMode::FirstPerson, None, VIEWPORT);
        navigation.set_movement_speed(3.0);
        navigation.switch_mode(&mut camera, CameraMode::FreeFlight, None, VIEWPORT);
        assert_eq!(navigation.movement_speed(), Some(3.0));
        navigation.set_movement_speed(6.0);
        navigation.handle_window_event(&WindowEvent::Focused(false), true);
        assert_eq!(navigation.controller.speed, 6.0);
        navigation.switch_mode(&mut camera, CameraMode::Orbit, None, VIEWPORT);
        navigation.switch_mode(&mut camera, CameraMode::FirstPerson, None, VIEWPORT);
        assert_eq!(navigation.movement_speed(), Some(6.0));
        navigation.switch_mode(&mut camera, CameraMode::FreeFlight, None, VIEWPORT);
        navigation.load_view(&camera, None);
        assert_eq!(navigation.controller.speed, 6.0);
    }

    #[test]
    fn frame_scene_fits_off_origin_bounds_in_a_narrow_viewport() {
        let bounds = Aabb {
            min: Vec3::new(91.0, -2.0, 7.0),
            max: Vec3::new(103.0, 6.0, 31.0),
        };
        let mut navigation = Navigation::default();
        let mut camera = authored_camera(Camera::default().projection);
        for mode in [CameraMode::Orbit, CameraMode::Orthographic] {
            navigation.switch_mode(&mut camera, mode, Some(bounds), VIEWPORT);
            navigation.frame_scene(&mut camera, bounds, VIEWPORT);
            assert!(navigation.pivot(&camera).abs_diff_eq(Vec3::new(97.0, 2.0, 19.0), EPSILON));
            let aspect = effective_aspect(&camera, VIEWPORT);
            for x in [bounds.min.x, bounds.max.x] {
                for y in [bounds.min.y, bounds.max.y] {
                    for z in [bounds.min.z, bounds.max.z] {
                        let view = camera.rotation.conjugate() * (Vec3::new(x, y, z) - camera.position);
                        let half_height = match camera.projection {
                            CameraProjection::Perspective { fov, .. } => -view.z * (fov * 0.5).tan(),
                            CameraProjection::Orthographic { half_height, .. } => half_height,
                        };
                        assert!(view.y.abs() < half_height && view.x.abs() < half_height * aspect);
                    }
                }
            }
        }
    }

    #[test]
    fn orthographic_pan_zoom_and_rotation_keep_their_respective_invariants() {
        let mut navigation = Navigation::default();
        let mut camera = authored_camera(orthographic());
        navigation.load_view(&camera, None);

        let initial = camera;
        drag(&mut navigation, MouseButton::Middle, (60.0, 0.0));
        navigation.update(&mut camera, 0.0, VIEWPORT);
        assert!(
            camera
                .position
                .abs_diff_eq(initial.position - initial.rotation * Vec3::X * 0.6, EPSILON)
        );
        assert_eq!(camera.rotation, initial.rotation);

        let position = camera.position;
        let wheel = WindowEvent::MouseWheel {
            device_id: winit::event::DeviceId::dummy(),
            delta: MouseScrollDelta::LineDelta(0.0, 1.0),
            phase: winit::event::TouchPhase::Moved,
        };
        navigation.handle_window_event(&wheel, true);
        navigation.update(&mut camera, 0.0, VIEWPORT);
        assert_eq!(camera.projection, initial.projection);
        navigation.handle_window_event(&wheel, false);
        navigation.update(&mut camera, 0.0, VIEWPORT);
        assert_eq!(camera.position, position);
        let CameraProjection::Orthographic {
            half_width,
            half_height,
            near,
            far,
        } = camera.projection
        else {
            panic!("expected orthographic projection");
        };
        assert!(half_height < 2.0 && (half_width / half_height - 1.5).abs() < EPSILON);
        assert_eq!((near, far), (0.2, 50.0));

        let pivot = navigation.pivot(&camera);
        let projection = camera.projection;
        navigation.snap_to_axis(&mut camera, Vec3::Z);
        let front_position = camera.position;
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            for _ in 0..8 {
                navigation.step_axis(&mut camera, axis, 1.0);
                assert!(navigation.pivot(&camera).abs_diff_eq(pivot, EPSILON));
                assert_eq!(camera.projection, projection);
            }
            assert!(camera.position.abs_diff_eq(front_position, EPSILON));
            assert!(camera.rotation.dot(Quat::IDENTITY).abs() > 1.0 - EPSILON);
        }
        navigation.snap_to_axis(&mut camera, Vec3::Z);
        assert!(navigation.pivot(&camera).abs_diff_eq(pivot, EPSILON));
        assert_eq!(camera.rotation, Quat::IDENTITY);
    }

    #[test]
    fn cardinal_snaps_preserve_the_orbit_pivot_or_the_camera_position() {
        for mode in CameraMode::ALL {
            let mut navigation = Navigation::default();
            let mut camera = authored_camera(Camera::default().projection);
            navigation.switch_mode(&mut camera, mode, None, VIEWPORT);
            let position = camera.position;
            let pivot = navigation.pivot(&camera);
            let projection = camera.projection;
            for direction in [Vec3::X, Vec3::NEG_X, Vec3::Y, Vec3::NEG_Y, Vec3::Z, Vec3::NEG_Z] {
                navigation.snap_to_axis(&mut camera, direction);
                assert!((camera.rotation * Vec3::Z).abs_diff_eq(direction, EPSILON));
                let up = if direction.y == 0.0 { Vec3::Y } else { -Vec3::Z * direction.y };
                assert!((camera.rotation * Vec3::Y).abs_diff_eq(up, EPSILON));
                assert_eq!(camera.projection, projection);
                assert_eq!(navigation.mode(), mode);
                if matches!(mode, CameraMode::Orbit | CameraMode::Orthographic) {
                    assert!(navigation.pivot(&camera).abs_diff_eq(pivot, EPSILON));
                } else {
                    assert_eq!(camera.position, position);
                }
            }
        }
    }

    #[test]
    fn orthographic_steps_snap_off_grid_angles_in_the_chosen_direction() {
        let mut navigation = Navigation::default();
        for axis in [Vec3::X, Vec3::Y, Vec3::Z] {
            for (angle, direction, expected) in [(20.0_f32, 1.0, 45.0_f32), (20.0, -1.0, 0.0), (-60.0, -1.0, -90.0)] {
                let mut camera = Camera {
                    rotation: Quat::from_axis_angle(axis, angle.to_radians()),
                    projection: orthographic(),
                    ..Camera::default()
                };
                navigation.load_view(&camera, None);
                let pivot = navigation.pivot(&camera);
                navigation.step_axis(&mut camera, axis, direction);
                assert!(
                    camera
                        .rotation
                        .abs_diff_eq(Quat::from_axis_angle(axis, expected.to_radians()), EPSILON)
                );
                assert!(navigation.pivot(&camera).abs_diff_eq(pivot, EPSILON));
            }
        }

        let side = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        let mut camera = Camera {
            rotation: Quat::from_rotation_x(20.0_f32.to_radians()) * side,
            projection: orthographic(),
            ..Camera::default()
        };
        navigation.load_view(&camera, None);
        navigation.step_axis(&mut camera, Vec3::X, 1.0);
        let expected = Quat::from_rotation_x(std::f32::consts::FRAC_PI_4) * side;
        assert!(camera.rotation.abs_diff_eq(expected, EPSILON));
    }
}
