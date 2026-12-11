use glam::{Affine3A, EulerRot, Mat4, Quat, Vec3, camera::rh::proj::vulkan};
#[cfg(feature = "winit")]
use std::collections::HashSet;
#[cfg(feature = "winit")]
use winit::{
    event::{DeviceEvent, ElementState, KeyEvent, MouseButton, WindowEvent},
    keyboard::{KeyCode, PhysicalKey},
};

#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Camera {
    pub position: Vec3,
    pub rotation: Quat,
    pub projection: CameraProjection,
    /// Fill the viewport while preserving vertical framing.
    pub use_window_aspect_ratio: bool,
}

#[derive(Debug, Clone, Copy, PartialEq)]
pub enum CameraProjection {
    Perspective {
        /// Vertical field of view in radians.
        fov: f32,
        /// Width divided by height. `None` uses the viewport aspect ratio.
        aspect_ratio: Option<f32>,
        near: f32,
        far: Option<f32>,
    },
    Orthographic {
        half_width: f32,
        half_height: f32,
        near: f32,
        far: f32,
    },
}

impl CameraProjection {
    /// The projection's fixed width-to-height ratio, when it defines one.
    pub fn aspect_ratio(self) -> Option<f32> {
        match self {
            Self::Perspective { aspect_ratio, .. } => aspect_ratio,
            Self::Orthographic {
                half_width, half_height, ..
            } => Some((half_width / half_height).abs()),
        }
    }
}

impl Camera {
    pub(crate) fn fixed_aspect_ratio(&self) -> Option<f32> {
        if self.use_window_aspect_ratio {
            None
        } else {
            self.projection.aspect_ratio()
        }
    }

    pub fn look_at(&mut self, center: Vec3) {
        let dir = center - self.position;
        if let Some(dir) = dir.try_normalize() {
            let pitch = (dir.y).asin();
            let yaw = (-dir.x).atan2(-dir.z);
            self.rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, 0.0);
        }
    }

    pub fn fly_forward(&mut self, dist: f32) {
        self.position += self.rotation * Vec3::Z * dist;
    }

    pub fn fly_up(&mut self, dist: f32) {
        self.position += self.rotation * Vec3::Y * dist;
    }

    pub fn set_rotation(&mut self, pitch: f32, yaw: f32, roll: f32) {
        self.rotation = Quat::from_euler(EulerRot::YXZ, yaw, pitch, roll);
    }

    pub fn set_transform(&mut self, affine: Affine3A) {
        let (_, rotation, translation) = affine.to_scale_rotation_translation();
        self.position = translation;
        self.rotation = rotation;
    }

    pub(crate) fn get_view_transform(&self) -> Affine3A {
        Affine3A::from_quat(self.rotation.conjugate()) * Affine3A::from_translation(-self.position)
    }

    pub(crate) fn get_view_rotation(&self) -> Affine3A {
        Affine3A::from_quat(self.rotation.conjugate())
    }

    pub(crate) fn skybox_viewproj_inverse(&self, scene_projection: Mat4, viewport_aspect: f32, reverse_depth: bool) -> Mat4 {
        let projection = match self.projection {
            CameraProjection::Perspective { .. } => scene_projection,
            // The sky is a backdrop. Give it a perspective view even when the
            // scene geometry uses parallel projection.
            CameraProjection::Orthographic { .. } => Self::default().get_projection(viewport_aspect, reverse_depth),
        };
        (projection * self.get_view_rotation()).inverse()
    }

    pub(crate) fn get_projection(&self, aspect: f32, reverse_depth: bool) -> Mat4 {
        match self.projection {
            CameraProjection::Perspective { fov, near, far, .. } => {
                let aspect = self.fixed_aspect_ratio().unwrap_or(aspect);
                match (far, reverse_depth) {
                    (Some(far), false) => vulkan::perspective(fov, aspect, near, far),
                    (Some(far), true) => vulkan::perspective(fov, aspect, far, near),
                    (None, false) => vulkan::perspective_infinite(fov, aspect, near),
                    (None, true) => vulkan::perspective_infinite_reverse(fov, aspect, near),
                }
            }
            CameraProjection::Orthographic {
                half_width,
                half_height,
                near,
                far,
            } => {
                let half_width = if self.use_window_aspect_ratio {
                    (half_height.abs() * aspect).copysign(half_width)
                } else {
                    half_width
                };
                let (near, far) = if reverse_depth { (far, near) } else { (near, far) };
                vulkan::orthographic(-half_width, half_width, -half_height, half_height, near, far)
            }
        }
    }
}

impl Default for Camera {
    #[inline]
    fn default() -> Self {
        Self {
            position: Vec3::ZERO,
            rotation: Quat::IDENTITY,
            projection: CameraProjection::Perspective {
                fov: 60.0_f32.to_radians(),
                aspect_ratio: None,
                near: 0.05,
                far: None,
            },
            use_window_aspect_ratio: false,
        }
    }
}

/// Controls a camera using its local axes for rotation and translation.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraController {
    pub speed: f32,
    pub forward_speed: f32,
    pub right_speed: f32,
    pub up_speed: f32,
    pub mouse_look: bool,
    /// Degrees of rotation per unit of mouse motion.
    pub sensitivity: f32,
    /// Degrees of roll per second while a roll key is held.
    pub roll_speed: f32,
    roll_direction: f32,
    pending_rotation: Quat,
}

impl Default for CameraController {
    fn default() -> Self {
        Self {
            speed: 1.0,
            forward_speed: 0.0,
            right_speed: 0.0,
            up_speed: 0.0,
            mouse_look: false,
            sensitivity: 0.1,
            roll_speed: 90.0,
            roll_direction: 0.0,
            pending_rotation: Quat::IDENTITY,
        }
    }
}

impl CameraController {
    /// Queue a relative roll in degrees around the camera's local Z axis.
    pub fn roll_by(&mut self, degrees: f32) {
        self.pending_rotation *= Quat::from_rotation_z(degrees.to_radians());
    }

    /// Queue a one-time roll that aligns the view with the horizon when it is defined.
    pub fn reset_roll(&mut self, camera: &Camera) {
        let rotation = camera.rotation * self.pending_rotation;
        let up = rotation.conjugate() * Vec3::Y;
        // World up projects to a point when the camera looks straight up or down.
        if up.truncate().length_squared() > 1e-8 {
            let correction = (-up.x).atan2(up.y);
            self.pending_rotation *= Quat::from_rotation_z(correction);
        }
    }

    pub fn update_camera(&mut self, camera: &mut Camera, dt: f32) {
        self.roll_by(self.roll_direction * self.roll_speed * dt);
        let rotation = std::mem::replace(&mut self.pending_rotation, Quat::IDENTITY);
        if rotation != Quat::IDENTITY {
            camera.rotation = (camera.rotation * rotation).normalize();
        }
        let velocity = Vec3::new(self.right_speed, self.up_speed, self.forward_speed);
        camera.position += camera.rotation * (velocity * dt);
    }

    #[cfg(feature = "winit")]
    pub fn update_from_device_event(&mut self, event: &DeviceEvent) {
        if let &DeviceEvent::MouseMotion { delta: (dx, dy) } = event
            && self.mouse_look
        {
            let pitch = (-dy as f32 * self.sensitivity).to_radians();
            let yaw = (-dx as f32 * self.sensitivity).to_radians();
            // Compose in input order, with each turn relative to the preceding one.
            self.pending_rotation *= Quat::from_scaled_axis(Vec3::new(pitch, yaw, 0.0));
        }
    }
}

/// Routes winit events to a camera controller while respecting UI input capture.
#[cfg(feature = "winit")]
#[derive(Debug, Default)]
pub struct CameraInput {
    held_keys: HashSet<KeyCode>,
}

#[cfg(feature = "winit")]
impl CameraInput {
    /// Set movement speed and refresh the velocities of currently held controls.
    pub fn set_speed(&self, controller: &mut CameraController, speed: f32) {
        controller.speed = speed;
        self.update_key_controls(controller);
    }

    /// Forward unconsumed presses and the releases needed to clear camera input.
    /// Pass every window event here, including events consumed by the UI.
    pub fn handle_window_event(&mut self, controller: &mut CameraController, event: &WindowEvent, consumed: bool) {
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
                self.handle_key(controller, *key, *state, *repeat, consumed);
            }
            WindowEvent::MouseInput {
                state,
                button: MouseButton::Left,
                ..
            } if !consumed || *state == ElementState::Released => {
                controller.mouse_look = *state == ElementState::Pressed;
            }
            WindowEvent::Focused(false) => {
                self.held_keys.clear();
                self.update_key_controls(controller);
                controller.mouse_look = false;
                controller.pending_rotation = Quat::IDENTITY;
            }
            _ => (),
        }
    }

    fn update_key_controls(&self, controller: &mut CameraController) {
        use KeyCode::*;

        let held = |key| f32::from(u8::from(self.held_keys.contains(&key)));
        let axis = |positive, negative| held(positive) - held(negative);
        controller.forward_speed = axis(KeyS, KeyW) * controller.speed;
        controller.right_speed = axis(KeyD, KeyA) * controller.speed;
        controller.up_speed = axis(Space, KeyC) * controller.speed;
        controller.roll_direction = axis(KeyQ, KeyE);
    }

    fn handle_key(&mut self, controller: &mut CameraController, key: KeyCode, state: ElementState, repeat: bool, consumed: bool) {
        let changed = match state {
            ElementState::Pressed => !consumed && !repeat && self.held_keys.insert(key),
            // egui can take keyboard focus while a camera key is held.
            ElementState::Released => self.held_keys.remove(&key),
        };
        if changed {
            self.update_key_controls(controller);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    const EPSILON: f32 = 1e-5;

    fn assert_depth(projection: Mat4, distance: f32, expected: f32) {
        let depth = projection.project_point3(Vec3::NEG_Z * distance).z;
        assert!(
            (depth - expected).abs() < EPSILON,
            "depth at distance {distance}: expected {expected}, got {depth}"
        );
    }

    #[test]
    fn view_transform_places_the_eye_at_the_origin_and_target_in_front() {
        let mut camera = Camera {
            position: Vec3::new(3.0, -2.0, 5.0),
            ..Camera::default()
        };
        let offset = Vec3::new(2.0, 3.0, -4.0);
        let target = camera.position + offset;
        camera.look_at(target);

        let view = camera.get_view_transform();
        assert!(view.transform_point3(camera.position).abs_diff_eq(Vec3::ZERO, EPSILON));
        assert!(view.transform_point3(target).abs_diff_eq(Vec3::NEG_Z * offset.length(), EPSILON));
    }

    #[test]
    fn finite_projection_maps_near_and_far_to_zero_and_one() {
        let camera = Camera {
            projection: CameraProjection::Perspective {
                fov: 1.0,
                aspect_ratio: None,
                near: 0.5,
                far: Some(64.0),
            },
            ..Camera::default()
        };
        let projection = camera.get_projection(1.5, false);
        let reverse = camera.get_projection(1.5, true);

        assert_depth(projection, 0.5, 0.0);
        assert_depth(projection, 64.0, 1.0);
        assert_depth(reverse, 0.5, 1.0);
        assert_depth(reverse, 64.0, 0.0);
        assert!(reverse.project_point3(Vec3::NEG_Z * 128.0).z < 0.0);
    }

    #[test]
    fn infinite_projections_map_depth_in_opposite_directions() {
        let camera = Camera {
            projection: CameraProjection::Perspective {
                fov: 1.0,
                aspect_ratio: None,
                near: 0.5,
                far: None,
            },
            ..Camera::default()
        };
        let forward = camera.get_projection(1.5, false);
        let reverse = camera.get_projection(1.5, true);

        assert_depth(forward, 0.5, 0.0);
        assert_depth(forward, 8.0, 0.9375);
        assert_depth(reverse, 0.5, 1.0);
        assert_depth(reverse, 8.0, 0.0625);
    }

    #[test]
    fn camera_projections_map_view_space_up_to_negative_ndc_y() {
        let mut camera = Camera::default();
        let above_center = Vec3::new(0.0, 1.0, -4.0);
        let infinite = camera.get_projection(1.5, false);
        let reverse = camera.get_projection(1.5, true);
        camera.projection = CameraProjection::Perspective {
            fov: 1.0,
            aspect_ratio: None,
            near: 0.5,
            far: Some(64.0),
        };
        let finite = camera.get_projection(1.5, false);

        for projection in [infinite, reverse, finite] {
            assert!(projection.project_point3(above_center).y < 0.0);
        }
    }

    #[test]
    fn orthographic_projection_preserves_size_and_clipping_planes() {
        let camera = Camera {
            projection: CameraProjection::Orthographic {
                half_width: 2.0,
                half_height: 1.0,
                near: 0.0,
                far: 10.0,
            },
            ..Camera::default()
        };
        for (reverse, near_depth, far_depth) in [(false, 0.0, 1.0), (true, 1.0, 0.0)] {
            let projection = camera.get_projection(1.5, reverse);
            assert_depth(projection, 0.0, near_depth);
            assert_depth(projection, 10.0, far_depth);
            for distance in [1.0, 9.0] {
                let projected = projection.project_point3(Vec3::new(2.0, 1.0, -distance));
                assert!((projected.x - 1.0).abs() < EPSILON);
                assert!((projected.y + 1.0).abs() < EPSILON);
            }
        }
    }

    #[test]
    fn window_aspect_override_preserves_vertical_framing_and_restores_fixed_projection() {
        for projection in [
            CameraProjection::Perspective {
                fov: 1.0,
                aspect_ratio: Some(1.0),
                near: 0.1,
                far: None,
            },
            CameraProjection::Orthographic {
                half_width: 1.0,
                half_height: 1.0,
                near: 0.0,
                far: 10.0,
            },
        ] {
            let mut camera = Camera {
                projection,
                ..Camera::default()
            };
            let fixed = camera.get_projection(2.0, true);
            assert_eq!(camera.fixed_aspect_ratio(), Some(1.0));

            camera.use_window_aspect_ratio = true;
            let full = camera.get_projection(2.0, true);
            assert_eq!(camera.fixed_aspect_ratio(), None);
            assert_eq!(full.x_axis.x, fixed.x_axis.x / 2.0);
            assert_eq!(full.y_axis, fixed.y_axis);
            assert_eq!(full.z_axis, fixed.z_axis);
            assert_eq!(full.w_axis, fixed.w_axis);

            camera.use_window_aspect_ratio = false;
            assert_eq!(camera.get_projection(2.0, true), fixed);
        }
    }

    #[test]
    fn orthographic_camera_skybox_rays_vary_across_the_viewport() {
        let camera = Camera {
            position: Vec3::new(3.0, 2.0, 1.0),
            rotation: Quat::from_rotation_y(0.5),
            projection: CameraProjection::Orthographic {
                half_width: 2.0,
                half_height: 1.0,
                near: 0.0,
                far: 10.0,
            },
            ..Camera::default()
        };
        for (reverse, far_depth) in [(false, 1.0), (true, 0.0)] {
            let inverse = camera.skybox_viewproj_inverse(camera.get_projection(2.0, reverse), 2.0, reverse);
            // Match the skybox vertex shader, which uses the xyz components as a direction.
            let ray = |x| (inverse * glam::Vec4::new(x, 0.0, far_depth, 1.0)).truncate().normalize();
            assert!(ray(0.0).abs_diff_eq(camera.rotation * Vec3::NEG_Z, EPSILON));
            assert!(ray(-1.0).dot(ray(1.0)) < 0.5);
        }
    }

    #[test]
    fn translation_uses_all_three_local_axes() {
        let mut camera = Camera {
            rotation: Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            ..Camera::default()
        };
        let mut controller = CameraController::default();
        controller.forward_speed = -4.0;
        controller.right_speed = 6.0;
        controller.up_speed = 8.0;
        controller.update_camera(&mut camera, 0.5);
        assert!(camera.position.abs_diff_eq(Vec3::new(-4.0, 3.0, -2.0), EPSILON));

        camera.rotation = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        controller.update_camera(&mut camera, 0.5);
        assert!(camera.position.abs_diff_eq(Vec3::new(-1.0, 5.0, 2.0), EPSILON));
    }

    #[test]
    fn relative_roll_applies_once_to_the_current_pose() {
        let initial = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);
        let mut camera = Camera {
            rotation: initial,
            ..Camera::default()
        };
        let mut controller = CameraController::default();
        controller.roll_by(90.0);
        controller.update_camera(&mut camera, 0.0);
        assert!((camera.rotation * Vec3::NEG_Z).abs_diff_eq(Vec3::Y, EPSILON));
        assert!((camera.rotation * Vec3::Y).abs_diff_eq(Vec3::NEG_X, EPSILON));

        let rolled = camera.rotation;
        controller.update_camera(&mut camera, 1.0);
        assert_eq!(camera.rotation, rolled);
    }

    #[test]
    fn reset_roll_levels_the_view_without_changing_its_direction() {
        let level = Quat::from_rotation_y(0.6) * Quat::from_rotation_x(-0.4);
        let mut camera = Camera {
            position: Vec3::new(1.0, 2.0, 3.0),
            rotation: level * Quat::from_rotation_z(2.0),
            ..Camera::default()
        };
        let mut controller = CameraController::default();
        let before = camera;
        controller.roll_by(15.0);
        controller.reset_roll(&camera);
        controller.update_camera(&mut camera, 1.0);
        assert!(camera.rotation.abs_diff_eq(level, EPSILON));
        assert_eq!(camera.position, before.position);
        assert!((camera.rotation * Vec3::NEG_Z).abs_diff_eq(before.rotation * Vec3::NEG_Z, EPSILON));
    }

    #[test]
    fn reset_roll_leaves_vertical_views_alone() {
        for pitch in [std::f32::consts::FRAC_PI_2, -std::f32::consts::FRAC_PI_2] {
            let mut camera = Camera {
                rotation: Quat::from_rotation_x(pitch) * Quat::from_rotation_z(1.0),
                ..Camera::default()
            };
            let mut controller = CameraController::default();
            let before = camera.rotation;
            controller.reset_roll(&camera);
            controller.update_camera(&mut camera, 0.0);
            assert_eq!(camera.rotation, before);
        }
    }

    #[cfg(feature = "winit")]
    #[test]
    fn camera_respects_key_capture_and_opposing_controls() {
        use ElementState::{Pressed, Released};
        use KeyCode::{KeyE, KeyQ, KeyS, KeyW};

        let mut input = CameraInput::default();
        let mut controller = CameraController::default();
        input.handle_key(&mut controller, KeyW, Pressed, false, true);
        input.handle_key(&mut controller, KeyW, Pressed, true, false);
        assert_eq!(controller.forward_speed, 0.0);

        input.handle_key(&mut controller, KeyW, Pressed, false, false);
        assert_eq!(controller.forward_speed, -controller.speed);
        input.handle_key(&mut controller, KeyS, Pressed, false, false);
        assert_eq!(controller.forward_speed, 0.0);
        input.handle_key(&mut controller, KeyW, Released, false, true);
        assert_eq!(controller.forward_speed, controller.speed);

        input.set_speed(&mut controller, 3.0);
        assert_eq!(controller.forward_speed, 3.0);

        let mut camera = Camera::default();
        input.handle_key(&mut controller, KeyQ, Pressed, false, false);
        input.handle_key(&mut controller, KeyE, Pressed, false, false);
        controller.update_camera(&mut camera, 0.5);
        assert_eq!(camera.rotation, Quat::IDENTITY);
        input.handle_key(&mut controller, KeyE, Released, false, true);
        controller.update_camera(&mut camera, 0.5);
        let expected = Quat::from_rotation_z(45.0_f32.to_radians());
        assert!(camera.rotation.abs_diff_eq(expected, EPSILON));
    }

    #[cfg(feature = "winit")]
    #[test]
    fn mouse_look_uses_only_an_accepted_drag_and_composes_motion_in_order() {
        use winit::event::DeviceId;

        let mut input = CameraInput::default();
        let mut controller = CameraController::default();
        controller.sensitivity = 1.0;
        let mut camera = Camera::default();
        let button = |state| WindowEvent::MouseInput {
            device_id: DeviceId::dummy(),
            state,
            button: MouseButton::Left,
        };
        let pitch = DeviceEvent::MouseMotion { delta: (0.0, -90.0) };
        let yaw = DeviceEvent::MouseMotion { delta: (-30.0, 0.0) };

        input.handle_window_event(&mut controller, &button(ElementState::Pressed), true);
        controller.update_from_device_event(&pitch);
        controller.update_camera(&mut camera, 0.0);
        assert_eq!(camera.rotation, Quat::IDENTITY);

        input.handle_window_event(&mut controller, &button(ElementState::Pressed), false);
        controller.update_from_device_event(&pitch);
        controller.update_from_device_event(&yaw);
        input.handle_window_event(&mut controller, &button(ElementState::Released), true);
        controller.update_from_device_event(&pitch);
        controller.update_camera(&mut camera, 0.0);
        let expected = Quat::from_rotation_x(90.0_f32.to_radians()) * Quat::from_rotation_y(30.0_f32.to_radians());
        assert!(camera.rotation.abs_diff_eq(expected, EPSILON));
    }

    #[cfg(feature = "winit")]
    #[test]
    fn focus_loss_clears_movement_roll_and_pending_mouse_input() {
        let mut input = CameraInput::default();
        let mut controller = CameraController::default();
        let mut camera = Camera::default();
        for key in [KeyCode::KeyW, KeyCode::KeyD, KeyCode::Space, KeyCode::KeyQ] {
            input.handle_key(&mut controller, key, ElementState::Pressed, false, false);
        }
        controller.mouse_look = true;
        controller.update_from_device_event(&DeviceEvent::MouseMotion { delta: (-20.0, 10.0) });

        input.handle_window_event(&mut controller, &WindowEvent::Focused(false), true);
        controller.update_camera(&mut camera, 1.0);

        assert_eq!(camera, Camera::default());
        assert!(!controller.mouse_look);
        assert!(input.held_keys.is_empty());
    }

    #[cfg(feature = "winit")]
    #[test]
    fn steady_mouse_input_completes_full_loops_through_both_poles() {
        for (bank, local_axis, delta) in [
            (180.0_f32, Vec3::X, (0.0, -5.0)),
            (90.0, Vec3::Y, (-5.0, 0.0)),
            (90.0, Vec3::Y, (5.0, 0.0)),
        ] {
            let initial = Quat::from_rotation_z(bank.to_radians());
            let mut camera = Camera {
                rotation: initial,
                ..Camera::default()
            };
            let mut controller = CameraController::default();
            controller.mouse_look = true;
            controller.sensitivity = 1.0;
            let world_axis = initial * local_axis;
            let step = (-(delta.0 + delta.1) as f32).to_radians();

            for count in 1..=72 {
                controller.update_from_device_event(&DeviceEvent::MouseMotion { delta });
                controller.update_camera(&mut camera, 0.0);
                let expected = initial * Quat::from_axis_angle(local_axis, step * count as f32);
                assert!((camera.rotation * local_axis).abs_diff_eq(world_axis, EPSILON));
                assert!((camera.rotation * Vec3::NEG_Z).abs_diff_eq(expected * Vec3::NEG_Z, EPSILON));
                assert!(camera.rotation.is_normalized());
            }
            assert!((camera.rotation * Vec3::Y).abs_diff_eq(initial * Vec3::Y, EPSILON));
        }
    }
}
