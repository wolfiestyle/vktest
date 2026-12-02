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
        self.position += Vec3::Y * dist;
    }

    pub fn walk_forward(&mut self, dist: f32, ground: Vec3) {
        self.position += (self.rotation * Vec3::X).cross(ground).normalize() * dist;
    }

    pub fn walk_right(&mut self, dist: f32) {
        self.position += self.rotation * Vec3::X * dist;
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

//FIXME: needs to account for simultaneous opposite movements and order of actions
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CameraController {
    pub speed: f32,
    pub flying: bool,
    pub forward_speed: f32,
    pub right_speed: f32,
    pub up_speed: f32,
    pub mouse_look: bool,
    pub sensitivity: f32,
    pub yaw: f32,
    pub pitch: f32,
    pub roll: f32,
}

impl CameraController {
    pub fn new(camera: &Camera) -> Self {
        let (y, x, z) = camera.rotation.to_euler(EulerRot::YXZ);
        Self {
            speed: 1.0,
            flying: false,
            forward_speed: 0.0,
            right_speed: 0.0,
            up_speed: 0.0,
            mouse_look: false,
            sensitivity: 0.1,
            yaw: y.to_degrees(),
            pitch: x.to_degrees(),
            roll: z.to_degrees(),
        }
    }

    pub fn update_camera(&self, camera: &mut Camera, dt: f32) {
        if self.forward_speed != 0.0 {
            if self.flying {
                camera.fly_forward(self.forward_speed * dt);
            } else {
                camera.walk_forward(self.forward_speed * dt, Vec3::Y);
            }
        }
        if self.right_speed != 0.0 {
            camera.walk_right(self.right_speed * dt);
        }
        if self.up_speed != 0.0 {
            camera.fly_up(self.up_speed * dt);
        }
        camera.set_rotation(self.pitch.to_radians(), self.yaw.to_radians(), self.roll.to_radians());
    }

    #[cfg(feature = "winit")]
    #[rustfmt::skip]
    pub fn update_from_window_event(&mut self, event: &WindowEvent) {
        use winit::event::{ElementState::*, KeyEvent, MouseButton::*};
        use winit::keyboard::{PhysicalKey, KeyCode::*};

        match event {
            WindowEvent::KeyboardInput { event: KeyEvent { state, physical_key: PhysicalKey::Code(keycode), .. }, .. } => match (state, keycode) {
                (Pressed, KeyW) => {
                    self.forward_speed = -self.speed;
                }
                (Pressed, KeyS) => {
                    self.forward_speed = self.speed;
                }
                (Released, KeyW | KeyS) => {
                    self.forward_speed = 0.0;
                }
                (Pressed, KeyA) => {
                    self.right_speed = -self.speed;
                }
                (Pressed, KeyD) => {
                    self.right_speed = self.speed;
                }
                (Released, KeyA | KeyD) => {
                    self.right_speed = 0.0;
                }
                (Pressed, Space) => {
                    self.up_speed = self.speed;
                }
                (Pressed, KeyC) => {
                    self.up_speed = -self.speed;
                }
                (Released, Space | KeyC) => {
                    self.up_speed = 0.0;
                }
                (Released, KeyF) => {
                    self.flying = !self.flying;
                }
                _ => (),
            }
            WindowEvent::MouseInput { state: Pressed, button: Left, .. } => {
                self.mouse_look = true;
            }
            WindowEvent::MouseInput { state: Released, button: Left, .. } => {
                self.mouse_look = false;
            }
            WindowEvent::Focused(false) => {
                self.forward_speed = 0.0;
                self.right_speed = 0.0;
                self.up_speed = 0.0;
                self.mouse_look = false;
            }
            _ => (),
        }
    }

    #[cfg(feature = "winit")]
    pub fn update_from_device_event(&mut self, event: &DeviceEvent) {
        match event {
            &DeviceEvent::MouseMotion { delta: (dx, dy) } if self.mouse_look => {
                let yaw = self.yaw - dx as f32 * self.sensitivity;
                let pitch = self.pitch - dy as f32 * self.sensitivity;
                self.yaw = yaw % 360.0;
                self.pitch = pitch.clamp(-89.0, 89.0);
            }
            _ => (),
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
    fn walking_stays_level_while_flying_follows_the_camera_pitch() {
        let start = Vec3::new(0.0, 3.0, 0.0);
        let mut walking = Camera {
            position: start,
            ..Camera::default()
        };
        walking.set_rotation(30.0_f32.to_radians(), 0.0, 0.0);
        let mut flying = walking;
        let mut controller = CameraController::new(&walking);
        controller.forward_speed = -4.0;

        controller.update_camera(&mut walking, 0.5);
        assert!(walking.position.abs_diff_eq(start + Vec3::new(0.0, 0.0, -2.0), EPSILON));

        controller.flying = true;
        controller.update_camera(&mut flying, 0.5);
        assert!(flying.position.abs_diff_eq(start + Vec3::new(0.0, 1.0, -3.0_f32.sqrt()), EPSILON));
    }

    #[cfg(feature = "winit")]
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

    #[cfg(feature = "winit")]
    #[test]
    fn camera_mouse_look_ends_on_a_consumed_release() {
        use winit::event::DeviceId;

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

    #[cfg(feature = "winit")]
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

    #[cfg(feature = "winit")]
    #[test]
    fn mouse_look_responds_while_held_and_clamps_pitch() {
        use winit::event::{DeviceId, ElementState, MouseButton};

        let mut controller = CameraController::new(&Camera::default());
        controller.sensitivity = 0.5;
        let motion = DeviceEvent::MouseMotion { delta: (-30.0, -20.0) };
        let left_button = |state| WindowEvent::MouseInput {
            device_id: DeviceId::dummy(),
            state,
            button: MouseButton::Left,
        };

        controller.update_from_device_event(&motion);
        assert_eq!((controller.yaw, controller.pitch), (0.0, 0.0));

        controller.update_from_window_event(&left_button(ElementState::Pressed));
        controller.update_from_device_event(&motion);
        assert_eq!((controller.yaw, controller.pitch), (15.0, 10.0));
        controller.update_from_device_event(&DeviceEvent::MouseMotion { delta: (0.0, -400.0) });
        assert_eq!(controller.pitch, 89.0);
        controller.update_from_device_event(&DeviceEvent::MouseMotion { delta: (0.0, 400.0) });
        assert_eq!(controller.pitch, -89.0);

        controller.update_from_window_event(&left_button(ElementState::Released));
        controller.update_from_device_event(&motion);
        assert_eq!((controller.yaw, controller.pitch), (15.0, -89.0));
    }
}
