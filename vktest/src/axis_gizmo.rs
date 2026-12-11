use crate::navigation::Navigation;
use glam::{Quat, Vec3};
use vkengine::Camera;
use vkengine_egui::egui::{self, Align2, Color32, FontId, Pos2, Sense, Stroke, Vec2};

const SIZE: f32 = 112.0;
const MARGIN: f32 = 16.0;
const AXIS_LENGTH: f32 = 37.0;
const END_RADIUS: f32 = 10.0;

#[derive(Clone, Copy)]
struct Axis {
    name: &'static str,
    direction: Vec3,
    color: Color32,
}

const AXES: [Axis; 3] = [
    Axis {
        name: "X",
        direction: Vec3::X,
        color: Color32::from_rgb(246, 101, 111),
    },
    Axis {
        name: "Y",
        direction: Vec3::Y,
        color: Color32::from_rgb(141, 216, 105),
    },
    Axis {
        name: "Z",
        direction: Vec3::Z,
        color: Color32::from_rgb(105, 171, 250),
    },
];

#[derive(Clone, Copy)]
struct Endpoint {
    axis: Axis,
    sign: f32,
    position: Pos2,
    depth: f32,
}

impl Endpoint {
    fn direction(self) -> Vec3 {
        self.axis.direction * self.sign
    }

    fn snap_direction(self, rotation: Quat) -> Vec3 {
        let direction = self.direction();
        if (rotation * Vec3::Z).abs_diff_eq(direction, 1e-5) {
            -direction
        } else {
            direction
        }
    }
}

fn project_axes(rotation: Quat, center: Pos2) -> [Endpoint; 6] {
    let view = rotation.conjugate();
    let mut endpoints = std::array::from_fn(|index| {
        let axis = AXES[index / 2];
        let sign = if index % 2 == 0 { -1.0 } else { 1.0 };
        let direction = view * (axis.direction * sign);
        Endpoint {
            axis,
            sign,
            position: center + Vec2::new(direction.x, -direction.y) * AXIS_LENGTH,
            depth: direction.z,
        }
    });
    endpoints.sort_by(|a, b| a.depth.total_cmp(&b.depth));
    endpoints
}

fn hit_endpoint(endpoints: &[Endpoint; 6], pointer: Pos2) -> Option<usize> {
    endpoints
        .iter()
        .rposition(|endpoint| endpoint.position.distance_sq(pointer) <= END_RADIUS * END_RADIUS)
}

pub(crate) fn show(ctx: &egui::Context, camera: &mut Camera, navigation: &Navigation, open: bool, locked: bool) {
    if !open {
        return;
    }
    egui::Area::new(egui::Id::unique("axis_gizmo"))
        .anchor(Align2::RIGHT_BOTTOM, Vec2::splat(-MARGIN))
        .default_size(Vec2::splat(SIZE))
        .order(egui::Order::Foreground)
        .interactable(!locked)
        .sense(Sense::hover())
        .show(ctx, |ui| {
            let sense = if locked { Sense::hover() } else { Sense::click() };
            let (rect, response) = ui.allocate_exact_size(Vec2::splat(SIZE), sense);
            let center = rect.center();
            let endpoints = project_axes(camera.rotation, center);
            let hovered = response.hover_pos().and_then(|pointer| hit_endpoint(&endpoints, pointer));

            let painter = ui.painter();
            let background = Color32::from_rgba_unmultiplied(23, 26, 32, 128);
            painter.circle(center, SIZE * 0.5 - 1.0, background, Stroke::NONE);
            // Paint each line and its endpoint together, from the far side to the near side.
            for (index, endpoint) in endpoints.iter().enumerate() {
                let color = endpoint.axis.color;
                let positive = endpoint.sign > 0.0;
                let opacity = if positive { 0.9 } else { 0.5 };
                painter.line_segment([center, endpoint.position], Stroke::new(2.0, color.gamma_multiply(opacity)));
                let (fill, text_color) = if positive {
                    (color, Color32::from_gray(20))
                } else {
                    (Color32::from_rgb(27, 32, 40), color)
                };
                let stroke = if !locked && hovered == Some(index) {
                    Stroke::new(2.0, Color32::WHITE)
                } else {
                    Stroke::new(1.25, color)
                };
                painter.circle(endpoint.position, END_RADIUS, fill, stroke);
                let label = if positive {
                    endpoint.axis.name.to_owned()
                } else {
                    format!("−{}", endpoint.axis.name)
                };
                painter.text(
                    endpoint.position,
                    Align2::CENTER_CENTER,
                    label,
                    FontId::proportional(11.0),
                    text_color,
                );
            }

            if locked {
                return;
            }
            if let Some(pointer) = response.interact_pointer_pos()
                && let Some(index) = hit_endpoint(&endpoints, pointer)
            {
                let endpoint = endpoints[index];
                if response.clicked() {
                    navigation.snap_to_axis(camera, endpoint.snap_direction(camera.rotation));
                } else if response.secondary_clicked() {
                    navigation.step_axis(camera, endpoint.axis.direction, endpoint.sign);
                }
            }

            if let Some(index) = hovered {
                ui.ctx().set_cursor_icon(egui::CursorIcon::PointingHand);
                let endpoint = endpoints[index];
                let target = endpoint.snap_direction(camera.rotation);
                let view_sign = if target.dot(endpoint.axis.direction) > 0.0 { "+" } else { "−" };
                let step_sign = if endpoint.sign > 0.0 { "+" } else { "−" };
                egui::Tooltip::for_widget(&response).show(|ui| {
                    ui.label(format!("Click to view from {view_sign}{}", endpoint.axis.name));
                    ui.label(format!("Right-click to step {step_sign}45° around {}", endpoint.axis.name));
                });
            }
        });
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nearer_axis_line_is_painted_over_the_rear_endpoint() {
        let context = egui::Context::default();
        let navigation = Navigation::default();
        let mut camera = Camera {
            rotation: Quat::from_rotation_y(30.0_f32.to_radians()),
            ..Camera::default()
        };
        let screen = egui::Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let center = screen.max - Vec2::splat(MARGIN + SIZE * 0.5);
        let endpoints = project_axes(camera.rotation, center);
        let rear = endpoints.iter().find(|endpoint| endpoint.direction() == Vec3::NEG_Z).unwrap();
        let near = endpoints.iter().find(|endpoint| endpoint.direction() == Vec3::X).unwrap();
        let mut frame = || {
            let mut output = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    ..Default::default()
                },
                |ui| show(ui.ctx(), &mut camera, &navigation, true, false),
            );
            output.textures_delta.clear();
            output.shapes
        };
        frame();
        let shapes = frame();
        let rear_circle = shapes
            .iter()
            .position(|shape| matches!(&shape.shape, egui::Shape::Circle(circle) if circle.center.distance(rear.position) < 0.1))
            .unwrap();
        let near_line = shapes
            .iter()
            .position(|shape| matches!(&shape.shape, egui::Shape::LineSegment { points, .. } if points[1].distance(near.position) < 0.1))
            .unwrap();
        assert!(rear_circle < near_line);
    }

    #[test]
    fn gizmo_flips_the_front_axis_and_follows_gui_visibility() {
        let context = egui::Context::default();
        let mut camera = Camera::default();
        let navigation = Navigation::default();
        let screen = egui::Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let position = screen.max - Vec2::splat(MARGIN + SIZE * 0.5);
        let frame = |camera: &mut Camera, open, locked, events| {
            let mut output = context.run_ui(
                egui::RawInput {
                    screen_rect: Some(screen),
                    events,
                    ..Default::default()
                },
                |ui| show(ui.ctx(), camera, &navigation, open, locked),
            );
            output.textures_delta.clear();
            output.shapes
        };
        let button = |pressed| egui::Event::PointerButton {
            pos: position,
            button: egui::PointerButton::Primary,
            pressed,
            modifiers: egui::Modifiers::NONE,
        };

        frame(&mut camera, true, false, vec![]);
        let shown = frame(&mut camera, true, false, vec![egui::Event::PointerMoved(position)]);
        assert!(!shown.is_empty());
        frame(&mut camera, true, false, vec![button(true)]);
        frame(&mut camera, true, false, vec![button(false)]);
        assert!((camera.rotation * Vec3::Z).abs_diff_eq(Vec3::NEG_Z, 1e-5));

        let hidden = frame(&mut camera, false, false, vec![]);
        assert!(hidden.is_empty());
        let shown_locked = frame(&mut camera, true, true, vec![]);
        assert!(!shown_locked.is_empty());
        frame(&mut camera, true, true, vec![button(true)]);
        frame(&mut camera, true, true, vec![button(false)]);
        assert!((camera.rotation * Vec3::Z).abs_diff_eq(Vec3::NEG_Z, 1e-5));

        frame(&mut camera, true, false, vec![]);
        frame(&mut camera, true, false, vec![button(true)]);
        frame(&mut camera, true, false, vec![button(false)]);
        assert!((camera.rotation * Vec3::Z).abs_diff_eq(Vec3::Z, 1e-5));
    }

    #[test]
    fn right_click_steps_the_picked_axis_in_all_modes() {
        use crate::navigation::CameraMode;

        let screen = egui::Rect::from_min_size(Pos2::ZERO, Vec2::new(800.0, 600.0));
        let center = screen.max - Vec2::splat(MARGIN + SIZE * 0.5);
        for mode in CameraMode::ALL {
            let context = egui::Context::default();
            let mut camera = Camera::default();
            let mut navigation = Navigation::default();
            navigation.switch_mode(&mut camera, mode, None, winit::dpi::PhysicalSize::new(800, 600));
            let frame = |camera: &mut Camera, events| {
                let mut output = context.run_ui(
                    egui::RawInput {
                        screen_rect: Some(screen),
                        events,
                        ..Default::default()
                    },
                    |ui| show(ui.ctx(), camera, &navigation, true, false),
                );
                output.textures_delta.clear();
            };
            let right_click = |camera: &mut Camera, position| {
                frame(camera, vec![egui::Event::PointerMoved(position)]);
                for pressed in [true, false] {
                    frame(
                        camera,
                        vec![egui::Event::PointerButton {
                            pos: position,
                            button: egui::PointerButton::Secondary,
                            pressed,
                            modifiers: egui::Modifiers::NONE,
                        }],
                    );
                }
            };

            frame(&mut camera, vec![]);
            right_click(&mut camera, center + Vec2::new(24.0, 24.0));
            assert_eq!(camera.rotation, Quat::IDENTITY);
            right_click(&mut camera, center + Vec2::new(AXIS_LENGTH, 0.0));
            assert!(
                camera
                    .rotation
                    .abs_diff_eq(Quat::from_rotation_x(std::f32::consts::FRAC_PI_4), 1e-5)
            );
            right_click(&mut camera, center - Vec2::new(AXIS_LENGTH, 0.0));
            assert!(camera.rotation.abs_diff_eq(Quat::IDENTITY, 1e-5));
        }
    }
}
