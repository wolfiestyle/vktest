use glam::{Mat4, Vec3, Vec4};

pub(super) struct PrimitiveBounds {
    min: Vec3,
    max: Vec3,
}

impl PrimitiveBounds {
    pub(super) fn new(min: Vec3, max: Vec3) -> Option<Self> {
        (min.is_finite() && max.is_finite() && min.cmple(max).all()).then_some(Self { min, max })
    }

    pub(super) fn center(&self) -> Vec3 {
        self.min * 0.5 + self.max * 0.5
    }
}

pub(super) struct Frustum {
    planes: [Vec4; 6],
    roundoff: Vec4,
}

impl Frustum {
    pub(super) fn new(clip_from_local: Mat4) -> Self {
        let x = clip_from_local.row(0);
        let y = clip_from_local.row(1);
        let z = clip_from_local.row(2);
        let w = clip_from_local.row(3);
        Self {
            // Vulkan clip space is -w <= x,y <= w and 0 <= z <= w.
            // The same inequalities apply to reverse depth and infinite projections.
            planes: [w + x, w - x, w + y, w - y, z, w - z],
            // Leave room for rounding near a clip plane. Use the original rows
            // so that cancellation when extracting the planes retains that margin.
            roundoff: (x.abs() + y.abs() + z.abs() + w.abs()) * (8.0 * f32::EPSILON),
        }
    }

    pub(super) fn intersects(&self, bounds: &PrimitiveBounds) -> bool {
        let min = bounds.min.extend(1.0);
        let max = bounds.max.extend(1.0);
        let tolerance = self.roundoff.dot(min.abs().max(max.abs()));
        // A box is outside only if the corner furthest inside a plane is outside it.
        !self.planes.iter().any(|&plane| {
            let corner = Vec4::select(plane.cmpge(Vec4::ZERO), max, min);
            plane.dot(corner) < -tolerance
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Camera, CameraProjection};
    use glam::{Affine3A, Quat};

    #[test]
    fn tests_all_six_planes_and_keeps_touching_boxes() {
        let frustum = Frustum::new(Mat4::IDENTITY);
        for point in [
            Vec3::new(-2.0, 0.0, 0.5),
            Vec3::new(2.0, 0.0, 0.5),
            Vec3::new(0.0, -2.0, 0.5),
            Vec3::new(0.0, 2.0, 0.5),
            Vec3::new(0.0, 0.0, -0.5),
            Vec3::new(0.0, 0.0, 1.5),
        ] {
            assert!(!frustum.intersects(&PrimitiveBounds::new(point, point).unwrap()));
        }
        let touching = PrimitiveBounds::new(Vec3::new(1.0, -0.5, 0.0), Vec3::new(2.0, 0.5, 1.0)).unwrap();
        let surrounding = PrimitiveBounds::new(Vec3::splat(-2.0), Vec3::splat(2.0)).unwrap();
        assert!(frustum.intersects(&touching));
        assert!(frustum.intersects(&surrounding));
    }

    #[test]
    fn handles_forward_and_reverse_depth_with_finite_and_infinite_far_planes() {
        for projection in [
            CameraProjection::Perspective {
                fov: 1.0,
                aspect_ratio: None,
                near: 0.5,
                far: Some(10.0),
            },
            Camera::default().projection,
            CameraProjection::Orthographic {
                half_width: 2.0,
                half_height: 1.0,
                near: 0.5,
                far: 10.0,
            },
        ] {
            let infinite = matches!(projection, CameraProjection::Perspective { far: None, .. });
            let camera = Camera {
                projection,
                ..Camera::default()
            };
            for reverse in [false, true] {
                let frustum = Frustum::new(camera.get_projection(2.0, reverse));
                let visible = |z| {
                    let point = Vec3::new(0.0, 0.0, z);
                    frustum.intersects(&PrimitiveBounds::new(point, point).unwrap())
                };
                assert!(!visible(1.0));
                assert!(!visible(-0.01));
                assert!(visible(-1.0));
                assert_eq!(visible(-100.0), infinite);
            }
        }
    }

    #[test]
    fn tests_local_bounds_with_the_model_transform() {
        let bounds = PrimitiveBounds::new(Vec3::new(1.0, -0.25, -0.25), Vec3::new(2.0, 0.25, 0.25)).unwrap();
        let model = Affine3A::from_scale_rotation_translation(
            Vec3::new(-2.0, 0.5, 1.0),
            Quat::from_rotation_z(std::f32::consts::FRAC_PI_2),
            Vec3::new(0.0, 3.0, 0.5),
        );
        assert!(Frustum::new(Mat4::from(model)).intersects(&bounds));
        let outside = Affine3A::from_translation(3.0 * Vec3::X) * model;
        assert!(!Frustum::new(Mat4::from(outside)).intersects(&bounds));
    }
}
