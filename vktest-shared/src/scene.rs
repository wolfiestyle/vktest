#[derive(Debug, Clone, Copy, PartialEq)]
pub enum LightType {
    Directional,
    Point,
    Spot { inner_angle: f32, outer_angle: f32 },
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
