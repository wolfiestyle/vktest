use bytemuck::{Pod, Zeroable};
use glam::{Mat3, Vec3};

/// Display transform applied to exposed scene radiance.
#[repr(u32)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ToneMapper {
    Reinhard = 0,
    #[default]
    KhronosPbrNeutral = 1,
    UnityNeutral = 2,
    AcesHill = 3,
}

// Match TONEMAP_EXTENDED_LINEAR in tonemap.inc.glsl. This mode is selected by the output, not the tone mapper preference.
const EXTENDED_LINEAR_MODE: u32 = 4;

pub const EXPOSURE_EV_RANGE: std::ops::RangeInclusive<f32> = -8.0..=8.0;

#[repr(C)]
#[derive(Debug, Clone, Copy, Pod, Zeroable)]
pub(crate) struct ToneMapParams {
    pub(crate) mode: u32,
    pub(crate) gain: f32,
}

impl ToneMapParams {
    pub(crate) fn new(mode: ToneMapper, exposure_ev: f32) -> Self {
        Self {
            mode: mode as u32,
            gain: exposure_ev.exp2(),
        }
    }

    pub(crate) fn extended_linear(self) -> Self {
        Self {
            mode: EXTENDED_LINEAR_MODE,
            ..self
        }
    }

    pub(crate) fn inverse(self, color: Vec3) -> Vec3 {
        let color = color.clamp(Vec3::ZERO, Vec3::ONE);
        let radiance = match self.mode {
            EXTENDED_LINEAR_MODE => color,
            mode if mode == ToneMapper::KhronosPbrNeutral as u32 => inverse_neutral(color, self.gain),
            mode if mode == ToneMapper::UnityNeutral as u32 => inverse_unity_neutral(color),
            mode if mode == ToneMapper::AcesHill as u32 => inverse_aces_hill(color, self.gain),
            _ => {
                let complement = Vec3::ONE - color;
                let discriminant = (complement * complement + color * (4.0 / 9.0)).to_array();
                2.0 * color / (complement + Vec3::from_array(discriminant.map(f32::sqrt)))
            }
        };
        (radiance / self.gain).clamp(Vec3::ZERO, Vec3::splat(FP16_MAX))
    }
}

impl Default for ToneMapParams {
    fn default() -> Self {
        // Keep the original curve for callers that use VulkanEngine directly.
        Self::new(ToneMapper::Reinhard, 0.0)
    }
}

const FP16_MAX: f32 = 65_504.0;
const NEUTRAL_START: f32 = 0.76;
const NEUTRAL_WIDTH: f32 = 1.0 - NEUTRAL_START;
const NEUTRAL_DESATURATION: f32 = 0.15;
const NEUTRAL_OFFSET: f32 = 0.04;

// Keep this in sync with inverseTonemapNeutral in tonemap.inc.glsl.
// Khronos analytical inverse: https://github.com/KhronosGroup/ToneMapping/tree/main/PBR_Neutral
fn inverse_neutral(mut color: Vec3, gain: f32) -> Vec3 {
    let peak = color.max_element();
    if peak > NEUTRAL_START {
        let width_sq = NEUTRAL_WIDTH * NEUTRAL_WIDTH;
        let max_peak = (FP16_MAX * gain).min(FP16_MAX) - NEUTRAL_OFFSET;
        let min_complement = width_sq / (max_peak + NEUTRAL_WIDTH - NEUTRAL_START);
        let mut excess = width_sq / (1.0 - peak).max(min_complement) - NEUTRAL_WIDTH;
        let mut peak_drop = excess * excess / (excess + NEUTRAL_WIDTH);
        let saturation = (peak - color.min_element()) / peak;

        if saturation * (1.0 + NEUTRAL_DESATURATION * peak_drop) > 1.0 {
            // Lower the peak of unreachable colors while preserving hue and saturation.
            let limit = (1.0 - saturation) / (saturation * NEUTRAL_DESATURATION);
            excess = 0.5 * (limit + (limit * (limit + 4.0 * NEUTRAL_WIDTH)).sqrt());
            peak_drop = limit;
        }

        let undo_desaturation = 1.0 + NEUTRAL_DESATURATION * peak_drop;
        color = (Vec3::ONE - (Vec3::splat(peak) - color) * (undo_desaturation / peak)).max(Vec3::ZERO) * (NEUTRAL_START + excess);
    }

    let darkest = color.min_element();
    let offset = if darkest < NEUTRAL_OFFSET {
        (4.0 * NEUTRAL_OFFSET * darkest).sqrt() - darkest
    } else {
        NEUTRAL_OFFSET
    };
    color + Vec3::splat(offset)
}

// Quadratic, linear, and constant coefficients, in that order.
// Keep both fitted curves in sync with tonemap.inc.glsl.
const UNITY_WHITE_LEVEL: f32 = 5.3;
const UNITY_NUMERATOR: Vec3 = Vec3::new(0.2 * (1.0 - 0.02 / 0.3), 0.29 * (0.24 - 0.02 / 0.3), 0.0);
const UNITY_DENOMINATOR: Vec3 = Vec3::new(0.2, 0.29, 0.272 * 0.3);
const ACES_NUMERATOR: Vec3 = Vec3::new(1.0, 0.0245786, -0.000090537);
const ACES_DENOMINATOR: Vec3 = Vec3::new(0.983729, 0.432951, 0.238081);

#[rustfmt::skip]
const ACES_INPUT: Mat3 = Mat3::from_cols_array(&[
    0.59719, 0.07600, 0.02840,
    0.35458, 0.90834, 0.13383,
    0.04823, 0.01566, 0.83777,
]);
#[rustfmt::skip]
const ACES_OUTPUT: Mat3 = Mat3::from_cols_array(&[
     1.60475, -0.10208, -0.00327,
    -0.53108,  1.10813, -0.07276,
    -0.07367, -0.00605,  1.07602,
]);

fn fitted_curve(x: f32, numerator: Vec3, denominator: Vec3) -> f32 {
    (x * (x * numerator.x + numerator.y) + numerator.z) / (x * (x * denominator.x + denominator.y) + denominator.z)
}

fn inverse_fitted_curve(color: Vec3, numerator: Vec3, denominator: Vec3) -> Vec3 {
    // Rearrange f(x) = color into a*x² + b*x - c = 0 and take the nonnegative root.
    Vec3::from_array(color.to_array().map(|value| {
        let a = numerator.x - value * denominator.x;
        let b = numerator.y - value * denominator.y;
        let c = value * denominator.z - numerator.z;
        let root = (b * b + 4.0 * a * c).sqrt();
        if b >= 0.0 { 2.0 * c / (root + b) } else { (root - b) / (2.0 * a) }
    }))
}

fn inverse_unity_neutral(color: Vec3) -> Vec3 {
    let white_scale = 1.0 / fitted_curve(UNITY_WHITE_LEVEL, UNITY_NUMERATOR, UNITY_DENOMINATOR);
    inverse_fitted_curve(color / white_scale, UNITY_NUMERATOR, UNITY_DENOMINATOR) / white_scale
}

fn inverse_aces_hill(color: Vec3, gain: f32) -> Vec3 {
    if color == Vec3::ZERO {
        return Vec3::ZERO;
    }
    // Clipped display colors can land outside the range of the fit after undoing the output matrix.
    // Limit the fit before solving and project negative scene-space channels onto the gamut boundary.
    let upper = fitted_curve(FP16_MAX * gain.min(1.0), ACES_NUMERATOR, ACES_DENOMINATOR);
    let lower = fitted_curve(0.0, ACES_NUMERATOR, ACES_DENOMINATOR);
    let fitted = (ACES_OUTPUT.inverse() * color).clamp(Vec3::splat(lower), Vec3::splat(upper));
    (ACES_INPUT.inverse() * inverse_fitted_curve(fitted, ACES_NUMERATOR, ACES_DENOMINATOR)).max(Vec3::ZERO)
}

#[cfg(test)]
mod tests {
    use super::*;

    // Khronos forward equations, evaluated independently of the inverse.
    fn neutral(mut color: Vec3) -> Vec3 {
        let darkest = color.min_element();
        let offset = if darkest < 0.08 { darkest - 6.25 * darkest * darkest } else { 0.04 };
        color -= Vec3::splat(offset);
        let peak = color.max_element();
        if peak <= 0.76 {
            return color;
        }
        let mapped_peak = 1.0 - 0.24_f32.powi(2) / (peak - 0.52);
        let retain_saturation = 1.0 / (1.0 + 0.15 * (peak - mapped_peak));
        Vec3::splat(mapped_peak).lerp(color * (mapped_peak / peak), retain_saturation)
    }

    #[test]
    fn inverse_compensates_exposure_for_authored_colors() {
        for ev in [-8.0, 0.0, 8.0] {
            let reinhard = ToneMapParams::new(ToneMapper::Reinhard, ev);
            for color in [0.0, 0.02, 0.18, 0.5, 1.0] {
                let hdr = reinhard.inverse(Vec3::splat(color)).x * reinhard.gain;
                let output = hdr * (hdr / 9.0 + 1.0) / (1.0 + hdr);
                assert!((output - color).abs() < 1.0e-6);
            }

            let pbr_neutral = ToneMapParams::new(ToneMapper::KhronosPbrNeutral, ev);
            for radiance in [
                Vec3::ZERO,
                Vec3::new(0.0001, 0.02, 0.2),
                Vec3::new(0.8, 0.4, 0.2),
                Vec3::new(2.0, 0.1, 0.8),
            ] {
                let color = neutral(radiance);
                let restored = neutral(pbr_neutral.inverse(color) * pbr_neutral.gain);
                assert!(restored.abs_diff_eq(color, 1.0e-6), "{restored:?} != {color:?}");
            }
        }
    }

    fn unity_neutral_reference(exposed: Vec3) -> Vec3 {
        let curve = |x: f32| ((x * (0.2 * x + 0.24 * 0.29) + 0.272 * 0.02) / (x * (0.2 * x + 0.29) + 0.272 * 0.3)) - 0.02 / 0.3;
        let white_scale = 1.0 / curve(5.3);
        Vec3::from_array(exposed.to_array().map(|x| curve(x * white_scale) * white_scale)).clamp(Vec3::ZERO, Vec3::ONE)
    }

    fn aces_hill_reference(exposed: Vec3) -> Vec3 {
        let rgb = ACES_INPUT * exposed;
        let fitted = (rgb * (rgb + 0.0245786) - 0.000090537) / (rgb * (0.983729 * rgb + 0.4329510) + 0.238081);
        (ACES_OUTPUT * fitted).clamp(Vec3::ZERO, Vec3::ONE)
    }

    #[test]
    fn fitted_inverses_preserve_reachable_colors_across_exposure() {
        let reference: [(ToneMapper, fn(Vec3) -> Vec3); 2] = [
            (ToneMapper::UnityNeutral, unity_neutral_reference),
            (ToneMapper::AcesHill, aces_hill_reference),
        ];
        for (mode, forward) in reference {
            for ev in [-8.0, 0.0, 8.0] {
                let params = ToneMapParams::new(mode, ev);
                for color in [
                    Vec3::ZERO,
                    Vec3::splat(0.001),
                    Vec3::new(0.01, 0.05, 0.2),
                    forward(Vec3::new(1.3, 0.2, 0.055)),
                    Vec3::splat(0.18),
                    Vec3::ONE,
                ] {
                    let hdr = params.inverse(color);
                    let restored = forward(hdr * params.gain);
                    assert!(restored.abs_diff_eq(color, 2.0e-6), "{mode:?}, {ev} EV: {restored:?} != {color:?}");

                    #[cfg(feature = "scene")]
                    {
                        let stored = Vec3::from_array(hdr.to_array().map(|v| half::f16::from_f32(v).to_f32()));
                        let restored = forward(stored * params.gain);
                        assert!(
                            restored.abs_diff_eq(color, 0.001),
                            "{mode:?}, {ev} EV (FP16): {restored:?} != {color:?}"
                        );
                    }
                }
            }
        }
    }

    #[test]
    fn aces_hill_inverse_stays_finite_for_display_saturation() {
        for ev in [-8.0, 0.0, 8.0] {
            let params = ToneMapParams::new(ToneMapper::AcesHill, ev);
            for color in [
                Vec3::X,
                Vec3::Y,
                Vec3::Z,
                Vec3::ONE - Vec3::X,
                Vec3::ONE - Vec3::Y,
                Vec3::ONE - Vec3::Z,
            ] {
                let hdr = params.inverse(color);
                assert!(hdr.is_finite() && hdr.min_element() >= 0.0 && hdr.max_element() <= FP16_MAX);
            }
        }
    }

    #[test]
    fn extended_linear_inverse_only_compensates_exposure_for_authored_colors() {
        let color = Vec3::new(0.18, 0.5, 1.0);
        for ev in [-8.0, 0.0, 8.0] {
            let params = ToneMapParams::new(ToneMapper::KhronosPbrNeutral, ev).extended_linear();
            assert_eq!(params.inverse(color) * params.gain, color);
        }
    }

    #[test]
    fn neutral_inverse_keeps_unreachable_colors_finite() {
        for ev in [-8.0, 0.0, 8.0] {
            let params = ToneMapParams::new(ToneMapper::KhronosPbrNeutral, ev);
            let white = params.inverse(Vec3::ONE);
            assert!(white.max_element() <= FP16_MAX);
            assert!(neutral(white * params.gain).abs_diff_eq(Vec3::ONE, 0.00025));

            let red = params.inverse(Vec3::X);
            assert!(neutral(red * params.gain).abs_diff_eq(Vec3::X * 0.76, 1.0e-6));
        }
    }
}
