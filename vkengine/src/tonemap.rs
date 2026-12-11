use bytemuck::{Pod, Zeroable};
use glam::Vec3;

/// Display transform applied to exposed scene radiance.
#[repr(u32)]
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub enum ToneMapper {
    Reinhard = 0,
    #[default]
    KhronosPbrNeutral = 1,
}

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

    pub(crate) fn inverse(self, color: Vec3) -> Vec3 {
        let color = color.clamp(Vec3::ZERO, Vec3::ONE);
        let radiance = if self.mode == ToneMapper::KhronosPbrNeutral as u32 {
            inverse_neutral(color, self.gain)
        } else {
            let complement = Vec3::ONE - color;
            let discriminant = (complement * complement + color * (4.0 / 9.0)).to_array();
            2.0 * color / (complement + Vec3::from_array(discriminant.map(f32::sqrt)))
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
