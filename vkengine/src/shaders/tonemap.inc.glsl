const float Lwhite = 3.0;
const float LwhiteSqInv = 1.0 / (Lwhite * Lwhite);

float colorToLuminance(vec3 color) {
    return dot(color, vec3(0.2125, 0.7154, 0.0721));
}

vec3 tonemapReinhard(vec3 L) {
    return L * (L * LwhiteSqInv + 1.0) / (1.0 + L);
}

vec3 inverseTonemapReinhard(vec3 color) {
    // Preserve display-referred colors through the shared HDR composite.
    color = clamp(color, 0.0, 1.0);
    vec3 b = 1.0 - color;
    return 2.0 * color / (b + sqrt(b * b + 4.0 * LwhiteSqInv * color));
}

// Match ToneMapper and inverse_neutral in tonemap.rs.
const uint TONEMAP_PBR_NEUTRAL = 1u;
const float FP16_MAX = 65504.0;
const float NEUTRAL_START = 0.76;
const float NEUTRAL_WIDTH = 1.0 - NEUTRAL_START;
const float NEUTRAL_DESATURATION = 0.15;
const float NEUTRAL_OFFSET = 0.04;

vec3 tonemapNeutral(vec3 color) {
    float darkest = min(color.r, min(color.g, color.b));
    float offset = darkest < 2.0 * NEUTRAL_OFFSET
        ? darkest * (1.0 - darkest / (4.0 * NEUTRAL_OFFSET))
        : NEUTRAL_OFFSET;
    color -= offset;
    float peak = max(color.r, max(color.g, color.b));
    if (peak <= NEUTRAL_START) {
        return color;
    }

    float mappedPeak = 1.0 - NEUTRAL_WIDTH * NEUTRAL_WIDTH / (peak + NEUTRAL_WIDTH - NEUTRAL_START);
    float retainSaturation = 1.0 / (1.0 + NEUTRAL_DESATURATION * (peak - mappedPeak));
    return mix(vec3(mappedPeak), color * (mappedPeak / peak), retainSaturation);
}

vec3 inverseTonemapNeutral(vec3 color, float gain) {
    float peak = max(color.r, max(color.g, color.b));
    if (peak > NEUTRAL_START) {
        float widthSq = NEUTRAL_WIDTH * NEUTRAL_WIDTH;
        float maxPeak = min(FP16_MAX * gain, FP16_MAX) - NEUTRAL_OFFSET;
        float minComplement = widthSq / (maxPeak + NEUTRAL_WIDTH - NEUTRAL_START);
        float excess = widthSq / max(1.0 - peak, minComplement) - NEUTRAL_WIDTH;
        float peakDrop = excess * excess / (excess + NEUTRAL_WIDTH);
        float saturation = (peak - min(color.r, min(color.g, color.b))) / peak;

        if (saturation * (1.0 + NEUTRAL_DESATURATION * peakDrop) > 1.0) {
            // Lower the peak of unreachable colors while preserving hue and saturation.
            float limit = (1.0 - saturation) / (saturation * NEUTRAL_DESATURATION);
            excess = 0.5 * (limit + sqrt(limit * (limit + 4.0 * NEUTRAL_WIDTH)));
            peakDrop = limit;
        }

        float undoDesaturation = 1.0 + NEUTRAL_DESATURATION * peakDrop;
        color = max(vec3(0.0), 1.0 - (peak - color) * (undoDesaturation / peak)) * (NEUTRAL_START + excess);
    }

    float darkest = min(color.r, min(color.g, color.b));
    float offset = darkest < NEUTRAL_OFFSET ? sqrt(4.0 * NEUTRAL_OFFSET * darkest) - darkest : NEUTRAL_OFFSET;
    return color + offset;
}

vec3 toneMap(vec3 radiance, uint mode, float gain) {
    vec3 exposed = clamp(radiance, 0.0, FP16_MAX) * gain;
    if (mode == TONEMAP_PBR_NEUTRAL) {
        return tonemapNeutral(exposed);
    }
    // Reinhard reaches white at Lwhite, so avoid evaluating beyond that point.
    return tonemapReinhard(min(exposed, vec3(Lwhite)));
}

vec3 inverseToneMap(vec3 color, uint mode, float gain) {
    color = clamp(color, 0.0, 1.0);
    vec3 radiance = mode == TONEMAP_PBR_NEUTRAL
        ? inverseTonemapNeutral(color, gain)
        : inverseTonemapReinhard(color);
    return clamp(radiance / gain, 0.0, FP16_MAX);
}
