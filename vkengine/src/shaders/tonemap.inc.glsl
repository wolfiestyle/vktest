// Match ToneMapper and inverse_neutral in tonemap.rs.
const uint TONEMAP_PBR_NEUTRAL = 1u;
const uint TONEMAP_UNITY_NEUTRAL = 2u;
const uint TONEMAP_ACES_HILL = 3u;
const uint TONEMAP_EXTENDED_LINEAR = 4u;
const float FP16_MAX = 65504.0;

// Reinhard
const float Lwhite = 3.0;
const float LwhiteSqInv = 1.0 / (Lwhite * Lwhite);

vec3 tonemapReinhard(vec3 L) {
    return L * (L * LwhiteSqInv + 1.0) / (1.0 + L);
}

vec3 inverseTonemapReinhard(vec3 color) {
    // Preserve display-referred colors through the shared HDR composite.
    color = clamp(color, 0.0, 1.0);
    vec3 b = 1.0 - color;
    return 2.0 * color / (b + sqrt(b * b + 4.0 * LwhiteSqInv * color));
}

// Khronos PBR Neutral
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

// Unity's SDR Neutral curve, with the constant offset folded into the numerator.
// https://github.com/Unity-Technologies/Graphics/blob/master/Packages/com.unity.render-pipelines.core/ShaderLibrary/Color.hlsl
const vec3 UNITY_NUMERATOR = vec3(0.2 * (1.0 - 0.02 / 0.3), 0.29 * (0.24 - 0.02 / 0.3), 0.0);
const vec3 UNITY_DENOMINATOR = vec3(0.2, 0.29, 0.272 * 0.3);

vec3 fittedCurve(vec3 x, vec3 numerator, vec3 denominator) {
    return (x * (x * numerator.x + numerator.y) + numerator.z) / (x * (x * denominator.x + denominator.y) + denominator.z);
}

vec3 inverseFittedCurve(vec3 color, vec3 numerator, vec3 denominator) {
    // Rearrange f(x) = color into a*x² + b*x - c = 0 and take the nonnegative root.
    vec3 a = numerator.x - color * denominator.x;
    vec3 b = numerator.y - color * denominator.y;
    vec3 c = color * denominator.z - numerator.z;
    vec3 root = sqrt(b * b + 4.0 * a * c);
    return mix((root - b) / (2.0 * a), 2.0 * c / (root + b), greaterThanEqual(b, vec3(0.0)));
}

vec3 tonemapUnityNeutral(vec3 color) {
    vec3 whiteScale = 1.0 / fittedCurve(vec3(5.3), UNITY_NUMERATOR, UNITY_DENOMINATOR);
    return fittedCurve(color * whiteScale, UNITY_NUMERATOR, UNITY_DENOMINATOR) * whiteScale;
}

vec3 inverseTonemapUnityNeutral(vec3 color) {
    vec3 whiteScale = 1.0 / fittedCurve(vec3(5.3), UNITY_NUMERATOR, UNITY_DENOMINATOR);
    return inverseFittedCurve(color / whiteScale, UNITY_NUMERATOR, UNITY_DENOMINATOR) / whiteScale;
}

// Stephen Hill's fitted ACES curve, as used in the Khronos glTF Sample Renderer.
const vec3 ACES_NUMERATOR = vec3(1.0, 0.0245786, -0.000090537);
const vec3 ACES_DENOMINATOR = vec3(0.983729, 0.432951, 0.238081);
const mat3 ACES_INPUT = mat3(
    0.59719, 0.07600, 0.02840,
    0.35458, 0.90834, 0.13383,
    0.04823, 0.01566, 0.83777
);
const mat3 ACES_OUTPUT = mat3(
     1.60475, -0.10208, -0.00327,
    -0.53108,  1.10813, -0.07276,
    -0.07367, -0.00605,  1.07602
);

vec3 tonemapAcesHill(vec3 color) {
    return ACES_OUTPUT * fittedCurve(ACES_INPUT * color, ACES_NUMERATOR, ACES_DENOMINATOR);
}

vec3 inverseTonemapAcesHill(vec3 color, float gain) {
    if (color == vec3(0.0)) {
        return vec3(0.0);
    }
    // Match the bounded inverse in tonemap.rs for colors outside the reachable gamut.
    vec3 upper = fittedCurve(vec3(FP16_MAX * min(gain, 1.0)), ACES_NUMERATOR, ACES_DENOMINATOR);
    vec3 lower = fittedCurve(vec3(0.0), ACES_NUMERATOR, ACES_DENOMINATOR);
    vec3 fitted = clamp(inverse(ACES_OUTPUT) * color, lower, upper);
    return max(vec3(0.0), inverse(ACES_INPUT) * inverseFittedCurve(fitted, ACES_NUMERATOR, ACES_DENOMINATOR));
}

vec3 toneMap(vec3 radiance, uint mode, float gain) {
    vec3 exposed = clamp(radiance, 0.0, FP16_MAX) * gain;
    if (mode == TONEMAP_PBR_NEUTRAL) {
        return tonemapNeutral(exposed);
    }
    if (mode == TONEMAP_UNITY_NEUTRAL) {
        return tonemapUnityNeutral(exposed);
    }
    if (mode == TONEMAP_ACES_HILL) {
        return tonemapAcesHill(exposed);
    }
    // Reinhard reaches white at Lwhite, so avoid evaluating beyond that point.
    return tonemapReinhard(min(exposed, vec3(Lwhite)));
}

// Keep reference white at 1.0 and compress brighter colors toward the chosen peak.
vec3 toneMapExtendedLinear(vec3 radiance, float gain, float headroom) {
    vec3 exposed = clamp(radiance, 0.0, FP16_MAX) * gain;
    float peak = max(exposed.r, max(exposed.g, exposed.b));
    if (peak <= 1.0) {
        return exposed;
    }
    float excess = peak - 1.0;
    float range = headroom - 1.0;
    float mappedPeak = 1.0 + range * (excess / (range + excess));
    return exposed * (mappedPeak / peak);
}

vec3 inverseToneMap(vec3 color, uint mode, float gain) {
    color = clamp(color, 0.0, 1.0);
    vec3 radiance;
    switch (mode) {
        case TONEMAP_EXTENDED_LINEAR:
            radiance = color;
            break;
        case TONEMAP_PBR_NEUTRAL:
            radiance = inverseTonemapNeutral(color, gain);
            break;
        case TONEMAP_UNITY_NEUTRAL:
            radiance = inverseTonemapUnityNeutral(color);
            break;
        case TONEMAP_ACES_HILL:
            radiance = inverseTonemapAcesHill(color, gain);
            break;
        default:
            radiance = inverseTonemapReinhard(color);
            break;
    }
    return clamp(radiance / gain, 0.0, FP16_MAX);
}
