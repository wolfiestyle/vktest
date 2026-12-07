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
