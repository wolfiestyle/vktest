vec3 linearToSrgb(vec3 color) {
    vec3 lower = 12.92 * color;
    vec3 higher = 1.055 * pow(max(color, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lower, higher, greaterThan(color, vec3(0.0031308)));
}

vec3 srgbToLinear(vec3 srgb) {
    vec3 lower = srgb / 12.92;
    vec3 higher = pow((srgb + 0.055) / 1.055, vec3(2.4));
    return mix(lower, higher, greaterThan(srgb, vec3(0.04045)));
}
