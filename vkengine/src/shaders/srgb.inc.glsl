vec3 linearToSrgb(vec3 color) {
    vec3 lower = 12.92 * color;
    vec3 higher = 1.055 * pow(max(color, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lower, higher, greaterThan(color, vec3(0.0031308)));
}
