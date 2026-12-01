#version 450
#include "mesh_material.inc.glsl"

layout(constant_id = 0) const bool targetIsSrgb = true;

layout(set = 1, binding = 0) uniform sampler2D texColor;
layout(set = 1, binding = 3) uniform sampler2D texEmissive;

layout(location = 0) in vec4 fragColor;
layout(location = 1) in vec2 uvColor;
layout(location = 2) in vec2 uvEmissive;

layout(location = 0) out vec4 outColor;

vec3 linearToSrgb(vec3 color) {
    vec3 lower = 12.92 * color;
    vec3 higher = 1.055 * pow(max(color, vec3(0.0)), vec3(1.0 / 2.4)) - 0.055;
    return mix(lower, higher, greaterThan(color, vec3(0.0031308)));
}

void main() {
    vec4 baseColor = texture(texColor, uvColor) * material.base_color * fragColor;
    vec3 color = baseColor.rgb;
    if (unlitEmissiveEnabled()) {
        color += texture(texEmissive, uvEmissive).rgb * material.emissive;
    }
    // sRGB attachments encode linear RGB on write.
    outColor = vec4(targetIsSrgb ? color : linearToSrgb(color), baseColor.a);
}
