#version 450
#include "mesh_fragment.inc.glsl"
#include "srgb.inc.glsl"

layout(constant_id = 0) const bool targetIsSrgb = true;

layout(set = 1, binding = 0) uniform sampler2D texColor;
layout(set = 1, binding = 3) uniform sampler2D texEmissive;

layout(location = 0) in FragIn {
    vec4 Color;
    vec2 uvColor;
    vec2 uvEmissive;
} frag;

layout(location = 0) out vec4 outColor;

void main() {
    vec4 baseColor = texture(texColor, frag.uvColor) * material.base_color * frag.Color;
    applyAlphaMask(baseColor.a);
    vec3 color = baseColor.rgb;
    if (unlitEmissiveEnabled()) {
        color += texture(texEmissive, frag.uvEmissive).rgb * material.emissive;
    }
    // sRGB attachments encode linear RGB on write.
    outColor = meshOutputColor(targetIsSrgb ? color : linearToSrgb(color), baseColor.a);
}
