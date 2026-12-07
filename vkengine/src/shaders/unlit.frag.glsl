#version 450
#include "mesh_fragment.inc.glsl"
#include "srgb.inc.glsl"
#include "tonemap.inc.glsl"

layout(constant_id = 0) const bool targetIsSrgb = true;

layout(set = 1, binding = 0) uniform sampler2D texColor;
layout(set = 1, binding = 1) uniform sampler2D texMetalRough;
layout(set = 1, binding = 3) uniform sampler2D texEmissive;

layout(location = 0) in FragIn {
    vec4 Color;
    vec2 uvColor;
    vec2 uvEmissive;
    vec2 uvMetalRough;
    vec2 uvTransmission;
} frag;

layout(location = 0) out vec4 outColor;

void main() {
    vec4 baseColor = texture(texColor, frag.uvColor) * material.base_color * frag.Color;
    applyAlphaMask(baseColor.a);
    vec3 color = baseColor.rgb;
    if (unlitEmissiveEnabled()) {
        color += texture(texEmissive, frag.uvEmissive).rgb * material.emissive;
    }
    // Preserve authored unlit colors through tone mapping on the HDR path.
    color = linearHdr ? inverseTonemapReinhard(color) : (targetIsSrgb ? color : linearToSrgb(color));
    float metallic = material.transmission_factor > 0.0 ? texture(texMetalRough, frag.uvMetalRough).b * material.base_pbr.b : 0.0;
    outColor = meshOutputColor(color, baseColor.a, metallic, frag.uvTransmission);
}
