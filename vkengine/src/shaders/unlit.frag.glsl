#version 450
#extension GL_EXT_nonuniform_qualifier : require
#include "srgb.inc.glsl"
#include "tonemap.inc.glsl"
#include "mesh_frame.inc.glsl"

layout(constant_id = 0) const bool targetIsSrgb = true;

layout(location = 0) in FragIn {
    vec4 Color;
    vec2 uvColor;
    vec2 uvEmissive;
    vec2 uvMetalRough;
    vec2 uvTransmission;
    flat uint draw_index;
} frag;

#include "mesh_fragment.inc.glsl"

layout(location = 0) out vec4 outColor;

void main() {
    vec4 baseColor = texture(texColor, frag.uvColor) * material.base_color * frag.Color;
    applyAlphaMask(baseColor.a);
    vec3 color = baseColor.rgb;
    if (unlitEmissiveEnabled()) {
        color += texture(texEmissive, frag.uvEmissive).rgb * material.emissive;
    }
    // Preserve authored unlit colors through tone mapping on the HDR path.
    color = linearHdr ? inverseToneMap(color, tone_mapper, exposure_gain) : (targetIsSrgb ? color : linearToSrgb(color));
    float metallic = material.transmission_factor > 0.0 ? texture(texMetalRough, frag.uvMetalRough).b * material.base_pbr.b : 0.0;
    outColor = meshOutputColor(color, baseColor.a, metallic, frag.uvTransmission);
}
