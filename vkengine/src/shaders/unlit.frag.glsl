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
    float alpha = meshCoverage(baseColor.a);
    outColor = vec4(color * alpha, alpha);
}
