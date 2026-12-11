#version 450
#include "presentation.inc.glsl"

layout(constant_id = 0) const bool targetIsSrgb = true;
layout(push_constant) uniform ToneMapParams {
    uint mode;
    float gain;
    float headroom;
};
layout(binding = 0) uniform sampler2D sceneColor;
layout(location = 0) out vec4 outColor;

void main() {
    vec4 hdr = texelFetch(sceneColor, ivec2(gl_FragCoord.xy), 0);
    vec3 color = mode == TONEMAP_EXTENDED_LINEAR
        ? toneMapExtendedLinear(hdr.rgb, gain, headroom)
        : presentHdr(hdr.rgb, targetIsSrgb, mode, gain);
    outColor = vec4(color, hdr.a);
}
