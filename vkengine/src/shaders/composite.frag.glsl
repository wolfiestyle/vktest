#version 450
#include "presentation.inc.glsl"

layout(constant_id = 0) const bool targetIsSrgb = true;
layout(push_constant) uniform ToneMapParams {
    uint mode;
    float gain;
};
layout(binding = 0) uniform sampler2D sceneColor;
layout(location = 0) out vec4 outColor;

void main() {
    vec4 hdr = texelFetch(sceneColor, ivec2(gl_FragCoord.xy), 0);
    outColor = vec4(presentHdr(hdr.rgb, targetIsSrgb, mode, gain), hdr.a);
}
