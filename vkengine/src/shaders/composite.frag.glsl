#version 450
#include "srgb.inc.glsl"
#include "tonemap.inc.glsl"

layout(constant_id = 0) const bool targetIsSrgb = true;
layout(binding = 0) uniform sampler2D sceneColor;
layout(location = 0) out vec4 outColor;

void main() {
    vec4 hdr = texelFetch(sceneColor, ivec2(gl_FragCoord.xy), 0);
    vec3 color = clamp(tonemapReinhard(max(hdr.rgb, vec3(0.0))), 0.0, 1.0);
    outColor = vec4(targetIsSrgb ? color : linearToSrgb(color), hdr.a);
}
