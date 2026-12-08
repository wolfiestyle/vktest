#include "srgb.inc.glsl"
#include "tonemap.inc.glsl"

vec3 presentHdr(vec3 radiance, bool targetIsSrgb) {
    vec3 color = clamp(tonemapReinhard(max(radiance, vec3(0.0))), 0.0, 1.0);
    return targetIsSrgb ? color : linearToSrgb(color);
}
