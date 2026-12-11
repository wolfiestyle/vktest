#include "srgb.inc.glsl"
#include "tonemap.inc.glsl"

vec3 presentHdr(vec3 radiance, bool targetIsSrgb, uint mode, float gain) {
    vec3 color = clamp(toneMap(radiance, mode, gain), 0.0, 1.0);
    return targetIsSrgb ? color : linearToSrgb(color);
}
