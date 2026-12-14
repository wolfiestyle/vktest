#version 450
#include "srgb.inc.glsl"

layout(local_size_x = 8, local_size_y = 8) in;

layout(binding = 0) uniform sampler2DArray sourceMip;
layout(binding = 1) uniform writeonly image2DArray targetMip;

void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(targetMip).xy;
    if (any(greaterThanEqual(pixel, size))) {
        return;
    }

    // Like a full-image linear blit, map destination pixel centers into
    // the source, including odd dimensions and one-texel axes.
    vec2 uv = (vec2(pixel) + 0.5) / vec2(size);
    vec4 color = textureLod(sourceMip, vec3(uv, gl_GlobalInvocationID.z), 0.0);
#ifdef ENCODE_SRGB
    // The sampled view decoded RGB. The UNORM storage view needs encoded RGB.
    color.rgb = linearToSrgb(color.rgb);
#endif
    imageStore(targetMip, ivec3(pixel, gl_GlobalInvocationID.z), color);
}
