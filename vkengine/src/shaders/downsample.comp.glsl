#version 450

layout(local_size_x = 8, local_size_y = 8) in;
layout(binding = 0) uniform sampler2D sourceMip;
layout(rgba16f, binding = 1) uniform writeonly image2D targetMip;

void main() {
    ivec2 coord = ivec2(gl_GlobalInvocationID.xy);
    ivec2 size = imageSize(targetMip);
    if (any(greaterThanEqual(coord, size))) {
        return;
    }

    vec2 uv = (vec2(coord) + 0.5) / vec2(size);
    // At a 2x reduction each bilinear fetch pairs the outer and inner taps of
    // [1, 3, 3, 1] / 8 in each axis. Adjacent output footprints overlap.
    vec2 offset = 0.75 / vec2(textureSize(sourceMip, 0));
    vec4 color =
        textureLod(sourceMip, uv + vec2(-offset.x, -offset.y), 0.0) +
        textureLod(sourceMip, uv + vec2( offset.x, -offset.y), 0.0) +
        textureLod(sourceMip, uv + vec2(-offset.x,  offset.y), 0.0) +
        textureLod(sourceMip, uv + vec2( offset.x,  offset.y), 0.0);
    imageStore(targetMip, coord, 0.25 * color);
}
