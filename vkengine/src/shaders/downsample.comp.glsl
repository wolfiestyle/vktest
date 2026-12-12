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
    // At a 2x reduction, pair adjacent taps of [1, 5, 10, 10, 5, 1] / 32.
    vec2 offset = (5.0 / 3.0) / vec2(textureSize(sourceMip, 0));
    const float outerWeight = 3.0 / 16.0;
    const float innerWeight = 10.0 / 16.0;
    vec4 corners =
        textureLod(sourceMip, uv + vec2(-offset.x, -offset.y), 0.0) +
        textureLod(sourceMip, uv + vec2( offset.x, -offset.y), 0.0) +
        textureLod(sourceMip, uv + vec2(-offset.x,  offset.y), 0.0) +
        textureLod(sourceMip, uv + vec2( offset.x,  offset.y), 0.0);
    vec4 sides =
        textureLod(sourceMip, uv - vec2(offset.x, 0.0), 0.0) +
        textureLod(sourceMip, uv + vec2(offset.x, 0.0), 0.0) +
        textureLod(sourceMip, uv - vec2(0.0, offset.y), 0.0) +
        textureLod(sourceMip, uv + vec2(0.0, offset.y), 0.0);
    vec4 center = textureLod(sourceMip, uv, 0.0);
    imageStore(targetMip, coord, corners * (outerWeight * outerWeight)
                               + sides * (outerWeight * innerWeight)
                               + center * (innerWeight * innerWeight));
}
