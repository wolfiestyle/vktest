#version 450

layout(local_size_x = 8, local_size_y = 8) in;
layout(constant_id = 0) const int sampleCount = 1;
layout(constant_id = 1) const bool hasLayer = false;

#ifdef MULTISAMPLED
layout(binding = 0) uniform sampler2DMS opaqueColor;
layout(binding = 2) uniform sampler2DMS blendLayer;
#else
layout(binding = 0) uniform sampler2D opaqueColor;
layout(binding = 2) uniform sampler2D blendLayer;
#endif
layout(rgba16f, binding = 1) uniform writeonly image2D snapshot;

vec4 composite(ivec2 pixel, int index) {
    // For a single-sampled input index is the mip level, always zero.
    vec4 color = texelFetch(opaqueColor, pixel, index);
    if (!hasLayer) return color;
    vec4 layer = texelFetch(blendLayer, pixel, index);
    return layer + color * (1.0 - layer.a);
}

void main() {
    ivec2 pixel = ivec2(gl_GlobalInvocationID.xy);
    if (any(greaterThanEqual(pixel, imageSize(snapshot)))) return;
#ifdef MULTISAMPLED
    // Coverage can differ per sample. Composite before averaging and sum
    // adjacent pairs to preserve the grouping of the four-sample resolve.
    vec4 sum = vec4(0.0);
    for (int i = 0; i < sampleCount; i += 2)
        sum += composite(pixel, i) + composite(pixel, i + 1);
    imageStore(snapshot, pixel, sum / float(sampleCount));
#else
    imageStore(snapshot, pixel, composite(pixel, 0));
#endif
}
