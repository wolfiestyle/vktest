#version 450

// Each invocation consumes three words: four RGB8, two RGB16, or one RGB32F.
// Use integer views so sRGB bytes and floating-point bit patterns pass through unchanged.
layout(local_size_x = 128) in;
layout(binding = 0, std430) readonly buffer Input { uint words[]; };
#if BITS == 8
layout(binding = 1, rgba8ui) uniform writeonly uimage2D dst;
#elif BITS == 16
layout(binding = 1, rgba16ui) uniform writeonly uimage2D dst;
#else
layout(binding = 1, rgba32ui) uniform writeonly uimage2D dst;
#endif

void main() {
    uvec2 size = uvec2(imageSize(dst));
    uint count = size.x * size.y;
    uint index = gl_GlobalInvocationID.x + gl_GlobalInvocationID.y * gl_NumWorkGroups.x * gl_WorkGroupSize.x;
    const uint batch = 32 / BITS;
    uint first = index * batch;
    if (first >= count) return;

    // The staging buffer is padded to a whole word, not a whole invocation.
    uint n = (count * 3 + batch - 1) / batch;
    uint a = words[index * 3];
    uint b = index * 3 + 1 < n ? words[index * 3 + 1] : 0;
    uint c = index * 3 + 2 < n ? words[index * 3 + 2] : 0;
#if BITS == 8
    uvec4 rgb = uvec4(a, (a >> 24) | (b << 8), (b >> 16) | (c << 16), c >> 8);
#endif
    for (uint j = 0; j < batch && first + j < count; ++j) {
#if BITS == 8
        uvec4 pixel = uvec4(rgb[j] & 255, (rgb[j] >> 8) & 255, (rgb[j] >> 16) & 255, 255);
#elif BITS == 16
        uvec4 pixel = j == 0 ? uvec4(a & 65535, a >> 16, b & 65535, 65535)
                             : uvec4(b >> 16, c & 65535, c >> 16, 65535);
#else
        uvec4 pixel = uvec4(a, b, c, floatBitsToUint(1.0));
#endif
        uint k = first + j;
        imageStore(dst, ivec2(k % size.x, k / size.x), pixel);
    }
}
