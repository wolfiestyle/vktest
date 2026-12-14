#version 450
#include "irradiance_source.inc.glsl"
#include "irradiance_sh.inc.glsl"
#include "probe_volume.inc.glsl"

layout(local_size_x = 64) in;
layout(binding = 0, std430) readonly buffer Capture { uvec2 surfaces[]; };
layout(binding = 1, std430) readonly buffer Positions { vec4 positions[]; };
layout(binding = 2) uniform samplerCube sky;
layout(binding = 3) uniform sampler2D directLight;
layout(binding = 4) uniform sampler2D previous;
layout(binding = 5, rgba32f) uniform writeonly image2D result;
layout(push_constant) uniform Params {
    vec4 grid;
    vec4 dimensions;
    uint first;
    uint bounce;
    uint size;
};

vec3 decodeNormal(uint packed) {
    vec2 xy = unpackSnorm4x8(packed).zw;
    vec3 n = vec3(xy, 1.0 - abs(xy.x) - abs(xy.y));
    n.xy += mix(vec2(1), vec2(-1), greaterThanEqual(n.xy, vec2(0))) * max(-n.z, 0.0);
    return normalize(n);
}

shared vec4 partial[64][9];

void main() {
    uint id = first + gl_WorkGroupID.x;
    uint lane = gl_LocalInvocationIndex;
    uint count = 6 * size * size;
    vec4 sums[9];
    for (int k = 0; k < 9; ++k) sums[k] = vec4(0);
    float lod = max(0.0, log2(float(textureSize(sky, 0).x) / float(size)));
    for (uint i = lane; i < count; i += 64) {
        uvec2 surface = surfaces[id * count + i];
        bool miss = surface.x == 0u;
        if (miss != (bounce == 0u)) continue;
        uvec3 coord = uvec3(i % size, (i / size) % size, i / (size * size));
        float weight;
        vec3 direction = sampleDirection(coord, uvec2(size), 0u, weight);
        vec3 radiance;
        if (miss) {
            radiance = textureLod(sky, direction, lod).rgb;
        } else {
            float distanceToHit = unpackHalf2x16(surface.x).x;
            vec3 hit = positions[id].xyz + distanceToHit * direction;
            vec3 diffuse = unpackUnorm4x8(surface.y).rgb;
            radiance = diffuse * sampleProbeVolume(previous, hit, decodeNormal(surface.x));
        }
        float basis[SH_L4_COUNT];
        irradiancePolynomial(direction, basis);
        // A miss sees the sky even when the environment itself is black.
        vec4 incoming = vec4(radiance, miss ? 1.0 : 0.0);
        for (int k = 0; k < 9; ++k) sums[k] += incoming * (weight * basis[k]);
    }
    for (int k = 0; k < 9; ++k) partial[lane][k] = sums[k];
    barrier();
    for (uint step = 32; step > 0; step >>= 1) {
        if (lane < step)
            for (int k = 0; k < 9; ++k) partial[lane][k] += partial[lane + step][k];
        barrier();
    }
    if (lane < 9) {
        ivec2 dst = ivec2(lane, id);
        // Only RGB gets the diffuse cosine convolution. Alpha stores the
        // directional sky mask with both projection and reconstruction scales.
        float norm = SH_NORMALIZATION[lane];
        vec4 value = partial[0][lane] * vec4(vec3(irradianceScale(int(lane))), norm * norm);
        // Bounce samples contribute zero alpha, preserving direct visibility.
        if (bounce != 0u) value += texelFetch(directLight, dst, 0);
        imageStore(result, dst, value);
    }
    if (id == 0 && lane == 0) {
        imageStore(result, ivec2(9, 0), grid);
        imageStore(result, ivec2(10, 0), dimensions);
    }
}
