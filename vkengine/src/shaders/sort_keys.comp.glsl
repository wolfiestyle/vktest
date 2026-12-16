#version 450
#extension GL_GOOGLE_include_directive : require
#include "sort.inc.glsl"
layout(local_size_x = 32) in;
layout(binding = 2, std430) buffer Commands { IndexedCommand commands[]; };
layout(binding = 3, std430) readonly buffer Samples { uvec2 points[]; };
shared float depths[32];

vec3 decodeNormal(uint code) {
    vec2 xy = (vec2(code & 255u, code >> 8u) - 127.0) / 126.0;
    vec3 n = vec3(xy, 1.0 - abs(xy.x) - abs(xy.y));
    if (n.z < 0.0) n.xy = (1.0 - abs(n.yx)) * mix(vec2(-1), vec2(1), greaterThanEqual(n.xy, vec2(0)));
    return n;
}

// One group per candidate. Borrow first_index until scatter restores it.
// All early exits are uniform across this draw's 32 lanes.
void main() {
    uint lane = gl_LocalInvocationIndex;
    uint i = groupIndex();
    if (i >= count) return;
    uint id = base + i;
    if (commands[id].instance_count == 0u) return;
    Candidate c = candidates[id];
    uint t = c.transform_offset;
    mat4 model = mat4(records[t], records[t+1], records[t+2], records[t+3]);
    vec4 axis = depth_row * model;
    float center = dot(axis, vec4((c.bounds_min + c.bounds_max) * 0.5, 1.0));
    float radius = dot(abs(axis.xyz), (c.bounds_max - c.bounds_min) * 0.5);
    if (c.bounds_tag < 2u || radius <= 0.25 * center) {
        if (lane == 0u) commands[id].first_index = floatBitsToUint(max(center, 0.0));
        return;
    }

    uvec2 point = points[(c.bounds_tag - 2u) * 32u + lane];
    vec3 xyz = vec3(unpackUnorm2x16(point.x), unpackUnorm2x16(point.y).x);
    vec4 p = vec4(mix(c.bounds_min, c.bounds_max, xyz), 1.0);
    vec4 world = model * p;
    vec4 q = clip * world;
    uint code = point.y >> 16u;
    mat3 normal = mat3(records[t+4].xyz, records[t+5].xyz, records[t+6].xyz);
    bool front = code == 65535u || dot(normal * decodeNormal(code), eye.xyz - world.xyz * eye.w) > 0.0;
    bool valid = front && abs(q.x) <= q.w && abs(q.y) <= q.w && q.z >= 0.0 && q.z <= q.w;
    float z = valid ? dot(axis, p) : uintBitsToFloat(0x7f800000u);
    depths[lane] = z;
    barrier();

    // Rank the 32 samples in parallel. Lane index breaks equal-depth ties.
    uint rank = 0u, hits = 0u;
    for (uint j = 0u; j < 32u; ++j) {
        float d = depths[j];
        hits += uint(!isinf(d));
        rank += uint(d < z || (d == z && j < lane));
    }
    if (hits == 0u) {
        if (lane == 0u) commands[id].first_index = floatBitsToUint(max(center, 0.0));
    } else if (rank == (hits - 1u) / 2u) {
        commands[id].first_index = floatBitsToUint(max(z, 0.0));
    }
}
