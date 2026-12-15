#version 450
layout(local_size_x = 64) in;

const float Epsilon = 1.1920928955078125e-7;

// Matches CullCandidate in scene/culling.rs. The fourth min component marks valid bounds.
struct Candidate {
    vec4 bounds_min;
    vec3 bounds_max;
    uint triangles;
    uint transform_offset;
    uint index_count;
    uint first_index;
    int vertex_offset;
};

struct IndexedCommand {
    uint index_count;
    uint instance_count;
    uint first_index;
    int vertex_offset;
    uint first_instance;
};

layout(set = 0, binding = 0, std430) readonly buffer Candidates {
    Candidate candidates[];
};
layout(set = 0, binding = 1, std430) readonly buffer MeshRecords {
    vec4 records[];
};
layout(set = 0, binding = 2, std430) writeonly buffer Commands {
    IndexedCommand commands[];
};
layout(set = 0, binding = 3, std430) writeonly buffer VisibilityCounts {
    uvec4 visibility_counts[];
};
layout(push_constant) uniform CullParams {
    mat4 world_to_clip;
    uint candidate_count;
};

shared uvec4 visible_lanes[64];

bool intersectsFrustum(Candidate candidate) {
    uint offset = candidate.transform_offset;
    if (records[offset + 7u].y == 0.0) {
        return false;
    }
    if (candidate.bounds_min.w == 0.0) {
        return true;
    }

    mat4 model = mat4(records[offset], records[offset + 1u], records[offset + 2u], records[offset + 3u]);
    mat4 rows = transpose(world_to_clip * model);
    vec4 lo = vec4(candidate.bounds_min.xyz, 1.0);
    vec4 hi = vec4(candidate.bounds_max.xyz, 1.0);
    // Match the CPU frustum's Vulkan clip planes and conservative roundoff margin.
    vec4 roundoff = (abs(rows[0]) + abs(rows[1]) + abs(rows[2]) + abs(rows[3])) * (8.0 * Epsilon);
    float tolerance = dot(roundoff, max(abs(lo), abs(hi)));
    vec4 planes[6] = vec4[6](rows[3] + rows[0], rows[3] - rows[0], rows[3] + rows[1], rows[3] - rows[1],
                            rows[2], rows[3] - rows[2]);
    for (int i = 0; i < 6; ++i) {
        vec4 corner = mix(lo, hi, greaterThanEqual(planes[i], vec4(0.0)));
        if (dot(planes[i], corner) < -tolerance) {
            return false;
        }
    }
    return true;
}

void main() {
    uint group = gl_WorkGroupID.y * gl_NumWorkGroups.x + gl_WorkGroupID.x;
    uint first = group * gl_WorkGroupSize.x;
    if (first >= candidate_count) {
        return;
    }

    uint lane = gl_LocalInvocationIndex;
    uint index = first + lane;
    uint visible = 0u;
    uint triangles = 0u;
    if (index < candidate_count) {
        Candidate candidate = candidates[index];
        visible = uint(intersectsFrustum(candidate));
        triangles = visible * candidate.triangles;
        commands[index] = IndexedCommand(candidate.index_count, visible, candidate.first_index, candidate.vertex_offset, index);
    }

    // Sum low and high halves independently so even 64 large draws cannot overflow.
    visible_lanes[lane] = uvec4(visible, triangles & 0xffffu, triangles >> 16u, 0u);
    barrier();
    for (uint step = gl_WorkGroupSize.x / 2u; step > 0u; step >>= 1u) {
        if (lane < step) {
            visible_lanes[lane] += visible_lanes[lane + step];
        }
        barrier();
    }
    if (lane == 0u) {
        visibility_counts[group] = visible_lanes[0];
    }
}
