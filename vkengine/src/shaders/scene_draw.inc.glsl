// Matches CullCandidate in scene/culling.rs. Tag 0 is unbounded, 1 is bounds only, 2+ indexes surface samples.
struct Candidate {
    vec3 bounds_min;
    uint bounds_tag;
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
