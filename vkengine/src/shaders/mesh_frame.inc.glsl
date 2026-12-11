// Matches FrameUniforms and MeshFrameUpload in renderer.rs.
layout(set = 0, binding = 0, std140) uniform FrameUniforms {
    mat4 world_to_clip;
    vec4 viewport;
    vec3 view_vector;
    uint num_lights;
    float perspective;
    uint draw_base;
    uint tone_mapper;
    float exposure_gain;
};

layout(set = 0, binding = 8, std430) readonly buffer MeshFrameRecords {
    uvec4 frame_records[];
};

vec4 transformColumn(uint offset) {
    return uintBitsToFloat(frame_records[offset]);
}

mat4 transformMatrix(uint offset) {
    return mat4(transformColumn(offset), transformColumn(offset + 1u),
                transformColumn(offset + 2u), transformColumn(offset + 3u));
}

mat3 meshNormalMatrix(uint offset) {
    return mat3(transformColumn(offset + 4u).xyz, transformColumn(offset + 5u).xyz,
                transformColumn(offset + 6u).xyz);
}
