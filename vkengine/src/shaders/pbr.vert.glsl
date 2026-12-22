#version 450
#include "mesh_vertex.inc.glsl"

layout(location = NORMAL_TANGENT_LOCATION) in vec4 inNormalTangent;
#ifdef VERTEX_PBR
layout(location = VERTEX_PBR_LOCATION) in vec2 inRoughnessMetalness;
#endif

layout(location = 0) out FragOut {
    vec3 Pos;
    vec4 Color;
    vec3 Normal;
    vec4 Tangent;
    vec2 uvColor;
#ifdef VERTEX_PBR
    vec2 vertexMetalRough;
#else
    vec2 uvMetalRough;
#endif
    vec2 uvNormal;
    vec2 uvEmissive;
    vec2 uvOcclusion;
    vec2 uvTransmission;
#ifdef SCENE_TRANSMISSION
    vec2 uvThickness;
    flat uint transform_offset;
#endif
    flat uint draw_index;
#ifndef PROBE_CAPTURE
    flat float windingSign;
#endif
} frag;

// Rotate +Z and +X by the unit quaternion (columns 2 and 0).
vec3 quaternionNormal(vec4 q) {
    return vec3(2.0 * (q.x * q.z + q.w * q.y),
                2.0 * (q.y * q.z - q.w * q.x),
                1.0 - 2.0 * (q.x * q.x + q.y * q.y));
}

vec3 quaternionTangent(vec4 q) {
    return vec3(1.0 - 2.0 * (q.y * q.y + q.z * q.z),
                2.0 * (q.x * q.y + q.w * q.z),
                2.0 * (q.x * q.z - q.w * q.y));
}

void main() {
    frag.draw_index = DRAW_RECORD_INDEX;
    uint transform_offset = frame_draw.y;
    mat4 model = transformMatrix(transform_offset);
    vec4 world_position = model * vec4(inPosition, 1.0);
    gl_Position = world_to_clip * world_position;
#ifdef PROBE_CAPTURE
    // Capture draws bypass camera culling, including its instance visibility test.
    if (frame_records[transform_offset + 7u].y == 0u)
        gl_Position = vec4(2.0, 2.0, 2.0, 1.0);
#endif
    gl_PointSize = 1.0;
    frag.Pos = world_position.xyz;
    frag.Color = linearVertexColor();
    // W = 0 denotes a standalone normal for vertices without tangents.
    bool hasTangent = inNormalTangent.w != 0.0;
    vec4 q = hasTangent ? normalize(inNormalTangent) : vec4(0.0);
    vec3 normal = hasTangent ? quaternionNormal(q) : inNormalTangent.xyz;
    frag.Normal = normalize(meshNormalMatrix(transform_offset) * normal);
    float determinantSign = transformColumn(transform_offset + 7u).x;
#ifndef PROBE_CAPTURE
    // Culled draws already account for reflections through Vulkan front-face state.
    frag.windingSign = (draw_record.shading_flags & DOUBLE_SIDED) != 0u ? determinantSign : 1.0;
#endif
    frag.Tangent = vec4(0.0);
    if (normalMapEnabled() && hasTangent) {
        vec3 tangent = quaternionTangent(q);
        // Reflections also reverse the handedness of the tangent frame.
        frag.Tangent = vec4(normalize((model * vec4(tangent, 0.0)).xyz), sign(inNormalTangent.w) * determinantSign);
    }
    frag.uvColor = materialUV(0, uv_transforms.base_color);
#ifdef VERTEX_PBR
    frag.vertexMetalRough = inRoughnessMetalness.yx;
#else
    frag.uvMetalRough = materialUV(1, uv_transforms.metallic_roughness);
#endif
    frag.uvNormal = materialUV(2, uv_transforms.normal);
    frag.uvEmissive = materialUV(3, uv_transforms.emissive);
    frag.uvOcclusion = materialUV(4, uv_transforms.occlusion);
    frag.uvTransmission = materialUV(draw_record.extension_uv_sets, TRANSMISSION_UV_SLOT, uv_transforms.transmission);
#ifdef SCENE_TRANSMISSION
    frag.transform_offset = transform_offset;
    frag.uvThickness = vec2(0.0);
    if (material.thickness_factor > 0.0) {
        frag.uvThickness = materialUV(draw_record.extension_uv_sets, THICKNESS_UV_SLOT, uv_transforms.thickness);
    }
#endif
}
