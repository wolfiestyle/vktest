// Match PackedUvSets and PackedExtensionUvSets in renderer.rs.
const int UV_BITS = 6;
const int TRANSMISSION_UV_SLOT = 0;
const int THICKNESS_UV_SLOT = 1;
const int INLINE_UVS = 2;

// Match the mesh vertex input layout in vertex.rs.
const int POSITION_LOCATION = 0;
const int NORMAL_LOCATION = 1;
const int TANGENT_LOCATION = 2;
const int TEXCOORD_LOCATION = 3;
const int COLOR_LOCATION = TEXCOORD_LOCATION + INLINE_UVS;
const int VERTEX_PBR_LOCATION = COLOR_LOCATION + 1;

layout(binding = 0) uniform ObjectUniforms {
    mat4 mvp;
    mat4 model;
    mat4 normal_matrix;
    vec3 view_vector;
    uint num_lights;
    float model_orientation;
    float perspective;
};

#include "mesh_material.inc.glsl"

struct UvTransform {
    vec4 u;
    vec4 v;
};

layout(set = 1, binding = 5, std140) uniform MaterialUvTransforms {
    UvTransform base_color;
    UvTransform metallic_roughness;
    UvTransform normal;
    UvTransform emissive;
    UvTransform occlusion;
    UvTransform transmission;
    UvTransform thickness;
} uv_transforms;

layout(set = 0, binding = 5, std430) readonly buffer ExtraUvBuffer {
    vec2 extra_uvs[];
};

layout(location = POSITION_LOCATION) in vec3 inPosition;
layout(location = TEXCOORD_LOCATION) in vec2 inTexCoords[INLINE_UVS];
layout(location = COLOR_LOCATION) in vec4 inColor;

vec2 materialUV(uint uv_sets, int slot, UvTransform transform) {
    uint uv_set = bitfieldExtract(uv_sets, slot * UV_BITS, UV_BITS);
    vec2 coords = vec2(0.0);
    if (uv_set < INLINE_UVS) {
        coords = inTexCoords[uv_set];
    } else if (uv_set - INLINE_UVS < material.extra_uv_count) {
        uint vertex = uint(gl_VertexIndex) - material.extra_uv_base_vertex;
        uint index = material.extra_uv_offset + vertex * material.extra_uv_count + (uv_set - INLINE_UVS);
        coords = extra_uvs[index];
    }
    vec3 uv = vec3(coords, 1.0);
    return vec2(dot(transform.u.xyz, uv), dot(transform.v.xyz, uv));
}

vec2 materialUV(int slot, UvTransform transform) {
    return materialUV(material.uv_sets, slot, transform);
}

vec4 linearVertexColor() {
    // The glTF importer packs linear RGB into gamma-encoded UNORM8.
    return vec4(pow(inColor.rgb, vec3(2.2)), inColor.a);
}
