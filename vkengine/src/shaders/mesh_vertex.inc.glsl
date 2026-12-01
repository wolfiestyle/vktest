const int UVbits = 1;
const uint NumUVs = 1 << UVbits;

layout(binding = 0) uniform ObjectUniforms {
    mat4 mvp;
    mat4 model;
    mat4 normal_matrix;
    vec3 view_pos;
    uint num_lights;
    float model_orientation;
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
} uv_transforms;

layout(location = 0) in vec3 inPosition;
layout(location = 3) in vec2 inTexCoords[NumUVs];
layout(location = 5) in vec4 inColor;

vec2 materialUV(int slot, UvTransform transform) {
    uint uv_set = bitfieldExtract(material.uv_sets, slot * UVbits, UVbits);
    vec3 uv = vec3(inTexCoords[uv_set], 1.0);
    return vec2(dot(transform.u.xyz, uv), dot(transform.v.xyz, uv));
}

vec4 linearVertexColor() {
    // The glTF importer packs linear RGB into gamma-encoded UNORM8.
    return vec4(pow(inColor.rgb, vec3(2.2)), inColor.a);
}
