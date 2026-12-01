#version 450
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

layout(push_constant) uniform PushConstants {
    vec4 base_color;
    vec4 base_pbr;
    vec3 emissive;
    uint uv_sets;
} material;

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
layout(location = 1) in vec3 inNormal;
layout(location = 2) in vec4 inTangent;
layout(location = 3) in vec2 inTexCoords[NumUVs];
layout(location = 5) in vec4 inColor;

layout(location = 0) out FragOut {
    vec3 Pos;
    vec4 Color;
    vec3 Normal;
    vec4 Tangent;
    vec2 uvColor;
    vec2 uvMetalRough;
    vec2 uvNormal;
    vec2 uvEmissive;
    vec2 uvOcclusion;
} frag;

vec2 materialUV(int slot, UvTransform transform) {
    uint uv_set = bitfieldExtract(material.uv_sets, slot * UVbits, UVbits);
    vec3 uv = vec3(inTexCoords[uv_set], 1.0);
    return vec2(dot(transform.u.xyz, uv), dot(transform.v.xyz, uv));
}

void main() {
    gl_Position = mvp * vec4(inPosition, 1.0);
    gl_PointSize = 1.0;
    frag.Pos = (model * vec4(inPosition, 1.0)).xyz;
    frag.Color = vec4(pow(inColor.rgb, vec3(2.2)), inColor.a);
    frag.Normal = normalize(mat3(normal_matrix) * inNormal);
    // Reflections also reverse the handedness of the tangent frame.
    frag.Tangent = vec4(normalize((model * vec4(inTangent.xyz, 0.0)).xyz), inTangent.w * model_orientation);
    frag.uvColor = materialUV(0, uv_transforms.base_color);
    frag.uvMetalRough = materialUV(1, uv_transforms.metallic_roughness);
    frag.uvNormal = materialUV(2, uv_transforms.normal);
    frag.uvEmissive = materialUV(3, uv_transforms.emissive);
    frag.uvOcclusion = materialUV(4, uv_transforms.occlusion);
}
