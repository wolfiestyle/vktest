// Match MaterialShadingFlags in renderer.rs.
const uint DISABLE_NORMAL_MAP = 1u << 0;
const uint UNLIT_BASE_COLOR_ONLY = 1u << 1;

layout(push_constant) uniform PushConstants {
    vec4 base_color;
    vec4 base_pbr;
    vec4 volume_attenuation;
    vec3 emissive;
    uint uv_sets;
    uint shading_flags;
    uint extra_uv_offset;
    uint extra_uv_count;
    uint extra_uv_base_vertex;
    float alpha_cutoff;
    float transmission_factor;
    uint extension_uv_sets;
    float transmission_lod_bias;
    float ior;
    float thickness_factor;
    uint material_index;
} material;

struct UvTransform {
    vec4 u;
    vec4 v;
};

struct MeshUvTransforms {
    UvTransform base_color;
    UvTransform metallic_roughness;
    UvTransform normal;
    UvTransform emissive;
    UvTransform occlusion;
    UvTransform transmission;
    UvTransform thickness;
};

struct BindlessMaterial {
    MeshUvTransforms transforms;
    uint image_indices[8];
    uint sampler_indices[8];
};

layout(set = 0, binding = 6, std430) readonly buffer BindlessMaterials {
    BindlessMaterial bindless_materials[];
};

bool normalMapEnabled() {
    return (material.shading_flags & DISABLE_NORMAL_MAP) == 0u;
}

bool unlitEmissiveEnabled() {
    return (material.shading_flags & UNLIT_BASE_COLOR_ONLY) == 0u;
}
