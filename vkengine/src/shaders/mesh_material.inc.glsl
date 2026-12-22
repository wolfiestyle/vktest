// Match MaterialShadingFlags in renderer.rs.
const uint DISABLE_NORMAL_MAP = 1u << 0;
const uint UNLIT_BASE_COLOR_ONLY = 1u << 1;
const uint DOUBLE_SIDED = 1u << 2;
const uint OPAQUE_TRANSMISSION = 1u << 3;

struct DrawRecord {
    uint material_index;
    uint uv_sets;
    uint extension_uv_sets;
    uint shading_flags;
    uint extra_uv_offset;
    uint extra_uv_count;
    uint extra_uv_base_vertex;
};

layout(set = 0, binding = 7, std430) readonly buffer DrawRecords {
    DrawRecord draw_records[];
};

struct MaterialFactors {
    vec4 base_color;
    vec4 base_pbr;
    vec4 volume_attenuation;
    vec3 emissive;
    float alpha_cutoff;
    float transmission_factor;
    float ior;
    float thickness_factor;
};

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
    MaterialFactors factors;
    MeshUvTransforms transforms;
    uint image_indices[8];
    uint sampler_indices[8];
};

layout(set = 0, binding = 6, std430) readonly buffer BindlessMaterials {
    BindlessMaterial bindless_materials[];
};

#define draw_record draw_records[DRAW_RECORD_INDEX]
#define bindless_material bindless_materials[draw_record.material_index]
#define material bindless_material.factors

bool normalMapEnabled() {
    return (draw_record.shading_flags & DISABLE_NORMAL_MAP) == 0u;
}

bool unlitEmissiveEnabled() {
    return (draw_record.shading_flags & UNLIT_BASE_COLOR_ONLY) == 0u;
}
