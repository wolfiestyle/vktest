layout(push_constant) uniform PushConstants {
    vec4 base_color;
    vec4 base_pbr;
    vec3 emissive;
    uint uv_sets;
} material;

bool normalMapEnabled() {
    return (material.uv_sets & (1u << 5)) == 0u;
}

bool unlitEmissiveEnabled() {
    return (material.uv_sets & (1u << 6)) == 0u;
}
