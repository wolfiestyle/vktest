// One row per stable probe ID. Only this lookup depends on the placement scheme.
// The global SH texture has just one row and retains its original hotspot encoding.
vec4 sampleProbeVolume(sampler2D volume, vec3 position, vec3 normal, vec3 reflection, float roughness) {
    vec4 grid = texelFetch(volume, ivec2(9, 0), 0);
    ivec3 dims = ivec3(texelFetch(volume, ivec2(10, 0), 0).xyz);
    vec3 cell = clamp((position - grid.xyz) / grid.w, vec3(0), vec3(dims - 1));
    ivec3 base = min(ivec3(cell), dims - 2);
    vec3 f = cell - vec3(base);
    float basis[SH_L4_COUNT];
    irradiancePolynomial(normal, basis);
    float visibilityBasis[SH_L4_COUNT];
    irradiancePolynomial(reflection, visibilityBasis);
    // Approximate the widening specular lobe by blending from directional
    // visibility to cosine-weighted visibility at maximum roughness.
    float spread = roughness * roughness;
    for (int k = 1; k < SH_L2_COUNT; ++k)
        visibilityBasis[k] *= mix(1.0, k < 4 ? 2.0 / 3.0 : 0.25, spread);
    vec4 value = vec4(0);
    for (int i = 0; i < 8; ++i) {
        ivec3 corner = (ivec3(i) >> ivec3(0, 1, 2)) & ivec3(1);
        ivec3 p = base + corner;
        int id = p.x + dims.x * (p.y + dims.y * p.z);
        vec3 w = mix(1.0 - f, f, vec3(corner));
        float weight = w.x * w.y * w.z;
        for (int k = 0; k < SH_L2_COUNT; ++k)
            value += texelFetch(volume, ivec2(k, id), 0) * (weight * vec4(vec3(basis[k]), visibilityBasis[k]));
    }
    return vec4(max(value.rgb, vec3(0)), clamp(value.a, 0.0, 1.0));
}

vec3 sampleProbeVolume(sampler2D volume, vec3 position, vec3 normal) {
    return sampleProbeVolume(volume, position, normal, normal, 0.0).rgb;
}
