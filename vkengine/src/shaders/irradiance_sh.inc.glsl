// Real SH with Z as the polar axis. Store bands 0, 1, 2 and 4.
const int SH_L2_COUNT = 9;
const int SH_L4_COUNT = 18;
layout(constant_id = 3) const int shCoefficientCount = 0;

// Y_lm is the Cartesian polynomial times its orthonormal normalization factor.
const float SH_NORMALIZATION[SH_L4_COUNT] = float[SH_L4_COUNT](
    0.282094792,
    0.488602512, 0.488602512, 0.488602512,
    1.092548431, 1.092548431, 0.315391565, 1.092548431, 0.546274215,
    2.503342942, 1.770130770, 0.946174696, 0.669046544, 0.105785547,
    0.669046544, 0.473087348, 1.770130770, 0.625835736
);

float irradianceScale(int term) {
    // Clamped-cosine convolution divided by pi, matching the cubemap bake.
    float kernel = term == 0 ? 1.0 : term < 4 ? 2.0 / 3.0 : term < SH_L2_COUNT ? 0.25 : -1.0 / 24.0;
    // Apply one normalization for projection and one for reconstruction.
    float normalization = SH_NORMALIZATION[term];
    return kernel * (normalization * normalization);
}

void irradiancePolynomial(vec3 n, out float basis[SH_L4_COUNT]) {
    float x = n.x, y = n.y, z = n.z;
    float xx = x * x, yy = y * y, zz = z * z;
    basis[0] = 1.0;
    basis[1] = y;
    basis[2] = z;
    basis[3] = x;
    basis[4] = x * y;
    basis[5] = y * z;
    basis[6] = 3.0 * zz - 1.0;
    basis[7] = x * z;
    basis[8] = xx - yy;
    if (shCoefficientCount == SH_L4_COUNT) {
        basis[9] = x * y * (xx - yy);
        basis[10] = y * z * (3.0 * xx - yy);
        basis[11] = x * y * (7.0 * zz - 1.0);
        basis[12] = y * z * (7.0 * zz - 3.0);
        basis[13] = 35.0 * zz * zz - 30.0 * zz + 3.0;
        basis[14] = x * z * (7.0 * zz - 3.0);
        basis[15] = (xx - yy) * (7.0 * zz - 1.0);
        basis[16] = x * z * (xx - 3.0 * yy);
        basis[17] = xx * xx - 6.0 * xx * yy + yy * yy;
    }
}

vec3 evaluateIrradianceSH(sampler2D coefficients, vec3 n) {
    // Each stored sky coefficient includes the basis normalization for reconstruction.
    // The last two texels contain hotspot energy, mean direction, and horizon width.
    float basis[SH_L4_COUNT];
    irradiancePolynomial(n, basis);
    vec3 diffuse = vec3(0.0);
    for (int i = 0; i < shCoefficientCount; ++i) {
        diffuse += texelFetch(coefficients, ivec2(i, 0), 0).rgb * basis[i];
    }
    vec3 energy = texelFetch(coefficients, ivec2(shCoefficientCount, 0), 0).rgb;
    vec4 hotspot = texelFetch(coefficients, ivec2(shCoefficientCount + 1, 0), 0);
    float cosine = dot(n, hotspot.xyz);
    float hotspotDiffuse = max(cosine, 0.0);
    if (abs(cosine) < hotspot.w) {
        // Approximate the partially visible solar disc, matching the value and slope at both ends.
        float t = 0.5 * (1.0 + cosine / hotspot.w);
        hotspotDiffuse = hotspot.w * t * t;
    }
    return max(diffuse, vec3(0.0)) + energy * hotspotDiffuse;
}
