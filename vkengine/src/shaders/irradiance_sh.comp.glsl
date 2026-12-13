#version 450
#include "cubemap.inc.glsl"
#include "irradiance_sh.inc.glsl"

layout(local_size_x = 32) in;
layout(binding = 0) uniform sampler2DArray sourceImage;
layout(binding = 1, std430) buffer Partials { vec4 sums[]; };
layout(binding = 2, rgba32f) uniform writeonly image2D coefficients;
layout(push_constant) uniform BakeParams {
    uint groupsPerLayer;
    uint projection;
    uint reduce;
};

shared vec4 scratch[32][SH_L4_COUNT + 2];
const float hotspotThreshold = 65504.0;

void reduceScratch(uint lane, int terms) {
    barrier();
    for (uint stride = gl_WorkGroupSize.x / 2; stride > 0; stride /= 2) {
        if (lane < stride) {
            for (int i = 0; i < terms; ++i) {
                scratch[lane][i] += scratch[lane + stride][i];
            }
        }
        barrier();
    }
}

vec3 sampleDirection(uvec3 texel, uvec2 size, out float weight) {
    if (projection == 0) {
        vec2 uv = (vec2(texel.xy) + 0.5) * (2.0 / vec2(size)) - 1.0;
        float invLength = inversesqrt(1.0 + dot(uv, uv));
        // Midpoint quadrature of the cubemap's solid-angle Jacobian.
        weight = (4.0 / (float(size.x) * float(size.y))) * invLength * invLength * invLength;
        return getCubemapDir(texel, vec2(size));
    }
    bool openExr = projection == 2;
    vec2 stepUV = 1.0 / vec2(openExr ? max(size - 1u, uvec2(1)) : size);
    vec2 uv = (vec2(texel.xy) + (openExr ? 0.0 : 0.5)) * stepUV;
    vec2 width = stepUV;
    float midpoint = uv.y;
    if (openExr) {
        if (texel.x == 0 || texel.x == size.x - 1u) {
            width.x *= 0.5;
        }
        if (size.y == 1) {
            uv.y = midpoint = 0.5;
        } else if (texel.y == 0 || texel.y == size.y - 1u) {
            width.y *= 0.5;
            midpoint += (texel.y == 0 ? 0.5 : -0.5) * width.y;
        }
    }
    weight = TwoPI * width.x * 2.0 * sin(PI * midpoint) * sin(0.5 * PI * width.y);
    float theta = PI * uv.y;
    float phi = TwoPI * (uv.x - 0.5);
    float sine = sin(theta);
    return openExr ? vec3(-sin(phi) * sine, cos(theta), cos(phi) * sine)
                   : vec3(cos(phi) * sine, cos(theta), sin(phi) * sine);
}

void projectTile(uint lane, uvec2 sourceSize, uint partialCount) {
    const int count = shCoefficientCount;
    vec3 skySH[SH_L4_COUNT];
    vec3 excessSH[SH_L4_COUNT];
    vec3 energy = vec3(0.0);
    vec4 moment = vec4(0.0);
    for (int i = 0; i < count; ++i) {
        skySH[i] = vec3(0.0);
        excessSH[i] = vec3(0.0);
    }
    // Subdivide very small cube faces so a constant one-texel cube also integrates the higher bands accurately.
    uvec2 size = projection == 0 ? sourceSize * max(uvec2(1), (31u + sourceSize) / sourceSize) : sourceSize;
    uint step = groupsPerLayer * gl_WorkGroupSize.x;
    for (uint index = gl_GlobalInvocationID.x; index < size.x * size.y; index += step) {
        uvec3 texel = uvec3(index % size.x, index / size.x, gl_WorkGroupID.z);
        float weight;
        vec3 direction = sampleDirection(texel, size, weight);
        uvec2 sourceXY = texel.xy * sourceSize / size;
        vec3 radiance = texelFetch(sourceImage, ivec3(sourceXY, texel.z), 0).rgb;
        vec3 sky = min(radiance, vec3(hotspotThreshold));
        vec3 weightedSky = sky * weight;
        float basis[SH_L4_COUNT];
        irradiancePolynomial(direction, basis);
        for (int i = 0; i < count; ++i) {
            skySH[i] += weightedSky * basis[i];
        }
        if (any(greaterThan(radiance, vec3(hotspotThreshold)))) {
            vec3 excess = (radiance - sky) * weight;
            energy += excess;
            float luminance = dot(excess, vec3(0.2126, 0.7152, 0.0722));
            moment += vec4(direction, 1.0) * luminance;
            for (int i = 0; i < count; ++i) {
                excessSH[i] += excess * basis[i];
            }
        }
    }
    for (int i = 0; i < count; ++i) {
        scratch[lane][i] = vec4(skySH[i], 0.0);
    }
    scratch[lane][count] = vec4(energy, 0.0);
    scratch[lane][count + 1] = moment;
    int skyTerms = count + 2;
    reduceScratch(lane, skyTerms);
    uint base = (gl_WorkGroupID.z * groupsPerLayer + gl_WorkGroupID.x) * partialCount;
    if (lane == 0) {
        for (int i = 0; i < skyTerms; ++i) {
            sums[base + i] = scratch[0][i];
        }
    }
    for (int i = 0; i < count; ++i) {
        scratch[lane][i] = vec4(excessSH[i], 0.0);
    }
    reduceScratch(lane, count);
    if (lane == 0) {
        for (int i = 0; i < count; ++i) {
            sums[base + skyTerms + i] = scratch[0][i];
        }
    }
}

void reduceTiles(uint lane, uint layers, uint partialCount) {
    const int count = shCoefficientCount;
    uint term = gl_WorkGroupID.x;
    vec4 sum = vec4(0.0);
    vec4 excess = vec4(0.0);
    vec4 moment = vec4(0.0);
    for (uint tile = lane; tile < groupsPerLayer * layers; tile += gl_WorkGroupSize.x) {
        uint base = tile * partialCount;
        sum += sums[base + term];
        moment += sums[base + count + 1u];
        if (term < count) {
            excess += sums[base + count + 2u + term];
        }
    }
    scratch[lane][0] = sum;
    scratch[lane][1] = excess;
    scratch[lane][2] = moment;
    reduceScratch(lane, 3);

    if (lane == 0) {
        vec3 result = scratch[0][0].rgb;
        moment = scratch[0][2];
        float momentLength = length(moment.xyz);
        // Reject diffuse excess and separated sources with a spread equivalent to more than two degrees.
        bool compact = momentLength > 0.0 && momentLength >= moment.w * cos(radians(2.0));
        if (term < count) {
            if (!compact) {
                result += scratch[0][1].rgb;
            }
            // Clamped-cosine convolution divided by pi, matching the cubemap bake.
            float kernel = term == 0 ? 1.0 : term < 4 ? 2.0 / 3.0 : term < SH_L2_COUNT ? 0.25 : -1.0 / 24.0;
            // Apply one normalization for projection and one for reconstruction.
            float normalization = SH_NORMALIZATION[term];
            result *= kernel * (normalization * normalization);
        } else if (compact) {
            result = term == count ? result / PI : moment.xyz / momentLength;
        } else {
            result = vec3(0.0);
        }
        imageStore(coefficients, ivec2(term, 0), vec4(result, 0.0));
    }
}

void main() {
    uint lane = gl_LocalInvocationID.x;
    uvec3 sourceSize = uvec3(textureSize(sourceImage, 0));
    uint partialCount = 2u * shCoefficientCount + 2u;
    if (reduce != 0) {
        reduceTiles(lane, sourceSize.z, partialCount);
    } else {
        projectTile(lane, sourceSize.xy, partialCount);
    }
}
