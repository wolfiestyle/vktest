#version 450
#include "irradiance_source.inc.glsl"

layout(local_size_x = 8, local_size_y = 8) in;

struct RadianceBin {
    vec4 energy;
    vec4 meanDirection;
};

layout(binding = 0) uniform sampler2DArray sourceImage;
layout(binding = 1, std430) buffer RadianceBins { RadianceBin bins[]; };
layout(binding = 2) uniform writeonly imageCube outputTex;
layout(push_constant) uniform BakeParams {
    uvec2 binsPerLayer;
    uint projection;
    uint integrate;
};

void buildBin(uvec3 bin, uvec2 sourceSize) {
    if (any(greaterThanEqual(bin.xy, binsPerLayer))) {
        return;
    }
    uvec2 size = projectionSize(sourceSize, projection);
    uvec2 begin = bin.xy * size / binsPerLayer;
    uvec2 end = (bin.xy + 1u) * size / binsPerLayer;
    vec3 energy = vec3(0.0);
    vec3 moment = vec3(0.0);
    float luminance = 0.0;
    for (uint y = begin.y; y < end.y; ++y) {
        for (uint x = begin.x; x < end.x; ++x) {
            uvec3 texel = uvec3(x, y, bin.z);
            float solidAngle;
            vec3 direction = sampleDirection(texel, size, projection, solidAngle);
            vec3 weightedRadiance = sampleRadiance(sourceImage, texel, size, sourceSize) * solidAngle;
            float weight = max(dot(weightedRadiance, luminanceWeights), 0.0);
            energy += weightedRadiance;
            moment += direction * weight;
            luminance += weight;
        }
    }
    // Keep the luminance-weighted first moment so small lights retain their direction within the bin.
    // Leave the mean vector unnormalized to preserve its cosine average when the whole bin is visible.
    float unused;
    vec3 meanDirection = luminance > 0.0
        ? moment / luminance
        : sampleDirection(uvec3((begin + end) / 2u, bin.z), size, projection, unused);
    uint index = (bin.z * binsPerLayer.y + bin.y) * binsPerLayer.x + bin.x;
    bins[index] = RadianceBin(vec4(energy, 0.0), vec4(meanDirection, 0.0));
}

void integrateBins(uvec3 texel, uint count) {
    vec3 normal = getCubemapDir(texel, vec2(imageSize(outputTex)));
    vec3 irradiance = vec3(0.0);
    for (uint index = 0; index < count; ++index) {
        RadianceBin bin = bins[index];
        irradiance += bin.energy.rgb * max(dot(normal, bin.meanDirection.xyz), 0.0);
    }
    imageStore(outputTex, ivec3(texel), vec4(irradiance / PI, 1.0));
}

void main() {
    uvec3 sourceSize = uvec3(textureSize(sourceImage, 0));
    if (integrate == 0u) {
        buildBin(gl_GlobalInvocationID, sourceSize.xy);
    } else {
        integrateBins(gl_GlobalInvocationID, binsPerLayer.x * binsPerLayer.y * sourceSize.z);
    }
}
