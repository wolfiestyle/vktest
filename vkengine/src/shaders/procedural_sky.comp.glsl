#version 450
#include "cubemap.inc.glsl"
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(binding = 0, rgba16f) uniform writeonly imageCube outputTex;

layout(push_constant) uniform Sky {
    vec4 skyColor;
    vec4 horizonColor;
    vec4 groundColorAndSoftness;
    vec4 sunDirection;
    vec4 sunRadiance;
} params;

void main() {
    ivec2 size = imageSize(outputTex);
    if (any(greaterThanEqual(gl_GlobalInvocationID.xy, uvec2(size)))) {
        return;
    }

    vec3 direction = getCubemapDir(gl_GlobalInvocationID, size);
    float height = direction.y;
    float softness = params.groundColorAndSoftness.w;
    vec3 sky = mix(params.horizonColor.rgb, params.skyColor.rgb, pow(max(height, 0.0), 0.32));
    vec3 ground = mix(params.horizonColor.rgb, params.groundColorAndSoftness.rgb, smoothstep(0.0, 0.24, -height));
    vec3 radiance = mix(ground, sky, smoothstep(-softness, softness, height));

    float sunAlignment = max(dot(direction, params.sunDirection.xyz), 0.0);
    float glow = pow(sunAlignment, 64.0) * smoothstep(0.0, softness, height);
    radiance += params.sunRadiance.rgb * glow;
    // Keep even extreme input radiances representable in the half-float cubemap.
    imageStore(outputTex, ivec3(gl_GlobalInvocationID), vec4(min(radiance, vec3(65504.0)), 1.0));
}
