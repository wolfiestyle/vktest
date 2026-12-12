#version 450
#include "presentation.inc.glsl"

layout(constant_id = 0) const bool targetIsSrgb = true;
layout(constant_id = 2) const bool linearHdr = false;
layout(push_constant) uniform PushConstants {
    mat4 viewproj_inv;
    float skyboxLod;
    float exposureGain;
    float farDepth;
    uint toneMapper;
};

layout(binding = 0) uniform samplerCube skybox;

layout(location = 0) in vec3 eyeDirection;

layout(location = 0) out vec4 outColor;

void main() {
    vec3 radiance = textureLod(skybox, eyeDirection, skyboxLod).rgb;
    vec3 color = linearHdr ? radiance : presentHdr(radiance, targetIsSrgb, toneMapper, exposureGain);
    outColor = vec4(color, 1.0);
}
