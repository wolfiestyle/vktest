#version 450
#include "fullscreen_triangle.inc.glsl"

layout(push_constant) uniform PushConstants {
    mat4 viewproj_inv;
    float skyboxLod;
    float exposureGain;
    float farDepth;
    uint toneMapper;
};

layout(location = 0) out vec3 eyeDirection;

void main() {
    vec4 pos = fullscreenTrianglePosition(gl_VertexIndex, farDepth);
    eyeDirection = (viewproj_inv * pos).xyz;
    gl_Position = pos;
}
