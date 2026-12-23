#version 450
#extension GL_KHR_shader_subgroup_basic : require

layout(early_fragment_tests) in;
layout(set = 0, binding = 9, std430) buffer Visibility {
    uint visible;
};

void main() {
    // Helpers cannot publish storage writes. Exclude them before election.
    if (gl_HelperInvocation) return;
    if (subgroupElect()) atomicOr(visible, 1u);
}
