#include "mesh_material.inc.glsl"

// Match MeshAlphaMode in renderer.rs.
layout(constant_id = 1) const uint ALPHA_MODE = 0u;
const uint ALPHA_MASK = 1u;
const uint ALPHA_BLEND = 2u;

void applyAlphaMask(float alpha) {
    if (ALPHA_MODE == ALPHA_MASK && alpha < material.alpha_cutoff) {
        discard;
    }
}

vec4 meshOutputColor(vec3 color, float alpha) {
    return ALPHA_MODE == ALPHA_BLEND ? vec4(color * alpha, alpha) : vec4(color, 1.0);
}
