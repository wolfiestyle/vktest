#include "mesh_material.inc.glsl"

layout(constant_id = 1) const bool ALPHA_MASK = false;

void applyAlphaMask(float alpha) {
    if (ALPHA_MASK && alpha < material.alpha_cutoff) {
        discard;
    }
}
