#include "mesh_material.inc.glsl"

// Match MeshAlphaMode in renderer.rs.
layout(constant_id = 1) const uint ALPHA_MODE = 0u;
layout(constant_id = 2) const bool linearHdr = false;
const uint ALPHA_MASK = 1u;
const uint ALPHA_BLEND = 2u;

layout(set = 1, binding = 6) uniform sampler2D texTransmission;

void applyAlphaMask(float alpha) {
    if (ALPHA_MODE == ALPHA_MASK && alpha < material.alpha_cutoff) {
        discard;
    }
}

float meshCoverage(float baseAlpha) {
    return ALPHA_MODE == ALPHA_BLEND ? baseAlpha : 1.0;
}

float meshTransmission(vec2 transmissionUV) {
    return clamp(material.transmission_factor * texture(texTransmission, transmissionUV).r, 0.0, 1.0);
}

vec4 meshOutputColor(vec3 color, float baseAlpha, float metallic, vec2 transmissionUV) {
    float alpha = meshCoverage(baseAlpha);
    if (material.transmission_factor > 0.0) {
        // Approximate optical transmission with the existing premultiplied blend pass.
        alpha *= 1.0 - meshTransmission(transmissionUV) * (1.0 - clamp(metallic, 0.0, 1.0));
    }
    return vec4(color * alpha, alpha);
}
