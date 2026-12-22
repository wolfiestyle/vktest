#define DRAW_RECORD_INDEX frag.draw_index
#include "mesh_material.inc.glsl"

// Match MeshAlphaMode in renderer.rs.
layout(constant_id = 1) const uint ALPHA_MODE = 0u;
layout(constant_id = 2) const bool linearHdr = false;
const uint ALPHA_MASK = 1u;
const uint ALPHA_BLEND = 2u;

layout(set = 1, binding = 0) uniform sampler material_samplers[];
layout(set = 1, binding = 1) uniform texture2D material_images[];

// Each draw uses one record, so its descriptor indices are dynamically uniform.
#define MATERIAL_TEXTURE(slot) sampler2D( \
    material_images[bindless_material.image_indices[slot]], \
    material_samplers[bindless_material.sampler_indices[slot]])
#define texColor MATERIAL_TEXTURE(0)
#define texMetalRough MATERIAL_TEXTURE(1)
#define texNormal MATERIAL_TEXTURE(2)
#define texEmissive MATERIAL_TEXTURE(3)
#define texOcclusion MATERIAL_TEXTURE(4)
#define texTransmission MATERIAL_TEXTURE(5)
#define texThickness MATERIAL_TEXTURE(6)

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
        // Opaque glass shares the blend pipeline but ignores authored base alpha.
        if ((draw_record.shading_flags & OPAQUE_TRANSMISSION) != 0u)
            alpha = 1.0;
        // Retain some shaded surface color when alpha blending stands in for optical transmission.
        const float fullyTransmissiveOpacity = 0.15;
        float transmission = meshTransmission(transmissionUV) * (1.0 - clamp(metallic, 0.0, 1.0));
        alpha *= mix(1.0, fullyTransmissiveOpacity, transmission);
    }
    return vec4(color * alpha, alpha);
}
