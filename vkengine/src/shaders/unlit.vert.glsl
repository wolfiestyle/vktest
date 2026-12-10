#version 450
#include "mesh_vertex.inc.glsl"

layout(location = 0) out FragOut {
    vec4 Color;
    vec2 uvColor;
    vec2 uvEmissive;
    vec2 uvMetalRough;
    vec2 uvTransmission;
    flat uint draw_index;
} frag;

void main() {
    frag.draw_index = DRAW_RECORD_INDEX;
    gl_Position = world_to_clip * (transformMatrix(frame_draw.y) * vec4(inPosition, 1.0));
    gl_PointSize = 1.0;
    frag.Color = linearVertexColor();
    frag.uvColor = materialUV(0, uv_transforms.base_color);
    frag.uvEmissive = unlitEmissiveEnabled() ? materialUV(3, uv_transforms.emissive) : vec2(0.0);
    frag.uvMetalRough = vec2(0.0);
    frag.uvTransmission = vec2(0.0);
    if (material.transmission_factor > 0.0) {
        frag.uvMetalRough = materialUV(1, uv_transforms.metallic_roughness);
        frag.uvTransmission = materialUV(draw_record.extension_uv_sets, TRANSMISSION_UV_SLOT, uv_transforms.transmission);
    }
}
