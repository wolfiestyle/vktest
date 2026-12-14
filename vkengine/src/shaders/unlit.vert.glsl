#version 450
#include "mesh_vertex.inc.glsl"

layout(location = 0) out FragOut {
    vec4 Color;
    vec2 uvColor;
    vec2 uvEmissive;
    flat uint draw_index;
} frag;

void main() {
    frag.draw_index = DRAW_RECORD_INDEX;
    gl_Position = world_to_clip * (transformMatrix(frame_draw.y) * vec4(inPosition, 1.0));
    gl_PointSize = 1.0;
    frag.Color = linearVertexColor();
    frag.uvColor = materialUV(0, uv_transforms.base_color);
    frag.uvEmissive = unlitEmissiveEnabled() ? materialUV(3, uv_transforms.emissive) : vec2(0.0);
}
