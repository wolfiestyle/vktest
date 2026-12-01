#version 450
#include "mesh_vertex.inc.glsl"

layout(location = 0) out vec4 fragColor;
layout(location = 1) out vec2 uvColor;
layout(location = 2) out vec2 uvEmissive;

void main() {
    gl_Position = mvp * vec4(inPosition, 1.0);
    gl_PointSize = 1.0;
    fragColor = linearVertexColor();
    uvColor = materialUV(0, uv_transforms.base_color);
    uvEmissive = materialUV(3, uv_transforms.emissive);
}
