#version 450
#include "mesh_frame.inc.glsl"

layout(location = 0) in vec3 inPosition;

void main() {
    uint offset = frame_records[draw_base + uint(gl_InstanceIndex)].y;
    vec4 world = transformMatrix(offset) * vec4(inPosition, 1.0);
    gl_Position = world_to_clip * world;
    gl_PointSize = 1.0;
}
