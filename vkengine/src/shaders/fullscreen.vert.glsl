#version 450
#include "fullscreen_triangle.inc.glsl"

void main() {
    gl_Position = fullscreenTrianglePosition(gl_VertexIndex, 0.0);
}
