#include "scene_draw.inc.glsl"
layout(push_constant) uniform Params {
    mat4 clip;
    vec4 depth_row;
    vec4 eye;
    uint base;
    uint count;
    uint scratch;
};

uint groupIndex() {
    return gl_WorkGroupID.x + gl_WorkGroupID.y * gl_NumWorkGroups.x;
}
