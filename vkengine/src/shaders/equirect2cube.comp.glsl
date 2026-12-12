#version 450
#include "cubemap.inc.glsl"
layout(local_size_x = 16, local_size_y = 16, local_size_z = 1) in;

layout(binding = 0) uniform sampler2D inputTex;
layout(binding = 1) uniform writeonly imageCube outputTex;

layout(push_constant) uniform Projection {
    uint openExrLatlong;
};

vec2 cubemapDirToEquirect(vec3 dir) {
    // Odd-sized faces can sample directly at a pole, where longitude is arbitrary.
    float longitude = all(equal(dir.xz, vec2(0.0))) ? 0.0 : atan(dir.z, dir.x);
    return vec2(
        0.5 + longitude / TwoPI,
        acos(dir.y) / PI
    );
}

vec2 cubemapDirToOpenExr(vec3 dir) {
    // OpenEXR puts +Z at longitude zero and its poles and seam at texel centers.
    float longitude = dir.z == 0.0 ? sign(dir.x) * (PI * 0.5) : atan(dir.x, dir.z);
    return vec2(
        0.5 - longitude / TwoPI,
        acos(dir.y) / PI
    );
}

void main() {
    ivec2 size = imageSize(outputTex);
    if (any(greaterThanEqual(gl_GlobalInvocationID.xy, uvec2(size)))) {
        return;
    }

    vec3 dir = getCubemapDir(gl_GlobalInvocationID, size);
    vec2 uv;
    if (openExrLatlong != 0) {
        uv = cubemapDirToOpenExr(dir);
        vec2 inputSize = vec2(textureSize(inputTex, 0));
        uv = (uv * (inputSize - 1.0) + 0.5) / inputSize;
    } else {
        uv = cubemapDirToEquirect(dir);
    }
    vec4 color = texture(inputTex, uv);
    imageStore(outputTex, ivec3(gl_GlobalInvocationID), color);
}
