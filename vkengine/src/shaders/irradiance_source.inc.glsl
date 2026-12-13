#include "cubemap.inc.glsl"

const vec3 luminanceWeights = vec3(0.2126, 0.7152, 0.0722);

vec3 sampleDirection(uvec3 texel, uvec2 size, uint projection, out float weight) {
    if (projection == 0) {
        vec2 uv = (vec2(texel.xy) + 0.5) * (2.0 / vec2(size)) - 1.0;
        float invLength = inversesqrt(1.0 + dot(uv, uv));
        // Midpoint quadrature of the cubemap's solid-angle Jacobian.
        weight = (4.0 / (float(size.x) * float(size.y))) * invLength * invLength * invLength;
        return getCubemapDir(texel, vec2(size));
    }
    bool openExr = projection == 2;
    vec2 stepUV = 1.0 / vec2(openExr ? max(size - 1u, uvec2(1)) : size);
    vec2 uv = (vec2(texel.xy) + (openExr ? 0.0 : 0.5)) * stepUV;
    vec2 width = stepUV;
    float midpoint = uv.y;
    if (openExr) {
        if (texel.x == 0 || texel.x == size.x - 1u) {
            width.x *= 0.5;
        }
        if (size.y == 1) {
            uv.y = midpoint = 0.5;
        } else if (texel.y == 0 || texel.y == size.y - 1u) {
            width.y *= 0.5;
            midpoint += (texel.y == 0 ? 0.5 : -0.5) * width.y;
        }
    }
    weight = TwoPI * width.x * 2.0 * sin(PI * midpoint) * sin(0.5 * PI * width.y);
    float theta = PI * uv.y;
    float phi = TwoPI * (uv.x - 0.5);
    float sine = sin(theta);
    return openExr ? vec3(-sin(phi) * sine, cos(theta), cos(phi) * sine)
                   : vec3(cos(phi) * sine, cos(theta), sin(phi) * sine);
}

uvec2 projectionSize(uvec2 sourceSize, uint projection) {
    // Subdivide small cube faces to integrate the higher bands accurately.
    return projection == 0 ? sourceSize * max(uvec2(1), (31u + sourceSize) / sourceSize) : sourceSize;
}

vec3 sampleRadiance(sampler2DArray sourceImage, uvec3 texel, uvec2 size, uvec2 sourceSize) {
    uvec2 sourceXY = texel.xy * sourceSize / size;
    return texelFetch(sourceImage, ivec3(sourceXY, texel.z), 0).rgb;
}
