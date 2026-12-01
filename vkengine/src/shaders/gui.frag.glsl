#version 450
#include "srgb.inc.glsl"

layout(constant_id = 0) const bool targetIsSrgb = false;
layout(binding = 0) uniform sampler2D texSampler;

layout(location = 0) in vec4 fragColor;
layout(location = 1) in vec2 fragTexCoord;

layout(location = 0) out vec4 outColor;

void main() {
    // egui supplies gamma-encoded premultiplied colors for both inputs.
    vec4 color = texture(texSampler, fragTexCoord) * fragColor;
    // Vulkan blends in linear space for sRGB attachments and encodes RGB on write.
    outColor = vec4(targetIsSrgb ? srgbToLinear(color.rgb) : color.rgb, color.a);
}
