#version 450
layout(constant_id = 0) const bool targetIsSrgb = false;
layout(binding = 0) uniform sampler2D texSampler;

layout(location = 0) in vec4 fragColor;
layout(location = 1) in vec2 fragTexCoord;

layout(location = 0) out vec4 outColor;

vec3 srgb_to_linear(vec3 srgb) {
    bvec3 cutoff = greaterThan(srgb, vec3(0.04045));
    vec3 lower = srgb / 12.92;
    vec3 higher = pow((srgb + 0.055) / 1.055, vec3(2.4));
    return mix(lower, higher, cutoff);
}

void main() {
    // egui supplies gamma-encoded premultiplied colors for both inputs.
    vec4 color = texture(texSampler, fragTexCoord) * fragColor;
    // Vulkan blends in linear space for sRGB attachments and encodes RGB on write.
    outColor = vec4(targetIsSrgb ? srgb_to_linear(color.rgb) : color.rgb, color.a);
}
