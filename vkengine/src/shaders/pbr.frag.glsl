#version 450
#include "pbr.inc.glsl"
#include "tonemap.inc.glsl"

struct LightData {
    vec4 pos;   // .w: 0 = directional, 1 = point/spot
    vec4 dir;   // .w = spot_scale
    vec4 color; // .w = spot_offset
};

layout(set = 0, binding = 0) uniform ObjectUniforms {
    mat4 mvp;
    mat4 model;
    mat4 normal_matrix;
    vec3 view_vector;
    uint num_lights;
    float model_orientation;
    float perspective;
};

layout(set = 0, binding = 1, std140) readonly buffer LightBuffer {
    LightData lights[];
};

layout(set = 0, binding = 2) uniform samplerCube irradianceMap;
layout(set = 0, binding = 3) uniform samplerCube prefilterMap;
layout(set = 0, binding = 4) uniform sampler2D BRDF_lut;

layout(set = 1, binding = 0) uniform sampler2D texColor;
layout(set = 1, binding = 1) uniform sampler2D texMetalRough;
layout(set = 1, binding = 2) uniform sampler2D texNormal;
layout(set = 1, binding = 3) uniform sampler2D texEmissive;
layout(set = 1, binding = 4) uniform sampler2D texOcclusion;

#include "mesh_fragment.inc.glsl"

layout(location = 0) in FragIn {
    vec3 Pos;
    vec4 Color;
    vec3 Normal;
    vec4 Tangent;
    vec2 uvColor;
    vec2 uvMetalRough;
    vec2 uvNormal;
    vec2 uvEmissive;
    vec2 uvOcclusion;
    vec2 uvTransmission;
} frag;

layout(location = 0) out vec4 outColor;

void decodeLight(LightData light, out vec3 L, out vec3 radiance) {
    float type = light.pos.w;
    vec3 dir = mix(-light.dir.xyz, light.pos.xyz - frag.Pos, type);
    L = normalize(dir);
    float spot = clamp(dot(light.dir.xyz, -L) * light.dir.w + light.color.w, 0.0, 1.0);
    float attenuation = 1.0 / mix(1.0, dot(dir, dir), type);
    radiance = light.color.rgb * spot * attenuation;
}

vec3 pbrLight(vec3 N, vec3 albedo, float metallic, float roughness, float ao) {
    // Parallel view rays for orthographic cameras, rays to the eye for perspective.
    vec3 V = normalize(view_vector - frag.Pos * perspective);
    vec3 R = reflect(-V, N);
    float NdotV = max(dot(N, V), Epsilon);
    vec3 F0 = mix(Fdielectric, albedo, metallic);
    float roughSq = roughness * roughness;

    // direct lighting
    vec3 direct = vec3(0.0);
    for (int i = 0; i < num_lights; ++i) {
        vec3 L, radiance;
        decodeLight(lights[i], L, radiance);
        vec3 H = normalize(V + L);

        float NdotH = max(dot(N, H), Epsilon);
        float NdotL = max(dot(N, L), Epsilon);
        float NDF = distributionGGX(NdotH, roughSq);
        float G = geometrySmith(NdotL, NdotV, roughSq);
        vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
        vec3 specular = (NDF * G * F) / (4.0 * NdotV * NdotL);

        vec3 kD = mix(vec3(1.0) - F, vec3(0.0), metallic);
        vec3 diffuse = kD * albedo * InvPI;
        direct += (diffuse + specular) * radiance * NdotL;
    }

    // IBL
    int maxLod = textureQueryLevels(prefilterMap) - 1;
    vec3 radiance = textureLod(prefilterMap, R, roughness * maxLod).rgb;
    vec3 irradiance = texture(irradianceMap, N).rgb;
    vec2 envBRDF = texture(BRDF_lut, vec2(NdotV, roughness)).rg;

    vec3 kS = fresnelSchlickRoughness(NdotV, F0, roughness);
    vec3 FssEss = kS * envBRDF.x + envBRDF.y;
    vec3 FmsEms = multiScatterIBL(envBRDF, FssEss, F0);

    vec3 Edss = mix(1.0 - FssEss - FmsEms, vec3(0.0), metallic);
    vec3 iblDiffuse = irradiance * (albedo * Edss + FmsEms);
    vec3 iblSpec = radiance * FssEss;
    vec3 ambient = iblDiffuse * ao + iblSpec;

    return direct + ambient;
}

void main() {
    vec4 albedo = texture(texColor, frag.uvColor) * material.base_color * frag.Color;
    applyAlphaMask(albedo.a);
    vec2 metalrough = texture(texMetalRough, frag.uvMetalRough).bg * material.base_pbr.bg;
    vec3 emissive = texture(texEmissive, frag.uvEmissive).rgb * material.emissive;
    float occlusion = (texture(texOcclusion, frag.uvOcclusion).r - 1.0) * material.base_pbr.r + 1.0;
    vec3 normal = normalize(frag.Normal);
    if (normalMapEnabled()) {
        vec3 normal_map = texture(texNormal, frag.uvNormal).rgb * 2.0 - 1.0;
        normal_map.xy *= material.base_pbr.w;
        vec3 T = normalize(frag.Tangent.xyz);
        T = normalize(T - dot(T, normal) * normal); // Gram-Schmidt process
        vec3 B = cross(normal, T) * frag.Tangent.w;
        normal = normalize(mat3(T, B, normal) * normal_map);
    }
    normal *= gl_FrontFacing ? 1.0 : -1.0;
    vec3 radiance = pbrLight(normal, albedo.rgb, metalrough.r, metalrough.g, occlusion) + emissive;
    vec3 color = linearHdr ? radiance : tonemapReinhard(radiance);
    outColor = meshOutputColor(color, albedo.a, metalrough.r, frag.uvTransmission);
}
