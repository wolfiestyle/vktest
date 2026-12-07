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

#ifdef SCENE_TRANSMISSION
layout(set = 2, binding = 0) uniform sampler2D opaqueScene;
#endif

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

vec3 pbrLight(vec3 N, vec3 albedo, float metallic, float roughness, float ao, float transmission) {
    // Parallel view rays for orthographic cameras, rays to the eye for perspective.
    vec3 V = normalize(view_vector - frag.Pos * perspective);
    vec3 R = reflect(-V, N);
    float NdotV = max(dot(N, V), Epsilon);
    float ior = material.ior;
    float iorRatio = (ior - 1.0) / (ior + 1.0);
    // IOR 0 gives F0 = 1 (legacy full reflection). For IOR 1, glTF's
    // Schlick approximation still produces reflections at grazing angles.
    vec3 dielectricF0 = vec3(iorRatio * iorRatio);
    vec3 F0 = mix(dielectricF0, albedo, metallic);
    float dielectricWeight = (1.0 - metallic) * float(ior != 0.0);
    float roughSq = roughness * roughness;
#ifdef SCENE_TRANSMISSION
    float dielectricTransmission = transmission * dielectricWeight;
    // Match the reference renderer's IOR scaling for transmitted roughness.
    float transmissionRoughnessScale = clamp(2.0 * (ior - 1.0), 0.0, 1.0);
    // A finite lobe keeps punctual lights well defined for perfectly smooth glass.
    const float minimumRoughness = 0.0625;
    float directRoughSq = max(roughSq, minimumRoughness * minimumRoughness);
    float transmissionRoughSq = max(roughSq * transmissionRoughnessScale, minimumRoughness * minimumRoughness);
#else
    float directRoughSq = roughSq;
#endif

    // direct lighting
    vec3 direct = vec3(0.0);
    for (int i = 0; i < num_lights; ++i) {
        vec3 L, radiance;
        decodeLight(lights[i], L, radiance);
#ifdef SCENE_TRANSMISSION
        float backNdotL = -dot(N, L);
        if (backNdotL > 0.0 && dielectricTransmission > 0.0) {
            // For a thin sheet, reflect the light direction through the tangent
            // plane to form the transmission half vector.
            vec3 halfSum = V + L + 2.0 * backNdotL * N;
            vec3 Ht = halfSum * inversesqrt(max(dot(halfSum, halfSum), Epsilon));
            float NDF = distributionGGX(max(dot(N, Ht), 0.0), transmissionRoughSq);
            float G = geometrySmith(backNdotL, NdotV, transmissionRoughSq);
            vec3 F = fresnelSchlick(clamp(dot(V, Ht), 0.0, 1.0), dielectricF0);
            direct += albedo * dielectricTransmission * (1.0 - F) * radiance * (NDF * G / (4.0 * NdotV));
        }
#endif
        vec3 H = normalize(V + L);

        float NdotH = max(dot(N, H), Epsilon);
        float NdotL = max(dot(N, L), Epsilon);
        float NDF = distributionGGX(NdotH, directRoughSq);
        float G = geometrySmith(NdotL, NdotV, directRoughSq);
        vec3 F = fresnelSchlick(max(dot(H, V), 0.0), F0);
        vec3 specular = (NDF * G * F) / (4.0 * NdotV * NdotL);

        vec3 kD = (1.0 - F) * dielectricWeight;
        vec3 diffuse = kD * albedo * (1.0 - transmission) * InvPI;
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

    vec3 Edss = (1.0 - FssEss - FmsEms) * dielectricWeight;
    vec3 iblDiffuse = irradiance * (albedo * Edss * (1.0 - transmission) + FmsEms);
    vec3 iblSpec = radiance * FssEss;
    vec3 ambient = iblDiffuse * ao + iblSpec;

#ifdef SCENE_TRANSMISSION
    if (dielectricTransmission > 0.0) {
        vec2 uv = gl_FragCoord.xy / vec2(textureSize(opaqueScene, 0));
        float mip = roughness * transmissionRoughnessScale * float(textureQueryLevels(opaqueScene) - 1);
        mip += material.transmission_lod_bias * smoothstep(0.0, 1.0, mip);
        vec3 background = textureLod(opaqueScene, uv, mip).rgb;
        ambient += background * albedo * max(Edss, vec3(0.0)) * transmission;
    }
#endif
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
#ifdef SCENE_TRANSMISSION
    float transmission = meshTransmission(frag.uvTransmission);
    vec3 radiance = pbrLight(normal, albedo.rgb, clamp(metalrough.r, 0.0, 1.0), clamp(metalrough.g, 0.0, 1.0), occlusion, transmission) + emissive;
    float coverage = meshCoverage(albedo.a);
    outColor = vec4(radiance * coverage, coverage);
#else
    vec3 radiance = pbrLight(normal, albedo.rgb, metalrough.r, metalrough.g, occlusion, 0.0) + emissive;
    vec3 color = linearHdr ? radiance : tonemapReinhard(radiance);
    outColor = meshOutputColor(color, albedo.a, metalrough.r, frag.uvTransmission);
#endif
}
