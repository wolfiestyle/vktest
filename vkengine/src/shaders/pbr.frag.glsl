#version 450
#extension GL_EXT_nonuniform_qualifier : require
#include "pbr.inc.glsl"
#include "presentation.inc.glsl"
#include "irradiance_sh.inc.glsl"
#include "probe_volume.inc.glsl"

layout(constant_id = 0) const bool targetIsSrgb = true;

struct LightData {
    vec4 pos;   // .w: 0 = directional, 1 = point/spot
    vec4 dir;   // .w = spot_scale
    vec4 color; // .w = spot_offset
};

#include "mesh_frame.inc.glsl"

layout(set = 0, binding = 1, std140) readonly buffer LightBuffer {
    LightData lights[];
};

layout(set = 0, binding = 2) uniform samplerCube irradianceMap;
layout(set = 0, binding = 3) uniform samplerCube prefilterMap;
layout(set = 0, binding = 4) uniform sampler2D BRDF_lut;
layout(set = 0, binding = 9) uniform sampler2D irradianceSH;

#ifdef SCENE_TRANSMISSION
layout(set = 2, binding = 0) uniform sampler2D opaqueScene;
layout(push_constant) uniform TransmissionPass {
    float lod_bias;
} transmission_pass;
#endif


layout(location = 0) in FragIn {
    // At MSAA silhouettes the pixel center can lie outside the triangle.
    // Keep the view vector and tangent frame at the same covered location.
    centroid vec3 Pos;
    vec4 Color;
    centroid vec3 Normal;
    centroid vec4 Tangent;
    vec2 uvColor;
#ifdef VERTEX_PBR
    vec2 vertexMetalRough;
#else
    vec2 uvMetalRough;
#endif
    vec2 uvNormal;
    vec2 uvEmissive;
    vec2 uvOcclusion;
    vec2 uvTransmission;
#ifdef SCENE_TRANSMISSION
    vec2 uvThickness;
    flat uint transform_offset;
#endif
    flat uint draw_index;
#ifndef PROBE_CAPTURE
    flat float windingSign;
#endif
} frag;

#include "mesh_fragment.inc.glsl"

#ifdef PROBE_CAPTURE
layout(location = 0) out uvec2 surface;

vec2 octEncode(vec3 n) {
    n /= abs(n.x) + abs(n.y) + abs(n.z);
    return n.z >= 0.0 ? n.xy : (1.0 - abs(n.yx)) * mix(vec2(-1), vec2(1), greaterThanEqual(n.xy, vec2(0)));
}
#else
layout(location = 0) out vec4 outColor;

void decodeLight(LightData light, vec3 position, out vec3 L, out vec3 radiance) {
    float type = light.pos.w;
    vec3 dir = mix(-light.dir.xyz, light.pos.xyz - position, type);
    L = normalize(dir);
    float spot = clamp(dot(light.dir.xyz, -L) * light.dir.w + light.color.w, 0.0, 1.0);
    float attenuation = 1.0 / mix(1.0, dot(dir, dir), type);
    radiance = light.color.rgb * spot * attenuation;
}

#ifdef SCENE_TRANSMISSION
float volumePathLength(vec3 rayDirection, float thickness) {
    // The transpose of the normal matrix converts world directions back to mesh space.
    // Scale the ray to travel the specified mesh-space distance, including nonuniform scale.
    float meshUnitsPerWorldUnit = length(rayDirection * meshNormalMatrix(frag.transform_offset));
    return meshUnitsPerWorldUnit > 0.0 ? thickness / meshUnitsPerWorldUnit : 0.0;
}

vec3 sampleTransmissionMip(vec2 uv, int mip) {
    vec2 size = vec2(textureSize(opaqueScene, mip));
    vec2 f = fract(uv * size - 0.5);
    vec2 invF = 1.0 - f;

    // Pair adjacent cubic B-spline weights so each 2x2 group needs one fetch.
    vec2 outerLow = invF * invF * invF / 6.0;
    vec2 outerHigh = f * f * f / 6.0;
    vec2 innerLow = (4.0 + f * f * (3.0 * f - 6.0)) / 6.0;
    vec2 weightLow = outerLow + innerLow;
    vec2 weightHigh = 1.0 - weightLow;

    // Keep the base mip bilinear so clear transmission stays sharp.
    vec2 scale = min(float(mip), 1.0) / size;
    vec2 low = uv + (-f - outerLow / weightLow) * scale;
    vec2 high = uv + (invF + outerHigh / weightHigh) * scale;

    float lod = float(mip);
    vec3 top = mix(textureLod(opaqueScene, low, lod).rgb,
                   textureLod(opaqueScene, vec2(high.x, low.y), lod).rgb, weightHigh.x);
    vec3 bottom = mix(textureLod(opaqueScene, vec2(low.x, high.y), lod).rgb,
                      textureLod(opaqueScene, high, lod).rgb, weightHigh.x);
    return mix(top, bottom, weightHigh.y);
}

vec3 sampleTransmission(vec2 uv, float lod, int maxMip) {
    int lowerMip = int(lod);
    int upperMip = min(lowerMip + 1, maxMip);
    // Reconstruct each mip on its own texel grid to avoid seams at fractional LODs.
    vec3 lower = sampleTransmissionMip(uv, lowerMip);
    vec3 upper = sampleTransmissionMip(uv, upperMip);
    return mix(lower, upper, fract(lod));
}
#endif

vec3 pbrLight(vec3 N, vec3 albedo, float metallic, float roughness, float ao, float transmission) {
    // Parallel view rays for orthographic cameras, rays to the eye for perspective.
    vec3 V = normalize(view_vector - frag.Pos * perspective);
    // Smooth or mapped normals can face away even on a visible triangle.
    // Keep a positive view component for both reflection and BRDF evaluation.
    float NdotV = dot(N, V);
    if (NdotV < Epsilon) {
        N = normalize(N + (Epsilon - NdotV) * V);
        NdotV = dot(N, V);
    }
    // Unit vectors can round above one, making the Fresnel pow base negative.
    NdotV = min(NdotV, 1.0);
    vec3 R = reflect(-V, N);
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
    vec3 transmissionRay = vec3(0.0);
    float transmissionDistance = 0.0;
    vec3 volumeTransmittance = vec3(1.0);
    if (material.thickness_factor > 0.0) {
        // Push constants are draw-uniform, so the thickness sample can use implicit derivatives.
        float thickness = material.thickness_factor * texture(texThickness, frag.uvThickness).g;
        if (thickness > 0.0 && dielectricTransmission > 0.0) {
            vec3 rayDirection = refract(-V, N, 1.0 / ior);
            transmissionDistance = volumePathLength(rayDirection, thickness);
            transmissionRay = rayDirection * transmissionDistance;
            float attenuationDistance = material.volume_attenuation.w;
            if (transmissionDistance > 0.0 && attenuationDistance > 0.0 && !isinf(attenuationDistance)) {
                volumeTransmittance = pow(material.volume_attenuation.rgb, vec3(transmissionDistance / attenuationDistance));
            }
        }
    }
#else
    float directRoughSq = roughSq;
#endif

    // direct lighting
    vec3 direct = vec3(0.0);
    for (int i = 0; i < num_lights; ++i) {
        vec3 L, radiance;
        decodeLight(lights[i], frag.Pos, L, radiance);
#ifdef SCENE_TRANSMISSION
        if (dielectricTransmission > 0.0) {
            vec3 Lt = L;
            vec3 transmittedRadiance = radiance;
            if (transmissionDistance > 0.0 && lights[i].pos.w != 0.0) {
                decodeLight(lights[i], frag.Pos + transmissionRay, Lt, transmittedRadiance);
            }
            float backNdotL = -dot(N, Lt);
            if (backNdotL > 0.0) {
                // Reflect the light direction through the tangent plane to form the transmission half vector.
                vec3 halfSum = V + Lt + 2.0 * backNdotL * N;
                vec3 Ht = halfSum * inversesqrt(max(dot(halfSum, halfSum), Epsilon));
                float NDF = distributionGGX(max(dot(N, Ht), 0.0), transmissionRoughSq);
                float G = geometrySmith(backNdotL, NdotV, transmissionRoughSq);
                vec3 F = fresnelSchlick(clamp(dot(V, Ht), 0.0, 1.0), dielectricF0);
                direct += albedo * dielectricTransmission * (1.0 - F) * transmittedRadiance
                    * volumeTransmittance * (NDF * G / (4.0 * NdotV));
            }
        }
#endif
        vec3 H = normalize(V + L);

        float NdotH = max(dot(N, H), Epsilon);
        float NdotL = max(dot(N, L), Epsilon);
        float NDF = distributionGGX(NdotH, directRoughSq);
        float G = geometrySmith(NdotL, NdotV, directRoughSq);
        vec3 F = fresnelSchlick(clamp(dot(H, V), 0.0, 1.0), F0);
        vec3 specular = (NDF * G * F) / (4.0 * NdotV * NdotL);

        vec3 kD = (1.0 - F) * dielectricWeight;
        vec3 diffuse = kD * albedo * (1.0 - transmission) * InvPI;
        direct += (diffuse + specular) * radiance * NdotL;
    }

    // IBL
    int maxLod = textureQueryLevels(prefilterMap) - 1;
    vec3 radiance = textureLod(prefilterMap, R, roughness * maxLod).rgb;
    vec3 irradiance;
    if (shCoefficientCount == 0)
        irradiance = texture(irradianceMap, N).rgb;
    else if (textureSize(irradianceSH, 0).y > 1) {
        vec4 probe = sampleProbeVolume(irradianceSH, frag.Pos, N, R, roughness);
        irradiance = probe.rgb;
        radiance *= probe.a;
    } else
        irradiance = evaluateIrradianceSH(irradianceSH, N);
    // The bake uses index / (size - 1), so map both endpoints to texel centers.
    vec2 lutSize = vec2(textureSize(BRDF_lut, 0));
    vec2 lutUV = (vec2(NdotV, roughness) * (lutSize - 1.0) + 0.5) / lutSize;
    vec2 envBRDF = texture(BRDF_lut, lutUV).rg;

    vec3 kS = fresnelSchlickRoughness(NdotV, F0, roughness);
    vec3 FssEss = kS * envBRDF.x + envBRDF.y;
    vec3 FmsEms = multiScatterIBL(envBRDF, FssEss, F0);

    vec3 Edss = (1.0 - FssEss - FmsEms) * dielectricWeight;
    vec3 iblDiffuse = irradiance * (albedo * Edss * (1.0 - transmission) + FmsEms);
    vec3 iblSpec = radiance * FssEss;
    vec3 ambient = iblDiffuse * ao + iblSpec;

#ifdef SCENE_TRANSMISSION
    if (dielectricTransmission > 0.0) {
        vec2 snapshotPixel = gl_FragCoord.xy;
        if (transmissionDistance > 0.0) {
            vec4 exitClip = world_to_clip * vec4(frag.Pos + transmissionRay, 1.0);
            if (exitClip.w > Epsilon) {
                vec2 viewportPixel = (exitClip.xy / exitClip.w * 0.5 + 0.5) * viewport.zw;
                snapshotPixel = viewport.xy + clamp(viewportPixel, vec2(0.5), viewport.zw - 0.5);
            }
        }
        vec2 uv = snapshotPixel / vec2(textureSize(opaqueScene, 0));
        int maxMip = textureQueryLevels(opaqueScene) - 1;
        float mip = roughness * transmissionRoughnessScale * float(maxMip);
        // Ramp over enough of the mip range to keep the biased LOD increasing with roughness.
        mip += transmission_pass.lod_bias * smoothstep(0.0, 1.5, mip);
        vec3 background = sampleTransmission(uv, clamp(mip, 0.0, float(maxMip)), maxMip);
        ambient += background * volumeTransmittance * albedo * max(Edss, vec3(0.0)) * transmission;
    }
#endif
    return direct + ambient;
}

#endif

void main() {
    vec4 albedo = texture(texColor, frag.uvColor) * material.base_color * frag.Color;
    applyAlphaMask(albedo.a);
#ifdef VERTEX_PBR
    vec2 metalrough = frag.vertexMetalRough;
#else
    vec2 metalrough = texture(texMetalRough, frag.uvMetalRough).bg * material.base_pbr.bg;
#endif
#ifdef PROBE_CAPTURE
    vec3 toProbe = view_vector - frag.Pos;
    vec3 n = normalize(frag.Normal);
    if (dot(n, toProbe) < 0.0) n = -n;
    // Distance zero denotes a miss. Store the normal in the upper two bytes.
    uint distanceBits = packHalf2x16(vec2(clamp(length(toProbe), 0.000001, 65504.0), 0.0));
    surface.x = distanceBits | (packSnorm4x8(vec4(octEncode(n), 0.0, 0.0)) << 16);
    surface.y = packUnorm4x8(vec4(albedo.rgb * (1.0 - metalrough.r), 1.0));
#else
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
    normal *= gl_FrontFacing ? frag.windingSign : -frag.windingSign;
#ifdef SCENE_TRANSMISSION
    float transmission = meshTransmission(frag.uvTransmission);
    vec3 radiance = pbrLight(normal, albedo.rgb, clamp(metalrough.r, 0.0, 1.0), clamp(metalrough.g, 0.0, 1.0), occlusion, transmission) + emissive;
    float coverage = meshCoverage(albedo.a);
    outColor = vec4(radiance * coverage, coverage);
#else
    vec3 radiance = pbrLight(normal, albedo.rgb, metalrough.r, metalrough.g, occlusion, 0.0) + emissive;
    vec3 color = linearHdr ? radiance : presentHdr(radiance, targetIsSrgb, tone_mapper, exposure_gain);
    outColor = meshOutputColor(color, albedo.a, metalrough.r, frag.uvTransmission);
#endif
#endif
}
