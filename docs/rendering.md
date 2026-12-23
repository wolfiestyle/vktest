# Rendering a scene

[Overview](../README.md) · [Frame lifecycle](architecture.md#frame-lifecycle) · [Viewer options](usage.md#graphics-and-diagnostics)

A frame has three separate geometry decisions. LOD chooses a representation.
Frustum culling decides which ranges could reach the screen. Sorting changes
the order in which the GPU visits surviving ranges. Only the first two
decisions can remove work from the draw list.

```mermaid
flowchart TD
    A[Camera and instances] --> B[CPU selects LOD]
    B --> C[Opaque and masked]
    C --> D[GPU frustum test]
    D --> E[Optional opaque sort]
    E --> F[Indexed indirect draws]
    B --> G[Blended and transmissive]
    G --> H[CPU frustum test and ordering]
    F --> I[Scene color and depth]
    I --> J[Transparent passes]
    H --> J
    J --> K[Composite or direct output]
```

## Meshlets and batches

At upload, [the partitioner](../vkengine/src/scene/cluster.rs) passes each
eligible primitive's indices and vertex positions to the spatial builder
in `meshoptimizer-rs`. It expands the builder's local vertex references
back into the original index format and computes a local axis-aligned
bounding box (AABB) for each meshlet. Shared source index ranges are
copied before rewriting to protect other users of the same indices.

A meshlet here is an indexed draw range. The renderer uses conventional
vertex and fragment shaders. Meshlets share vertex and material data.
The default limits are 256 unique vertices and 256 triangles. These limits
do not constrain world-space dimensions. A wall made of two triangles can
span an entire room because partitioning never cuts a triangle.

Bounded opaque and alpha-masked triangle lists are eligible. Lines, points,
blended and transmissive geometry and primitives without bounds keep their
ranges. A failed partition falls back to the source draw. The debug palette
in [upload.rs](../vkengine/src/scene/upload.rs) assigns unlit materials
without duplicating vertices along cluster boundaries.

![A sci-fi helmet with colored patches showing individual meshlets](images/helmet-meshlets.png)

*Meshlets on [SciFiHelmet](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/SciFiHelmet)
by Michael Pavlovic, converted to glTF by Norbert Nopper (CC0).
[Reproduce this view with `--cluster-colors`](usage.md#visualize-meshlets).*

[Opaque scene preparation](../vkengine/src/scene/mesh.rs) groups compatible
draws by bindings, pipeline variant, cull mode and winding. Equal state
preserves scene order. A batch can issue many indexed commands with one
indirect call. Smaller ranges allow finer rejection and ordering but require
more candidates, bounds tests and command slots.

Each mesh command buffer tracks the bound pipeline, front face and cull
mode across binding groups. Changing model buffers still starts a new
indirect batch, but only changed state is set again. The viewport and
scissor are set once per mesh recording.

Double-sided triangles use a common counterclockwise front face so mirrored
and regular instances can share opaque and transparent batches. The PBR
shader uses the transform determinant sign to correct facing after normal
mapping. Backface-culled geometry, including materials with nonzero volume
thickness, still selects winding per instance.

## Authored geometry LOD

Node visibility and application enablement are inherited independently.
Both must permit drawing, along with the per-mesh override. This test
applies to CPU blend preparation, indirect records and visible bounds.
Detached alternatives inherit the high root's visibility and enablement
so a distance switch cannot reveal a hidden object. Their transforms
remain relative to the high root's parent.

The [prefab builder](../vkengine/src/model/lod.rs) expands node-based
`MSFT_lod` groups. Each level can replace an entire subtree, changing
mesh counts, materials and blending. All levels are resident. A tiled
terrain can switch tiles independently if each has its own group.

[Selection](../vkengine/src/scene/detail.rs) runs on the CPU. It unions
the transformed bounds of the full-detail instances, even when a lower
level is active. Using the same reference every frame avoids changing
the switching threshold when the alternative has smaller bounds.

1. Enclose the union box in a sphere with radius half its diagonal.
2. Estimate the projected diameter as a fraction of viewport height.
   For view-projection matrix `M`, the fraction is
   `radius × length(M.row(1).xyz) / clip_center.w`. Missing bounds or a
   sphere crossing the eye plane select full detail.
3. Pick the first level whose minimum coverage is met. For thresholds
   `[0.5, 0.25, 0.0]`, a diameter covering 30% of the viewport selects
   the middle level. A positive final cutoff can hide the entire group.

The importer reads `extras.MSFT_screencoverage`. Missing or invalid hints
default to 50%, 25% and so on with a final zero. Selection applies to
GPU opaque and masked records and CPU blend preparation. Probe captures
keep the original full-detail records.

For the camera, the renderer [reuses record buffers](../vkengine/src/scene/mesh/lod.rs)
across LOD switches. It shares a matching buffer or patches only the
four-byte visibility flags that differ in a free buffer. If all copies
are still in flight, it initializes a new one. Transform and layout changes
invalidate these copies. A scene at full detail can use the probe records
directly.
See [native LOD groups](../vkengine/README.md#native-lod-groups).

## Frustum culling

The [CPU test](../vkengine/src/scene/frustum.rs) for transparent geometry
and [compute shader](../vkengine/src/shaders/scene_cull.comp.glsl) for
opaque and masked geometry use the same Vulkan clip volume.
In homogeneous coordinates, x and y range from −w to w and z from 0 to w.

Extract six planes from the local-to-clip matrix. For each plane, choose
the box corner farthest along the inward normal. If even that corner is
outside beyond the floating-point tolerance, reject the box. Otherwise
keep testing. A touching box survives. Missing bounds keep an enabled
candidate eligible. This conservative test can keep a box near a frustum
corner or behind a wall. Frustum culling alone cannot detect occlusion.

The compute shader processes 64 candidates per workgroup. Each candidate
gets a command with instance count one or zero. The first instance
identifies its draw record. The workgroup also reduces visible counts and
triangle totals for later reporting. Rendering consumes the command buffer
directly without waiting for a CPU visibility readback.

## Front-to-back sorting

Sorting defaults to off. Drawing near opaque surfaces first can let depth
testing reject fragments before expensive shading. The compute cost is
paid even when little geometry overlaps. Compare [total GPU time](profiling.md#timing-boundaries)
on the views that matter.

The [sort plan](../vkengine/src/scene/sorting.rs) works inside each
existing opaque triangle batch with at least two draws. This preserves
state grouping and leaves masked, blended and transmissive ordering alone.

1. **Estimate depth.** [Key generation](../vkengine/src/shaders/sort_keys.comp.glsl)
   uses box center depth if the depth radius is at most 25% of center
   depth or no samples exist. A large box can reach behind the camera
   even when its visible surface is far away. For these wide depth ranges
   the shader considers up to 32 area-weighted local surface samples.
   It keeps in-frustum points facing the camera where facing applies,
   takes the lower median depth and falls back to center on a miss.
2. **Assign buckets.** [The sort shader](../vkengine/src/shaders/sort.comp.glsl)
   reduces the farthest finite visible depth per batch. It scales
   `log2(1 + depth)` into 30 buckets. Two additional bins handle nonfinite
   keys and culled commands.
3. **Scatter stably.** Histograms and ranks in blocks of 128 give equal-key
   draws deterministic input order across the batch. The key temporarily
   occupies the first-index field. Scatter restores the original indexed
   range and retains the command's draw identity. Culled slots stay empty.

[Sample generation](../vkengine/src/scene/sorting/samples.rs) caches
256 bytes per sampled primitive on the CPU, shared across instances,
with one uploaded copy per active scene layout. Enabling sorting after
upload may require a geometry readback. Disabling it releases caches as
in-flight references retire. Exceeding the sample table limit falls back
to center depths. Insufficient command or scratch space can skip sorting.
An inaccurate key affects overdraw and never rejects a candidate.

## Depth and lighting

The engine uses reverse depth with floating-point depth attachments.
Near maps to 1 and far to 0, with a far clear value of 0. The forward
path uses the opposite convention. Projection, clear and comparison must
agree. The homogeneous frustum inequalities stay the same.

[The PBR shader](../vkengine/src/shaders/pbr.frag.glsl) combines
metallic-roughness materials, normal maps, punctual lights, emissive
contributions and environment lighting. [Shared BRDF functions](../vkengine/src/shaders/pbr.inc.glsl)
implement GGX and Schlick terms. The unlit path bypasses PBR lighting.

[Environment baking](../vkengine/src/baker.rs) prepares diffuse irradiance,
a prefiltered reflection cubemap and a BRDF lookup texture. Diffuse light
can use a cubemap or spherical harmonics. Roughness selects a reflection
mip. This moves environment integration out of the per-fragment path.

## Irradiance probes

[Experimental probes](../vkengine/src/scene/probes.rs) add spatial variation
to diffuse lighting. A uniform grid fits the visible scene bounds with
12 probes on the longest axis. The renderer captures one probe per frame,
six 16×16 faces each. Cached geometry can use up to 20.25 MiB. Opaque
and masked surfaces participate. Dynamic lights keep their existing shading.

The renderer projects skylight and computes two diffuse bounces. Alpha
channels in the coefficients encode directional sky visibility, attenuating
HDR reflections in blocked directions. There is no local reflection
replacement. Low-order visibility softens boundaries and interpolation
can leak light through walls. See [viewer controls](usage.md#lighting-and-background)
for cache invalidation and progress.

## Transparency and transmission

[Blend preparation](../vkengine/src/scene/mesh.rs) sorts primitives across
instances by view-space center depth, back to front, preserving ties.
Adjacent draws can batch across meshes when their GPU buffer bindings,
material table, frame data and draw state match. This preserves compositing
order. Center depth can be ambiguous for large intersecting surfaces.

With HDR compositing, transmission in the camera frustum can request a
[scene color snapshot](../vkengine/src/engine/offscreen.rs). At the end of
opaque rendering, a [visibility test](../vkengine/src/scene/mesh/transmission_visibility.rs)
replays only the indirect batches that sample the snapshot. It tests their
geometry against opaque depth without writing color or depth. One surviving
fragment per subgroup sets a shared flag for the frame. The test skips
material evaluation, so a fully masked surface can still count as visible.

A [compute shader](../vkengine/src/shaders/transmission_patch.comp.glsl)
reads the flag and writes an indirect dispatch for each snapshot level.
If no transmission passes the depth test, it sets the Z workgroup count
to zero and clears the instance counts for transmissive draws and snapshot
redraws. Ordinary blends in the final pass keep their original commands.
The CPU still records the passes and reports the submitted batch counts.
Layer clears and any attachment resolve still execute.

When ordinary blends contribute to the snapshot, the renderer redraws them
into a transparent black layer using the opaque depth buffer. The layer
stores premultiplied color and accumulated opacity. A compute shader
composites it over the opaque scene per sample, then averages the samples
and writes the first mip level.
This keeps the original scene intact for the final transparent pass.

Without a redraw, the shader reads only opaque color. On Apple platforms
the renderer uses an attachment resolve for this case with MSAA.
Compute filtering generates the remaining mip levels in both cases.

The shader samples the snapshot along the transmission direction with
roughness-dependent filtering. Depth-writing transmissive draws precede
alpha blends. Without a snapshot, opaque transmissive draws share the PBR
blend pipeline with ordinary alpha blends. A per-draw flag gives opaque
glass full coverage before transmission reduces its opacity. Masked glass
keeps its alpha cutoff and a separate pipeline.

[SceneRenderer](../vkengine/src/scene.rs) reports the latest completed
transmission result through `PrimitiveVisibility::transmission` and
`transmission_passes()`. The viewer shows `inactive` when there are no
candidates, `culled` when all candidates fail the GPU depth test, and
`snapshot` with the enabled operations when any pass. The result can lag
the camera by several frames. Recorded batch counts include culled draws.
The viewer shows `alpha fallback` when rendering glass without a snapshot.

The HDR path applies exposure and tone
mapping in the [composite shader](../vkengine/src/shaders/composite.frag.glsl)
before presentation. The direct path skips that intermediate HDR target.
