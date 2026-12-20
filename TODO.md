# TODO

## Rendering

- [ ] Preserve authored hierarchies and support mutable prefab instances.
  Follow the [incremental plan](docs/prefabs.md#incremental-plan), starting
  with a CPU-only hierarchy and a compatibility path for flat scenes.
- [ ] Add shadow maps for punctual lights. Cache each light's map and
  invalidate it when the light or a relevant caster changes. Consider
  array layers for storage and expose shadow quality in the viewer.
  Stencil shadows remain an alternative to evaluate.
- [ ] Evaluate order-independent transparency for intersecting surfaces
  where [back-to-front sorting](docs/rendering.md#transparency-and-transmission)
  produces artifacts. Check interaction with transmission.
- [ ] Add animation playback and skinning. Evaluate a compute pass that
  deforms vertices before drawing and account for deformation in culling bounds.
- [ ] Explore baked lightmaps and array storage. Compare ray-traced baking
  or updates with the existing [environment lighting](docs/rendering.md#depth-and-lighting)
  and [irradiance probes](docs/rendering.md#irradiance-probes).

## Viewer and platform support

- [ ] Expose anisotropic filtering in [graphics settings](docs/usage.md#graphics-and-diagnostics).
  The engine already supports per-sampler anisotropy. Decide how changes
  should affect textures that are already loaded.
- [ ] Integrate OpenXR. Account for runtime requirements during Vulkan
  instance and device creation, then support XR swapchains and per-eye views.

## Experiments to revisit only with new evidence

- **Indirect draw compaction.** `experiment/portal-culling` at `d938466`
  tested compacting before sorting and using indirect counts after sorting.
  Neither improved median GPU time over fixed slots across the tested views.
  Keep zero-instance commands unless a new workload or device shows a
  bottleneck. See [timing boundaries](docs/profiling.md#timing-boundaries).
- **Depth prepass.** The opaque overdraw benchmark on
  `experiment/visibility-order` compared a full prepass with read-only
  `EQUAL` shading against preordered draws. Front-to-back won the eight-layer
  GGX cases with sorting cost excluded. A real-scene test would need to
  include ordering costs and handle alpha cutouts in the depth pass.
