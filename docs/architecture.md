# Engine architecture

[Overview](../README.md) · [Rendering algorithms](rendering.md) · [Using vkengine](../vkengine/README.md)

The viewer owns the window, input, preferences and choice of assets. The
scene renderer turns those choices into Vulkan work. A native application
can supply a model in memory and use the same rendering path without
depending on the viewer or the glTF importer.

The [document and prefab design](prefabs.md) explains the separation
between authored scenes and mutable runtime scenes and the remaining
work on attachments and animation.

## Crate boundaries

Arrows point from a consumer to a dependency. The dashed edge is enabled
by the engine's `gltf` feature.

```mermaid
flowchart TD
    viewer[vktest] --> engine[vkengine]
    viewer --> ui[vkengine-egui]
    ui --> engine
    engine -.-> importer[gltf-import]
    importer --> shared[vktest-shared]
    engine --> shared
```

| If you are changing… | Start here |
| --- | --- |
| Input, asset replacement or startup | [Viewer event loop](../vktest/src/main.rs) and [asset coordinator](../vktest/src/asset_loading.rs) |
| File parsing or scene graph validation | [Standalone importer](../gltf-import/README.md) |
| Vertex layout, index storage or tangent packing | [Shared representations](../vktest-shared/src/) |
| Conversion from glTF to native models | [glTF adapter](../vkengine/src/gltf.rs) |
| Placement, camera selection or pass scheduling | [SceneRenderer](../vkengine/src/scene.rs) |
| Vulkan commands, submission or presentation | [Engine](../vkengine/src/engine.rs), [device](../vkengine/src/device.rs) and [swapchain](../vkengine/src/swapchain.rs) |
| egui resources and draw commands | [Overlay implementation](../vkengine-egui/src/lib.rs) |

## From file to scene

1. **Decode.** The viewer drives an asynchronous executor on an asset
   coordinator thread. Rayon workers handle CPU work such as mesh import
   and image decoding. The loader limits outstanding models, including
   decoded models waiting for upload.
2. **Prepare uploads.** The importer keeps the document and source buffers
   together while independent stages run. Image callbacks allow textures
   to enter the upload queue before the whole model is ready. The viewer
   drains texture requests on the render thread, checking its time budget
   between uploads. A large individual upload can still occupy a frame.
3. **Build the package.** [ModelData](../vkengine/src/model.rs) describes
   geometry, materials, textures and scenes with package-local IDs. The
   [prefab builder](../vkengine/src/model/prefab.rs) evaluates each native
   prefab's default pose from local transforms, then emits the existing
   flat mesh, camera and light lists in breadth-first order. Detached
   LOD alternatives inherit the selected high root's parent transform.
   Imported models retain the shared hierarchy alongside flat lists. The
   renderer can accept this data directly or reuse prepared texture uploads.
   [Scene upload](../vkengine/src/scene/upload.rs) prepares GPU resources
   and the indexed ranges used for drawing.
4. **Instantiate prefabs.** A `ModelId` identifies the uploaded package.
   The viewer creates an independent [runtime scene](../vkengine/src/scene/runtime.rs)
   for each authored prefab. An `InstanceId` identifies one occurrence
   within a world. [Placement code](../vkengine/src/scene/placement.rs)
   tracks mesh, camera and light ranges as objects move or disappear.
   Applications can select additional roots with `define_prefab` and
   [attach instances](../vkengine/src/scene/attachment.rs) within a world.
   [Node edits](../vkengine/src/scene/nodes.rs) validate affected poses
   in attachment order and refresh these ranges before returning. Camera movement alone
   does not evaluate the hierarchy.
   Legacy model-owned scenes and mesh-only placements remain available.
5. **Prepare a view.** On first render the scene builds its opaque draw
   layout. Later frames refresh changed state and apply camera-dependent
   LOD selection. Multiple instances can share the same geometry and
   materials while using different transforms and visibility flags.

## Material lifetimes

[The bindless table](../vkengine/src/scene/bindless.rs) stores sampled
images and samplers shared by loaded models. Material records reference
slots in this table. Within one model, textures with the same image view
and layout share an image slot even when their samplers differ. Draws can select different materials within an
indirect batch without binding a new texture set per primitive. Push
descriptors supply pass-specific resources such as buffers and lighting.

The renderer sizes the table once from device limits and reserves default
slots. For scale, an Apple M4 Pro with MoltenVK 1.4.2 exposed 1,060 sampled
image slots and 151 sampler slots in this layout. Other drivers can yield
different capacities. A load fails if its new resources cannot fit.

Unloading the source model removes its handle. Live instances in independent
worlds retain their prefab definitions and mesh resources. Submitted frames also
retain the resources they use. The allocator can recycle a slot once the
last reference is released. When investigating table exhaustion, check
live placements and pending frames as well as the loaded model list.

## Frame lifecycle

Start at `SceneRenderer::render` and follow `render_with_compute` into
`VulkanEngine`. The diagram shows dependencies for a typical frame.
The CPU can record graphics commands before GPU visibility results exist
because those commands refer to an indirect buffer.

```mermaid
flowchart TD
    A[Prepare frame and targets] --> B{Can render?}
    B -->|No| C[Return Skipped]
    B -->|Yes| D[Update camera, layout and LOD]
    D --> E[Record compute and indirect draws]
    D --> F[Prepare blends, sky and overlay]
    E --> G[Acquire swapchain image and submit]
    F --> G
    G --> H[GPU culling and optional sorting]
    H --> I[Scene draws and optional HDR composite]
    I --> J[Present]
    I --> K[GPU completion]
    K --> L[Collect timestamps and release retained resources]
```

- **Prepare.** The engine handles changes to drawable size, requested
  sample count and VSync. A hidden window or unavailable target can skip
  a frame. Count `FrameOutcome::Presented` when measuring progress.
- **Record.** Scoped workers prepare independent commands. The CPU prepares
  transparent visibility and compositing order. The compute path writes
  opaque draw commands. The engine orders the passes and makes compute
  writes visible to indirect drawing. See [rendering](rendering.md) for
  the pass-specific decisions.
- **Submit.** Dynamic rendering uses the attachments selected for this
  frame. The HDR path can insert a transmission snapshot and final
  composite. The direct path draws to the swapchain. The overlay targets
  the presentation image.
- **Retire.** Results such as `primitive_visibility` reflect completed GPU
  work and can lag the current camera. See [timing boundaries](profiling.md#timing-boundaries)
  before correlating counters with input.

## Ownership and synchronization

[Instance setup](../vkengine/src/instance.rs) selects the physical device
and required features. GPU objects retain an `Arc<VulkanDevice>`.
Buffers and images pair Vulkan handles with allocations from `gpu-allocator`.
Rust destruction releases owned handles and allocations. A CPU handle's
scope alone cannot establish that a submitted GPU command has finished.

The HDR compositor allocates a transmission snapshot lazily for each frame
in flight. Each snapshot owns a GPU buffer with space for a visibility flag
and one indirect dispatch per mip level, including level zero. The graphics
queue clears the flag, tests transmission during opaque rendering and runs
one compute workgroup to update the draw and dispatch commands. A barrier
orders the detector's indirect reads before the compute writes. A second
barrier publishes those writes to indirect draws and dispatches. The same
workgroup writes the visibility flag to the first word of the host-visible
transmission index buffer. The barrier also makes that word available to
the CPU. The frame completion callback reads it alongside the opaque counts
after the normal timeline wait, including frames with only glass. Frame
payloads retain the snapshot, command buffers and transmission indices
until submission completes. Each new upload restores the instance counts.

The allocator uses 64 MiB blocks for both device and host-visible memory.
Texture staging requests host-cached memory through the `GpuToCpu` placement
hint to reduce mapping costs. The CPU still writes the texture data and the
GPU reads it. If no compatible cached type exists, the allocator falls back
to host-visible, coherent memory. Other CPU upload buffers use `CpuToGpu`.

The engine retains submitted draw payloads until completion. `QUEUE_DEPTH`
is three. Command and upload rings have an extra slot for preparation.
Before overwriting data, account for references held by recorded draws.
Keep GPU ownership in the submitted payload when adding a pass.

[Queue submission](../vkengine/src/device/submission.rs) tracks a timeline
per actual queue. Compute and transfer roles prefer dedicated families and
can fall back to graphics. A `GpuCompletion` identifies a queue and timeline
value. Compare values only on the same device and queue. Use dependencies
to order GPU work across queues. Dropping a completion handle does not wait.
The swapchain path uses binary semaphores for image acquisition and
presentation, with render-finished semaphores associated with images.

## Shaders and pipelines

[Pipeline construction](../vkengine/src/pipeline.rs) pairs compiled shaders
with layouts and rendering state. GLSL lives under [shaders](../vkengine/src/shaders/).
`inline_spirv` compiles it at build time. [build.rs](../vkengine/build.rs)
tracks the shader directory so changes to shared includes cause a rebuild.

When changing a GPU record, inspect both the Rust producer and the GLSL
consumer. Check field offsets, array strides, descriptor bindings and the
stages that read each field. For example, [scene_draw.inc.glsl](../vkengine/src/shaders/scene_draw.inc.glsl)
is shared by the culling and sorting paths. Follow a layout change with
[validation and a fixed-view comparison](profiling.md).
