# Vulkan test

This is me basically following Vulkan tutorials and trying to fit it's semantics
into the Rust type system.
This might become a full blown 3D engine someday, maybe.

Requires Vulkan 1.3, `VK_KHR_push_descriptor`, and bindless material support.
The device must support `shaderSampledImageArrayDynamicIndexing`,
`runtimeDescriptorArray`, `descriptorBindingSampledImageUpdateAfterBind`,
`descriptorBindingPartiallyBound`, and `descriptorBindingUpdateUnusedWhilePending`.
The scene renderer also requires `multiDrawIndirect` and `drawIndirectFirstInstance`
for opaque and masked geometry.

Run `cargo run -p vktest` to open an empty scene with a generated daylight sky.
Run `cargo run -p vktest -- model.glb` to load a glTF model at startup. Add
`-s FILE` to load an HDR skybox, with or without a model. Use
`--solid-background` for a neutral gray backdrop and matching uniform lighting,
or set a six-digit sRGB color with `--solid-background=708090`. An explicit `--skybox` supplies the
lighting when used with a solid backdrop. The Background controls in the GUI
change the backdrop while keeping the current environment lighting.

The window opens with an empty scene and shows a spinner while command-line
assets load. Startup files can decode in parallel before upload.

On macOS, Windows, and Linux/X11, drop a `.gltf` or `.glb` file anywhere in
the window to replace the model, or drop an `.exr` or `.hdr` file to replace the
skybox. A failed load leaves the current asset in place. Choose **Open files…**
in the control panel to use your desktop's file picker, including on native
Wayland. On Linux and BSD, the picker uses the desktop file chooser portal
and can fall back to Zenity.

## Experimental irradiance probes

With a model and environment loaded, enable **Irradiance probes (experimental)**
under **Background**. The viewer captures one probe per frame on a uniform
grid fitted to the visible scene bounds. The longest axis has 12 probes.
The six 16x16 faces per probe use up to 20.25 MiB in total for cached geometry.
The progress indicator tracks capture, skylight projection and two diffuse
bounces. Global lighting stays visible until the first pass finishes.

Changing the environment reuses the captures. Changing opaque geometry or
switching scenes restarts capture. Turning probes off releases the cache.
Only opaque and alpha-masked surfaces participate in the bake. Dynamic lights
keep their existing shading. The alpha channels of the probe coefficients store
directional sky visibility, which attenuates the original HDR reflections.
Blocked directions have no local reflection replacement. The low-order mask
softens edges, and interpolation across walls can leak light between rooms.

## Known limitations

All loaded models share one fixed-size bindless texture table. Its capacity
depends on the GPU and driver. For example, the current layout on an Apple M4
Pro with MoltenVK 1.4.2 has 1,060 sampled-image slots and 151 sampler slots,
including slots reserved for default textures. A model load fails if its
textures or new samplers exceed the available slots. The table has a fixed
capacity for the lifetime of the renderer.

Slots are reusable once the model is unloaded and all references to its
materials are released. Mesh instances placed in other scenes still render
after the source model is unloaded, so they keep the source model's material
allocation alive. In-flight draws also retain the resources they use.

## Front-to-back sorting

Turn on **Front-to-back sorting** in Graphics or use the command line for
a session override. Sorting defaults to off. The GUI saves your selection.

```sh
cargo run --release -p vktest -- model.glb --front-to-back on
```

Sorting works with original primitives and meshlets. After frustum culling,
the GPU groups visible opaque triangle draws into 30 logarithmic depth
buckets within each existing indirect batch. It preserves input order inside
each bucket. Culled draws retain zero instances. Masked, blended and
transmissive surfaces keep their existing ordering.

Small depth ranges use the bounding box center. For large ranges the GPU
estimates depth from the median of up to 32 projected surface samples.
A sampling miss falls back to the box center and never removes a draw.
Samples are area-weighted in local space and shared across instances.
The renderer caches 256 bytes of packed samples per sampled primitive on
the CPU and uploads one copy per active scene layout. When the sample
table exceeds the storage buffer limit, the scene uses center depths.

Enabling sorting on an already loaded model can briefly pause rendering
while the renderer reads back the packed geometry to build samples.
Enabling it before loading prepares the samples during upload. Turning it
off releases the caches and lets in-flight frames finish with their own
resources. Use `--front-to-back off` to compare total GPU cost, including
the sorting work reported in the culling timer. Benefits depend on the
GPU and how much overlapping geometry the camera sees.

## Authored geometry LOD

The scene renderer automatically switches mesh subtrees linked by glTF
`MSFT_lod`. Each group can change mesh count, materials, and blending mode.
The CPU estimates screen coverage from the full-detail bounding sphere's
diameter relative to viewport height. The selected level feeds both GPU
opaque culling and CPU blend preparation. Probe captures use full detail.

The importer reads descending `extras.MSFT_screencoverage` thresholds,
including the last cutoff. Zero keeps the coarsest level at any distance.
Missing or invalid hints default to 50%, 25%, and so on, with a final zero.
All levels load up front. Nested groups and material-only LOD switching
are unsupported.

Native scenes can supply `SceneData::lod_groups`. Each level lists its
scene instance indices. A mesh instance can belong to only one level.
For manual drawing, call `Scene::select_lods` with the current view-projection
matrix before drawing instances. `SceneMesh::lod_visible()` reports the
current selection independently of the caller's visibility flag.

## Geometry clustering

By default, the renderer splits bounded opaque and alpha-masked triangle
primitives into spatial meshlets during upload, with up to 256 vertices and
256 triangles each. Use `--meshlet-size 64x124` to override the vertex
(3–256) and triangle (1–512) limits. Use `--no-meshlets` to benchmark the
original primitive ranges. Both modes support front-to-back sorting.

Each meshlet from `meshoptimizer-rs` becomes one indexed draw with its own
bounds. Draws share the original vertex and material records. The builder
keeps a primitive whole if it fits both limits, regardless of physical
size. It never subdivides individual triangles. Blended and transmissive
draws, lines, points and unbounded primitives keep their original ranges.

Add `--cluster-colors` to assign unlit, untextured colors per meshlet or
per original primitive when clustering is disabled. Instances share colors.
Authored vertex colors tint the result, and texture-based alpha cutouts
appear filled. Blended and transmissive draws keep their original materials.

To compare individual meshlet sizes with the unclustered baseline on Windows,
pass the Khronos sample assets directory and a Vulkan device name substring.

```powershell
cargo run --locked -p vkengine --profile release-prof --features winit,gltf --example cluster_bench -- "C:\src\glTF-Sample-Assets\Models" 9070 | Set-Content -Encoding utf8 cluster-9070xt.csv
```

The hidden window renders four fixed Sponza poses and VirtualCity's first four
cameras at 1920×1080, 1× MSAA, direct swapchain rendering and VSync requested
off. Each model's four variants stay resident together. Each of three runs
skips 16 frames per case and takes the upper median of 48 valid samples.
The CSV contains 96 data rows. Mode `off` disables clustering. In `meshlet`
mode, `cluster_limit` sets both vertex and triangle limits (256, 128, 64).
`cluster_ms` is measured once per upload. `draws` and `visible` count draw
candidates before and after culling. `triangles` counts submitted triangle
instances, including blended geometry once. `batches` and `binds` describe
the opaque pass. `combined_us` measures the median sum of GPU culling and
graphics timestamps. It excludes presentation waits.

## Repeatable profiling runs

Start from a fixed view down the main hall of Sponza. Use the model from a
checkout of [Khronos glTF-Sample-Assets](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza).

```sh
cargo run -p vktest --profile release-prof -- \
  /path/to/glTF-Sample-Assets/Models/Sponza/glTF/Sponza.gltf \
  --camera-position=-8,1.6,0 --camera-target=8,1.6,0 --lock-camera \
  --window-size 1920x1080 --msaa 1 --vsync off --no-gui
```

`--camera-direction X,Y,Z` can set a world-space direction in place of a target.
`--scene` uses zero-based indices and `--camera` uses the one-based numbers
shown in the GUI. Pose overrides also work with the fallback camera in models
that have no authored cameras. The app prints the actual framebuffer size and
present mode after swapchain creation.

Repeat `--place FILE X,Y,Z` to place additional glTF or GLB files in the initial
scene selected by the primary model and `--scene`, or in the empty scene if you
omit the primary model. Each placement adds the source file's default scene,
or its first scene, as a mesh group. The root scene supplies the cameras and lights.

```sh
cargo run -p vktest -- /path/to/glTF-Sample-Assets/Models/Sponza/glTF/Sponza.gltf \
  --place /path/to/teapot.glb 0,0,0 --place /path/to/another-model.glb 3,0,-2
```

Use `--skybox` to pin the HDR file and `--skybox-size` to fix its maximum IBL
resolution. Add `--frame-limit 600`
to exit after 600 successful presentations once command-line assets are ready.
See `vktest --help` for all options.

Failed glTF images are reported once per image during model loading. A failed
base-color image is replaced by a magenta checkerboard that uses the material's
shading. Other affected slots use their usual defaults. Use `--strict-images`
to fail on unusable image sources.

### Draw submission stress scene

Generate a grid of 4,096 visible instances of one unlit triangle. The packed
version draws the same grid as one primitive and provides a control with the
same triangle count and nearly the same pixel coverage.

```sh
python3 tools/mesh_batch_fixture.py /tmp/mesh-batches.gltf
python3 tools/mesh_batch_fixture.py /tmp/mesh-batches-packed.gltf --packed

RUST_LOG=info,vkengine::frame_performance=trace \
  cargo run -p vktest --profile release-prof -- \
  /tmp/mesh-batches.gltf --camera-position=0,0,4 --camera-target=0,0,0 \
  --camera-fov 50 --lock-camera --window-size 640x400 --msaa 1 --vsync off \
  --no-gui --solid-background --no-hdr-composite --frame-limit 3000
```

Run both files with the same settings and compare CPU preparation time, GPU
culling and render times, and draw and batch counts after warm-up. Use
`--instances` to vary the load. Aim the same camera away from the grid with
`--camera-target=0,0,8` to measure the fully culled case.

The scene renderer culls opaque and masked geometry on the GPU. Each batch has
one indirect slot per candidate. Culled slots have an instance count of zero,
so `indirect_draws` counts candidates while `visible_primitives` reports the
latest completed visibility sample. Blended and transmission visibility is
computed on the CPU. Transparent draws are batched in compositing order.
Frame performance traces report transparent preparation and recording times,
plus draw, batch, and singleton counts for the transparent scene and snapshot
redraw passes.
CPU preparation includes command recording and excludes
queue submission and presentation. The render timer starts after compute.
`gpu_cull_time` measures culling and optional sorting separately from rendering
on devices with timestamp support. `opaque_pipeline_binds` counts the Vulkan graphics pipeline bind
commands recorded for opaque and masked draws in the sampled frame.

## Using vkengine

The default `scene` feature supports uploading in-memory `vkengine::model::ModelData` with
`SceneRenderer::upload_model`. The procedural example places two instances of
one mesh from a separate package. Press **Space** to move the right triangle or
**Delete** to remove or restore it.

```sh
cargo run -p vkengine --example native_scene --features winit
```

Use `place_scene` to place the mesh instances from another uploaded scene, or
`place_mesh` to place a single mesh by its package-local ID. Use the returned
placement ID to move or remove those instances.

Enable the `gltf` feature to load `.gltf` and `.glb` assets directly into the renderer.

```rust
use vkengine::gltf::GltfModel;

let model = GltfModel::from_file(&engine, "model.glb")?;
```

The model exposes renderable meshes, cameras, and lights per scene, along with the
document's default scene index when present. Use `SceneRenderer::place_mesh`
to place an individual mesh from an uploaded model.

Use `default-features = false` for a base engine build without glTF, Basis Universal, or KTX2 dependencies.
With the `gltf` feature, use `SceneRenderer::load_gltf_with_image_policy` and
`vkengine::gltf::GltfImagePolicy::Strict` to require a usable source for each image.
Enable `image` on its own to upload `image::DynamicImage` textures and `winit`
for window integration. For egui, add `vkengine-egui`, construct an `EguiOverlay`
with the window and `SceneRenderer::device()`, and pass it to `Frame::overlay`.
Custom overlays can implement `vkengine::scene::Overlay`.
