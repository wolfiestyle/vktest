# Using the viewer

[Overview](../README.md) · [Rendering](rendering.md) · [Profiling](profiling.md)

Run `cargo run -p vktest --release -- --help` for the full syntax.
Arguments after the first `--` go to the viewer. The model is positional.

## Load a scene

```sh
cargo run -p vktest --release -- model.glb --scene 0 --camera 1
cargo run -p vktest --release -- room.gltf --place chair.glb 1,0,-2 --place chair.glb -1,0,-2
```

The window opens immediately with an empty scene. A spinner indicates that
startup assets are loading. Files can decode in parallel before upload.
Keep a `.gltf` file together with its external buffers and images.

- **Open files…** opens the desktop picker, including on native Wayland.
  Linux and BSD use the desktop portal with Zenity as a fallback.
- On macOS, Windows and X11, drop a `.glb` or `.gltf` to replace the model,
  or an `.exr` or `.hdr` to replace the skybox. A failed replacement leaves
  the current asset in place.
- `--scene` selects a **zero-based** scene index. `--camera` selects a
  **one-based** camera number as shown in the GUI. Both require a model.
- Repeat `--place FILE X,Y,Z` to add prefab instances to the initial scene.
  Each placement takes the source's default scene or its first scene,
  including its meshes, cameras and lights. The primary scene's cameras
  come first, followed by placed cameras in placement order. Omit the
  primary model to place objects in an empty world. Switching scenes in
  the viewer preserves each world's instances.

See [glTF support](../gltf-import/README.md#format-support) for supported
extensions. Node-based `MSFT_lod` groups switch automatically. Ordinary
meshes retain their authored detail at every distance.

Open **Node visibility** below the light controls to toggle a node and its
descendants within one instance. Bracketed numbers are source node indices.
Checkboxes show the local value. A checked node can still be hidden by a
parent. Hiding affects meshes and lights, while cameras remain available.
Changing the number of visible lights reloads the light controls from the
scene.

## Navigate

| Mode | Controls |
| --- | --- |
| Orbit | Left-drag to orbit, middle-drag to pan, scroll to zoom |
| First-person | Left-drag to look, WASD to move, Space/C to move up/down |
| Free flight | First-person controls plus Q/E to roll |
| Orthographic | Orbit controls with parallel projection. Right-click an axis label for 45° steps |

**Esc** toggles the GUI, **F11** toggles borderless fullscreen and **F1**
logs a Vulkan memory report. Mouse sensitivity and graphics preferences
are stored under `vktest/settings.toml` in the platform configuration directory.

For a reproducible pose, set `--camera-position X,Y,Z` and either
`--camera-target X,Y,Z` (a point) or `--camera-direction X,Y,Z` (a vector).
Coordinates are in world space. Use `--camera-position=-8,1.6,0` for a
negative first component. These overrides also work with a fallback camera.
`--camera-fov` sets vertical perspective FOV in degrees from 1 to 179.9.
`--lock-camera` ignores keyboard movement and mouse look.

## Lighting and background

```sh
cargo run -p vktest --release -- model.glb -s studio.exr --solid-background=708090
```

This shows a blue-gray backdrop while the studio lights the model. Without
`--skybox` (`-s`), a solid background supplies matching uniform lighting.
Omit the color for neutral gray (`808080`). Use the equals sign when
supplying a six-digit sRGB value. Changing the backdrop in **Background**
keeps the current environment lighting.

| Option | Effect |
| --- | --- |
| `--skybox FILE` | Load an EXR or HDR panorama, or a tagged OpenEXR cubemap |
| `--skybox-size N` | Limit environment lighting resolution, default 1024, zero for unlimited |
| `--diffuse-irradiance sh2` | Choose `sh2` (default), `sh4` or `cubemap` for diffuse environment light |
| `--gltf-light-scale FACTOR` | Scale imported lights from 0 to 1 without changing the sky or exposure. Default 1 |

With a model and environment, try **Background → Irradiance probes
(experimental)**. Global lighting remains visible during initial capture.
The progress indicator follows capture, sky projection and two diffuse
bounces. Switching scenes or changing opaque geometry restarts capture.
Changing the environment reuses captures. Turning probes off releases the
cache. See [probe limitations](rendering.md#irradiance-probes).

## Graphics and diagnostics

These are initial defaults. Saved preferences can change them. Use explicit
command-line settings for comparisons.

| Option | Effect |
| --- | --- |
| `--window-size 1920x1080` | Request physical pixels. Check the startup log for actual framebuffer size |
| `--msaa 1` | Disable multisampling. Default request is 4×. Accepts powers of two through 64, subject to device and render target support |
| `--vsync off` | Request unsynchronized presentation. Default on. Check the actual present mode in the log |
| `--hdr-composite` | Require HDR compositing. Normally enabled when supported |
| `--no-hdr-composite` | Draw directly to the swapchain. This also affects transmission |
| `--front-to-back on` | Sort opaque triangles on the GPU. Default off. The GUI saves the selection |
| `--meshlet-size 64x124` | Override the default `256x256` limits. Vertices first (3–256), triangles second (1–512) |
| `--no-meshlets` | Keep original primitive ranges. Mutually exclusive with `--meshlet-size` |
| `--cluster-colors` | Assign unlit, untextured colors during upload |
| `--no-gui` | Disable the overlay for the run |
| `--frame-limit 600` | Exit after 600 successful presentations once startup assets are ready |

Enabling sorting after loading can pause rendering while the engine reads
geometry back to build samples. Enable it before loading to avoid this.
Use [fixed-camera runs](profiling.md#repeatable-profiling-runs) to measure
the effect for your scene.

### Visualize meshlets

To reproduce the [helmet visualization](rendering.md#meshlets-and-batches)
with the Khronos sample assets, run this command from the workspace root.

```sh
cargo run -p vktest --release -- /path/to/glTF-Sample-Assets/Models/SciFiHelmet/glTF/SciFiHelmet.gltf \
  --window-size 960x480 --camera-position=-2.8,0.9,4.2 --camera-target=0,0,0 \
  --camera-fov 40 --solid-background=586683 --no-hdr-composite --no-gui --cluster-colors
```

To see how geometry is split, compare `--cluster-colors` with
`--cluster-colors --no-meshlets`. Instances share colors. Authored vertex
colors can tint them, and texture cutouts appear filled. Blended and
transmissive draws keep their materials. A large wall can stay one color
when its triangles already fit the limits.

## Device requirements

The viewer requires Vulkan 1.3, a driver with graphics, compute and
presentation support, `VK_KHR_swapchain`, `VK_KHR_push_descriptor` and
the following features.

- Device creation checks `samplerAnisotropy`, `shaderStorageImageWriteWithoutFormat`,
  `timelineSemaphore`, `synchronization2` and `dynamicRendering`.
- Material textures and samplers use `shaderSampledImageArrayDynamicIndexing`,
  `runtimeDescriptorArray`, `descriptorBindingSampledImageUpdateAfterBind`,
  `descriptorBindingPartiallyBound` and `descriptorBindingUpdateUnusedWhilePending`.
- Opaque and masked draws use `multiDrawIndirect` and `drawIndirectFirstInstance`.
- The scene renderer requires `fragmentStoresAndAtomics` and basic subgroup
  operations in the fragment stage.

HDR compositing requires RGBA16F color attachment, blending, linear filtering and
storage image support. Available MSAA counts depend on the image usages
of the HDR scene and blend attachments. The storage image is single-sampled.

Debug builds also require [Vulkan validation](profiling.md#validation).

## Troubleshooting

**Magenta checkerboard.** A base-color image failed to load. Other failed
image slots use their defaults. Check the log for the per-image diagnostic.
Use `--strict-images` to fail loading on unusable sources.

**Texture table full.** All loaded models share a device-dependent table.
Replacing a model may require space for both sets of resources. Remove
unneeded placements or reduce unique textures and samplers. See
[material lifetimes](architecture.md#material-lifetimes).

**Scene looks different with direct rendering.** Check HDR compositing,
tone mapping, exposure and [transmission](rendering.md#transparency-and-transmission)
before comparing material parameters.
