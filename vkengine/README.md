# vkengine

A Rust library for Vulkan rendering. Use `SceneRenderer` for uploaded scenes
or work directly with the device, resources, pipelines and command buffers.
The caller owns the window and event loop.

[Workspace](../README.md) · [Architecture](../docs/architecture.md) · [Rendering](../docs/rendering.md)

## Run the native example

From the workspace root, run the [procedural scene](examples/native_scene.rs).
It needs a Vulkan window and, in debug builds, the [validation layer](../docs/profiling.md#validation).
It needs no external model files.

```sh
cargo run --locked -p vkengine --example native_scene --features winit
```

The example builds a root scene with a camera and a separate package
containing a colored triangle. It places one instance by mesh ID and one by
scene ID. Press **Space** to move the right triangle and **Delete** to
remove or restore it.

## Choose features

In a project beside this checkout, adjust the local path as needed.

```toml
[dependencies]
vkengine = { path = "../vktest/vkengine", features = ["winit", "gltf"] }
```

| Feature | Provides |
| --- | --- |
| `scene` (default) | Native model upload, scene rendering, meshlets, images and KTX2/Basis support |
| `gltf` | Scene support and the [glTF importer](../gltf-import/README.md) |
| `winit` | Window and input integration for winit applications |
| `image` | Uploads from `image::DynamicImage`, also enabled by `scene` |
| `gpu-markers` | GPU debug labels when debug utilities are available |

For the base engine, set `default-features = false` and omit `scene` and
`gltf`. This avoids glTF, Basis Universal and KTX2 dependencies. See the
[manifest](Cargo.toml) for the full dependency list.

## Upload and draw

Create a `SceneRenderer` with an `Arc` to the window, an application name
and a device selection. Use `new_with_settings` to set options such as
sample count, VSync and front-to-back sorting before the first upload.

For native content, build [ModelData](src/model.rs) and call
`upload_model(&data)`. Define vertices, indices, primitive ranges and
materials once per package. `SceneData::instances` references meshes by
local `MeshId` and supplies transforms. Provide accurate local bounds to
enable meshlet generation and frustum rejection.

With `gltf` enabled, the following helper loads a model and draws one
frame. In a render loop keep the model, scene, camera, lights and environment
between redraws. Repeat only the `render` call with current frame inputs.

```rust
use std::path::Path;
use vkengine::VulkanResult;
use vkengine::scene::{Background, Frame, FrameOutcome, SceneRenderer};

fn draw_once(renderer: &mut SceneRenderer, path: &Path) -> VulkanResult<FrameOutcome> {
    let model = renderer.load_gltf(path)?;
    let scene = renderer.default_scene(model)?;
    let camera = renderer.initial_camera(scene)?;
    let lights = renderer.scene(scene)?.lights.clone();
    let environment = renderer.create_uniform_environment([128, 128, 128])?;

    renderer.render(Frame {
        scene,
        camera: &camera,
        lights: &lights,
        environment: Some(environment),
        background: Background::default(),
        overlay: None,
    })
}
```

Forward resize events to `renderer.resize(width, height)`. Handle both
`FrameOutcome::Presented` and `FrameOutcome::Skipped`. The [example event
loop](examples/native_scene.rs) shows when to request a redraw. A call to
`primitive_visibility(scene)` can return `None` while GPU work is pending.
Each completed sample includes opaque and masked batches in `opaque_batches`
and blended and transmissive batches in `transparent_batches`. Extra redraws
for transmission appear separately in `snapshot_blend_batches`. Each pass
also reports its recorded pipeline binds, even when tracing is disabled.
The [GPU transmission test](../docs/rendering.md#transparency-and-transmission)
can zero instance counts without changing these recording statistics.

### Alternative loading paths

- Use `load_gltf_with_image_policy` with `vkengine::gltf::GltfImagePolicy::Strict`
  to reject unusable image sources. The default supplies a checkerboard for
  missing base color and neutral values for other failed slots.
- To decode on another thread, import `vkengine::gltf::import::GltfData`
  and call `upload_gltf` on the renderer with the completed data.
- For lower-level drawing, `vkengine::gltf::GltfModel::from_file(&engine, path)`
  accepts a `VulkanEngine` and returns scenes with renderable meshes, cameras,
  lights and an optional default scene index.
- Use `load_environment` for an HDR file, `create_procedural_environment`
  for a generated sky or `create_uniform_environment` for a solid color.

## Runtime scenes and prefabs

Use `create_scene()` to start an empty world. Upload a package once and
instantiate its prefabs in any number of worlds. The
[native scene example](examples/native_scene.rs) uses this path.

```rust
use glam::Affine3A;
use vkengine::model::ModelData;
use vkengine::scene::{SceneId, SceneRenderer};
use vkengine::VulkanResult;

fn make_world(renderer: &mut SceneRenderer, data: &ModelData) -> VulkanResult<SceneId> {
    let model = renderer.upload_prefabs(data)?;
    let prefab = renderer.default_prefab(model)?;
    let world = renderer.create_scene();
    renderer.instantiate(world, prefab, Affine3A::IDENTITY)?;
    renderer.unload_models(&[model])?;
    Ok(world)
}
```

Use `prefab_count(model)` and `prefab(model, index)` for explicit selection.
`default_prefab` falls back to the first prefab. Packages without scenes
can still supply individual meshes through `place_mesh`. Each prefab
instance includes its mesh occurrences, LOD groups, cameras and lights.
The application chooses which camera and lights to pass to each frame.

Keep the returned `InstanceId` for `set_instance_transform` and
`remove_instance`. Movement uses the original local values each time.
`instance_prefab` exposes the retained hierarchy view when available.
Unloading a model prevents new instantiations and leaves live instances
intact. Use `destroy_scene` or `destroy_scenes` for runtime worlds.
Destruction and model unload currently wait for GPU completion.

### Edit nodes in a prefab instance

For imported models, `instance_nodes(instance)` yields each `NodeRef`,
depth and current state in preorder. Native callers can supply
`SceneData::node_bindings` via `NodeBindings::from_prefab` for flat
arrays ordered like the prefab's typed bindings. A `NodeRef` pairs the
instance with a native node ID. Map glTF indices with `Hierarchy::resolve`.

- `set_node_transform` replaces a local TRS or affine matrix.
- `set_node_visible` controls inherited mesh and light visibility.
  Cameras continue to track the node.
- `set_node_enabled` suppresses all subtree outputs, including cameras.
  Re-enabling preserves local visibility and descendant edits.
- `node_state` reads local values, world transform and inherited flags.

Edits update the scene immediately. Refresh application-owned camera or
light copies after edits. `SceneData::lights` contains all authored lights.
Use `visible_lights()` and `mesh_visible(index)` to inspect default visibility
before upload. For uploaded meshes, `SceneMesh::is_visible()` combines
node visibility with the `enabled` override before LOD and frustum culling.

### Compose instances at runtime

Use `define_prefab(model, &[root])` to register a reusable subtree view.
It also accepts multiple disjoint roots in selection order. Roots keep
their local transforms and start without their former ancestors. The new
`PrefabRef` reuses uploaded resources and appends to the model's prefab
list. glTF import supplies the camera and light templates and required
skin joints in `ModelData::prefab_resources`. Native authors can fill
the template arrays by resource ID and specify node dependencies.

```rust,no_run
use glam::Affine3A;
use vkengine::scene::{DetachMode, InstanceId, NodeRef, SceneRenderer};

fn equip_and_drop(renderer: &mut SceneRenderer, hand: NodeRef, sword: InstanceId,
                  light: InstanceId, grip: Affine3A) -> vkengine::VulkanResult<()> {
    renderer.attach(sword, hand, grip)?;
    renderer.attach(light, sword, Affine3A::IDENTITY)?;
    // The light stays attached to the sword when it leaves the hand.
    renderer.detach(sword, DetachMode::KeepWorld)
}
```

`create_group(scene, transform)` creates an empty instance. Attachments
inherit transforms, visibility and enablement from their target.
Use `set_instance_visible` and `set_instance_enabled` for whole groups.
`instance_transform` is local to the target. Read `instance_state(id)?.world`
for the composed transform and `instance_parent` for the link.
`DetachMode::KeepLocal` makes the existing local transform scene-relative.
`remove_instance` recursively removes attached instances. To preserve
direct children and their descendants in place, call
`remove_instance_with_policy(id, RemovalPolicy::DetachChildren)`.

## Legacy model-owned scenes

`upload_model` and `load_gltf` also create model-owned render scenes.
`upload_prefabs` skips those copies. Both paths provide prefab definitions.

Use `scene_id(model, index)` to select a specific scene. Call
`place_scene(destination, source, transform)` for a group, or
`place_mesh(destination, model, mesh_id, transform)` for an individual
mesh. The destination keeps its own cameras and lights. Live placements
in the source scene are excluded from the copy.

Keep the returned `PlacementId` to call `set_placement_transform` or
`remove_placement`. Release uploaded packages with `unload_models` and
environments with `unload_environment`. A placed mesh can outlive its
source handle. See [material lifetimes](../docs/architecture.md#material-lifetimes).

## Native LOD groups

Supply `SceneData::lod_groups` with instance indices for each alternative
level. A mesh instance can belong to only one level. `SceneRenderer`
[selects levels automatically](../docs/rendering.md#authored-geometry-lod).
When drawing a `Scene` manually, call `Scene::select_lods` after updating
the view-projection matrix. Check `SceneMesh::lod_visible()` alongside the
caller's visibility flag.

## Overlays and API reference

For egui add [vkengine-egui](../vkengine-egui/src/lib.rs). Create
`EguiOverlay` with the window and `renderer.device()`, forward window
events to `event_input`, build the UI with `run` and pass a mutable reference
in `Frame::overlay`. Custom overlays implement `vkengine::scene::Overlay`.

Generate the API reference from the workspace root.

```sh
cargo doc --no-deps -p vkengine --features gltf,winit
```
