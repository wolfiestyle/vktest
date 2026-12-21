# gltf-import

Read glTF 2.0 documents and GLB containers into Rust data structures.
The crate handles file access, geometry, images, materials and scene
hierarchies without creating a Vulkan device or window. The [vkengine
adapter](../vkengine/src/gltf.rs) handles conversion and GPU upload.

## Inspect a model

For a project beside this checkout, adjust the path to your local copy.

```toml
[dependencies]
gltf-import = { path = "../vktest/gltf-import" }
```

The Rust crate name is `gltf_import`. This example visits mesh instances
in every scene, including multiple nodes that reference the same mesh.

```rust
use gltf_import::{GltfData, ImportResult};

fn inspect(path: &str) -> ImportResult<()> {
    let data = GltfData::from_file(path)?;
    for (index, scene) in data.scenes.iter().enumerate() {
        for node in scene.nodes(&data) {
            if let Some(mesh) = node.mesh {
                let primitives = data.meshes[mesh.0].primitives.len();
                println!("Scene {index}, node {:?}, {primitives} primitives", node.name);
            }
        }
    }
    for group in data.node_lods()? {
        println!("LOD root {:?}, {} alternatives", group.root, group.alternatives.len());
    }
    Ok(())
}
```

Use `GltfData::from_memory(bytes)` for self-contained documents. Loading
from a file retains its directory for relative resources. The
[URI reader](src/uri.rs) handles embedded data and confines external file
reads to that directory. Keep referenced buffers and images within the
model tree. Memory imports have no directory to resolve external files.

## Data model

- [GltfData](src/import.rs) owns the source document, buffers and indexed
  collections. Typed IDs refer to entries within that document.
- [Scene::nodes](src/scene.rs) walks scene roots and children breadth first.
  Each node retains its local transform, accumulated transform, hierarchy
  links and optional mesh, camera and light IDs. Use `validate_scene_graph`
  to recheck root and child references and cycles after edits.
- `GltfData::hierarchy()` builds a [native forest](../vktest-shared/src/hierarchy.rs)
  on demand. Each scene becomes a prefab view. Use `hierarchy.resolve(node.id)`
  to map a source ID to preorder, including detached LOD nodes. Use
  `hierarchy.select(&roots)` for a custom view. The builder rejects cycles,
  repeated children, multiple parents and overlapping roots within one view.
  Authored TRS and matrix transforms stay distinct. Edits to the existing
  affine `local_transform` field take precedence as matrices.
- `GltfData::bound_hierarchy()` also collects [typed bindings](../vktest-shared/src/bindings.rs)
  for meshes, cameras and lights, sorted by native preorder ID. Given
  `let bound = data.bound_hierarchy()?;`, use
  `bound.meshes.for_node(id)` for a single native node or
  `bound.meshes.for_subtree(&bound.hierarchy, id)` for the whole branch.
  `bound.meshes.for_prefab(view)` follows the selected root order. Use
  IDs and views from the same hierarchy as the bindings.
- [Mesh data](src/mesh.rs) includes shared vertex and index storage and
  primitive ranges. The loader can generate missing tangents with
  MikkTSpace. The shared [mesh types](../vktest-shared/src/mesh.rs) also
  serve native engine models.
- [Materials](src/material.rs) reference texture slots, UV sets, transforms
  and samplers. A texture can list multiple possible source images.
- [Node LOD links](src/lod.rs) are resolved separately by `node_lods()`.
  Alternatives replace a subtree under its original parent. Following
  ordinary child links alone does not select a level.

## Format support

| Area | Handling |
| --- | --- |
| Geometry | Indexed and non-indexed primitives, including [Draco](src/draco.rs) via `KHR_draco_mesh_compression` |
| Lighting | Cameras and `KHR_lights_punctual` |
| Visibility | `KHR_node_visibility` including required use. The local flag defaults to true and prefab evaluation propagates it to descendants |
| Materials | Metallic-roughness, `KHR_materials_unlit`, `KHR_materials_emissive_strength`, `KHR_materials_ior`, `KHR_materials_transmission` and `KHR_materials_volume` |
| Textures | `KHR_texture_transform`, alternate images from `KHR_texture_basisu` and `EXT_texture_webp` |
| Detail levels | Node `MSFT_lod` with optional `extras.MSFT_screencoverage` |

The loader checks required extensions before document validation. An
unsupported required extension, including `MSFT_texture_dds`, fails import.
For unsupported optional entries in `extensionsUsed`, the loader logs a
warning through `tracing` and continues importing the model.
Reading alternative texture references and decoding the selected GPU
format are separate operations. KTX2 data can reach the renderer as bytes.

The importer reads static visibility. If the glTF parser rejects a file
with optional `KHR_animation_pointer` channels, the importer retries
without those channels and drops animations left empty. The returned
document reflects that filtering. Ordinary animation channels remain.
Required pointer animation is unsupported.

For node LOD, coverage hints must decrease strictly within [0, 1] and
include one entry per level, including the last cutoff. Invalid hints are
discarded. Invalid alternative references can return `InvalidLod`.
Nested groups and material-only switching are outside the renderer's
[LOD implementation](../docs/rendering.md#authored-geometry-lod).

## Staged loading and errors

The convenience path runs image and mesh import in parallel. To receive
images as workers complete, create `GltfImport::from_file`, call
`import_images_with` and `import_meshes`, then pass their results to
`finish(images, meshes)`. The image callback must be `Sync` and can run
out of order. The returned vector retains document order. Pass the full
vectors from the same import to `finish`.

[ImportResult](src/types.rs) reports failures such as invalid buffers,
malformed geometry and unsupported required extensions. An individual
image failure can instead appear as `ImageData::Missing` on a successful
import. Check each image if your application requires complete textures.
Other variants include decoded pixels, KTX2, raw bytes and URI references.
See [renderer image policy](../vkengine/README.md#alternative-loading-paths)
for strict loading and fallback behavior.

## Tests

From the workspace root, run `cargo test --locked -p gltf-import`.
The [integration tests](tests/) cover file resolution, Draco decoding,
mesh indices and scene traversal. Generate the API reference with
`cargo doc --no-deps -p gltf-import`.
