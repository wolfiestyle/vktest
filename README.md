# Vulkan test

This is me basically following Vulkan tutorials and trying to fit it's semantics
into the Rust type system.
This might become a full blown 3D engine someday, maybe.

Requires Vulkan 1.3 and a device with `VK_KHR_push_descriptor`.

## Using vkengine

Enable the `gltf` feature to load `.gltf` and `.glb` assets directly into the renderer.

```rust
use vkengine::gltf::GltfModel;

let model = GltfModel::from_file(&engine, "model.glb")?;
```

The model exposes renderable meshes, cameras, and lights per scene, along with the
document's default scene index when present. Use `MeshRenderer::from_gltf` to
upload an individual imported mesh.

The base engine builds without glTF, Basis Universal, or KTX2 dependencies.
Enable `image` on its own to upload `image::DynamicImage` textures, and enable
`winit` or `egui` for the corresponding window and UI integrations.
