# VkTest

VkTest is an experimental Vulkan renderer and glTF viewer written in Rust.
The project explores how to express Vulkan resource lifetimes, command
submission and scene rendering through Rust's type system.

![A translucent amber dragon in Sponza’s courtyard, surrounded by stone arches and colorful banners](docs/images/sponza-dragon.jpg)

*VkTest renders [DragonAttenuation](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/DragonAttenuation)
inside [Sponza](https://github.com/KhronosGroup/glTF-Sample-Assets/tree/main/Models/Sponza).
The glass dragon shows [transmission and volume attenuation](docs/rendering.md#transparency-and-transmission).*

- Load glTF and GLB scenes with cameras, punctual lights and authored levels of detail.
- Light physically based materials with an HDR environment or a procedural sky.
- Inspect meshlets with debug colors and try GPU front-to-back sorting.
- Build scenes directly in Rust with the `vkengine` library.

## Quick start

Use a current stable Rust toolchain with Cargo (`vkengine` requires Rust 1.95
or newer), a Vulkan 1.3 loader and a compatible driver. The viewer needs
push descriptors, descriptor indexing and multi-draw indirect support.
See [device requirements](docs/usage.md#device-requirements) for details.

From the workspace root, start with a generated daylight sky.

```sh
cargo run --locked --release -p vktest
```

Choose **Open files…** to load a model. You can also supply your own model
and optional environment on the command line.

```sh
cargo run --locked --release -p vktest -- model.glb -s studio.exr
```

In Orbit mode, left-drag to rotate, middle-drag to pan and scroll to zoom.
Press **Esc** to toggle the controls.

## Documentation

| Guide | Start here to… |
| --- | --- |
| [Viewer usage](docs/usage.md) | Load assets, navigate, change graphics settings and diagnose import failures |
| [Architecture](docs/architecture.md) | Follow a model from disk to the GPU and understand frame ownership |
| [Rendering](docs/rendering.md) | Understand culling, sorting, lighting, transparency and LOD |
| [Testing and profiling](docs/profiling.md) | Run tests, capture timings and compare benchmark results |

## Workspace

| Crate | Responsibility |
| --- | --- |
| [vktest](vktest/) | Desktop viewer, input, preferences and asynchronous asset loading |
| [vkengine](vkengine/README.md) | Vulkan abstractions, scene renderer and native model API |
| [vkengine-egui](vkengine-egui/) | egui overlay for the renderer |
| [gltf-import](gltf-import/README.md) | Standalone glTF import and scene traversal |
| [vktest-shared](vktest-shared/) | Mesh, scene and tangent types shared across crates |
