# Testing and profiling

[Overview](../README.md) · [Viewer options](usage.md) · [Rendering](rendering.md)

Run these commands from the workspace root. The test suite runs without
the sample asset checkout. The viewer and windowed benchmarks require
a working Vulkan device and a desktop session, even with a hidden window.

## Test the change

```sh
cargo test --locked --workspace
cargo test --locked -p gltf-import
cargo test --locked -p vkengine --features gltf,winit
cargo check --locked -p vkengine --no-default-features
cargo check --locked -p vkengine --features gltf,winit --examples
```

Use the workspace command for routine checks. The focused commands exercise
the importer, the renderer with its viewer features, the base engine and
the example binaries. Feature selection matters because workspace builds
can enable dependencies through other crates.

| Change | Useful focused check |
| --- | --- |
| CLI parsing | `cargo test -p vktest --test cli` |
| External resources and URI handling | `cargo test -p gltf-import --test asset_loading` |
| Compressed primitives | `cargo test -p gltf-import --test draco_mesh` |
| Clip planes and bounds | `cargo test -p vkengine --lib frustum` |
| Partitioning | `cargo test -p vkengine --lib scene::cluster` |
| LOD transitions | `cargo test -p vkengine --lib scene::detail` |
| Incremental LOD records | `cargo test -p vkengine --lib patch` |

## Validation

Debug assertions enable `VK_LAYER_KHRONOS_validation` at instance creation.
Install the validation layer for the Vulkan loader you use. Check debug
output for `vkengine::vulkan::validation`. Exercise resize, model replacement,
scene switches and shutdown to cover resources held by in-flight frames.

```sh
cargo run --locked -p vkengine --example native_scene --features winit
```

Some ignored tests require a window system, a particular platform or local
assets. Inspect their annotations before selecting them. For example, to
exercise startup and frame counting on a machine with Vulkan and a display,
run the following command.

```sh
cargo test -p vktest --test cli loads_startup_assets_before_counting_frames -- --ignored --nocapture
```

On Windows and Linux, exercise rapid LOD switches, probe captures and
instance edits with frames in flight.

```sh
cargo test -p vkengine --lib --features winit lod_switches_and_instance_edits -- --ignored --nocapture
```

To check transmission on Windows or Linux, run the following tests
separately. Each creates a window and requires HDR compositing support.

```sh
cargo test --locked -p vkengine --features winit --lib transmission_visibility_reuses_slots -- --ignored --nocapture
cargo test --locked -p vkengine --features winit --test transparent_batches -- --ignored --nocapture
```

The first test submits visible and blocked glass with and without ordinary
blends at every supported HDR sample count. It checks the GPU-written
instance counts after submission, including frames that reuse the same
slots. The second checks batching and the fallback when HDR is disabled.

## Choose a build

| Cargo option | Use |
| --- | --- |
| Default dev profile | Debugging, validation and assertions. Several image dependencies have light optimization |
| `--release` | Optimized interactive runs |
| `--profile release-prof` | Release optimization with debug information for profilers |
| `--profile release-lto` | Release with link-time optimization. Compare against the same profile |

[Build settings](../Cargo.toml) define these profiles. [The engine build script](../vkengine/build.rs)
enables GPU markers with debug information. The viewer also exposes
`--features gpu-markers` for builds without it. Marker visibility depends
on debug utilities support.

## Repeatable profiling runs

Use the [Khronos sample assets](https://github.com/KhronosGroup/glTF-Sample-Assets)
and substitute your checkout path. This view looks down Sponza's main hall.

```sh
RUST_LOG=info,vkengine::frame_performance=trace \
  cargo run --locked -p vktest --profile release-prof -- \
  /path/to/glTF-Sample-Assets/Models/Sponza/glTF/Sponza.gltf \
  --camera-position=-8,1.6,0 --camera-target=8,1.6,0 --lock-camera \
  --window-size 1920x1080 --msaa 1 --vsync off --no-gui \
  --front-to-back off --no-hdr-composite --frame-limit 3000
```

In PowerShell set `$env:RUST_LOG = "info,vkengine::frame_performance=trace"`
before running Cargo. Repeat with `--front-to-back on` and keep the same
asset, camera and output path. Sorting works with either the default
meshlets or `--no-meshlets`. Measure those choices separately.

The frame limit counts successful presentations after startup assets are
ready. Allow extra frames for warm-up and asynchronous samples. Pin
`--skybox` and `--skybox-size` when comparing environments. Verify the
actual framebuffer size and present mode in the log. For a scene with
transmission, repeat with `--hdr-composite` to exercise the snapshot path.

## Timing boundaries

[Frame performance traces](../vkengine/src/scene.rs) report roughly once
per second. FPS covers the interval. Individual timings and counts are
samples, so a trace line is unsuitable for pairing every pose in motion.

| Trace field | Interpretation |
| --- | --- |
| `cpu_time` | CPU preparation including command recording, excluding queue submission and presentation |
| `gpu_cull_time` | GPU culling and optional front-to-back sorting |
| `gpu_time` | Graphics timing after compute. A missing timestamp is unavailable |
| `indirect_draws` | Candidate slots including zero-instance commands |
| `visible_primitives`, `submitted_triangles` | Latest completed visibility counts. Hidden surfaces can still survive the frustum test |
| `indirect_batches`, `singleton_batches`, `opaque_pipeline_binds` | Batching and recorded opaque or masked pipeline binds |
| `transparent_prepare_time`, `transparent_record_time` | CPU work for transparent preparation and recording |
| `transparent_*`, `snapshot_blend_*` counts | Draws, batches, singletons and pipeline binds for scene blends and snapshot redraws |

The transparent counters describe CPU recording. A fully occluded glass
surface can still contribute a draw and a pipeline bind. In a GPU capture,
inspect the instance counts after `Patch transmission commands` and the
Z workgroup count of the snapshot dispatches. Both should be zero when all
glass is hidden. Ordinary blends in the final pass keep their instances.

Include culling when evaluating a sorting change. Use measurements from
the same frame when adding GPU intervals. CPU and GPU work can overlap.
A sum of their durations cannot predict presentation latency.

## Draw submission stress scene

[Generate](../tools/mesh_batch_fixture.py) 4,096 instances of an unlit
triangle and a packed control with the same triangle count and nearly
identical pixel coverage. Disable meshlets in **both** runs so the packed
primitive stays a single draw.

```sh
python3 tools/mesh_batch_fixture.py /tmp/mesh-batches.gltf
python3 tools/mesh_batch_fixture.py /tmp/mesh-batches-packed.gltf --packed

for model in /tmp/mesh-batches.gltf /tmp/mesh-batches-packed.gltf; do
  RUST_LOG=info,vkengine::frame_performance=trace \
    cargo run --locked -p vktest --profile release-prof -- "$model" \
    --camera-position=0,0,4 --camera-target=0,0,0 --camera-fov 50 \
    --lock-camera --window-size 640x400 --msaa 1 --vsync off \
    --no-gui --solid-background --no-hdr-composite --frame-limit 3000 \
    --no-meshlets --front-to-back off
done
```

Compare CPU preparation, GPU cull and render times, candidates and batches
after warm-up. Use `--instances N` on both generator commands to vary load.
Aim away with `--camera-target=0,0,8` for a fully culled control. The
packed version also changes vertex storage and transforms. Confirm any
conclusion on a real model.

## Meshlet benchmark

[cluster_bench](../vkengine/examples/cluster_bench.rs) accepts the sample
`Models` directory and an optional GPU name substring. Save stdout as CSV.
Device and driver information goes to stderr. Keep results outside
`target/` if you need them after `cargo clean`.

```sh
cargo run --locked -p vkengine --profile release-prof --features winit,gltf \
  --example cluster_bench -- /path/to/glTF-Sample-Assets/Models > cluster.csv
```

```powershell
cargo run --locked -p vkengine --profile release-prof --features winit,gltf --example cluster_bench -- "C:\src\glTF-Sample-Assets\Models" 9070 | Set-Content -Encoding utf8 cluster-9070xt.csv
```

The hidden window renders at 1920×1080, single sample, direct to the
swapchain with VSync requested off and sorting disabled. Four Sponza poses
and the first four VirtualCity cameras each run four variants in three
orders. Expect **96 data rows** plus the header. The four variants of a
model stay resident together. Each case skips 16 frames and takes the
upper median of 48 valid samples. Insufficient timestamps fail the run.

| CSV columns | Meaning |
| --- | --- |
| `scene`, `view`, `run` | Pair rows by these three keys |
| `mode`, `cluster_limit` | `off` uses original ranges. `meshlet` uses 256, 128 or 64 for both limits |
| `cluster_ms` | Clustering time measured once per upload and repeated across views |
| `draws`, `visible`, `triangles` | Candidates, frustum survivors and submitted triangle instances including blends once |
| `batches`, `binds` | Opaque batches and pipeline binds |
| `cpu_us`, `cull_us`, `render_us` | CPU preparation, GPU culling and GPU graphics in microseconds |
| `combined_us` | Median of per-sample cull plus graphics durations, excluding presentation waits |

For each matched key subtract `off.combined_us` from the variant's
`combined_us`. Negative means faster. Summarize paired deltas by scene.
Adding the separate medians can yield a different result.

## Comparing builds and adding benchmarks

[The tangent benchmark](../tools/tangent_bench.py) compares two saved
viewer binaries on a synthetic grid or sample assets. Run
`python3 tools/tangent_bench.py --help` for the options. It reads
`gpu_time` from traces, so use a separate culling measurement if your
change moves work into compute.

For a new benchmark, keep the following information with the results.

1. Record the commit, build profile, GPU, driver, asset revision, camera,
   actual resolution, sampling, presentation mode and lighting.
2. Keep a baseline on the same asset. Rotate variant order, discard warm-up
   and repeat close results. Report per-view differences before pooling.
3. Separate loading and upload costs from steady rendering. Match delayed
   GPU results to their submitting frame when the camera moves.
4. Capture color, depth and counters outside timed frames. Exact culling
   should preserve the image. For intentional LOD changes, inspect motion
   and silhouettes as well as counting changed pixels.
5. Keep raw samples, units and timing boundaries. Check row counts and
   missing counters before interpreting small deltas.
