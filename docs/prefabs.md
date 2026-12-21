# Documents, prefabs and runtime scenes

**Status — phases 1 through 5 implemented.** The [prefab builder](../vkengine/src/model/prefab.rs)
derives flat scenes from native prefab views. [Runtime worlds](../vkengine/src/scene/runtime.rs)
own instances independently of uploaded models and support node edits and
attachments. Animation playback remains planned. See [Engine architecture](architecture.md)
and the [incremental plan](#incremental-plan) for the migration.

Keep the authored hierarchy in an immutable document. A **prefab** is a
view into that document, defined by an ordered selection of subtree roots.
A **scene** is a mutable world where the application can instantiate,
attach and remove those prefabs. The renderer keeps a flat representation
and updates it when the world changes.

## Example

Suppose a file contains a house with a door and a garden. Its author
exported two glTF scenes. An application can also select the door as a
prefab without editing the file or copying any geometry.

| Prefab | Roots | Origin |
| --- | --- | --- |
| Property | House, Garden | First authored scene |
| Building | House | Second authored scene |
| Door assembly | Door | Application selection |

```text
Document                         Runtime scene
House                            ├── Property instance
├── Walls                        │   ├── House
└── Door                         │   │   ├── Walls
    ├── Panel                    │   │   └── Door (disabled)
    └── Handle                   │   └── Garden
Garden                           └── Door assembly instance
                                     └── Door
                                         ├── Panel
                                         └── Handle
```

The two occurrences of Door share authored data. Disabling one leaves the
other intact. To replace the original door, attach the new assembly to
House with an identity instance transform. The selected Door root already
contains the authored offset. Attaching it to the disabled Door would
also disable the replacement.

## Ownership and identity

| Type | Responsibility |
| --- | --- |
| `DocumentData` | Native CPU package of nodes, resource definitions and authored prefabs |
| `Document` | Uploaded package with shared topology and resources, addressed by `DocumentId` |
| `Prefab` | Selection of roots in one document. Authored selections have a document-local `PrefabId` |
| `NodeId` | Stable index within one immutable document |
| `Binding<T>` | Immutable association of a document node with a typed resource |
| `Scene` | Runtime owner of instances, with an implicit identity root and independent `SceneId` |
| `PrefabInstance` | One occurrence of a prefab, with an `InstanceId`, parent, transform and per-node state |
| `NodeRef` | An `InstanceId` and a document-local `NodeId` identifying one runtime node |
| `MeshInstance` | A mesh occurrence consumed by the renderer |

Create an empty scene without uploading a dummy model. The first file
loaded has no ownership role. The viewer decides whether to replace the
world, add another instance or switch the displayed prefab. Removing the
environment leaves independent objects in the scene.

Keep runtime handles scoped to their scene and check generations on reuse.
Validate that a referenced node belongs to the instance's selection.
Names are labels and may be missing or repeated. An instance retains the
document data and GPU resources it uses even after the public document
handle is released. In-flight work retains resources through completion.

### Selecting content

- Import each glTF scene as a named or unnamed prefab. Preserve the
  optional default selection. The viewer can fall back to the first
  prefab. A document with no scenes can still supply resources.
- Allow applications to create views from one or more roots. Reject
  duplicate roots and ancestor/descendant overlap within a view so each
  selected node occurs once. Different views can freely overlap.
- A selected root keeps its local transform. Its former ancestors
  contribute neither transforms nor visibility. To reproduce its old
  world pose, supply its former parent's world transform at instantiation.
- A bare mesh is equivalent to a synthetic one-node prefab with identity
  transform. An empty instance can use just its implicit root for grouping.
  Neither operation needs to append nodes to the source document.
- Validate dependencies outside a selection. Initially reject a skin
  whose required joints are missing. Resolve authored LOD alternatives
  explicitly, including detached alternatives. Never silently lose a
  required dependency or import unrelated siblings.

## Linearized topology

Keep native CPU hierarchy types in `vktest-shared`. The importer maps
source IDs to native IDs. The engine owns runtime state and Vulkan work.
The following sketch omits resource types and validation.

```rust
struct Node {
    name: Option<String>,
    parent: Option<NodeId>,
    subtree_end: usize,
    local: LocalTransform,
    visible: bool,
}

enum LocalTransform {
    Trs { translation: Vec3, rotation: Quat, scale: Vec3 },
    Matrix(Affine3A),
}

struct Prefab {
    name: Option<String>,
    roots: Vec<NodeId>,
}
```

Build a depth-first preorder array once. For node index `i`, the range
`i..subtree_end` contains the node and all descendants. A parent precedes
its children. Walk immediate children by starting at `i + 1` and jumping
to each child's exclusive end. Validate the forest before linearizing it.
Remap every node reference, including roots, LOD links and eventually
animation targets and skin joints. Keep source indices available for
diagnostics. Preserve authored TRS components for animation and matrices
for matrix-authored nodes. Accumulate world transforms as affines.

A prefab may span disjoint ranges. Prepare a compact parent-first list
per view, shared by its instances. Each entry identifies a document node
and an optional parent slot within the list. Selected roots have no parent
slot even when the document node has a parent. Resolve document IDs to
slots at the API boundary. Only the selected entries need mutable state.
The evaluation order need not dictate draw order or camera enumeration.

## Typed resource bindings

A node defines a coordinate system and inherited properties. Any number
of resources can share it, including several of the same kind. Use a
child node when a resource needs its own transform, visibility or
animation target. An empty grouping node or a skeleton joint needs no
resource slots.

The [shared binding types](../vktest-shared/src/bindings.rs) keep one
immutable collection per resource type alongside the spatial hierarchy.
The document owns the resource definitions. Multiple bindings can refer
to the same definition.

```rust
struct Binding<T> {
    node: NodeId,
    resource: T,
}

struct BoundHierarchy {
    hierarchy: Hierarchy,
    meshes: Bindings<MeshId>,
    cameras: Bindings<CameraId>,
    lights: Bindings<LightId>,
}
```

For example, a streetlamp can bind two meshes and two lights to one
node. Both meshes use the same evaluated transform. A future mesh
binding can carry a skin reference and morph weights specific to that
occurrence without adding fields to every node. A runtime **attachment**
parents an instance to a target and can change independently of these
authored bindings.

Build each collection after assigning native preorder IDs. Validate the
node IDs and sort stably by `NodeId`, preserving input order for ties.
The glTF adapter expands its optional source references into individual
bindings, including those on detached nodes. Resource IDs retain their
document-local indices.

For a subtree rooted at `i`, binary search for the first binding at or
after `i` and the first at or after `subtree_end`. The slice between
them includes the root and excludes its next sibling. A single-node
lookup uses the same approach with an inclusive upper bound of `i`.
With `B` bindings of one type, finding either slice costs O(log B) and
visiting its `k` entries costs O(k). No allocation or descendant walk
is required. A prefab visits one slice per root in selection order.
Keep compatibility ordering for cameras and transparent draws explicit
when preparing the renderer's flat lists.

## Runtime changes

Each instance has an implicit root so a multi-root prefab can move as a
unit. Its parent can be the scene root, another instance root or a node
in another instance. Evaluate parents before attached instances. Within
each changed instance, walk the prepared list once.

```text
instance_world = attachment_world × instance_local
node_world     = parent_world × node_local
node_enabled   = parent_enabled AND local_enabled
node_visible   = parent_visible AND local_visible
```

For a selected root, use the instance root as its parent. Seed the
instance root from the attachment's inherited state and instance flags.
Start with a simple array of node states per instance. A shared default
pose for unchanged instances is a possible later optimization.

| Operation | Semantics |
| --- | --- |
| Hide | Suppress meshes and lights through inherited visibility. Preserve child values, camera evaluation and interaction |
| Disable | Suppress the authored subtree and its attachments through an independent application override. Preserve identity and state for reactivation |
| Attach | Make the instance transform relative to the target. Reject cycles, stale targets and cross-scene links |
| Detach | Explicitly preserve either world or local transform |
| Remove | Destroy a runtime instance. The default is recursive removal of attachments, with an explicit option to detach children in world space |

Keep [KHR_node_visibility](https://github.com/KhronosGroup/glTF/blob/main/extensions/2.0/Khronos/KHR_node_visibility/README.md)
separate from application enablement, viewer mesh overrides, LOD and
frustum tests. Visibility defaults to true. Animation can change local
visibility without undoing an application disable. Continue evaluating
transforms required by cameras or skin joints even under hidden nodes.
Disabled cameras leave the active scene list until re-enabled. Applications
own their current view and should refresh camera selection after disabling
a camera. Define external joint behavior when adding skins. Use an affine transform when preserving
world space would otherwise lose shear.

## From instances to indirect draws

Prepare the correspondence between evaluated nodes and flat meshes,
lights and cameras when instantiating. A node with no visual attachment
can still affect descendants. One mesh occurrence can supply a transform
to many primitive or meshlet draw records. A `PrefabInstance` implies no
particular Vulkan draw count or hardware instancing strategy.

| Trigger | Work |
| --- | --- |
| Import or upload | Validate topology, prepare geometry and shared resources |
| First use of a prefab | Resolve selected nodes, parent slots and render bindings |
| Add or remove an instance | Update flat ranges and invalidate affected draw layouts. A full layout rebuild is acceptable initially |
| Transform, visibility, animation or attachment change | Evaluate affected instances and dependents. Refresh changed render state, bounds and LOD inputs. A winding change can require rebatching |
| Render a view | Select LOD, prepare blended and transmissive draws, run GPU culling, optional sorting and indirect drawing |

An unchanged world needs no hierarchy evaluation or hierarchy-driven
uploads even when the camera moves. Synchronize edits before preparing
views so multiple views can reuse the same evaluated pose. The existing
[opaque path](rendering.md#frustum-culling) still writes an indirect
command per candidate with instance count zero or one. Grouping repeated
geometry into hardware-instanced draws is an independent optimization.

Initially mark whole instances dirty and propagate changes across
attachments. Coalesce edits before evaluating. The current
[`refresh` path](../vkengine/src/scene/mesh.rs) can compare all opaque
instances and reupload all records after a single edit. CPU hierarchy
invalidation alone does not make GPU uploads incremental. Measure both
costs before introducing subtree dirty ranges or partial buffer updates.

## Incremental plan

Each step should leave the viewer usable. Keep the existing flat native
API available during migration. Introduce the new types alongside it and
retire adapters only after migrating native examples and viewer callers.

### 1. Preserve the hierarchy on the CPU

Add a validated forest builder, typed IDs, prefab views, local transforms
and sorted mesh, camera and light bindings in `vktest-shared`.
Reuse the hierarchy already read by
[gltf-import](../gltf-import/src/scene.rs). Preserve TRS before the
current conversion to affine matrices. Leave Vulkan and the viewer alone.

**Verify** with CPU tests for out-of-order source IDs, multiple roots,
overlapping views, empty nodes, invalid links, cycles, duplicate parents,
subtree boundaries, negative scales and matrix-authored nodes. Check
same-node binding order, source ID remapping and disjoint prefab ranges.

### 2. Derive today's flat scenes from prefab views

Replace the flattening loop in [the engine adapter](../vkengine/src/gltf.rs)
with a default-pose evaluator joining typed bindings to node transforms
and feeding existing `SceneData`. Preserve
camera order, lights, mesh sharing, transparent tie order and LOD group
indices. Detached [LOD alternatives](../vkengine/src/model/lod.rs)
inherit the high-detail root's parent transform as siblings.

**Verify** old and new flat outputs on the same fixtures, including a
document with no scenes and multiple scenes sharing resources. Compare
color and depth captures with identical camera, LOD and sorting settings.
Exercise opaque, masked, blended and transmissive geometry.
For the optional [sample comparison](../vkengine/tests/prefab.rs), set
`GLTF_SAMPLE_MODELS` to the sample checkout's `Models` directory and run
`cargo test --locked -p vkengine --features gltf --test prefab -- --include-ignored`.

### 3. Separate runtime scenes from uploaded assets

Introduce independent scene creation and stable instance handles.
Support authored prefabs and bare meshes first. Migrate the viewer's
empty startup scene, open, add and scene selection paths. Keep legacy
`place_scene` mesh-only semantics during migration. New prefab instances
include lights and cameras. Selecting an active camera remains viewer policy.

The implementation retains `ModelData` and `ModelId` as the document
package and handle. `PrefabRef` combines a model handle and prefab index.
`upload_prefabs` skips legacy render scenes. `upload_model` also constructs
those scenes for existing callers. Each runtime instance retains the
immutable flat definition and optional native hierarchy. Mesh occurrences
hold their own references to uploaded geometry and materials. The viewer
creates one world per authored scene so switching preserves instance edits.

**Verify** two worlds sharing a document, two instances with independent
transforms, removing the first loaded asset, stale handles, unload while
instantiated and teardown with GPU work in flight.

### 4. Enable node edits and inherited visibility

The [node API](../vkengine/src/scene/nodes.rs) stages instance edits
and updates flat records immediately. It scans the instance
in parent-first order and skips evaluation where local and inherited
inputs are unchanged. A failed transform leaves the prior pose intact.
Detached LOD levels inherit their high root's visibility and enablement,
while following its parent for transforms. The renderer still uses its
existing refresh path. Batching several edits into one scan remains an
optimization for animation.

**Verify** hiding a parent and restoring it preserves hidden children.
Check independent copies, hidden lights, usable cameras, mirrored transforms,
both culling paths and LOD transitions. Count evaluated nodes and uploads
to confirm that moving only the camera causes no hierarchy work.

### 5. Compose instances dynamically

`define_prefab` registers a view of one or more disjoint roots on a
live model. Authored indices stay stable. The builder resolves detached
LOD alternatives and checks required joint membership. Skin deformation
is separate work.

[Runtime links](../vkengine/src/scene/attachment.rs) connect an instance
to another instance's implicit root or an authored node. Each instance
tracks its parent target and direct children. Changes propagate in
parent-first order only when the target's world transform or inherited
flags change. All affected poses and views must validate before publishing
any changes. The renderer continues to consume flat arrays.

**Verify** a moving hand holding a sword with an attached light, both
detach modes, disabled parents, nested removal, cycle rejection and a
replacement part attached beside a disabled original.

### 6. Measure update costs and add animation

Measure a static world, one moving instance in a large scene and many
moving instances. Record CPU evaluation, bytes uploaded, layout rebuilds
and GPU time separately. If needed, separate mutable transform and
visibility records from static draw data, respecting frames in flight.
Add TRS playback against node IDs before skinning. Treat skin palettes,
deformed bounds and morph targets as separate follow-up work.

**Verify** independent playback of one clip on two instances, attachment
motion and restoration of the rest pose. Compare static rendering against
the earlier baseline and run Vulkan validation during repeated edits.

For code changes run `cargo test --locked --workspace`,
`cargo check --locked -p vkengine --no-default-features` and
`cargo check --locked -p vkengine --features gltf,winit --examples`.
Use the [profiling guide](profiling.md) for renderer comparisons.
