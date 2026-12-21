use glam::Vec3;
use gltf_import::{GltfData, NodeId};

#[test]
fn optional_pointer_channels_keep_core_animation_and_binary_data() {
    let json = br#"{
        "asset":{"version":"2.0"},
        "extensionsUsed":["KHR_animation_pointer","KHR_node_visibility"],
        "nodes":[{"extensions":{"KHR_node_visibility":{"visible":false}}}],
        "buffers":[{"byteLength":16}],
        "bufferViews":[{"buffer":0,"byteLength":16}],
        "accessors":[
            {"bufferView":0,"componentType":5126,"count":1,"type":"SCALAR","min":[0],"max":[0]},
            {"bufferView":0,"byteOffset":4,"componentType":5126,"count":1,"type":"VEC3"}
        ],
        "animations":[{
            "samplers":[{"input":0,"output":1}],
            "channels":[
                {"sampler":0,"target":{"node":0,"path":"translation"}},
                {"sampler":0,"target":{"path":"pointer","extensions":{"KHR_animation_pointer":{"pointer":"/nodes/0/extensions/KHR_node_visibility/visible"}}}}
            ]
        }]
    }"#;
    let bytes = gltf::binary::Glb {
        header: gltf::binary::Header {
            magic: *b"glTF",
            version: 2,
            length: 0,
        },
        json: std::borrow::Cow::Borrowed(json),
        bin: Some(std::borrow::Cow::Borrowed(&[0; 16])),
    }
    .to_vec()
    .unwrap();
    let data = GltfData::from_memory(&bytes).unwrap();
    assert_eq!(data.buffers[0].data.len(), 16);
    assert!(!data.nodes[0].visible);
    let channel = data.document.animations().next().unwrap();
    assert_eq!(channel.channels().count(), 1);
    assert_eq!(
        channel.channels().next().unwrap().target().property(),
        gltf::animation::Property::Translation
    );
    let required = std::str::from_utf8(json).unwrap().replace("extensionsUsed", "extensionsRequired");
    assert!(matches!(
        GltfData::from_memory(required.as_bytes()),
        Err(gltf_import::ImportError::UnsupportedExtensions(_))
    ));
}

#[test]
fn node_visibility_supports_required_extension_and_defaults() {
    let json = r#"{
        "asset":{"version":"2.0"},
        "extensionsUsed":["KHR_node_visibility"],
        "extensionsRequired":["KHR_node_visibility"],
        "nodes":[
            {"children":[1,2],"extensions":{"KHR_node_visibility":{"visible":false}}},
            {"extensions":{"KHR_node_visibility":{}}}, {}
        ],
        "scenes":[{"nodes":[0]}]
    }"#;
    let data = GltfData::from_memory(json.as_bytes()).unwrap();
    assert!(!data.nodes[0].visible);
    assert!(data.nodes[1].visible && data.nodes[2].visible);
    let h = data.hierarchy().unwrap();
    let pose = h.prefab(vktest_shared::hierarchy::PrefabId(0)).unwrap().default_pose(None);
    assert!(pose.iter().all(|entry| !entry.visible));
    for value in ["null", "1", "\"false\""] {
        let invalid = json.replace("false", value);
        assert!(matches!(
            GltfData::from_memory(invalid.as_bytes()),
            Err(gltf_import::ImportError::InvalidNodeVisibility { node: 0 })
        ));
    }
}

const MODEL: &[u8] = br#"{
    "asset": {"version": "2.0"},
    "nodes": [
        {"translation": [1, 2, 0]},
        {"translation": [4, 0, 0], "children": [0]},
        {"translation": [10, 0, 0], "scale": [2, 3, 1], "children": [1]},
        {"translation": [-5, 0, 0]},
        {"translation": [0, 0, 7]}
    ],
    "scenes": [{"nodes": [2, 3]}, {"nodes": [4]}]
}"#;

#[test]
fn resolves_world_transforms_when_children_precede_parents() {
    let data = GltfData::from_memory(MODEL).unwrap();
    let grandchild = &data[NodeId(0)];
    let parent = &data[NodeId(1)];
    let root = &data[NodeId(2)];

    assert_eq!(grandchild.parent, Some(parent.id));
    assert_eq!(parent.parent, Some(root.id));
    assert_eq!(root.parent, None);

    assert_eq!(grandchild.local_transform.transform_point3(Vec3::ZERO), Vec3::new(1.0, 2.0, 0.0));
    assert_eq!(root.transform.transform_point3(Vec3::ZERO), Vec3::new(10.0, 0.0, 0.0));
    assert_eq!(parent.transform.transform_point3(Vec3::ZERO), Vec3::new(18.0, 0.0, 0.0));
    assert_eq!(grandchild.transform.transform_point3(Vec3::ZERO), Vec3::new(20.0, 6.0, 0.0));
    assert_eq!(grandchild.transform.transform_point3(Vec3::X), Vec3::new(22.0, 6.0, 0.0));
}

#[test]
fn visits_all_nodes_in_the_selected_scene() {
    let data = GltfData::from_memory(MODEL).unwrap();
    let mut first_scene_nodes: Vec<_> = data.scenes[0].nodes(&data).map(|node| node.id.0).collect();
    first_scene_nodes.sort_unstable();

    assert_eq!(first_scene_nodes, [0, 1, 2, 3]);
    assert_eq!(data.scenes[1].nodes(&data).map(|node| node.id).collect::<Vec<_>>(), [NodeId(4)]);
}

#[test]
fn native_views_share_nodes_and_preserve_authored_transforms() {
    use vktest_shared::hierarchy::{LocalTransform, NodeId as NativeId, PrefabId};
    let mut data = GltfData::from_memory(
        br#"{
        "asset":{"version":"2.0"},
        "nodes":[
            {"matrix":[1,0,0,0,0,1,0,0,0,0,1,0,4,5,6,1]},
            {"name":"Parent","children":[0],"scale":[1,-2,3]},
            {}
        ],
        "scenes":[{"name":"Both","nodes":[2,1]},{"nodes":[1]}],
        "scene":1
    }"#,
    )
    .unwrap();
    let h = data.hierarchy().unwrap();
    assert_eq!(h.prefab_count(), 2);
    assert_eq!(h.default_prefab(), Some(PrefabId(1)));
    let both = h.prefab(PrefabId(0)).unwrap();
    assert_eq!(both.name, Some("Both"));
    assert_eq!(both.roots(), &[NativeId(2), NativeId(0)]);
    assert_eq!(h.prefab(PrefabId(1)).unwrap().roots(), &[NativeId(0)]);
    assert_eq!(h.resolve(NodeId(0)), Some(NativeId(1)));
    let parent = &h.nodes()[0].data;
    assert_eq!(parent.name.as_deref(), Some("Parent"));
    assert!(matches!(parent.local, LocalTransform::Trs {scale, ..} if scale == Vec3::new(1.,-2.,3.)));
    let child = h.nodes()[1].data.local;
    assert!(matches!(child, LocalTransform::Matrix(_)));
    assert_eq!(parent.local.to_affine() * child.to_affine(), data.nodes[0].transform);
    data.nodes[1].local_transform = glam::Affine3A::IDENTITY;
    assert_eq!(
        data.hierarchy().unwrap().nodes()[0].data.local,
        LocalTransform::Matrix(glam::Affine3A::IDENTITY)
    );
}

#[test]
fn native_document_without_scenes_keeps_detached_nodes() {
    let data = GltfData::from_memory(br#"{"asset":{"version":"2.0"},"nodes":[{}]}"#).unwrap();
    let h = data.hierarchy().unwrap();
    assert_eq!(h.default_prefab(), None);
    assert_eq!(h.prefab_count(), 0);
    let root = h.resolve(NodeId(0)).unwrap();
    assert_eq!(h.select(&[root]).unwrap().entries().count(), 1);
}

#[test]
fn native_bindings_follow_preorder_and_keep_detached_resources() {
    use gltf_import::{CameraId, LightId, MeshId};
    use vktest_shared::hierarchy::{NodeId as NativeId, PrefabId};
    let data = GltfData::from_memory(
        br#"{
        "asset":{"version":"2.0"},
        "extensionsUsed":["KHR_lights_punctual"],
        "extensions":{"KHR_lights_punctual":{"lights":[{"type":"point"}]}},
        "cameras":[{"type":"perspective","perspective":{"yfov":1,"znear":0.1}}],
        "buffers":[{"byteLength":36,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}],
        "bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "nodes":[
            {"mesh":0,"camera":0,"extensions":{"KHR_lights_punctual":{"light":0}}},
            {"children":[0],"mesh":0},
            {"camera":0}
        ],
        "scenes":[{"nodes":[1]}]
    }"#,
    )
    .unwrap();
    let bound = data.bound_hierarchy().unwrap();
    let prefab = bound.hierarchy.prefab(PrefabId(0)).unwrap();
    let child = bound.hierarchy.resolve(NodeId(0)).unwrap();
    assert_eq!(child, NativeId(1));
    assert_eq!(bound.meshes.for_node(child)[0].resource, MeshId(0));
    assert_eq!(
        bound.meshes.for_prefab(prefab).map(|entry| entry.node).collect::<Vec<_>>(),
        [NativeId(0), child]
    );
    assert_eq!(bound.lights.for_node(child)[0].resource, LightId(0));
    assert_eq!(bound.cameras.for_node(child)[0].resource, CameraId(0));
    assert_eq!(bound.cameras.as_slice().len(), 2);
    assert_eq!(bound.cameras.for_prefab(prefab).count(), 1);
}
