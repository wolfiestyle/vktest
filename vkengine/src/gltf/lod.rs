use super::*;
fn asset(extras: &str, ids: &str) -> GltfData {
    let json = r#"{
        "asset": {"version":"2.0"},
        "extensionsUsed":["MSFT_lod"],
        "extensionsRequired":["MSFT_lod"],
        "buffers":[{"byteLength":36,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAAAACAPwAAAAAAAAAAAAAAAAAAgD8AAAAA"}],
        "bufferViews":[{"buffer":0,"byteLength":36}],
        "accessors":[{"bufferView":0,"componentType":5126,"count":3,"type":"VEC3","min":[0,0,0],"max":[1,1,0]}],
        "meshes":[{"primitives":[{"attributes":{"POSITION":0}}]}],
        "nodes":[
          {"translation":[10,0,0],"children":[1]},
          {"translation":[1,0,0],"children":[2,3],"extras":EXTRAS,"extensions":{"MSFT_lod":{"ids":IDS}}},
          {"mesh":0},{"mesh":0},
          {"translation":[2,0,0],"children":[5]},
          {"translation":[3,0,0],"mesh":0}
        ],
        "scenes":[{"nodes":[0]},{"nodes":[2]}]
        }"#
    .replace("EXTRAS", extras)
    .replace("IDS", ids);
    GltfData::from_memory(json.as_bytes()).unwrap()
}

#[test]
fn detached_subtree_inherits_parent_and_replaces_both_children() {
    let gltf = asset(r#"{"MSFT_screencoverage":[0.3,0.01]}"#, "[4]");
    let model = ModelData::try_from(gltf).unwrap();
    model.validate().unwrap();
    let scene = &model.scenes[0];
    let levels = &scene.lod_groups[0].levels;
    assert_eq!(levels[0].instances, [0, 1]);
    assert_eq!(levels[1].instances, [2]);
    assert_eq!(levels[0].min_coverage, 0.3);
    assert_eq!(levels[1].min_coverage, 0.01);
    assert_eq!(scene.instances[0].transform.translation.x, 11.);
    assert_eq!(scene.instances[2].transform.translation.x, 15.);
    assert!(model.scenes[1].lod_groups.is_empty());
}

#[test]
fn lod_uses_preorder_membership_and_prefab_relative_parent() {
    let mut data = asset("{}", "[4]");
    // Put one high mesh below the other branch's depth. The high
    // level lists preorder membership in a breadth-first output array.
    data.nodes[2].children.push(import::NodeId(6));
    let mut leaf = data.nodes[3].clone();
    leaf.id = import::NodeId(6);
    leaf.parent = Some(import::NodeId(2));
    data.nodes.push(leaf);
    data.scenes[1].root_nodes = vec![import::NodeId(1)];
    let model = ModelData::try_from(data).unwrap();
    for (scene, offset) in model.scenes.iter().zip([10., 0.]) {
        let levels = &scene.lod_groups[0].levels;
        assert_eq!(levels[0].instances, [0, 2, 1]);
        assert_eq!(levels[1].instances, [3]);
        assert_eq!(scene.instances[0].transform.translation.x, offset + 1.);
        assert_eq!(scene.instances[3].transform.translation.x, offset + 5.);
    }
}

#[test]
fn absent_or_invalid_hints_keep_the_last_level() {
    for extras in ["{}", r#"{"MSFT_screencoverage":[0.2,0.4]}"#] {
        let model = ModelData::try_from(asset(extras, "[4]")).unwrap();
        let levels = &model.scenes[0].lod_groups[0].levels;
        assert_eq!(levels[0].min_coverage, 0.5);
        assert_eq!(levels[1].min_coverage, 0.);
    }
}

#[test]
fn selected_lod_root_rebases_detached_alternatives() {
    let model = ModelData::try_from(asset("{}", "[4]")).unwrap();
    let bound = model.hierarchy.as_ref().unwrap();
    let root = bound.hierarchy.resolve(import::NodeId(1)).unwrap();
    let scene = model
        .prefab_resources
        .build(bound, bound.hierarchy.select(&[root]).unwrap(), &|_| Some(None))
        .unwrap();
    assert_eq!(scene.lod_groups[0].levels[1].instances, [2]);
    assert_eq!(scene.instances[0].transform.translation.x, 1.);
    assert_eq!(scene.instances[2].transform.translation.x, 5.);
}

#[test]
fn rejects_invalid_node_links() {
    for ids in ["[]", "[1]", "[4,4]", "[5]", "[6]", "[0]", "[-1]"] {
        assert!(ModelData::try_from(asset("{}", ids)).is_err(), "{ids}");
    }
}
