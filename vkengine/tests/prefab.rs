#![cfg(feature = "gltf")]

use vkengine::gltf::import::GltfData;
use vkengine::model::ModelData;
use vkengine::{Camera, LightData};

// Compare with the old breadth-first adapter for documents without LOD.
// Detached alternatives and their group indices have separate unit tests.
fn compare_flat_scenes(data: &GltfData) {
    assert!(data.node_lods().unwrap().is_empty());
    let model = ModelData::from_gltf(data).unwrap();
    assert_eq!(model.default_scene, data.document.default_scene().map(|s| s.index()));
    assert_eq!(model.scenes.len(), data.scenes.len());
    for (source, scene) in data.scenes.iter().zip(&model.scenes) {
        assert_eq!(scene.name, source.name);
        let mut meshes = scene.instances.iter();
        let mut cameras = scene.cameras.iter();
        let mut lights = scene.lights.iter();
        for node in source.nodes(data) {
            if let Some(id) = node.mesh {
                let instance = meshes.next().unwrap();
                assert_eq!(instance.mesh, id);
                assert_eq!(
                    instance.name,
                    Some(data[id].name.clone().unwrap_or_else(|| format!("Node {}", node.id.0)))
                );
                assert_eq!(instance.transform, node.transform);
                assert!(instance.enabled);
            }
            if let Some(id) = node.camera {
                assert_eq!(*cameras.next().unwrap(), Camera::from_gltf(&data[id], node));
            }
            if let Some(id) = node.light {
                let expected = LightData::from_gltf(&data[id], node);
                assert_eq!(bytemuck::bytes_of(lights.next().unwrap()), bytemuck::bytes_of(&expected));
            }
        }
        assert_eq!((meshes.len(), cameras.len(), lights.len()), (0, 0, 0));
        assert!(scene.lod_groups.is_empty());
    }
}

#[test]
fn preserves_breadth_first_order_across_shared_subtrees() {
    let mut data = GltfData::from_memory(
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
            {"mesh":0,"camera":0,"extensions":{"KHR_lights_punctual":{"light":0}},"translation":[1,0,0]},
            {"mesh":0,"camera":0,"extensions":{"KHR_lights_punctual":{"light":0}},"translation":[2,0,0]},
            {"children":[0],"translation":[10,0,0]},
            {"mesh":0,"translation":[3,0,0]}
        ],
        "scenes":[{"name":"Both","nodes":[2,1,3]},{"nodes":[3,2]}],"scene":1
    }"#,
    )
    .unwrap();
    compare_flat_scenes(&data);
    // Recompute from current locals even when the importer cached an older world pose.
    data.nodes[2].local_transform = glam::Affine3A::from_translation(glam::Vec3::X * 20.);
    let scene = &ModelData::try_from(data).unwrap().scenes[0];
    assert_eq!(scene.instances[2].transform.translation.x, 21.);
    assert_eq!(scene.cameras[1].position.x, 21.);
    assert_eq!(scene.lights[1].pos.x, 21.);
}

#[test]
#[ignore = "set GLTF_SAMPLE_MODELS to the Models directory of glTF-Sample-Assets"]
fn sample_visibility_defaults() {
    let root = std::path::PathBuf::from(std::env::var_os("GLTF_SAMPLE_MODELS").unwrap());
    for (name, mesh_count, light_count) in [("NodeVisibilityTest", 3, 0), ("CubeVisibility", 2, 0), ("LightVisibility", 1, 2)] {
        let path = root.join(name).join("glTF").join(format!("{name}.gltf"));
        let model = ModelData::try_from(GltfData::from_file(path).unwrap()).unwrap();
        let scene = &model.scenes[model.default_scene.unwrap_or(0)];
        assert_eq!(
            (0..scene.instances.len()).filter(|&i| scene.mesh_visible(i)).count(),
            mesh_count,
            "{name}"
        );
        assert_eq!(scene.visible_lights().count(), light_count, "{name}");
    }
}

#[test]
fn asset_only_document_has_no_implicit_scene() {
    compare_flat_scenes(&GltfData::from_memory(br#"{"asset":{"version":"2.0"},"nodes":[{}]}"#).unwrap());
}

#[test]
#[ignore = "set GLTF_SAMPLE_MODELS to the Models directory of glTF-Sample-Assets"]
fn compare_sample_asset_scenes() {
    let root = std::path::PathBuf::from(std::env::var_os("GLTF_SAMPLE_MODELS").unwrap());
    for name in [
        "Cameras",
        "LightsPunctualLamp",
        "AlphaBlendModeTest",
        "TransmissionTest",
        "VirtualCity",
        "Sponza",
    ] {
        eprintln!("Checking {name}");
        let path = root.join(name).join("glTF").join(format!("{name}.gltf"));
        compare_flat_scenes(&GltfData::from_file(path).unwrap());
    }
}
