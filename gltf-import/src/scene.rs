use crate::import::GltfData;
use crate::mesh::MeshId;
use glam::{Affine3A, Mat4, Quat};
use gltf::scene::Transform;
use std::collections::VecDeque;
use vktest_shared::bindings::{Binding, Bindings, BoundHierarchy};
pub use vktest_shared::bindings::{CameraId, LightId};
use vktest_shared::hierarchy::{Hierarchy, HierarchyError, NodeData, PrefabId, SourceNode, SourcePrefab};
pub use vktest_shared::hierarchy::{LocalTransform, SourceNodeId as NodeId};

#[derive(Debug, Clone)]
pub struct Node {
    pub id: NodeId,
    pub transform: Affine3A,
    pub local_transform: Affine3A,
    /// Original transform representation, including signed TRS scales.
    pub authored_transform: LocalTransform,
    pub visible: bool,
    pub mesh: Option<MeshId>,
    pub camera: Option<CameraId>,
    pub light: Option<LightId>,
    pub children: Vec<NodeId>,
    pub parent: Option<NodeId>,
    pub name: Option<String>,
}

impl From<gltf::Node<'_>> for Node {
    fn from(node: gltf::Node) -> Self {
        let authored_transform = match node.transform() {
            Transform::Matrix { matrix } => LocalTransform::Matrix(Affine3A::from_mat4(Mat4::from_cols_array_2d(&matrix))),
            Transform::Decomposed {
                translation,
                rotation,
                scale,
            } => LocalTransform::Trs {
                scale: scale.into(),
                rotation: Quat::from_array(rotation),
                translation: translation.into(),
            },
        };
        let transform = authored_transform.to_affine();
        Self {
            id: NodeId(node.index()),
            transform,
            local_transform: transform,
            authored_transform,
            visible: node
                .extension_value("KHR_node_visibility")
                .and_then(|ext| ext["visible"].as_bool())
                .unwrap_or(true),
            mesh: node.mesh().map(|m| MeshId(m.index())),
            camera: node.camera().map(|c| CameraId(c.index())),
            light: node.light().map(|l| LightId(l.index())),
            children: node.children().map(|n| NodeId(n.index())).collect(),
            parent: None,
            name: node.name().map(str::to_string),
        }
    }
}

impl GltfData {
    /// Build a native hierarchy from the current source arrays. Source IDs
    /// (including node LOD references) map through `Hierarchy::resolve`.
    pub fn hierarchy(&self) -> Result<Hierarchy, HierarchyError> {
        let nodes = self
            .nodes
            .iter()
            .map(|node| {
                // Preserve edits made through the existing affine field.
                let local = if node.local_transform == node.authored_transform.to_affine() {
                    node.authored_transform
                } else {
                    LocalTransform::Matrix(node.local_transform)
                };
                SourceNode {
                    data: NodeData {
                        name: node.name.clone(),
                        local,
                        visible: node.visible,
                    },
                    children: node.children.clone(),
                }
            })
            .collect();
        let prefabs = self
            .scenes
            .iter()
            .map(|scene| SourcePrefab {
                name: scene.name.clone(),
                roots: scene.root_nodes.clone(),
            })
            .collect();
        Hierarchy::build(nodes, prefabs, self.document.default_scene().map(|scene| PrefabId(scene.index())))
    }

    /// Convert topology and resource references together, including detached nodes.
    pub fn bound_hierarchy(&self) -> Result<BoundHierarchy, HierarchyError> {
        let hierarchy = self.hierarchy()?;
        let mut meshes = Vec::new();
        let mut cameras = Vec::new();
        let mut lights = Vec::new();
        for (i, native) in hierarchy.nodes().iter().enumerate() {
            let node = vktest_shared::hierarchy::NodeId(i);
            let source = &self[native.source];
            if let Some(resource) = source.mesh {
                meshes.push(Binding { node, resource });
            }
            if let Some(resource) = source.camera {
                cameras.push(Binding { node, resource });
            }
            if let Some(resource) = source.light {
                lights.push(Binding { node, resource });
            }
        }
        Ok(BoundHierarchy {
            meshes: Bindings::new(&hierarchy, meshes)?,
            cameras: Bindings::new(&hierarchy, cameras)?,
            lights: Bindings::new(&hierarchy, lights)?,
            hierarchy,
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Scene {
    pub root_nodes: Vec<NodeId>,
    pub name: Option<String>,
}

impl Scene {
    pub fn nodes<'a>(&self, gltf: &'a GltfData) -> NodeTreeIter<'a> {
        NodeTreeIter {
            nodes: &gltf.nodes,
            queue: VecDeque::from(self.root_nodes.clone()),
        }
    }
}

impl From<gltf::Scene<'_>> for Scene {
    fn from(scene: gltf::Scene) -> Self {
        Self {
            root_nodes: scene.nodes().map(|n| NodeId(n.index())).collect(),
            name: scene.name().map(str::to_string),
        }
    }
}

#[derive(Debug, Clone)]
pub struct NodeTreeIter<'a> {
    nodes: &'a [Node],
    queue: VecDeque<NodeId>,
}

impl<'a> Iterator for NodeTreeIter<'a> {
    type Item = &'a Node;

    fn next(&mut self) -> Option<Self::Item> {
        self.queue.pop_front().map(|curr_id| {
            let curr_node = &self.nodes[curr_id.0];
            self.queue.extend(curr_node.children.iter());
            curr_node
        })
    }
}

#[derive(Debug, Clone, PartialEq)]
pub struct Camera {
    pub projection: Projection,
    pub name: Option<String>,
}

impl From<gltf::Camera<'_>> for Camera {
    fn from(camera: gltf::Camera) -> Self {
        Self {
            projection: projection(camera.projection()),
            name: camera.name().map(str::to_string),
        }
    }
}

pub use vktest_shared::scene::CameraProjection as Projection;

fn projection(proj: gltf::camera::Projection) -> Projection {
    match proj {
        gltf::camera::Projection::Orthographic(ortho) => Projection::Orthographic {
            half_width: ortho.xmag(),
            half_height: ortho.ymag(),
            near: ortho.znear(),
            far: ortho.zfar(),
        },
        gltf::camera::Projection::Perspective(persp) => Projection::Perspective {
            aspect_ratio: persp.aspect_ratio(),
            fov: persp.yfov(),
            near: persp.znear(),
            far: persp.zfar(),
        },
    }
}

pub use vktest_shared::scene::LightType;

#[derive(Debug, Clone, PartialEq)]
pub struct Light {
    pub color: [f32; 3],
    pub intensity: f32,
    pub range: Option<f32>,
    pub type_: LightType,
    pub name: Option<String>,
}

impl From<gltf::khr_lights_punctual::Light<'_>> for Light {
    fn from(light: gltf::khr_lights_punctual::Light) -> Self {
        use gltf::khr_lights_punctual::Kind;

        let type_ = match light.kind() {
            Kind::Directional => LightType::Directional,
            Kind::Point => LightType::Point,
            Kind::Spot {
                inner_cone_angle: inner_angle,
                outer_cone_angle: outer_angle,
            } => LightType::Spot { inner_angle, outer_angle },
        };
        Self {
            color: light.color(),
            intensity: light.intensity(),
            range: light.range(),
            type_,
            name: light.name().map(str::to_string),
        }
    }
}
