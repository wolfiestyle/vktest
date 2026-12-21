use crate::draco::{DRACO_EXTENSION, viewless_accessor_paths};
use crate::material::{ImageId, Material, MaterialId, Texture, TextureInfo};
use crate::mesh::{MeshData, MeshId};
use crate::scene::{Camera, CameraId, Light, LightId, Node, NodeId, Scene};
use crate::types::*;
use crate::uri::{ModelDirectory, Uri};
use gltf::Document;
use gltf::json::{self, validation::Validate};
use image::{DynamicImage, ImageFormat};
use std::borrow::Cow;
use std::collections::VecDeque;
use std::fs::File;
use std::io::{self, BufRead, BufReader, Seek};
use std::ops;
use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

#[derive(Debug, Clone)]
pub struct GltfData {
    pub document: Document,
    pub buffers: Vec<BufferData>,
    pub images: Vec<Image>,
    pub meshes: Vec<MeshData>,
    pub materials: Vec<Material>,
    pub textures: Vec<Texture>,
    pub nodes: Vec<Node>,
    pub scenes: Vec<Scene>,
    pub cameras: Vec<Camera>,
    pub lights: Vec<Light>,
}

/// Validated document and buffers shared by the independent import stages.
/// Retain the original directory handle until external images have been read.
pub struct GltfImport {
    document: Document,
    directory: Option<ModelDirectory>,
    buffers: Vec<BufferData>,
    materials: Vec<Material>,
    textures: Vec<Texture>,
}

impl GltfImport {
    pub fn from_file(path: impl AsRef<Path>) -> ImportResult<Self> {
        let path = path.as_ref();
        if path.file_name().is_none() {
            return Err(ImportError::Io(
                io::Error::new(io::ErrorKind::InvalidInput, "expected a model filename"),
                path.into(),
            ));
        }
        let directory = ModelDirectory::open(path.parent().unwrap_or_else(|| Path::new(".")))?;
        // The caller selects the model path. Only URIs from the model are confined to its directory.
        let file = File::open(path).map_err(|err| ImportError::Io(err, path.into()))?;
        let mut reader = BufReader::new(file);
        let gltf = match gltf::Gltf::from_reader_without_validation(&mut reader) {
            Err(err @ gltf::Error::Deserialize(_)) => {
                reader.rewind().map_err(gltf::Error::from)?;
                Self::without_pointer_channels(reader, err)?
            }
            result => result?,
        };
        Self::parse(gltf, Some(directory), Some(path))
    }

    // gltf-json requires a target node even for optional pointer channels.
    // Retry only failed deserialization, preserving ordinary channels and the GLB payload.
    fn without_pointer_channels(mut reader: impl BufRead, original: gltf::Error) -> ImportResult<gltf::Gltf> {
        let (mut root, blob): (json::Value, _) = if reader.fill_buf().map_err(gltf::Error::from)?.starts_with(b"glTF") {
            let glb = gltf::binary::Glb::from_reader(reader).map_err(gltf::Error::from)?;
            (
                json::deserialize::from_slice(&glb.json).map_err(gltf::Error::from)?,
                glb.bin.map(Cow::into_owned),
            )
        } else {
            (json::deserialize::from_reader(reader).map_err(gltf::Error::from)?, None)
        };
        const POINTER: &str = "KHR_animation_pointer";
        if root["extensionsRequired"]
            .as_array()
            .is_some_and(|names| names.iter().any(|name| name == POINTER))
        {
            return Err(ImportError::UnsupportedExtensions(vec![POINTER.into()]));
        }
        if !root["extensionsUsed"]
            .as_array()
            .is_some_and(|names| names.iter().any(|name| name == POINTER))
        {
            return Err(original.into());
        }
        let mut removed = 0;
        if let Some(animations) = root.get_mut("animations").and_then(json::Value::as_array_mut) {
            animations.retain_mut(|animation| {
                let Some(channels) = animation.get_mut("channels").and_then(json::Value::as_array_mut) else {
                    return true;
                };
                let before = channels.len();
                channels.retain(|channel| {
                    let target = &channel["target"];
                    !(target["path"] == "pointer" && target["extensions"][POINTER]["pointer"].is_string())
                });
                removed += before - channels.len();
                before == 0 || !channels.is_empty()
            });
        }
        if removed == 0 {
            return Err(original.into());
        }
        tracing::debug!(removed, "Skipping optional animation pointer channels");
        let bytes = json::serialize::to_vec(&root).map_err(gltf::Error::from)?;
        let document = Document::from_json_without_validation(json::deserialize::from_slice(&bytes).map_err(gltf::Error::from)?);
        Ok(gltf::Gltf { document, blob })
    }

    fn parse(gltf: gltf::Gltf, directory: Option<ModelDirectory>, path: Option<&Path>) -> ImportResult<Self> {
        // gltf-json parses volume materials with the feature enabled, but omits
        // the extension from its required-extension allowlist.
        let mut extra_supported = vec![DRACO_EXTENSION, "KHR_materials_volume", "KHR_node_visibility"];
        if !gltf.document.materials().any(|m| m.extension_value("MSFT_lod").is_some()) {
            extra_supported.push("MSFT_lod");
        }
        // Check required extensions first because missing extension support can cause
        // cascading validation errors. allow_empty_texture admits DDS, which we cannot load.
        let unsupported = |ext: &&str| {
            !extra_supported.contains(ext) && (*ext == "MSFT_texture_dds" || !json::extensions::ENABLED_EXTENSIONS.contains(ext))
        };
        let required: Vec<_> = gltf.document.extensions_required().filter(unsupported).map(str::to_owned).collect();
        if !required.is_empty() {
            return Err(ImportError::UnsupportedExtensions(required));
        }
        let optional: Vec<_> = gltf.document.extensions_used().filter(unsupported).collect();
        if !optional.is_empty() {
            tracing::warn!(
                path = path.map(|path| tracing::field::display(path.display())),
                extensions = ?optional,
                "Ignoring unsupported optional glTF extensions"
            );
        }

        let root = gltf.document.as_json();
        let draco_accessors = viewless_accessor_paths(root);
        let extra_required_paths: Vec<_> = root
            .extensions_required
            .iter()
            .enumerate()
            .filter(|(_, ext)| extra_supported.contains(&ext.as_str()))
            .map(|(index, ext)| json::Path::new().field("extensionsRequired").index(index).value_str(ext))
            .collect();
        let mut errors = Vec::new();
        root.validate(root, json::Path::new, &mut |path, error| {
            let path = path();
            // Ignore the missing allowlist entries and permit Draco's viewless accessors.
            if error == json::validation::Error::Unsupported && extra_required_paths.contains(&path)
                || error == json::validation::Error::Missing && draco_accessors.contains(&path.0)
            {
                return;
            }
            errors.push((path, error));
        });
        if !errors.is_empty() {
            return Err(gltf::Error::Validation(errors).into());
        }
        for node in gltf.document.nodes() {
            if let Some(ext) = node.extension_value("KHR_node_visibility")
                && (!ext.is_object() || ext.get("visible").is_some_and(|value| !value.is_boolean()))
            {
                return Err(ImportError::InvalidNodeVisibility { node: node.index() });
            }
        }

        let image_count = gltf.document.images().len();
        let textures = gltf
            .document
            .textures()
            .map(|texture| Texture::from_gltf(texture, image_count))
            .collect::<ImportResult<_>>()?;
        let buffers = BufferData::import_buffers(&gltf.document, gltf.blob, directory.as_ref())?;
        let materials = gltf
            .document
            .materials()
            .map(Material::try_from)
            .collect::<ImportResult<Vec<_>>>()?;
        Ok(Self {
            document: gltf.document,
            directory,
            buffers,
            materials,
            textures,
        })
    }

    pub fn textures(&self) -> &[Texture] {
        &self.textures
    }

    pub fn materials(&self) -> &[Material] {
        &self.materials
    }

    pub fn import_images(&self) -> Vec<Image> {
        self.import_images_with(|_, _| {})
    }

    /// Report each decoded image on its worker, retaining document order in the result.
    pub fn import_images_with(&self, ready: impl Fn(ImageId, &Image) + Sync) -> Vec<Image> {
        let started = Instant::now();
        let images = Image::import_images(&self.document, &self.buffers, self.directory.as_ref(), &ready);
        tracing::info!(images = images.len(), elapsed = ?started.elapsed(), "Imported glTF images");
        images
    }

    pub fn import_meshes(&self) -> ImportResult<Vec<MeshData>> {
        let started = Instant::now();
        let meshes = crate::mesh::import_meshes(&self.document, &self.buffers, &self.materials)?;
        tracing::info!(meshes = meshes.len(), elapsed = ?started.elapsed(), "Imported glTF meshes");
        Ok(meshes)
    }

    fn import(self) -> ImportResult<GltfData> {
        let (images, meshes) = rayon::join(|| self.import_images(), || self.import_meshes());
        self.finish(images, meshes?)
    }

    /// Assemble the images and meshes produced by this import in document order.
    pub fn finish(self, images: Vec<Image>, meshes: Vec<MeshData>) -> ImportResult<GltfData> {
        if images.len() != self.document.images().len() || meshes.len() != self.document.meshes().len() {
            return Err(ImportError::IncompleteImport);
        }
        let Self {
            document,
            buffers,
            materials,
            textures,
            ..
        } = self;
        let nodes = document.nodes().map(From::from).collect();
        let scenes = document.scenes().map(From::from).collect();
        let cameras = document.cameras().map(From::from).collect();
        let lights = document.lights().map(|iter| iter.map(From::from).collect()).unwrap_or_default();
        let mut this = GltfData {
            document,
            buffers,
            images,
            meshes,
            materials,
            textures,
            nodes,
            scenes,
            cameras,
            lights,
        };

        this.validate_scene_graph()?;
        this.set_node_parents();
        this.update_transforms();
        this.set_srgb_images();

        Ok(this)
    }
}

impl GltfData {
    pub fn from_file(path: impl AsRef<Path>) -> ImportResult<Self> {
        GltfImport::from_file(path)?.import()
    }

    pub fn from_memory(bytes: &[u8]) -> ImportResult<Self> {
        let gltf = match gltf::Gltf::from_slice_without_validation(bytes) {
            Err(err @ gltf::Error::Deserialize(_)) => GltfImport::without_pointer_channels(bytes, err)?,
            result => result?,
        };
        GltfImport::parse(gltf, None, None)?.import()
    }

    /// Check root and child references and reject cycles in the node graph.
    pub fn validate_scene_graph(&self) -> ImportResult<()> {
        for (scene, data) in self.scenes.iter().enumerate() {
            for &NodeId(node) in &data.root_nodes {
                if node >= self.nodes.len() {
                    return Err(ImportError::InvalidSceneRoot { scene, node });
                }
            }
        }

        // Count every child edge before assigning parents. A single parent per node
        // would hide cycles in malformed graphs that give a node multiple parents.
        let mut incoming = vec![0usize; self.nodes.len()];
        for (node, data) in self.nodes.iter().enumerate() {
            for &NodeId(child) in &data.children {
                let count = incoming.get_mut(child).ok_or(ImportError::InvalidChildNode { node, child })?;
                *count += 1;
            }
        }
        let mut ready: VecDeque<_> = incoming
            .iter()
            .enumerate()
            .filter_map(|(node, &count)| (count == 0).then_some(node))
            .collect();
        let mut resolved = 0;
        while let Some(node) = ready.pop_front() {
            resolved += 1;
            for &NodeId(child) in &self.nodes[node].children {
                incoming[child] -= 1;
                if incoming[child] == 0 {
                    ready.push_back(child);
                }
            }
        }
        if resolved != self.nodes.len() {
            return Err(ImportError::NodeCycle);
        }
        Ok(())
    }

    fn set_node_parents(&mut self) {
        let mut parents = vec![None; self.nodes.len()];
        for node in &self.nodes {
            for child_id in &node.children {
                parents[child_id.0] = Some(node.id);
            }
        }
        for (node, parent) in self.nodes.iter_mut().zip(parents) {
            node.parent = parent;
        }
    }

    fn update_transforms(&mut self) {
        // glTF only recommends that parent nodes come before their children in the node array,
        // so world transforms are resolved in parent-first order instead of relying on indices.
        let node_count = self.nodes.len();
        let mut children: Vec<Vec<usize>> = vec![Vec::new(); node_count];
        let mut ready: VecDeque<usize> = VecDeque::new();
        for (i, node) in self.nodes.iter().enumerate() {
            match node.parent {
                Some(NodeId(parent_id)) => children[parent_id].push(i),
                None => ready.push_back(i),
            }
        }

        while let Some(i) = ready.pop_front() {
            let local_transform = self.nodes[i].local_transform;
            let parent_transform = match self.nodes[i].parent {
                Some(NodeId(parent_id)) => Some(self.nodes[parent_id].transform),
                None => None,
            };
            self.nodes[i].transform = parent_transform.map_or(local_transform, |parent| parent * local_transform);
            ready.extend(children[i].iter().copied());
        }
    }

    fn set_srgb_images(&mut self) {
        for material in &self.materials {
            for info in [
                material.normal_tex,
                material.metallic_roughness_tex,
                material.occlusion_tex,
                material.transmission_tex,
                material.thickness_tex,
            ]
            .into_iter()
            .flatten()
            {
                self.textures[info.id].srgb.get_or_insert(false);
            }
            for info in [material.color_tex, material.emissive_tex].into_iter().flatten() {
                let texture = &mut self.textures[info.id];
                texture.srgb = Some(true);
                for id in [texture.image, texture.basis_image, texture.webp_image].into_iter().flatten() {
                    self.images[id.0].srgb = true;
                }
            }
        }
    }
}

impl ops::Index<ImageId> for GltfData {
    type Output = Image;

    #[inline]
    fn index(&self, id: ImageId) -> &Self::Output {
        &self.images[id.0]
    }
}

impl ops::Index<MeshId> for GltfData {
    type Output = MeshData;

    #[inline]
    fn index(&self, id: MeshId) -> &Self::Output {
        &self.meshes[id.0]
    }
}

impl ops::Index<MaterialId> for GltfData {
    type Output = Material;

    #[inline]
    fn index(&self, id: MaterialId) -> &Self::Output {
        &self.materials[id.0]
    }
}

impl ops::Index<TextureInfo> for GltfData {
    type Output = Texture;

    #[inline]
    fn index(&self, info: TextureInfo) -> &Self::Output {
        &self.textures[info.id]
    }
}

impl ops::Index<NodeId> for GltfData {
    type Output = Node;

    #[inline]
    fn index(&self, id: NodeId) -> &Self::Output {
        &self.nodes[id.0]
    }
}

impl ops::Index<CameraId> for GltfData {
    type Output = Camera;

    #[inline]
    fn index(&self, id: CameraId) -> &Self::Output {
        &self.cameras[id.0]
    }
}

impl ops::Index<LightId> for GltfData {
    type Output = Light;

    #[inline]
    fn index(&self, id: LightId) -> &Self::Output {
        &self.lights[id.0]
    }
}

#[derive(Debug, Clone)]
pub struct BufferData {
    pub data: Vec<u8>,
    pub name: Option<String>,
}

impl BufferData {
    fn import_buffers(document: &Document, mut blob: Option<Vec<u8>>, directory: Option<&ModelDirectory>) -> ImportResult<Vec<Self>> {
        use gltf::buffer::Source;

        document
            .buffers()
            .map(|buffer| {
                let data = match buffer.source() {
                    Source::Uri(uri) => Uri::parse(uri)?.read_contents(directory)?,
                    Source::Bin => blob.take().ok_or(ImportError::MissingBlob)?,
                };
                if data.len() < buffer.length() {
                    return Err(ImportError::BufferSize {
                        id: buffer.index(),
                        actual: data.len(),
                        expected: buffer.length(),
                    });
                }
                Ok(Self {
                    data,
                    name: buffer.name().map(str::to_string),
                })
            })
            .collect::<Result<_, _>>()
    }

    /// The bytes of a buffer view. glTF parsing does not check view ranges, so a
    /// malformed file can describe a view outside its buffer.
    pub fn view_slice<'a>(buffers: &'a [Self], view: &gltf::buffer::View) -> ImportResult<&'a [u8]> {
        let range_error = || ImportError::BufferViewRange { id: view.index() };
        let buffer = buffers.get(view.buffer().index()).ok_or_else(range_error)?;
        let start = view.offset();
        let end = start.checked_add(view.length()).ok_or_else(range_error)?;
        // Data can be longer than the declared length; views must stay within the declaration.
        if end > view.buffer().length() {
            return Err(range_error());
        }
        buffer.data.get(start..end).ok_or_else(range_error)
    }
}

#[derive(Debug, Clone)]
pub struct Image {
    pub data: ImageData,
    pub mime_type: Option<String>,
    pub srgb: bool,
    pub name: Option<String>,
}

impl Image {
    fn import_images(
        document: &Document, buffers: &[BufferData], directory: Option<&ModelDirectory>, ready: &(impl Fn(ImageId, &Image) + Sync),
    ) -> Vec<Self> {
        use rayon::prelude::*;
        document
            .images()
            .collect::<Vec<_>>()
            .into_par_iter()
            .map(|image_src| {
                let (data, mime_type) = ImageData::load(&image_src, buffers, directory);
                let image = Image {
                    data,
                    mime_type,
                    srgb: false,
                    name: image_src.name().map(str::to_string),
                };
                ready(ImageId(image_src.index()), &image);
                image
            })
            .collect()
    }
}

#[derive(Debug, Clone)]
pub enum ImageData {
    Decoded(Arc<DynamicImage>),
    Ktx2(Vec<u8>),
    Raw(Vec<u8>),
    Uri(String),
    Missing(Arc<ImportError>),
}

impl ImageData {
    fn load(image_src: &gltf::image::Image, buffers: &[BufferData], directory: Option<&ModelDirectory>) -> (Self, Option<String>) {
        use gltf::image::Source;

        match image_src.source() {
            Source::Uri { uri, mime_type } => {
                let uri = match Uri::parse(uri) {
                    Ok(uri) => uri,
                    Err(err) => return (Self::Missing(err.into()), None),
                };
                let mtype = mime_type.or_else(|| uri.media_type());
                match uri.read_contents(directory) {
                    Ok(data) => Self::decode(mtype, data.into()),
                    Err(ImportError::UnsupportedUri(uri)) => (Self::Uri(uri), mtype.map(str::to_string)),
                    Err(err) => (Self::Missing(err.into()), mtype.map(str::to_string)),
                }
            }
            Source::View { view, mime_type } => match BufferData::view_slice(buffers, &view) {
                Ok(data) => Self::decode(Some(mime_type), data.into()),
                Err(err) => (Self::Missing(err.into()), Some(mime_type.to_string())),
            },
        }
    }

    fn decode(mime_type: Option<&str>, data: Cow<[u8]>) -> (Self, Option<String>) {
        if mime_type == Some("image/ktx2") || data.starts_with(b"\xABKTX 20\xBB\r\n\x1A\n") {
            return (Self::Ktx2(data.into_owned()), Some("image/ktx2".into()));
        }
        let format = match mime_type {
            Some("image/png") => Some(ImageFormat::Png),
            Some("image/jpeg") => Some(ImageFormat::Jpeg),
            Some("image/webp") => Some(ImageFormat::WebP),
            Some("image/gif") => Some(ImageFormat::Gif),
            Some("image/bmp") => Some(ImageFormat::Bmp),
            _ => image::guess_format(&data).ok(),
        };
        let actual_mime = format.as_ref().map(ImageFormat::to_mime_type).or(mime_type).map(str::to_owned);
        let image = if let Some(fmt) = format {
            match image::load_from_memory_with_format(&data, fmt) {
                Ok(image) => Self::Decoded(Arc::new(image)),
                Err(err) => Self::Missing(ImportError::Image(err).into()),
            }
        } else {
            Self::Raw(data.into_owned())
        };
        (image, actual_mime)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn with_image_view(byte_offset: u64, byte_length: u64) -> GltfData {
        // A 12-byte buffer of zeros.
        let document = format!(
            r#"{{"asset":{{"version":"2.0"}},
            "buffers":[{{"byteLength":12,"uri":"data:application/octet-stream;base64,AAAAAAAAAAAAAAAA"}}],
            "bufferViews":[{{"buffer":0,"byteOffset":{byte_offset},"byteLength":{byte_length}}}],
            "images":[{{"bufferView":0,"mimeType":"image/png"}}]}}"#
        );
        GltfData::from_memory(document.as_bytes()).expect("malformed image views must not fail the import")
    }

    #[test]
    fn out_of_range_image_views_become_missing_images() {
        // gltf-json requires each field to fit in usize before we check their sum.
        for (offset, length) in [(8, 8), (13, 0), (usize::MAX as u64 - 3, 8)] {
            let gltf = with_image_view(offset, length);
            let ImageData::Missing(err) = &gltf.images[0].data else {
                panic!("view {offset}+{length} should be missing, got {:?}", gltf.images[0].data);
            };
            assert!(matches!(**err, ImportError::BufferViewRange { id: 0 }), "{err}");
        }
    }

    #[test]
    fn in_range_image_views_are_decoded() {
        // The bytes are not a PNG, so decoding fails, but the view itself is read.
        let gltf = with_image_view(4, 8);
        let ImageData::Missing(err) = &gltf.images[0].data else {
            panic!("expected a decode failure, got {:?}", gltf.images[0].data);
        };
        assert!(matches!(**err, ImportError::Image(_)), "{err}");
    }
}
