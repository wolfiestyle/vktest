use std::path::PathBuf;
use thiserror::Error;

pub type ImportResult<T> = Result<T, ImportError>;

#[derive(Debug, Error)]
pub enum ImportError {
    #[error("Failed to parse glTF: {0}")]
    Gltf(#[from] gltf::Error),

    #[error("{0}")]
    Utf8(#[from] std::string::FromUtf8Error),

    /// A Base64 data URI could not be decoded.
    /// With `base64` 0.23, match invalid trailing bits using
    /// `DecodeError::InvalidLastSymbol { offset, symbol, .. }`.
    #[error("{0}")]
    Base64(#[from] base64::DecodeError),

    #[error("{0}: {1}")]
    Io(#[source] std::io::Error, std::path::PathBuf),

    #[error("{0}")]
    Image(#[from] image::ImageError),

    #[error("Failed to parse data Uri")]
    DataParsingFailed,

    #[error("External file unavailable: {0}")]
    ExternalFile(PathBuf),

    #[error("External file is outside the model directory: {0}")]
    PathOutsideModel(PathBuf),

    #[error("Unsupported Uri: {0}")]
    UnsupportedUri(String),

    #[error("glTF import requires one image and mesh result per document entry")]
    IncompleteImport,

    #[error("Invalid MSFT_lod on node {node}: {reason}")]
    InvalidLod { node: usize, reason: &'static str },

    #[error("Invalid KHR_node_visibility on node {node}: expected an object with an optional boolean visible")]
    InvalidNodeVisibility { node: usize },

    #[error("Missing data blob")]
    MissingBlob,

    #[error("Incorrect buffer {id} size (actual: {actual}, expected: {expected})")]
    BufferSize { id: usize, actual: usize, expected: usize },

    #[error("Buffer view {id} is outside its buffer")]
    BufferViewRange { id: usize },

    #[error("glTF node hierarchy contains a cycle")]
    NodeCycle,

    #[error("glTF node {node} references missing child node {child}")]
    InvalidChildNode { node: usize, child: usize },

    #[error("glTF scene {scene} references missing root node {node}")]
    InvalidSceneRoot { scene: usize, node: usize },

    #[error("Invalid mesh {mesh} primitive {primitive}: {reason}")]
    InvalidPrimitive { mesh: usize, primitive: usize, reason: String },

    #[error("Invalid texture {texture}: {reason}")]
    InvalidTexture { texture: usize, reason: String },

    #[error("emissiveStrength must be finite and nonnegative, got {0}")]
    InvalidEmissiveStrength(f32),

    #[error("Unsupported required glTF extension{suffix}: {}", .0.join(", "), suffix = if .0.len() == 1 { "" } else { "s" })]
    UnsupportedExtensions(Vec<String>),
}
