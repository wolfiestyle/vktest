use crate::types::*;
use base64::engine::{Engine, general_purpose::STANDARD as BASE64};
use std::borrow::Cow;
use std::path::Path;

#[derive(Debug, Clone)]
pub enum Uri<'a> {
    Data(&'a str, Encoding, &'a str),
    Relative(Cow<'a, str>),
    Other(&'a str),
}

impl<'a> Uri<'a> {
    pub fn parse(uri: &'a str) -> ImportResult<Self> {
        if let Some((scheme, rest)) = uri.split_once(':') {
            match scheme.to_ascii_lowercase().as_str() {
                "data" => rest.split_once(',').ok_or(ImportError::DataParsingFailed).map(|(meta, data)| {
                    let (mtype, enc, data) = if let Some(mtype) = meta.strip_suffix(";base64") {
                        (mtype, Encoding::Base64, data)
                    } else {
                        (meta, Encoding::UrlEnc, data)
                    };
                    Uri::Data(mtype, enc, data)
                }),
                _ => Ok(Uri::Other(uri)),
            }
        } else {
            urlencoding::decode(uri).map(Uri::Relative).map_err(ImportError::Utf8)
        }
    }

    pub fn media_type(&self) -> Option<&str> {
        match self {
            Self::Data(mtype, _, _) if !mtype.is_empty() => Some(mtype),
            _ => None,
        }
    }

    pub fn read_contents(&self, base_path: Option<&Path>) -> ImportResult<Vec<u8>> {
        match self {
            Self::Data(_, Encoding::Base64, data) => BASE64.decode(data).map_err(ImportError::Base64),
            Self::Data(_, Encoding::UrlEnc, data) => Ok(urlencoding::decode_binary(data.as_bytes()).into_owned()),
            Self::Relative(path) => {
                let base_path = base_path.ok_or_else(|| ImportError::ExternalFile(path.to_string().into()))?;
                let path = resolve_within(base_path, Path::new(&**path))?;
                std::fs::read(&path).map_err(|err| ImportError::Io(err, path))
            }
            Self::Other(uri) => Err(ImportError::UnsupportedUri(uri.to_string())),
        }
    }
}

/// Resolve a relative URI path against the model directory. Untrusted files must
/// not read outside it, through absolute paths, `..` segments or symlinks.
fn resolve_within(base_path: &Path, path: &Path) -> ImportResult<std::path::PathBuf> {
    use std::path::Component;

    if path.components().any(|part| matches!(part, Component::Prefix(_) | Component::RootDir)) {
        return Err(ImportError::PathOutsideModel(path.into()));
    }
    // A model file in the current directory has an empty parent path.
    let base_path = if base_path.as_os_str().is_empty() { Path::new(".") } else { base_path };
    let joined = base_path.join(path);
    let canonicalize = |path: &Path| path.canonicalize().map_err(|err| ImportError::Io(err, path.into()));
    let resolved = canonicalize(&joined)?;
    if !resolved.starts_with(canonicalize(base_path)?) {
        return Err(ImportError::PathOutsideModel(path.into()));
    }
    Ok(resolved)
}

#[derive(Debug, Clone, Copy)]
pub enum Encoding {
    Base64,
    UrlEnc,
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::path::PathBuf;

    /// A model directory with a sibling file outside it, removed on drop.
    struct Layout {
        root: PathBuf,
    }

    impl Layout {
        fn new(name: &str) -> Self {
            let root = std::env::temp_dir().join(format!("gltf-import-uri-{name}-{}", std::process::id()));
            let _ = std::fs::remove_dir_all(&root);
            std::fs::create_dir_all(root.join("model/textures")).unwrap();
            std::fs::write(root.join("model/textures/inside.bin"), b"inside").unwrap();
            std::fs::write(root.join("secret.bin"), b"secret").unwrap();
            Self { root }
        }

        fn model(&self) -> PathBuf {
            self.root.join("model")
        }

        fn read(&self, uri: &str) -> ImportResult<Vec<u8>> {
            Uri::parse(uri)?.read_contents(Some(&self.model()))
        }
    }

    impl Drop for Layout {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.root);
        }
    }

    #[test]
    fn reads_files_inside_the_model_directory() {
        let layout = Layout::new("inside");
        assert_eq!(layout.read("textures/inside.bin").unwrap(), b"inside");
        assert_eq!(layout.read("./textures/../textures/inside.bin").unwrap(), b"inside");
        assert_eq!(layout.read("textures%2Finside.bin").unwrap(), b"inside");
    }

    #[test]
    fn rejects_paths_that_leave_the_model_directory() {
        let layout = Layout::new("outside");
        let secret = layout.root.join("secret.bin");
        let mut uris = vec!["../secret.bin", "textures/../../secret.bin", "%2E%2E/secret.bin"];
        // Windows absolute paths parse as a URI scheme and are rejected as unsupported URIs.
        if cfg!(unix) {
            uris.push(secret.to_str().unwrap());
        }
        for uri in uris {
            assert!(
                matches!(layout.read(uri), Err(ImportError::PathOutsideModel(_))),
                "{uri} should be rejected"
            );
        }
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_that_point_outside_the_model_directory() {
        let layout = Layout::new("symlink");
        std::os::unix::fs::symlink(layout.root.join("secret.bin"), layout.model().join("link.bin")).unwrap();
        assert!(matches!(layout.read("link.bin"), Err(ImportError::PathOutsideModel(_))));
    }

    #[test]
    fn resolves_an_empty_parent_as_the_current_directory() {
        let path = resolve_within(Path::new(""), Path::new("Cargo.toml")).unwrap();
        assert_eq!(path, Path::new("Cargo.toml").canonicalize().unwrap());
    }
}
