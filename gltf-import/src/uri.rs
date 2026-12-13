use crate::types::*;
use base64::engine::{Engine, general_purpose::STANDARD as BASE64};
use cap_std::ambient_authority;
use cap_std::fs::{Dir, File};
use std::borrow::Cow;
use std::io::{self, Read};
use std::path::{Component, Path};

pub(crate) struct ModelDirectory {
    dir: Dir,
    path: std::path::PathBuf,
}

impl ModelDirectory {
    pub(crate) fn open(path: &Path) -> ImportResult<Self> {
        // A model in the current directory can have an empty parent path.
        let path = if path.as_os_str().is_empty() { Path::new(".") } else { path };
        let dir = Dir::open_ambient_dir(path, ambient_authority()).map_err(|err| ImportError::Io(err, path.into()))?;
        Ok(Self {
            dir,
            path: path.to_owned(),
        })
    }

    pub(crate) fn open_file(&self, path: &Path) -> ImportResult<File> {
        if path
            .components()
            .any(|part| matches!(part, Component::Prefix(_) | Component::RootDir))
        {
            return Err(ImportError::PathOutsideModel(path.into()));
        }
        // Resolve and open relative to the retained directory handle. Reading
        // from the returned file avoids reopening a separately checked path.
        self.dir.open(path).map_err(|err| {
            // cap-std reports containment failures as a synthetic PermissionDenied.
            if err.kind() == io::ErrorKind::PermissionDenied && err.raw_os_error().is_none() {
                ImportError::PathOutsideModel(path.into())
            } else {
                ImportError::Io(err, self.path.join(path))
            }
        })
    }
}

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

    pub fn read_contents(&self, directory: Option<&ModelDirectory>) -> ImportResult<Vec<u8>> {
        match self {
            Self::Data(_, Encoding::Base64, data) => BASE64.decode(data).map_err(ImportError::Base64),
            Self::Data(_, Encoding::UrlEnc, data) => Ok(urlencoding::decode_binary(data.as_bytes()).into_owned()),
            Self::Relative(path) => {
                let directory = directory.ok_or_else(|| ImportError::ExternalFile(path.to_string().into()))?;
                let path = Path::new(&**path);
                let mut file = directory.open_file(path)?;
                let mut bytes = Vec::new();
                file.read_to_end(&mut bytes)
                    .map_err(|err| ImportError::Io(err, directory.path.join(path)))?;
                Ok(bytes)
            }
            Self::Other(uri) => Err(ImportError::UnsupportedUri(uri.to_string())),
        }
    }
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
            let path = self.model();
            Uri::parse(uri)?.read_contents(Some(&ModelDirectory::open(&path)?))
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
    fn loads_a_model_symlink_with_assets_relative_to_the_supplied_path() {
        let layout = Layout::new("model-symlink");
        let target = layout.root.join("target.glb");
        gltf::binary::Glb {
            header: gltf::binary::Header {
                magic: *b"glTF",
                version: 2,
                length: 0,
            },
            json: Cow::Borrowed(br#"{"asset":{"version":"2.0"},"buffers":[{"byteLength":6,"uri":"textures/inside.bin"}]}"#),
            bin: None,
        }
        .to_writer(std::fs::File::create(&target).unwrap())
        .unwrap();
        let path = layout.model().join("model.glb");
        std::os::unix::fs::symlink(&target, &path).unwrap();

        let model = crate::GltfData::from_file(path).unwrap();
        assert_eq!(model.buffers[0].data, b"inside");
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_that_point_outside_the_model_directory() {
        let layout = Layout::new("symlink");
        std::os::unix::fs::symlink(layout.root.join("secret.bin"), layout.model().join("link.bin")).unwrap();
        assert!(matches!(layout.read("link.bin"), Err(ImportError::PathOutsideModel(_))));
    }

    #[test]
    fn keeps_external_reads_bound_to_the_open_model_directory() {
        let layout = Layout::new("directory-handle");
        let path = layout.model();
        let directory = ModelDirectory::open(&path).unwrap();
        match std::fs::rename(&path, layout.root.join("renamed-model")) {
            Ok(()) => {
                std::fs::create_dir_all(path.join("textures")).unwrap();
                std::fs::write(path.join("textures/inside.bin"), b"replacement").unwrap();
            }
            // On Windows the directory handle can prevent the rename.
            #[cfg(windows)]
            Err(err) if err.kind() == io::ErrorKind::PermissionDenied || err.raw_os_error() == Some(32) => {}
            Err(err) => panic!("renaming the model directory failed: {err}"),
        }

        let uri = Uri::parse("textures/inside.bin").unwrap();
        assert_eq!(uri.read_contents(Some(&directory)).unwrap(), b"inside");
    }

    #[test]
    fn resolves_an_empty_parent_as_the_current_directory() {
        let directory = ModelDirectory::open(Path::new("")).unwrap();
        let uri = Uri::parse("Cargo.toml").unwrap();
        assert_eq!(uri.read_contents(Some(&directory)).unwrap(), std::fs::read("Cargo.toml").unwrap());
    }
}
