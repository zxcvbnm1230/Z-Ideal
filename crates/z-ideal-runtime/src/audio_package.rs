//! Bounded, path-safe discovery and loading of packaged audio source files.
use std::{
    fs::{self, File},
    io::{self, Read},
    path::{Path, PathBuf},
};

use thiserror::Error;
use z_ideal_assets::{AssetUri, AudioBuildError, AudioBuildManifest};
use z_ideal_audio::{AudioError, MAX_ENCODED_AUDIO_BYTES};

use crate::RuntimeAudioSystem;

/// Maximum filesystem entries inspected while discovering one audio package.
pub const MAX_AUDIO_PACKAGE_ENTRIES: usize = 65_536;
/// Maximum audio assets exposed by one audio package.
pub const MAX_AUDIO_PACKAGE_ASSETS: usize = 16_384;
/// Maximum directory nesting accepted during discovery.
pub const MAX_AUDIO_PACKAGE_DEPTH: usize = 128;

/// A directory-backed collection of packaged audio assets.
///
/// Audio files are addressed by normalized paths relative to the package root.
/// The package tree must remain stable while it is being discovered or loaded;
/// symlinks and paths resolving outside the root are rejected.
#[derive(Debug, Clone)]
pub struct RuntimeAudioPackage {
    directory: PathBuf,
    assets: Vec<AssetUri>,
    manifest: Option<AudioBuildManifest>,
}

impl RuntimeAudioPackage {
    /// Opens a package directory and discovers supported audio file extensions.
    ///
    /// Discovery is recursive and deterministic. Supported filename extensions
    /// are `wav`, `mp3`, `flac`, and `ogg`; actual decoding support is
    /// determined by the configured miniaudio decoder.
    pub fn open(directory: impl AsRef<Path>) -> Result<Self, RuntimeAudioPackageError> {
        let requested = directory.as_ref();
        let root_metadata =
            fs::symlink_metadata(requested).map_err(|source| RuntimeAudioPackageError::Io {
                path: requested.to_path_buf(),
                source,
            })?;
        if root_metadata.file_type().is_symlink() || !root_metadata.is_dir() {
            return Err(RuntimeAudioPackageError::InvalidRoot(
                requested.to_path_buf(),
            ));
        }
        let directory =
            fs::canonicalize(requested).map_err(|source| RuntimeAudioPackageError::Io {
                path: requested.to_path_buf(),
                source,
            })?;
        let mut assets = Vec::new();
        let mut inspected = 0;
        Self::discover_directory(&directory, &directory, &mut assets, &mut inspected, 0)?;
        assets.sort();
        Ok(Self {
            directory,
            assets,
            manifest: None,
        })
    }

    /// Opens a cooked audio package and verifies its manifest and every source fingerprint.
    pub fn open_cooked(directory: impl AsRef<Path>) -> Result<Self, RuntimeAudioPackageError> {
        let requested = directory.as_ref();
        let metadata =
            fs::symlink_metadata(requested).map_err(|source| RuntimeAudioPackageError::Io {
                path: requested.to_path_buf(),
                source,
            })?;
        if metadata.file_type().is_symlink() || !metadata.is_dir() {
            return Err(RuntimeAudioPackageError::InvalidRoot(
                requested.to_path_buf(),
            ));
        }
        let directory =
            fs::canonicalize(requested).map_err(|source| RuntimeAudioPackageError::Io {
                path: requested.to_path_buf(),
                source,
            })?;
        let manifest = AudioBuildManifest::load(&directory)?;
        let assets = manifest
            .audio
            .iter()
            .map(|entry| entry.metadata.uri.clone())
            .collect();
        Ok(Self {
            directory,
            assets,
            manifest: Some(manifest),
        })
    }

    /// Returns the canonical package directory.
    #[must_use]
    pub fn directory(&self) -> &Path {
        &self.directory
    }

    /// Returns the sorted audio asset URIs discovered when the package was opened.
    pub fn audio_uris(&self) -> impl ExactSizeIterator<Item = &AssetUri> {
        self.assets.iter()
    }

    /// Loads and decodes one discovered asset into a runtime audio system.
    ///
    /// The file is revalidated and read with a strict encoded-byte limit each
    /// time it is loaded; discovery does not imply that later file contents are
    /// trusted or unchanged.
    pub fn load_clip(
        &self,
        system: &mut RuntimeAudioSystem,
        uri: &AssetUri,
    ) -> Result<(), RuntimeAudioPackageError> {
        if self.assets.binary_search(uri).is_err() {
            return Err(RuntimeAudioPackageError::UnknownAsset(uri.clone()));
        }
        if let Some(manifest) = &self.manifest {
            let encoded = manifest.load_source(&self.directory, uri)?;
            system.load_clip(uri.clone(), &encoded)?;
            return Ok(());
        }
        let path = self.resolve_file(uri)?;
        let metadata = fs::metadata(&path).map_err(|source| RuntimeAudioPackageError::Io {
            path: path.clone(),
            source,
        })?;
        if !metadata.is_file() {
            return Err(RuntimeAudioPackageError::NotAFile(path));
        }
        if metadata.len() > MAX_ENCODED_AUDIO_BYTES as u64 {
            return Err(RuntimeAudioPackageError::EncodedFileTooLarge {
                path,
                limit: MAX_ENCODED_AUDIO_BYTES,
            });
        }
        let mut file = File::open(&path).map_err(|source| RuntimeAudioPackageError::Io {
            path: path.clone(),
            source,
        })?;
        let mut encoded = Vec::with_capacity(metadata.len() as usize);
        file.by_ref()
            .take((MAX_ENCODED_AUDIO_BYTES as u64) + 1)
            .read_to_end(&mut encoded)
            .map_err(|source| RuntimeAudioPackageError::Io {
                path: path.clone(),
                source,
            })?;
        if encoded.len() > MAX_ENCODED_AUDIO_BYTES {
            return Err(RuntimeAudioPackageError::EncodedFileTooLarge {
                path,
                limit: MAX_ENCODED_AUDIO_BYTES,
            });
        }
        system.load_clip(uri.clone(), &encoded)?;
        Ok(())
    }

    fn discover_directory(
        root: &Path,
        directory: &Path,
        assets: &mut Vec<AssetUri>,
        inspected: &mut usize,
        depth: usize,
    ) -> Result<(), RuntimeAudioPackageError> {
        if depth > MAX_AUDIO_PACKAGE_DEPTH {
            return Err(RuntimeAudioPackageError::DiscoveryLimit);
        }
        let directory_entries =
            fs::read_dir(directory).map_err(|source| RuntimeAudioPackageError::Io {
                path: directory.to_path_buf(),
                source,
            })?;
        let mut entries = Vec::new();
        for entry in directory_entries {
            *inspected = (*inspected).saturating_add(1);
            if *inspected > MAX_AUDIO_PACKAGE_ENTRIES {
                return Err(RuntimeAudioPackageError::DiscoveryLimit);
            }
            entries.push(entry.map_err(|source| RuntimeAudioPackageError::Io {
                path: directory.to_path_buf(),
                source,
            })?);
        }
        entries.sort_by_key(|entry| entry.file_name());
        for entry in entries {
            let path = entry.path();
            let metadata =
                fs::symlink_metadata(&path).map_err(|source| RuntimeAudioPackageError::Io {
                    path: path.clone(),
                    source,
                })?;
            if metadata.file_type().is_symlink() {
                return Err(RuntimeAudioPackageError::SymlinkNotAllowed(path));
            }
            if metadata.is_dir() {
                Self::discover_directory(root, &path, assets, inspected, depth + 1)?;
            } else if metadata.is_file() && Self::is_audio_file(&path) {
                let canonical =
                    fs::canonicalize(&path).map_err(|source| RuntimeAudioPackageError::Io {
                        path: path.clone(),
                        source,
                    })?;
                if !canonical.starts_with(root) {
                    return Err(RuntimeAudioPackageError::PathEscapesPackage(path));
                }
                let relative = path
                    .strip_prefix(root)
                    .map_err(|_| RuntimeAudioPackageError::PathEscapesPackage(path.clone()))?;
                let logical = relative
                    .to_str()
                    .ok_or_else(|| RuntimeAudioPackageError::NonUtf8Path(relative.to_path_buf()))?
                    .replace('\\', "/");
                assets.push(AssetUri::new(logical).map_err(|_| {
                    RuntimeAudioPackageError::InvalidAssetPath(relative.to_path_buf())
                })?);
                if assets.len() > MAX_AUDIO_PACKAGE_ASSETS {
                    return Err(RuntimeAudioPackageError::DiscoveryLimit);
                }
            }
        }
        Ok(())
    }

    fn resolve_file(&self, uri: &AssetUri) -> Result<PathBuf, RuntimeAudioPackageError> {
        let path = self.directory.join(uri.as_str());
        let metadata =
            fs::symlink_metadata(&path).map_err(|source| RuntimeAudioPackageError::Io {
                path: path.clone(),
                source,
            })?;
        if metadata.file_type().is_symlink() {
            return Err(RuntimeAudioPackageError::SymlinkNotAllowed(path));
        }
        let canonical = fs::canonicalize(&path).map_err(|source| RuntimeAudioPackageError::Io {
            path: path.clone(),
            source,
        })?;
        if !canonical.starts_with(&self.directory) {
            return Err(RuntimeAudioPackageError::PathEscapesPackage(path));
        }
        Ok(canonical)
    }

    fn is_audio_file(path: &Path) -> bool {
        path.extension()
            .and_then(|extension| extension.to_str())
            .is_some_and(|extension| {
                matches!(
                    extension.to_ascii_lowercase().as_str(),
                    "wav" | "mp3" | "flac" | "ogg"
                )
            })
    }
}

/// Errors opening, discovering, or loading packaged audio assets.
#[derive(Debug, Error)]
pub enum RuntimeAudioPackageError {
    /// Package root is not a real directory.
    #[error("audio package root is not a directory or is a symlink: {0}")]
    InvalidRoot(PathBuf),
    /// A symlink was found in the package tree.
    #[error("audio package does not allow symlinks: {0}")]
    SymlinkNotAllowed(PathBuf),
    /// A path resolved outside the package root.
    #[error("audio asset path escapes its package: {0}")]
    PathEscapesPackage(PathBuf),
    /// An audio path cannot be represented as a UTF-8 logical URI.
    #[error("audio asset path is not valid UTF-8: {0}")]
    NonUtf8Path(PathBuf),
    /// A discovered path cannot be represented as a normalized asset URI.
    #[error("audio asset path is not a valid logical URI: {0}")]
    InvalidAssetPath(PathBuf),
    /// Discovery exceeded a bounded entry, asset, or directory-depth limit.
    #[error("audio package discovery exceeded its configured limits")]
    DiscoveryLimit,
    /// The requested URI was not discovered in this package.
    #[error("audio asset is not part of this package: {0}")]
    UnknownAsset(AssetUri),
    /// The source file is not a regular file.
    #[error("audio asset is not a regular file: {0}")]
    NotAFile(PathBuf),
    /// Encoded file exceeds the decoder input limit.
    #[error("audio file {path} exceeds the {limit}-byte encoded input limit")]
    EncodedFileTooLarge { path: PathBuf, limit: usize },
    /// Filesystem operation failed.
    #[error("audio package I/O failed for {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    /// Cooked audio manifest validation or source fingerprint verification failed.
    #[error(transparent)]
    Build(#[from] AudioBuildError),
    /// Audio decoder rejected the source or the runtime cache could not load it.
    #[error(transparent)]
    Audio(#[from] AudioError),
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    use z_ideal_audio::AudioEngine;

    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    struct TestTree(PathBuf);
    impl TestTree {
        fn new() -> Self {
            let id = SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("z-ideal-audio-package-{}-{id}", std::process::id()));
            fs::create_dir_all(&path).expect("create test tree");
            Self(path)
        }
    }
    impl Drop for TestTree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn wav() -> Vec<u8> {
        let samples = [1000_i16; 64];
        let data_bytes = std::mem::size_of_val(&samples) as u32;
        let mut bytes = Vec::new();
        bytes.extend_from_slice(b"RIFF");
        bytes.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        bytes.extend_from_slice(b"WAVEfmt ");
        bytes.extend_from_slice(&16_u32.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&1_u16.to_le_bytes());
        bytes.extend_from_slice(&48_000_u32.to_le_bytes());
        bytes.extend_from_slice(&96_000_u32.to_le_bytes());
        bytes.extend_from_slice(&2_u16.to_le_bytes());
        bytes.extend_from_slice(&16_u16.to_le_bytes());
        bytes.extend_from_slice(b"data");
        bytes.extend_from_slice(&data_bytes.to_le_bytes());
        for sample in samples {
            bytes.extend_from_slice(&sample.to_le_bytes());
        }
        bytes
    }

    #[test]
    fn discovers_deterministically_and_loads_verified_clip_bytes() {
        let tree = TestTree::new();
        fs::create_dir_all(tree.0.join("audio/nested")).expect("audio dirs");
        fs::write(tree.0.join("audio/z.wav"), wav()).expect("write wav");
        fs::write(tree.0.join("audio/nested/a.wav"), wav()).expect("write nested wav");
        fs::write(tree.0.join("audio/readme.txt"), b"ignored").expect("write text");
        let package = RuntimeAudioPackage::open(&tree.0).expect("open audio package");
        let uris: Vec<_> = package.audio_uris().map(AssetUri::as_str).collect();
        assert_eq!(uris, ["audio/nested/a.wav", "audio/z.wav"]);
        let mut system = RuntimeAudioSystem::new(AudioEngine::open_null().expect("null engine"));
        let uri = AssetUri::new("audio/nested/a.wav").expect("URI");
        package
            .load_clip(&mut system, &uri)
            .expect("load packaged audio");
        assert!(matches!(
            package.load_clip(
                &mut system,
                &AssetUri::new("audio/missing.wav").expect("URI")
            ),
            Err(RuntimeAudioPackageError::UnknownAsset(_))
        ));
        system.shutdown().expect("shutdown");
    }

    #[test]
    fn packaged_clip_loads_into_scene_driven_runtime_playback() {
        use crate::{RuntimeSimulation, RuntimeSimulationConfig};
        use std::time::Duration;
        use z_ideal_scene::AudioEmitter;

        let tree = TestTree::new();
        fs::create_dir_all(tree.0.join("audio")).expect("audio dir");
        fs::write(tree.0.join("audio/ambience.wav"), wav()).expect("write wav");
        let package = RuntimeAudioPackage::open(&tree.0).expect("open package");
        let mut simulation =
            RuntimeSimulation::new(RuntimeSimulationConfig::default()).expect("simulation");
        simulation
            .set_audio_engine(AudioEngine::open_null().expect("null engine"))
            .expect("install engine");
        let listener = simulation.world_mut().spawn().expect("spawn listener");
        simulation
            .world_mut()
            .insert(listener, z_ideal_scene::AudioListener::default())
            .expect("insert listener");
        simulation
            .load_audio_clip_from_package(
                &package,
                &AssetUri::new("audio/ambience.wav").expect("URI"),
            )
            .expect("load package audio");
        let entity = simulation.world_mut().spawn().expect("spawn entity");
        simulation
            .world_mut()
            .insert(
                entity,
                AudioEmitter::new("audio/ambience.wav").expect("emitter"),
            )
            .expect("insert emitter");
        let report = simulation.advance(Duration::ZERO).expect("advance");
        assert!(report.audio_diagnostics.is_empty());
        assert_eq!(simulation.audio_active_voice_count(), 1);
        let _ = simulation.shutdown();
    }

    #[test]
    fn failed_package_decode_keeps_the_previously_mounted_audio_system_active() {
        use std::time::Duration;
        use z_ideal_assets::AudioBuildPipeline;
        use z_ideal_scene::AudioEmitter;

        let tree = TestTree::new();
        let source = tree.0.join("source");
        let cooked = tree.0.join("cooked");
        fs::create_dir_all(source.join("audio")).expect("source dirs");
        fs::write(source.join("audio/a-good.wav"), wav()).expect("valid wav");
        fs::write(source.join("audio/z-bad.wav"), b"not an audio stream").expect("invalid audio");
        AudioBuildPipeline
            .cook(&source, &cooked)
            .expect("cook package");
        let package = RuntimeAudioPackage::open_cooked(&cooked).expect("verify package");

        let mut simulation =
            crate::RuntimeSimulation::new(crate::RuntimeSimulationConfig::default())
                .expect("simulation");
        simulation
            .set_audio_engine(AudioEngine::open_null().expect("existing null engine"))
            .expect("install existing audio system");
        let existing_uri = AssetUri::new("audio/existing.wav").expect("URI");
        simulation
            .load_audio_clip(existing_uri, &wav())
            .expect("load existing clip");
        let listener = simulation.world_mut().spawn().expect("spawn listener");
        simulation
            .world_mut()
            .insert(listener, z_ideal_scene::AudioListener::default())
            .expect("insert listener");
        let entity = simulation.world_mut().spawn().expect("spawn emitter");
        simulation
            .world_mut()
            .insert(
                entity,
                AudioEmitter::new("audio/existing.wav").expect("emitter"),
            )
            .expect("insert emitter");
        simulation.advance(Duration::ZERO).expect("start voice");
        assert_eq!(simulation.audio_active_voice_count(), 1);

        let result = simulation.mount_audio_package(
            &package,
            AudioEngine::open_null().expect("candidate null engine"),
        );
        assert!(
            result.is_err(),
            "invalid clip decoding must reject the package"
        );
        assert_eq!(
            simulation.audio_active_voice_count(),
            1,
            "failed package preparation must leave existing voices active"
        );
        simulation
            .advance(Duration::ZERO)
            .expect("existing system remains live");
        assert_eq!(simulation.audio_active_voice_count(), 1);
        let _ = simulation.shutdown();
    }

    #[test]
    fn cooked_manifest_is_verified_before_runtime_clip_load() {
        use z_ideal_assets::AudioBuildPipeline;
        let tree = TestTree::new();
        let source = tree.0.join("source");
        let cooked = tree.0.join("cooked");
        fs::create_dir_all(source.join("audio")).expect("source dirs");
        fs::write(source.join("audio/music.wav"), wav()).expect("source wav");
        AudioBuildPipeline
            .cook(&source, &cooked)
            .expect("cook audio");
        let package = RuntimeAudioPackage::open_cooked(&cooked).expect("verify cooked package");
        let mut simulation =
            crate::RuntimeSimulation::new(crate::RuntimeSimulationConfig::default())
                .expect("simulation");
        assert_eq!(
            simulation
                .mount_audio_package(&package, AudioEngine::open_null().expect("null engine"),)
                .expect("mount verified package"),
            1
        );
        let listener = simulation.world_mut().spawn().expect("spawn listener");
        simulation
            .world_mut()
            .insert(listener, z_ideal_scene::AudioListener::default())
            .expect("insert listener");
        let entity = simulation
            .world_mut()
            .spawn()
            .expect("spawn emitter entity");
        simulation
            .world_mut()
            .insert(
                entity,
                z_ideal_scene::AudioEmitter::new("audio/music.wav").expect("emitter"),
            )
            .expect("insert emitter");
        let report = simulation
            .advance(std::time::Duration::ZERO)
            .expect("advance simulation");
        assert!(report.audio_diagnostics.is_empty());
        assert_eq!(simulation.audio_active_voice_count(), 1);
        let _ = simulation.shutdown();
        fs::write(cooked.join("audio/audio/music.wav"), b"tampered").expect("tamper source");
        assert!(matches!(
            RuntimeAudioPackage::open_cooked(&cooked),
            Err(RuntimeAudioPackageError::Build(
                AudioBuildError::ContentFingerprintMismatch(_)
            ))
        ));
    }

    #[cfg(unix)]
    #[test]
    fn rejects_symlinks_during_discovery_and_package_root_open() {
        use std::os::unix::fs::symlink;
        let tree = TestTree::new();
        let target = tree.0.join("target");
        fs::create_dir_all(&target).expect("target dir");
        fs::write(target.join("sound.wav"), wav()).expect("write target");
        let alias = tree.0.join("alias");
        symlink(&target, &alias).expect("directory symlink");
        assert!(matches!(
            RuntimeAudioPackage::open(&tree.0),
            Err(RuntimeAudioPackageError::SymlinkNotAllowed(_))
        ));
        let root_alias = tree.0.join("root-alias");
        symlink(&target, &root_alias).expect("root symlink");
        assert!(matches!(
            RuntimeAudioPackage::open(root_alias),
            Err(RuntimeAudioPackageError::InvalidRoot(_))
        ));
    }

    #[test]
    fn rejects_audio_files_over_encoded_size_limit() {
        let tree = TestTree::new();
        fs::create_dir_all(tree.0.join("audio")).expect("audio dir");
        let path = tree.0.join("audio/large.wav");
        let file = File::create(&path).expect("create file");
        file.set_len((MAX_ENCODED_AUDIO_BYTES as u64) + 1)
            .expect("size file");
        let package = RuntimeAudioPackage::open(&tree.0).expect("discover package");
        let mut system = RuntimeAudioSystem::new(AudioEngine::open_null().expect("null engine"));
        let result =
            package.load_clip(&mut system, &AssetUri::new("audio/large.wav").expect("URI"));
        assert!(matches!(
            result,
            Err(RuntimeAudioPackageError::EncodedFileTooLarge { .. })
        ));
        system.shutdown().expect("shutdown");
    }
}
