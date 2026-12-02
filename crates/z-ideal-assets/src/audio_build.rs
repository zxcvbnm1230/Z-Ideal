//! Bounded audio source import, deterministic manifests, and transactional cooking.
use crate::{AssetCatalog, AssetCatalogError, AssetKind, AssetMetadata, AssetUri};
use serde::{Deserialize, Serialize};
use std::{
    collections::BTreeSet,
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

/// Stable audio importer identifier stored in asset metadata.
pub const AUDIO_IMPORTER_ID: &str = "z-ideal-audio-source/1";
/// Current audio package manifest schema version.
pub const AUDIO_BUILD_MANIFEST_VERSION: u32 = 1;
/// Audio package manifest filename.
pub const AUDIO_BUILD_MANIFEST_FILE: &str = "audio-manifest.json";
/// Maximum encoded bytes in one audio source.
pub const MAX_AUDIO_SOURCE_BYTES: usize = 64 * 1024 * 1024;
/// Maximum combined encoded bytes in one cooked audio package.
pub const MAX_AUDIO_PACKAGE_SOURCE_BYTES: usize = 512 * 1024 * 1024;
/// Maximum number of audio files in one package.
pub const MAX_AUDIO_PACKAGE_FILES: usize = 16_384;
/// Maximum serialized audio manifest size.
pub const MAX_AUDIO_MANIFEST_BYTES: usize = 16 * 1024 * 1024;
/// Maximum filesystem entries inspected during audio discovery.
pub const MAX_AUDIO_DISCOVERY_ENTRIES: usize = 65_536;
/// Maximum directory nesting accepted during audio discovery.
pub const MAX_AUDIO_DISCOVERY_DEPTH: usize = 128;
static STAGING_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Imported encoded audio source and its stable asset metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AudioAsset {
    metadata: AssetMetadata,
    encoded: Vec<u8>,
}
impl AudioAsset {
    /// Returns the validated asset metadata.
    #[must_use]
    pub const fn metadata(&self) -> &AssetMetadata {
        &self.metadata
    }
    /// Returns the original encoded audio bytes.
    #[must_use]
    pub fn encoded(&self) -> &[u8] {
        &self.encoded
    }
}

/// Imports encoded audio files without decoding or executing them.
#[derive(Debug, Clone, Copy, Default)]
pub struct AudioImporter;
impl AudioImporter {
    /// Imports one supported encoded audio source and records its content fingerprint.
    pub fn import(&self, uri: AssetUri, bytes: &[u8]) -> Result<AudioAsset, AudioBuildError> {
        if !is_audio_uri(&uri) {
            return Err(AudioBuildError::UnsupportedExtension(uri));
        }
        if bytes.is_empty() {
            return Err(AudioBuildError::EmptySource(uri));
        }
        if bytes.len() > MAX_AUDIO_SOURCE_BYTES {
            return Err(AudioBuildError::SourceTooLarge {
                uri,
                actual: bytes.len(),
                maximum: MAX_AUDIO_SOURCE_BYTES,
            });
        }
        let metadata = AssetMetadata::new(
            uri,
            AssetKind::Audio,
            fnv1a64(bytes),
            BTreeSet::new(),
            AUDIO_IMPORTER_ID,
        );
        metadata.validate()?;
        Ok(AudioAsset {
            metadata,
            encoded: bytes.to_vec(),
        })
    }
}

/// One audio file copied into a cooked package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct CookedAudioEntry {
    /// Asset metadata, including the encoded-source fingerprint.
    pub metadata: AssetMetadata,
    /// Package-relative copied source path.
    pub source_file: String,
}

/// Deterministic, versioned index of audio sources in a cooked package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioBuildManifest {
    /// Manifest schema version.
    pub schema_version: u32,
    /// Entries sorted by logical URI.
    pub audio: Vec<CookedAudioEntry>,
}
impl AudioBuildManifest {
    /// Validates schema, metadata, package paths, and sorted unique entries.
    pub fn validate(&self) -> Result<(), AudioBuildError> {
        if self.schema_version != AUDIO_BUILD_MANIFEST_VERSION {
            return Err(AudioBuildError::UnsupportedManifestVersion {
                found: self.schema_version,
                supported: AUDIO_BUILD_MANIFEST_VERSION,
            });
        }
        if self.audio.len() > MAX_AUDIO_PACKAGE_FILES {
            return Err(AudioBuildError::TooManyFiles {
                actual: self.audio.len(),
                maximum: MAX_AUDIO_PACKAGE_FILES,
            });
        }
        let mut previous: Option<&str> = None;
        let mut catalog = AssetCatalog::new();
        for entry in &self.audio {
            if entry.metadata.kind != AssetKind::Audio
                || entry.metadata.importer != AUDIO_IMPORTER_ID
                || !is_audio_uri(&entry.metadata.uri)
            {
                return Err(AudioBuildError::InvalidAudioMetadata(
                    entry.metadata.uri.clone(),
                ));
            }
            let expected = format!("audio/{}", entry.metadata.uri.as_str());
            validate_relative_path(&entry.source_file)?;
            if entry.source_file != expected {
                return Err(AudioBuildError::InvalidSourcePath {
                    uri: entry.metadata.uri.clone(),
                    path: entry.source_file.clone(),
                });
            }
            if previous.is_some_and(|value| value >= entry.metadata.uri.as_str()) {
                return Err(AudioBuildError::UnsortedOrDuplicateUri(
                    entry.metadata.uri.clone(),
                ));
            }
            previous = Some(entry.metadata.uri.as_str());
            catalog.register(entry.metadata.clone())?;
        }
        catalog.validate_complete()?;
        Ok(())
    }

    /// Loads a manifest, validates its schema, and verifies every packaged source.
    pub fn load(package: impl AsRef<Path>) -> Result<Self, AudioBuildError> {
        let root = canonical_root(package.as_ref())?;
        let path = root.join(AUDIO_BUILD_MANIFEST_FILE);
        let bytes = read_safe_file(&root, &path, MAX_AUDIO_MANIFEST_BYTES)?;
        let manifest: Self = serde_json::from_slice(&bytes)
            .map_err(|source| AudioBuildError::InvalidManifest { path, source })?;
        manifest.verify_sources(&root)?;
        Ok(manifest)
    }

    /// Verifies all source files against their manifest fingerprints.
    pub fn verify_sources(&self, package: impl AsRef<Path>) -> Result<(), AudioBuildError> {
        self.validate()?;
        let root = canonical_root(package.as_ref())?;
        let mut total = 0_usize;
        for entry in &self.audio {
            let path = root.join(&entry.source_file);
            let bytes = read_safe_file(&root, &path, MAX_AUDIO_SOURCE_BYTES)?;
            total = total
                .checked_add(bytes.len())
                .ok_or(AudioBuildError::PackageTooLarge {
                    maximum: MAX_AUDIO_PACKAGE_SOURCE_BYTES,
                })?;
            if total > MAX_AUDIO_PACKAGE_SOURCE_BYTES {
                return Err(AudioBuildError::PackageTooLarge {
                    maximum: MAX_AUDIO_PACKAGE_SOURCE_BYTES,
                });
            }
            if fnv1a64(&bytes) != entry.metadata.content_hash {
                return Err(AudioBuildError::ContentFingerprintMismatch(
                    entry.metadata.uri.clone(),
                ));
            }
        }
        Ok(())
    }

    /// Reads one verified encoded source from the package.
    pub fn load_source(
        &self,
        package: impl AsRef<Path>,
        uri: &AssetUri,
    ) -> Result<Vec<u8>, AudioBuildError> {
        self.validate()?;
        let entry = self
            .audio
            .iter()
            .find(|entry| &entry.metadata.uri == uri)
            .ok_or_else(|| AudioBuildError::UnknownAudio(uri.clone()))?;
        let root = canonical_root(package.as_ref())?;
        let path = root.join(&entry.source_file);
        let bytes = read_safe_file(&root, &path, MAX_AUDIO_SOURCE_BYTES)?;
        if fnv1a64(&bytes) != entry.metadata.content_hash {
            return Err(AudioBuildError::ContentFingerprintMismatch(uri.clone()));
        }
        Ok(bytes)
    }
}

/// Discovers and cooks encoded audio sources into a new package directory.
#[derive(Debug, Clone, Copy, Default)]
pub struct AudioBuildPipeline;
impl AudioBuildPipeline {
    /// Discovers supported files in a project audio directory in stable URI order.
    pub fn discover(&self, source: impl AsRef<Path>) -> Result<Vec<AudioAsset>, AudioBuildError> {
        let root = canonical_root(source.as_ref())?;
        let mut files = Vec::new();
        let mut inspected = 0;
        collect_audio_files(&root, &root, &mut files, &mut inspected, 0)?;
        files.sort_by(|left, right| left.0.cmp(&right.0));
        let mut total = 0_usize;
        let mut assets = Vec::with_capacity(files.len());
        for (uri, path) in files {
            let bytes = read_safe_file(&root, &path, MAX_AUDIO_SOURCE_BYTES)?;
            total = total
                .checked_add(bytes.len())
                .ok_or(AudioBuildError::PackageTooLarge {
                    maximum: MAX_AUDIO_PACKAGE_SOURCE_BYTES,
                })?;
            if total > MAX_AUDIO_PACKAGE_SOURCE_BYTES {
                return Err(AudioBuildError::PackageTooLarge {
                    maximum: MAX_AUDIO_PACKAGE_SOURCE_BYTES,
                });
            }
            assets.push(AudioImporter.import(uri, &bytes)?);
        }
        Ok(assets)
    }

    /// Cooks a new package transactionally; existing destinations are never overwritten.
    pub fn cook(
        &self,
        source: impl AsRef<Path>,
        destination: impl AsRef<Path>,
    ) -> Result<AudioBuildManifest, AudioBuildError> {
        let assets = self.discover(source.as_ref())?;
        let destination = destination.as_ref();
        if destination.exists() || fs::symlink_metadata(destination).is_ok() {
            return Err(AudioBuildError::DestinationExists(
                destination.to_path_buf(),
            ));
        }
        let parent = destination
            .parent()
            .filter(|path| !path.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|source| io_error(parent, source))?;
        let source_root = canonical_root(source.as_ref())?;
        let canonical_parent =
            fs::canonicalize(parent).map_err(|source| io_error(parent, source))?;
        let candidate = canonical_parent.join(destination.file_name().ok_or_else(|| {
            AudioBuildError::InvalidPackagePath(destination.display().to_string())
        })?);
        if candidate.starts_with(&source_root) {
            return Err(AudioBuildError::OutputInsideSourceTree {
                source_root,
                destination: candidate,
            });
        }
        let staging = create_staging(parent, destination.file_name().unwrap_or_default())?;
        let result = write_package(&staging, assets);
        let manifest = match result {
            Ok(value) => value,
            Err(error) => {
                let _ = fs::remove_dir_all(&staging);
                return Err(error);
            }
        };
        if destination.exists() || fs::symlink_metadata(destination).is_ok() {
            let _ = fs::remove_dir_all(&staging);
            return Err(AudioBuildError::DestinationExists(
                destination.to_path_buf(),
            ));
        }
        if let Err(source) = fs::rename(&staging, destination) {
            let _ = fs::remove_dir_all(&staging);
            return Err(io_error(destination, source));
        }
        Ok(manifest)
    }
}

fn write_package(
    staging: &Path,
    assets: Vec<AudioAsset>,
) -> Result<AudioBuildManifest, AudioBuildError> {
    let mut entries = Vec::with_capacity(assets.len());
    for asset in assets {
        let relative = format!("audio/{}", asset.metadata.uri.as_str());
        validate_relative_path(&relative)?;
        let output = staging.join(&relative);
        let parent = output
            .parent()
            .ok_or_else(|| AudioBuildError::InvalidPackagePath(relative.clone()))?;
        fs::create_dir_all(parent).map_err(|source| io_error(parent, source))?;
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&output)
            .map_err(|source| io_error(&output, source))?;
        file.write_all(&asset.encoded)
            .map_err(|source| io_error(&output, source))?;
        entries.push(CookedAudioEntry {
            metadata: asset.metadata,
            source_file: relative,
        });
    }
    entries.sort_by(|left, right| left.metadata.uri.cmp(&right.metadata.uri));
    let manifest = AudioBuildManifest {
        schema_version: AUDIO_BUILD_MANIFEST_VERSION,
        audio: entries,
    };
    manifest.validate()?;
    let path = staging.join(AUDIO_BUILD_MANIFEST_FILE);
    let bytes = serde_json::to_vec_pretty(&manifest).map_err(AudioBuildError::SerializeManifest)?;
    let mut file = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(&path)
        .map_err(|source| io_error(&path, source))?;
    file.write_all(&bytes)
        .map_err(|source| io_error(&path, source))?;
    Ok(manifest)
}

fn collect_audio_files(
    root: &Path,
    directory: &Path,
    files: &mut Vec<(AssetUri, PathBuf)>,
    inspected: &mut usize,
    depth: usize,
) -> Result<(), AudioBuildError> {
    if depth > MAX_AUDIO_DISCOVERY_DEPTH {
        return Err(AudioBuildError::DiscoveryLimit);
    }
    let mut entries = fs::read_dir(directory)
        .map_err(|source| io_error(directory, source))?
        .map(|entry| entry.map_err(|source| io_error(directory, source)))
        .collect::<Result<Vec<_>, _>>()?;
    entries.sort_by_key(|entry| entry.file_name());
    for entry in entries {
        *inspected = (*inspected).saturating_add(1);
        if *inspected > MAX_AUDIO_DISCOVERY_ENTRIES {
            return Err(AudioBuildError::DiscoveryLimit);
        }
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|source| io_error(&path, source))?;
        if metadata.file_type().is_symlink() {
            return Err(AudioBuildError::SymlinkNotAllowed(path));
        }
        if metadata.is_dir() {
            collect_audio_files(root, &path, files, inspected, depth + 1)?;
        } else if metadata.is_file()
            && path
                .extension()
                .and_then(|value| value.to_str())
                .is_some_and(|value| {
                    matches!(
                        value.to_ascii_lowercase().as_str(),
                        "wav" | "mp3" | "flac" | "ogg"
                    )
                })
        {
            let relative = path
                .strip_prefix(root)
                .map_err(|_| AudioBuildError::PathEscapesRoot(path.clone()))?;
            let logical = relative
                .to_str()
                .ok_or_else(|| AudioBuildError::NonUtf8Path(relative.to_path_buf()))?
                .replace('\\', "/");
            files.push((
                AssetUri::new(logical)
                    .map_err(|_| AudioBuildError::InvalidAssetPath(relative.to_path_buf()))?,
                path,
            ));
            if files.len() > MAX_AUDIO_PACKAGE_FILES {
                return Err(AudioBuildError::TooManyFiles {
                    actual: files.len(),
                    maximum: MAX_AUDIO_PACKAGE_FILES,
                });
            }
        }
    }
    Ok(())
}

fn canonical_root(path: &Path) -> Result<PathBuf, AudioBuildError> {
    let metadata = fs::symlink_metadata(path).map_err(|source| io_error(path, source))?;
    if metadata.file_type().is_symlink() {
        return Err(AudioBuildError::SymlinkNotAllowed(path.to_path_buf()));
    }
    if !metadata.is_dir() {
        return Err(AudioBuildError::NotDirectory(path.to_path_buf()));
    }
    fs::canonicalize(path).map_err(|source| io_error(path, source))
}
fn read_safe_file(root: &Path, path: &Path, maximum: usize) -> Result<Vec<u8>, AudioBuildError> {
    let metadata = fs::symlink_metadata(path).map_err(|source| io_error(path, source))?;
    if metadata.file_type().is_symlink() {
        return Err(AudioBuildError::SymlinkNotAllowed(path.to_path_buf()));
    }
    if !metadata.is_file() {
        return Err(AudioBuildError::NotRegularFile(path.to_path_buf()));
    }
    let canonical = fs::canonicalize(path).map_err(|source| io_error(path, source))?;
    if !canonical.starts_with(root) {
        return Err(AudioBuildError::PathEscapesRoot(path.to_path_buf()));
    }
    let mut file = fs::File::open(&canonical).map_err(|source| io_error(&canonical, source))?;
    let mut bytes = Vec::new();
    Read::by_ref(&mut file)
        .take((maximum as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|source| io_error(&canonical, source))?;
    if bytes.len() > maximum {
        return Err(AudioBuildError::FileTooLarge {
            path: canonical,
            actual_at_least: bytes.len(),
            maximum,
        });
    }
    Ok(bytes)
}
fn validate_relative_path(path: &str) -> Result<(), AudioBuildError> {
    let parsed = Path::new(path);
    if parsed.is_absolute()
        || parsed
            .components()
            .any(|part| !matches!(part, Component::Normal(_)))
        || path.contains('\\')
        || path.contains('\0')
    {
        return Err(AudioBuildError::InvalidPackagePath(path.to_owned()));
    }
    Ok(())
}
fn create_staging(parent: &Path, name: &std::ffi::OsStr) -> Result<PathBuf, AudioBuildError> {
    for _ in 0..128 {
        let sequence = STAGING_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!(
            ".{}.audio-staging-{}-{sequence}",
            name.to_string_lossy(),
            std::process::id()
        ));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(source) => return Err(io_error(&path, source)),
        }
    }
    Err(AudioBuildError::StagingNameExhausted(parent.to_path_buf()))
}
fn is_audio_uri(uri: &AssetUri) -> bool {
    uri.as_str().rsplit('.').next().is_some_and(|ext| {
        matches!(
            ext.to_ascii_lowercase().as_str(),
            "wav" | "mp3" | "flac" | "ogg"
        )
    })
}
fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}
fn io_error(path: &Path, source: io::Error) -> AudioBuildError {
    AudioBuildError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Audio import and package-build failures.
#[derive(Debug, thiserror::Error)]
pub enum AudioBuildError {
    #[error("audio package discovery exceeded its configured limits")]
    DiscoveryLimit,
    #[error("unsupported audio extension for {0}")]
    UnsupportedExtension(AssetUri),
    #[error("audio source is empty: {0}")]
    EmptySource(AssetUri),
    #[error("audio source {uri} is {actual} bytes; maximum is {maximum}")]
    SourceTooLarge {
        uri: AssetUri,
        actual: usize,
        maximum: usize,
    },
    #[error("audio package manifest schema {found} is unsupported; expected {supported}")]
    UnsupportedManifestVersion { found: u32, supported: u32 },
    #[error("invalid audio metadata for {0}")]
    InvalidAudioMetadata(AssetUri),
    #[error("invalid cooked source path {path:?} for {uri}")]
    InvalidSourcePath { uri: AssetUri, path: String },
    #[error("audio manifest entries are unsorted or duplicated: {0}")]
    UnsortedOrDuplicateUri(AssetUri),
    #[error("too many audio files: {actual}; maximum is {maximum}")]
    TooManyFiles { actual: usize, maximum: usize },
    #[error("audio package exceeds {maximum} encoded bytes")]
    PackageTooLarge { maximum: usize },
    #[error("cooked audio source fingerprint does not match manifest for {0}")]
    ContentFingerprintMismatch(AssetUri),
    #[error("audio source is not in the cooked package: {0}")]
    UnknownAudio(AssetUri),
    #[error("audio package destination already exists: {0}")]
    DestinationExists(PathBuf),
    #[error("audio package output {destination} is inside source tree {source_root}")]
    OutputInsideSourceTree {
        source_root: PathBuf,
        destination: PathBuf,
    },
    #[error("invalid package-relative path: {0:?}")]
    InvalidPackagePath(String),
    #[error("audio package root is not a directory: {0}")]
    NotDirectory(PathBuf),
    #[error("audio package path is a symlink: {0}")]
    SymlinkNotAllowed(PathBuf),
    #[error("audio package path escapes root: {0}")]
    PathEscapesRoot(PathBuf),
    #[error("audio package file is not regular: {0}")]
    NotRegularFile(PathBuf),
    #[error("non-UTF8 audio path: {0}")]
    NonUtf8Path(PathBuf),
    #[error("invalid audio asset path: {0}")]
    InvalidAssetPath(PathBuf),
    #[error("file at {path} is at least {actual_at_least} bytes; maximum is {maximum}")]
    FileTooLarge {
        path: PathBuf,
        actual_at_least: usize,
        maximum: usize,
    },
    #[error("could not allocate staging directory under {0}")]
    StagingNameExhausted(PathBuf),
    #[error("I/O error for {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
    #[error("invalid audio manifest at {path}: {source}")]
    InvalidManifest {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    #[error("audio manifest serialization failed: {0}")]
    SerializeManifest(#[source] serde_json::Error),
    #[error(transparent)]
    Catalog(#[from] AssetCatalogError),
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::atomic::{AtomicU64, Ordering};
    static SEQUENCE: AtomicU64 = AtomicU64::new(0);
    struct Tree(PathBuf);
    impl Tree {
        fn new() -> Self {
            let path = std::env::temp_dir().join(format!(
                "z-ideal-audio-build-{}-{}",
                std::process::id(),
                SEQUENCE.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).expect("tree");
            Self(path)
        }
    }
    impl Drop for Tree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }
    #[test]
    fn cooks_and_verifies_manifest_and_sources_deterministically() {
        let tree = Tree::new();
        let source = tree.0.join("source");
        let output = tree.0.join("cooked");
        fs::create_dir_all(source.join("ambience")).expect("dirs");
        fs::write(source.join("ambience/z.wav"), b"RIFF-test-z").expect("wav");
        fs::write(source.join("ambience/a.ogg"), b"OggS-test-a").expect("ogg");
        fs::write(source.join("ignore.txt"), b"ignored").expect("text");
        let manifest = AudioBuildPipeline.cook(&source, &output).expect("cook");
        assert_eq!(
            manifest
                .audio
                .iter()
                .map(|entry| entry.metadata.uri.as_str())
                .collect::<Vec<_>>(),
            ["ambience/a.ogg", "ambience/z.wav"]
        );
        let loaded = AudioBuildManifest::load(&output).expect("verify package");
        assert_eq!(loaded, manifest);
        assert_eq!(
            loaded
                .load_source(&output, &AssetUri::new("ambience/z.wav").expect("URI"))
                .expect("load"),
            b"RIFF-test-z"
        );
    }
    #[test]
    fn detects_modified_cooked_source_and_never_overwrites_destination() {
        let tree = Tree::new();
        let source = tree.0.join("source");
        let output = tree.0.join("cooked");
        fs::create_dir_all(&source).expect("source");
        fs::write(source.join("loop.wav"), b"original").expect("source file");
        AudioBuildPipeline.cook(&source, &output).expect("cook");
        fs::write(output.join("audio/loop.wav"), b"modified").expect("modify");
        assert!(matches!(
            AudioBuildManifest::load(&output),
            Err(AudioBuildError::ContentFingerprintMismatch(_))
        ));
        assert!(matches!(
            AudioBuildPipeline.cook(&source, &output),
            Err(AudioBuildError::DestinationExists(_))
        ));
    }
}
