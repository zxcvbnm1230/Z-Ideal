//! Versioned, deterministic game-package manifests and verification.
use serde::{Deserialize, Serialize};
use std::{
    fs::{self, OpenOptions},
    io::{self, Read, Write},
    path::{Component, Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
};

static GAME_PACKAGE_STAGING_SEQUENCE: AtomicU64 = AtomicU64::new(0);

/// Current serialized game-package manifest schema.
pub const GAME_PACKAGE_MANIFEST_VERSION: u32 = 2;
/// Manifest filename at the package root.
pub const GAME_PACKAGE_MANIFEST_FILE: &str = "game-manifest.json";
/// Maximum encoded manifest size.
pub const MAX_GAME_PACKAGE_MANIFEST_BYTES: usize = 16 * 1024 * 1024;
/// Maximum inventory entries in one package.
pub const MAX_GAME_PACKAGE_FILES: usize = 65_536;
/// Maximum size of one packaged file.
pub const MAX_GAME_PACKAGE_FILE_BYTES: u64 = 512 * 1024 * 1024;
/// Maximum combined bytes verified from package files.
pub const MAX_GAME_PACKAGE_TOTAL_BYTES: u64 = 2 * 1024 * 1024 * 1024;

/// One regular file included in a game package.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GamePackageFile {
    /// Normalized path relative to the package root, using forward slashes.
    pub path: String,
    /// Exact encoded file length.
    pub size_bytes: u64,
    /// FNV-1a 64-bit change-detection fingerprint (not a cryptographic signature).
    pub content_hash: u64,
}

/// Strict, versioned index of the files required by an exported game.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct GamePackageManifest {
    /// Manifest schema version.
    pub schema_version: u32,
    /// Canonical target operating system (`linux`, `windows`, or `macos`).
    pub target_os: String,
    /// Canonical target CPU architecture (`x86_64` or `aarch64`).
    pub target_arch: String,
    /// Human-readable game name.
    pub game_name: String,
    /// Package-relative scene file loaded at startup.
    pub entry_scene: String,
    /// Optional package-relative cooked Lua package directory.
    pub scripts_package: Option<String>,
    /// Optional package-relative cooked audio package directory.
    pub audio_package: Option<String>,
    /// Files sorted lexicographically by normalized package path.
    pub files: Vec<GamePackageFile>,
}

/// Inputs for assembling a self-contained game directory.
#[derive(Debug, Clone)]
pub struct GamePackageBuildOptions {
    /// Display name recorded in the manifest.
    pub game_name: String,
    /// Target operating system recorded in the manifest.
    pub target_os: String,
    /// Target CPU architecture recorded in the manifest.
    pub target_arch: String,
    /// Project root containing the entry scene and referenced assets.
    pub project_root: PathBuf,
    /// Entry scene path relative to the project root.
    pub entry_scene: String,
    /// Target-platform runtime executable.
    pub runtime_executable: PathBuf,
    /// Optional already-cooked Lua package.
    pub scripts_package: Option<PathBuf>,
    /// Optional already-cooked audio package.
    pub audio_package: Option<PathBuf>,
    /// New output directory; it must not already exist.
    pub destination: PathBuf,
}

/// Result of a successfully assembled and verified game package.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GamePackageBuild {
    /// Published package directory.
    pub directory: PathBuf,
    /// Runtime executable path relative to the package root.
    pub executable: String,
    /// Verified package inventory.
    pub manifest: GamePackageManifest,
}

/// Transactional game-package assembler.
#[derive(Debug, Default, Clone, Copy)]
pub struct GamePackageBuilder;

impl GamePackageBuilder {
    /// Copies scene dependencies, optional cooked packages, and runtime executable
    /// into a sibling staging directory, verifies the manifest, then publishes it
    /// with a directory rename. Existing destinations are never overwritten.
    pub fn build(
        &self,
        options: &GamePackageBuildOptions,
    ) -> Result<GamePackageBuild, GamePackageError> {
        validate_target(&options.target_os, &options.target_arch)?;
        let project = canonical_package_root(&options.project_root)?;
        validate_package_path(&options.entry_scene)?;
        let entry = Path::new(&options.entry_scene);
        let scene_source = resolve_project_file(&project, entry)?;
        let dependencies = collect_scene_asset_dependencies(&project, entry)?;
        let executable_source = canonical_regular_file(&options.runtime_executable)?;
        let executable_name = executable_source
            .file_name()
            .and_then(|name| name.to_str())
            .ok_or_else(|| {
                GamePackageError::InvalidPackagePath(
                    options.runtime_executable.display().to_string(),
                )
            })?;
        let executable = format!("bin/{executable_name}");
        validate_package_path(&executable)?;
        if let Some(path) = &options.scripts_package {
            crate::ScriptBuildManifest::load(path).map_err(|error| {
                GamePackageError::InvalidCookedPackage {
                    path: path.clone(),
                    message: error.to_string(),
                }
            })?;
        }
        if let Some(path) = &options.audio_package {
            crate::AudioBuildManifest::load(path).map_err(|error| {
                GamePackageError::InvalidCookedPackage {
                    path: path.clone(),
                    message: error.to_string(),
                }
            })?;
        }
        let destination = &options.destination;
        if fs::symlink_metadata(destination).is_ok() {
            return Err(GamePackageError::DestinationExists(destination.clone()));
        }
        let parent = destination
            .parent()
            .filter(|p| !p.as_os_str().is_empty())
            .unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent).map_err(|error| io_error(parent, error))?;
        let canonical_parent = fs::canonicalize(parent).map_err(|error| io_error(parent, error))?;
        let name = destination.file_name().ok_or_else(|| {
            GamePackageError::InvalidPackagePath(destination.display().to_string())
        })?;
        let published = canonical_parent.join(name);
        let mut package_roots = Vec::new();
        if let Some(path) = &options.scripts_package {
            package_roots.push(canonical_package_root(path)?);
        }
        if let Some(path) = &options.audio_package {
            package_roots.push(canonical_package_root(path)?);
        }
        for (index, root) in package_roots.iter().enumerate() {
            if root == &project || project.starts_with(root) {
                return Err(GamePackageError::OverlappingInputTrees(root.clone()));
            }
            if package_roots
                .iter()
                .skip(index + 1)
                .any(|other| root.starts_with(other) || other.starts_with(root))
            {
                return Err(GamePackageError::OverlappingInputTrees(root.clone()));
            }
        }
        if package_roots.iter().any(|root| published.starts_with(root)) {
            return Err(GamePackageError::OutputInsideSourceTree(published));
        }
        if package_roots
            .iter()
            .any(|root| executable_source.starts_with(root))
        {
            return Err(GamePackageError::ExecutableInsidePackageInput(
                executable_source,
            ));
        }
        let staging = create_game_staging(&canonical_parent, name)?;
        let result = (|| {
            copy_file(&scene_source, &staging.join(&options.entry_scene))?;
            let scene_directory = entry.parent().unwrap_or_else(|| Path::new(""));
            let scene_asset_root = project.join(scene_directory);
            for dependency in &dependencies {
                let source = resolve_project_file(&scene_asset_root, Path::new(dependency))?;
                copy_file(&source, &staging.join(scene_directory).join(dependency))?;
            }
            copy_file(&executable_source, &staging.join(&executable))?;
            if let Some(source) = &options.scripts_package {
                copy_directory(source, &staging.join("scripts"))?;
            }
            if let Some(source) = &options.audio_package {
                copy_directory(source, &staging.join("audio"))?;
            }
            let manifest = GamePackageManifest::build(
                &staging,
                options.game_name.clone(),
                options.entry_scene.clone(),
                options
                    .scripts_package
                    .as_ref()
                    .map(|_| "scripts".to_owned()),
                options.audio_package.as_ref().map(|_| "audio".to_owned()),
            )?;
            let manifest = GamePackageManifest {
                target_os: options.target_os.clone(),
                target_arch: options.target_arch.clone(),
                ..manifest
            };
            manifest.write(&staging)?;
            GamePackageManifest::load(&staging)
        })();
        let manifest = match result {
            Ok(value) => value,
            Err(error) => {
                let _ = fs::remove_dir_all(&staging);
                return Err(error);
            }
        };
        if fs::symlink_metadata(destination).is_ok() {
            let _ = fs::remove_dir_all(&staging);
            return Err(GamePackageError::DestinationExists(destination.clone()));
        }
        if let Err(error) = fs::rename(&staging, destination) {
            let _ = fs::remove_dir_all(&staging);
            return Err(io_error(destination, error));
        }
        Ok(GamePackageBuild {
            directory: destination.clone(),
            executable,
            manifest,
        })
    }
}

fn canonical_regular_file(path: &Path) -> Result<PathBuf, GamePackageError> {
    let metadata = fs::symlink_metadata(path).map_err(|error| io_error(path, error))?;
    if metadata.file_type().is_symlink() {
        return Err(GamePackageError::SymlinkNotAllowed(path.to_path_buf()));
    }
    if !metadata.is_file() {
        return Err(GamePackageError::NotRegularFile(path.to_path_buf()));
    }
    fs::canonicalize(path).map_err(|error| io_error(path, error))
}

fn copy_file(source: &Path, destination: &Path) -> Result<(), GamePackageError> {
    let metadata = fs::symlink_metadata(source).map_err(|error| io_error(source, error))?;
    if metadata.file_type().is_symlink() {
        return Err(GamePackageError::SymlinkNotAllowed(source.to_path_buf()));
    }
    if !metadata.is_file() {
        return Err(GamePackageError::NotRegularFile(source.to_path_buf()));
    }
    if metadata.len() > MAX_GAME_PACKAGE_FILE_BYTES {
        return Err(GamePackageError::FileTooLarge {
            path: source.display().to_string(),
            actual: metadata.len(),
            maximum: MAX_GAME_PACKAGE_FILE_BYTES,
        });
    }
    let parent = destination
        .parent()
        .ok_or_else(|| GamePackageError::InvalidPackagePath(destination.display().to_string()))?;
    fs::create_dir_all(parent).map_err(|error| io_error(parent, error))?;
    let input = fs::File::open(source).map_err(|error| io_error(source, error))?;
    let mut output = OpenOptions::new()
        .write(true)
        .create_new(true)
        .open(destination)
        .map_err(|error| io_error(destination, error))?;
    let copied = io::copy(
        &mut input.take(MAX_GAME_PACKAGE_FILE_BYTES + 1),
        &mut output,
    )
    .map_err(|error| io_error(destination, error))?;
    if copied > MAX_GAME_PACKAGE_FILE_BYTES {
        return Err(GamePackageError::FileTooLarge {
            path: source.display().to_string(),
            actual: copied,
            maximum: MAX_GAME_PACKAGE_FILE_BYTES,
        });
    }
    output
        .sync_all()
        .map_err(|error| io_error(destination, error))?;
    fs::set_permissions(destination, metadata.permissions())
        .map_err(|error| io_error(destination, error))
}

fn copy_directory(source: &Path, destination: &Path) -> Result<(), GamePackageError> {
    let root = canonical_package_root(source)?;
    fs::create_dir(destination).map_err(|error| io_error(destination, error))?;
    let mut files = Vec::new();
    let mut inspected = 0;
    collect_package_files(&root, &root, &mut files, &mut inspected, 0)?;
    files.sort_by(|a, b| a.0.cmp(&b.0));
    for (relative, path) in files {
        copy_file(&path, &destination.join(relative))?;
    }
    Ok(())
}

fn create_game_staging(parent: &Path, name: &std::ffi::OsStr) -> Result<PathBuf, GamePackageError> {
    for _ in 0..128 {
        let sequence = GAME_PACKAGE_STAGING_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let path = parent.join(format!(
            ".{}.game-staging-{}-{sequence}",
            name.to_string_lossy(),
            std::process::id()
        ));
        match fs::create_dir(&path) {
            Ok(()) => return Ok(path),
            Err(error) if error.kind() == io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(io_error(&path, error)),
        }
    }
    Err(GamePackageError::StagingNameExhausted(parent.to_path_buf()))
}

/// Discovers the project-relative glTF files and external resources required by a scene.
///
/// The scene is parsed as JSON and every `source_uri` string is treated as relative to the
/// scene file's parent directory, matching runtime loading. Each glTF is imported with the bounded importer before its external
/// buffer/image URIs are added. The returned paths are normalized, sorted, and unique.
pub fn collect_scene_asset_dependencies(
    project_root: impl AsRef<Path>,
    scene_path: impl AsRef<Path>,
) -> Result<Vec<String>, GamePackageError> {
    let root = canonical_package_root(project_root.as_ref())?;
    let scene = resolve_project_file(&root, scene_path.as_ref())?;
    let scene_asset_root = scene.parent().ok_or_else(|| {
        GamePackageError::InvalidPackagePath(scene_path.as_ref().display().to_string())
    })?;
    let scene_bytes = read_safe_file(&root, &scene, 64 * 1024 * 1024)?;
    let document: serde_json::Value = serde_json::from_slice(&scene_bytes).map_err(|source| {
        GamePackageError::InvalidSceneDocument {
            path: scene.clone(),
            source,
        }
    })?;
    let mut gltf_uris = std::collections::BTreeSet::new();
    collect_source_uris(&document, &mut gltf_uris)?;
    let mut dependencies = std::collections::BTreeSet::new();
    for uri in gltf_uris {
        let relative = Path::new(&uri);
        validate_package_path(&uri)?;
        let gltf_path = resolve_project_file(scene_asset_root, relative)?;
        dependencies.insert(uri.clone());
        let imported = crate::GltfImporter::import(&gltf_path).map_err(|source| {
            GamePackageError::GltfDependencyImport {
                path: gltf_path.clone(),
                message: source.to_string(),
            }
        })?;
        let parent = relative.parent().unwrap_or_else(|| Path::new(""));
        for external_uri in imported.dependency_uris {
            let external = parent.join(&external_uri);
            let normalized = external
                .to_str()
                .ok_or_else(|| {
                    GamePackageError::InvalidPackagePath(external.display().to_string())
                })?
                .replace('\\', "/");
            validate_package_path(&normalized)?;
            let external_path = resolve_project_file(scene_asset_root, Path::new(&normalized))?;
            let _ = external_path;
            dependencies.insert(normalized);
        }
    }
    Ok(dependencies.into_iter().collect())
}

fn collect_source_uris(
    value: &serde_json::Value,
    output: &mut std::collections::BTreeSet<String>,
) -> Result<(), GamePackageError> {
    match value {
        serde_json::Value::Object(object) => {
            for (key, child) in object {
                if key == "source_uri" {
                    let uri = child
                        .as_str()
                        .ok_or(GamePackageError::InvalidSceneAssetReference)?;
                    validate_package_path(uri)?;
                    output.insert(uri.to_owned());
                } else {
                    collect_source_uris(child, output)?;
                }
            }
        }
        serde_json::Value::Array(items) => {
            for item in items {
                collect_source_uris(item, output)?;
            }
        }
        _ => {}
    }
    Ok(())
}

fn resolve_project_file(root: &Path, relative: &Path) -> Result<PathBuf, GamePackageError> {
    let text = relative
        .to_str()
        .ok_or_else(|| GamePackageError::InvalidPackagePath(relative.display().to_string()))?
        .replace('\\', "/");
    validate_package_path(&text)?;
    let candidate = root.join(relative);
    let mut current = root.to_path_buf();
    let components = relative.components().collect::<Vec<_>>();
    for (index, component) in components.iter().enumerate() {
        let Component::Normal(part) = component else {
            return Err(GamePackageError::InvalidPackagePath(text));
        };
        current.push(part);
        let metadata =
            fs::symlink_metadata(&current).map_err(|source| io_error(&current, source))?;
        if metadata.file_type().is_symlink() {
            return Err(GamePackageError::SymlinkNotAllowed(current));
        }
        if index + 1 < components.len() && !metadata.is_dir() {
            return Err(GamePackageError::NotDirectory(current));
        }
        if index + 1 == components.len() && !metadata.is_file() {
            return Err(GamePackageError::NotRegularFile(current));
        }
    }
    let canonical = fs::canonicalize(&candidate).map_err(|source| io_error(&candidate, source))?;
    if !canonical.starts_with(root) {
        return Err(GamePackageError::PathEscapesRoot(candidate));
    }
    Ok(canonical)
}

impl GamePackageManifest {
    /// Validates schema, metadata, path safety, and deterministic unique inventory order.
    pub fn validate(&self) -> Result<(), GamePackageError> {
        if self.schema_version != GAME_PACKAGE_MANIFEST_VERSION {
            return Err(GamePackageError::UnsupportedManifestVersion {
                found: self.schema_version,
                supported: GAME_PACKAGE_MANIFEST_VERSION,
            });
        }
        validate_target(&self.target_os, &self.target_arch)?;
        if self.game_name.trim().is_empty() || self.game_name.len() > 256 {
            return Err(GamePackageError::InvalidGameName);
        }
        validate_package_path(&self.entry_scene)?;
        if let Some(path) = &self.scripts_package {
            validate_package_path(path)?;
        }
        if let Some(path) = &self.audio_package {
            validate_package_path(path)?;
        }
        if self.files.len() > MAX_GAME_PACKAGE_FILES {
            return Err(GamePackageError::TooManyFiles {
                actual: self.files.len(),
                maximum: MAX_GAME_PACKAGE_FILES,
            });
        }
        let mut previous: Option<&str> = None;
        let mut total = 0_u64;
        let mut contains_entry_scene = false;
        for file in &self.files {
            validate_package_path(&file.path)?;
            if previous.is_some_and(|path| path >= file.path.as_str()) {
                return Err(GamePackageError::UnsortedOrDuplicatePath(file.path.clone()));
            }
            previous = Some(&file.path);
            if file.size_bytes > MAX_GAME_PACKAGE_FILE_BYTES {
                return Err(GamePackageError::FileTooLarge {
                    path: file.path.clone(),
                    actual: file.size_bytes,
                    maximum: MAX_GAME_PACKAGE_FILE_BYTES,
                });
            }
            total =
                total
                    .checked_add(file.size_bytes)
                    .ok_or(GamePackageError::PackageTooLarge {
                        actual: u64::MAX,
                        maximum: MAX_GAME_PACKAGE_TOTAL_BYTES,
                    })?;
            if total > MAX_GAME_PACKAGE_TOTAL_BYTES {
                return Err(GamePackageError::PackageTooLarge {
                    actual: total,
                    maximum: MAX_GAME_PACKAGE_TOTAL_BYTES,
                });
            }
            contains_entry_scene |= file.path == self.entry_scene;
        }
        if !contains_entry_scene {
            return Err(GamePackageError::EntrySceneNotInInventory(
                self.entry_scene.clone(),
            ));
        }
        Ok(())
    }

    /// Builds a deterministic inventory from an already assembled package directory.
    /// The manifest file itself is excluded; all other regular files are included.
    pub fn build(
        package_root: impl AsRef<Path>,
        game_name: impl Into<String>,
        entry_scene: impl Into<String>,
        scripts_package: Option<String>,
        audio_package: Option<String>,
    ) -> Result<Self, GamePackageError> {
        let root = canonical_package_root(package_root.as_ref())?;
        let mut paths = Vec::new();
        let mut inspected = 0_usize;
        collect_package_files(&root, &root, &mut paths, &mut inspected, 0)?;
        paths.sort();
        let mut files = Vec::with_capacity(paths.len());
        let mut total = 0_u64;
        for (relative, absolute) in paths {
            let bytes = read_safe_file(&root, &absolute, MAX_GAME_PACKAGE_FILE_BYTES as usize)?;
            total =
                total
                    .checked_add(bytes.len() as u64)
                    .ok_or(GamePackageError::PackageTooLarge {
                        actual: u64::MAX,
                        maximum: MAX_GAME_PACKAGE_TOTAL_BYTES,
                    })?;
            if total > MAX_GAME_PACKAGE_TOTAL_BYTES {
                return Err(GamePackageError::PackageTooLarge {
                    actual: total,
                    maximum: MAX_GAME_PACKAGE_TOTAL_BYTES,
                });
            }
            files.push(GamePackageFile {
                path: relative,
                size_bytes: bytes.len() as u64,
                content_hash: fnv1a64(&bytes),
            });
        }
        let manifest = Self {
            schema_version: GAME_PACKAGE_MANIFEST_VERSION,
            target_os: std::env::consts::OS.to_owned(),
            target_arch: std::env::consts::ARCH.to_owned(),
            game_name: game_name.into(),
            entry_scene: entry_scene.into(),
            scripts_package,
            audio_package,
            files,
        };
        manifest.validate()?;
        Ok(manifest)
    }

    /// Writes a new manifest without overwriting an existing one.
    pub fn write(&self, package_root: impl AsRef<Path>) -> Result<(), GamePackageError> {
        self.validate()?;
        let root = canonical_package_root(package_root.as_ref())?;
        self.verify_files(&root)?;
        let bytes = serde_json::to_vec_pretty(self).map_err(GamePackageError::SerializeManifest)?;
        if bytes.len() > MAX_GAME_PACKAGE_MANIFEST_BYTES {
            return Err(GamePackageError::ManifestTooLarge {
                actual: bytes.len(),
                maximum: MAX_GAME_PACKAGE_MANIFEST_BYTES,
            });
        }
        let path = root.join(GAME_PACKAGE_MANIFEST_FILE);
        let mut file = OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&path)
            .map_err(|source| io_error(&path, source))?;
        if let Err(source) = file.write_all(&bytes).and_then(|()| file.sync_all()) {
            drop(file);
            let _ = fs::remove_file(&path);
            return Err(io_error(&path, source));
        }
        Ok(())
    }

    /// Loads the package manifest and verifies every inventoried file before returning it.
    pub fn load(package_root: impl AsRef<Path>) -> Result<Self, GamePackageError> {
        let root = canonical_package_root(package_root.as_ref())?;
        let manifest_path = root.join(GAME_PACKAGE_MANIFEST_FILE);
        let bytes = read_safe_file(&root, &manifest_path, MAX_GAME_PACKAGE_MANIFEST_BYTES)?;
        let manifest: Self =
            serde_json::from_slice(&bytes).map_err(|source| GamePackageError::InvalidManifest {
                path: manifest_path,
                source,
            })?;
        manifest.verify_files(&root)?;
        Ok(manifest)
    }

    /// Verifies inventory files, including exact size and deterministic fingerprint.
    pub fn verify_files(&self, package_root: impl AsRef<Path>) -> Result<(), GamePackageError> {
        self.validate()?;
        let root = canonical_package_root(package_root.as_ref())?;
        let mut total = 0_u64;
        for entry in &self.files {
            let path = root.join(&entry.path);
            let bytes = read_safe_file(&root, &path, MAX_GAME_PACKAGE_FILE_BYTES as usize)?;
            let actual_size = bytes.len() as u64;
            if actual_size != entry.size_bytes {
                return Err(GamePackageError::FileSizeMismatch {
                    path: entry.path.clone(),
                    expected: entry.size_bytes,
                    actual: actual_size,
                });
            }
            let actual_hash = fnv1a64(&bytes);
            if actual_hash != entry.content_hash {
                return Err(GamePackageError::ContentFingerprintMismatch(
                    entry.path.clone(),
                ));
            }
            total = total
                .checked_add(actual_size)
                .ok_or(GamePackageError::PackageTooLarge {
                    actual: u64::MAX,
                    maximum: MAX_GAME_PACKAGE_TOTAL_BYTES,
                })?;
            if total > MAX_GAME_PACKAGE_TOTAL_BYTES {
                return Err(GamePackageError::PackageTooLarge {
                    actual: total,
                    maximum: MAX_GAME_PACKAGE_TOTAL_BYTES,
                });
            }
        }
        Ok(())
    }
}

fn collect_package_files(
    root: &Path,
    directory: &Path,
    files: &mut Vec<(String, PathBuf)>,
    inspected: &mut usize,
    depth: usize,
) -> Result<(), GamePackageError> {
    if depth > 128 {
        return Err(GamePackageError::DirectoryDepthExceeded);
    }
    let entries = fs::read_dir(directory).map_err(|source| io_error(directory, source))?;
    for entry in entries {
        *inspected += 1;
        if *inspected > MAX_GAME_PACKAGE_FILES {
            return Err(GamePackageError::TooManyFiles {
                actual: *inspected,
                maximum: MAX_GAME_PACKAGE_FILES,
            });
        }
        let entry = entry.map_err(|source| io_error(directory, source))?;
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(|source| io_error(&path, source))?;
        if metadata.file_type().is_symlink() {
            return Err(GamePackageError::SymlinkNotAllowed(path));
        }
        if metadata.is_dir() {
            collect_package_files(root, &path, files, inspected, depth + 1)?;
        } else if metadata.is_file() {
            if path == root.join(GAME_PACKAGE_MANIFEST_FILE) {
                continue;
            }
            let relative = path
                .strip_prefix(root)
                .map_err(|_| GamePackageError::PathEscapesRoot(path.clone()))?;
            let normalized = relative
                .components()
                .map(|component| match component {
                    Component::Normal(value) => value.to_str().ok_or_else(|| {
                        GamePackageError::InvalidPackagePath(relative.display().to_string())
                    }),
                    _ => Err(GamePackageError::InvalidPackagePath(
                        relative.display().to_string(),
                    )),
                })
                .collect::<Result<Vec<_>, _>>()?
                .join("/");
            validate_package_path(&normalized)?;
            files.push((normalized, path));
        } else {
            return Err(GamePackageError::NotRegularFile(path));
        }
    }
    Ok(())
}

fn validate_target(target_os: &str, target_arch: &str) -> Result<(), GamePackageError> {
    if !matches!(target_os, "linux" | "windows" | "macos")
        || !matches!(target_arch, "x86_64" | "aarch64")
    {
        return Err(GamePackageError::InvalidTarget {
            os: target_os.to_owned(),
            architecture: target_arch.to_owned(),
        });
    }
    Ok(())
}

fn validate_package_path(value: &str) -> Result<(), GamePackageError> {
    if value.is_empty() || value.len() > 4096 || value.contains('\\') || value.contains('\0') {
        return Err(GamePackageError::InvalidPackagePath(value.to_owned()));
    }
    let path = Path::new(value);
    if path.is_absolute()
        || path
            .components()
            .any(|component| !matches!(component, Component::Normal(_)))
        || path.components().count() > 128
        || path.to_str() != Some(value)
        || value
            .split('/')
            .any(|part| part.is_empty() || part == "." || part == ".." || part.contains(':'))
    {
        return Err(GamePackageError::InvalidPackagePath(value.to_owned()));
    }
    Ok(())
}

fn canonical_package_root(path: &Path) -> Result<PathBuf, GamePackageError> {
    let metadata = fs::symlink_metadata(path).map_err(|source| io_error(path, source))?;
    if metadata.file_type().is_symlink() {
        return Err(GamePackageError::SymlinkNotAllowed(path.to_path_buf()));
    }
    if !metadata.is_dir() {
        return Err(GamePackageError::NotDirectory(path.to_path_buf()));
    }
    fs::canonicalize(path).map_err(|source| io_error(path, source))
}

fn read_safe_file(root: &Path, path: &Path, maximum: usize) -> Result<Vec<u8>, GamePackageError> {
    let relative = path
        .strip_prefix(root)
        .map_err(|_| GamePackageError::PathEscapesRoot(path.to_path_buf()))?;
    let mut current = root.to_path_buf();
    for component in relative.components() {
        let Component::Normal(part) = component else {
            return Err(GamePackageError::InvalidPackagePath(
                relative.display().to_string(),
            ));
        };
        current.push(part);
        let metadata =
            fs::symlink_metadata(&current).map_err(|source| io_error(&current, source))?;
        if metadata.file_type().is_symlink() {
            return Err(GamePackageError::SymlinkNotAllowed(current));
        }
        if current != path && !metadata.is_dir() {
            return Err(GamePackageError::NotDirectory(current));
        }
    }
    let metadata = fs::symlink_metadata(path).map_err(|source| io_error(path, source))?;
    if !metadata.is_file() {
        return Err(GamePackageError::NotRegularFile(path.to_path_buf()));
    }
    let canonical = fs::canonicalize(path).map_err(|source| io_error(path, source))?;
    if !canonical.starts_with(root) {
        return Err(GamePackageError::PathEscapesRoot(path.to_path_buf()));
    }
    if metadata.len() > maximum as u64 {
        return Err(GamePackageError::FileTooLarge {
            path: path.display().to_string(),
            actual: metadata.len(),
            maximum: maximum as u64,
        });
    }
    let file = fs::File::open(&canonical).map_err(|source| io_error(&canonical, source))?;
    let mut bytes = Vec::with_capacity(metadata.len() as usize);
    file.take((maximum as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|source| io_error(&canonical, source))?;
    if bytes.len() > maximum {
        return Err(GamePackageError::FileTooLarge {
            path: path.display().to_string(),
            actual: bytes.len() as u64,
            maximum: maximum as u64,
        });
    }
    Ok(bytes)
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut hash = 0xcbf2_9ce4_8422_2325_u64;
    for byte in bytes {
        hash ^= u64::from(*byte);
        hash = hash.wrapping_mul(0x0000_0100_0000_01b3);
    }
    hash
}

fn io_error(path: &Path, source: io::Error) -> GamePackageError {
    GamePackageError::Io {
        path: path.to_path_buf(),
        source,
    }
}

/// Failures while validating or loading a game package.
#[derive(Debug, thiserror::Error)]
pub enum GamePackageError {
    #[error("unsupported game package target {os}/{architecture}")]
    InvalidTarget { os: String, architecture: String },
    /// The serialized schema is newer or older than this runtime supports.
    #[error("unsupported game package manifest version {found}; supported version is {supported}")]
    UnsupportedManifestVersion { found: u32, supported: u32 },
    /// Game name is empty or exceeds its documented bound.
    #[error("game name must contain 1 to 256 non-whitespace UTF-8 bytes")]
    InvalidGameName,
    /// Inventory exceeds the supported file count.
    #[error("game package contains {actual} files; maximum is {maximum}")]
    TooManyFiles { actual: usize, maximum: usize },
    /// A file path is absolute, non-normalized, or otherwise unsafe.
    #[error("invalid package-relative path: {0:?}")]
    InvalidPackagePath(String),
    /// Paths must be strictly sorted and unique.
    #[error("game package inventory is unsorted or contains duplicate path {0:?}")]
    UnsortedOrDuplicatePath(String),
    /// The entry scene must be included in the file inventory.
    #[error("entry scene is missing from package inventory: {0}")]
    EntrySceneNotInInventory(String),
    /// One file exceeds the supported file-size bound.
    #[error("package file {path} is {actual} bytes; maximum is {maximum}")]
    FileTooLarge {
        path: String,
        actual: u64,
        maximum: u64,
    },
    /// Combined package size exceeds the supported bound.
    #[error("package is {actual} bytes; maximum is {maximum}")]
    PackageTooLarge { actual: u64, maximum: u64 },
    /// A package root or file is a symbolic link.
    #[error("package path is a symbolic link: {0}")]
    SymlinkNotAllowed(PathBuf),
    /// A package root is not a directory.
    #[error("package root is not a directory: {0}")]
    NotDirectory(PathBuf),
    /// A package file is not a regular file.
    #[error("package path is not a regular file: {0}")]
    NotRegularFile(PathBuf),
    /// A resolved package path escapes its root.
    #[error("package path escapes package root: {0}")]
    PathEscapesRoot(PathBuf),
    /// A packaged file differs from its recorded byte length.
    #[error("package file {path} has {actual} bytes; expected {expected}")]
    FileSizeMismatch {
        path: String,
        expected: u64,
        actual: u64,
    },
    /// A packaged file differs from its recorded fingerprint.
    #[error("package file fingerprint mismatch: {0}")]
    ContentFingerprintMismatch(String),
    /// Manifest serialization exceeds its supported size.
    #[error("serialized game package manifest is {actual} bytes; maximum is {maximum}")]
    ManifestTooLarge { actual: usize, maximum: usize },
    /// Package directory nesting exceeds the supported limit.
    #[error("game package directory nesting exceeds 128 levels")]
    DirectoryDepthExceeded,
    /// A scene document contains an invalid glTF asset reference.
    #[error("scene contains an invalid glTF source_uri reference")]
    InvalidSceneAssetReference,
    /// The scene document could not be parsed.
    #[error("invalid scene document at {path}: {source}")]
    InvalidSceneDocument {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    /// A referenced glTF or one of its external resources could not be imported safely.
    #[error("could not import glTF dependency {path}: {message}")]
    GltfDependencyImport { path: PathBuf, message: String },
    /// Output destination already exists and is never overwritten.
    #[error("game package destination already exists: {0}")]
    DestinationExists(PathBuf),
    /// Output would be created within an input tree.
    #[error("game package output is inside an input source tree: {0}")]
    OutputInsideSourceTree(PathBuf),
    /// Source package directory trees overlap, making their destination layout ambiguous.
    #[error("game package input directory trees overlap: {0}")]
    OverlappingInputTrees(PathBuf),
    /// Runtime executable is already inside a source tree that is being packaged.
    #[error("runtime executable is inside a package input tree: {0}")]
    ExecutableInsidePackageInput(PathBuf),
    /// A staging directory could not be allocated.
    #[error("could not allocate game-package staging directory under {0}")]
    StagingNameExhausted(PathBuf),
    /// A supplied cooked package failed its own verification.
    #[error("invalid cooked package at {path}: {message}")]
    InvalidCookedPackage { path: PathBuf, message: String },
    /// Manifest serialization failed.
    #[error("game package manifest serialization failed: {0}")]
    SerializeManifest(#[source] serde_json::Error),
    /// Manifest JSON is malformed or contains unknown fields.
    #[error("invalid game package manifest at {path}: {source}")]
    InvalidManifest {
        path: PathBuf,
        #[source]
        source: serde_json::Error,
    },
    /// Filesystem operation failed.
    #[error("I/O error for {path}: {source}")]
    Io {
        path: PathBuf,
        #[source]
        source: io::Error,
    },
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
                "z-ideal-game-package-{}-{}",
                std::process::id(),
                SEQUENCE.fetch_add(1, Ordering::Relaxed)
            ));
            fs::create_dir_all(&path).expect("create test tree");
            Self(path)
        }
    }
    impl Drop for Tree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn manifest_for(root: &Path) -> GamePackageManifest {
        fs::create_dir_all(root.join("scenes")).expect("scene directory");
        fs::write(root.join("scenes/main.zscene"), b"scene-data").expect("scene");
        let bytes = fs::read(root.join("scenes/main.zscene")).expect("read scene");
        GamePackageManifest {
            schema_version: GAME_PACKAGE_MANIFEST_VERSION,
            target_os: std::env::consts::OS.to_owned(),
            target_arch: std::env::consts::ARCH.to_owned(),
            game_name: "Example".to_owned(),
            entry_scene: "scenes/main.zscene".to_owned(),
            scripts_package: None,
            audio_package: None,
            files: vec![GamePackageFile {
                path: "scenes/main.zscene".to_owned(),
                size_bytes: bytes.len() as u64,
                content_hash: fnv1a64(&bytes),
            }],
        }
    }

    #[test]
    fn collects_scene_glb_dependencies_in_stable_order() {
        let tree = Tree::new();
        fs::create_dir_all(tree.0.join("scenes")).expect("scenes");
        fs::create_dir_all(tree.0.join("scenes/assets/models")).expect("models");
        fs::write(tree.0.join("scenes/main.zscene"), r#"{"entities":[{"components":{"z_ideal.gltf.mesh_instance":{"schema_version":1,"data":{"source_uri":"assets/models/sample.gltf"}}}}]}"#).expect("scene");
        let fixture = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../z-ideal-runtime/tests/fixtures/sample_scene.gltf");
        fs::copy(fixture, tree.0.join("scenes/assets/models/sample.gltf"))
            .expect("copy gltf fixture");
        assert_eq!(
            collect_scene_asset_dependencies(&tree.0, "scenes/main.zscene").expect("dependencies"),
            ["assets/models/sample.gltf"]
        );
    }

    #[test]
    fn rejects_scene_asset_paths_that_escape_the_project() {
        let tree = Tree::new();
        fs::create_dir_all(tree.0.join("scenes")).expect("scenes");
        fs::write(
            tree.0.join("scenes/main.zscene"),
            r#"{"source_uri":"../outside.gltf"}"#,
        )
        .expect("scene");
        assert!(matches!(
            collect_scene_asset_dependencies(&tree.0, "scenes/main.zscene"),
            Err(GamePackageError::InvalidPackagePath(_))
        ));
    }

    #[test]
    fn validates_and_loads_a_deterministic_manifest() {
        let tree = Tree::new();
        let manifest = manifest_for(&tree.0);
        manifest.validate().expect("valid manifest");
        fs::write(
            tree.0.join(GAME_PACKAGE_MANIFEST_FILE),
            serde_json::to_vec_pretty(&manifest).expect("serialize"),
        )
        .expect("write manifest");
        assert_eq!(GamePackageManifest::load(&tree.0).expect("load"), manifest);
    }

    #[test]
    fn builds_and_writes_sorted_inventory_without_overwriting() {
        let tree = Tree::new();
        fs::create_dir_all(tree.0.join("textures")).expect("textures");
        fs::write(tree.0.join("z.bin"), b"z").expect("z");
        fs::write(tree.0.join("textures/a.bin"), b"a").expect("a");
        let manifest = GamePackageManifest::build(&tree.0, "Example", "z.bin", None, None)
            .expect("build manifest");
        assert_eq!(
            manifest
                .files
                .iter()
                .map(|file| file.path.as_str())
                .collect::<Vec<_>>(),
            ["textures/a.bin", "z.bin"]
        );
        manifest.write(&tree.0).expect("write manifest");
        assert_eq!(GamePackageManifest::load(&tree.0).expect("load"), manifest);
        assert!(matches!(
            manifest.write(&tree.0),
            Err(GamePackageError::Io { .. })
        ));
    }

    #[test]
    fn rejects_unknown_versions_unknown_fields_and_unsafe_paths() {
        let tree = Tree::new();
        let mut manifest = manifest_for(&tree.0);
        manifest.schema_version += 1;
        assert!(matches!(
            manifest.validate(),
            Err(GamePackageError::UnsupportedManifestVersion { .. })
        ));
        manifest.schema_version = GAME_PACKAGE_MANIFEST_VERSION;
        manifest.target_os = "plan9".to_owned();
        assert!(matches!(
            manifest.validate(),
            Err(GamePackageError::InvalidTarget { .. })
        ));
        manifest.target_os = std::env::consts::OS.to_owned();
        manifest.entry_scene = "../outside.zscene".to_owned();
        assert!(matches!(
            manifest.validate(),
            Err(GamePackageError::InvalidPackagePath(_))
        ));
        let json = br#"{"schema_version":1,"game_name":"x","entry_scene":"x","files":[],"unexpected":true}"#;
        assert!(serde_json::from_slice::<GamePackageManifest>(json).is_err());
    }

    #[test]
    fn rejects_modified_missing_and_symlinked_package_files() {
        let tree = Tree::new();
        let manifest = manifest_for(&tree.0);
        fs::write(tree.0.join("scenes/main.zscene"), b"changed").expect("modify");
        assert!(matches!(
            manifest.verify_files(&tree.0),
            Err(GamePackageError::FileSizeMismatch { .. })
                | Err(GamePackageError::ContentFingerprintMismatch(_))
        ));
        fs::remove_file(tree.0.join("scenes/main.zscene")).expect("remove");
        assert!(matches!(
            manifest.verify_files(&tree.0),
            Err(GamePackageError::Io { .. })
        ));
        fs::write(tree.0.join("outside"), b"outside").expect("outside");
        #[cfg(unix)]
        {
            std::os::unix::fs::symlink(tree.0.join("outside"), tree.0.join("scenes/main.zscene"))
                .expect("symlink");
            assert!(matches!(
                manifest.verify_files(&tree.0),
                Err(GamePackageError::SymlinkNotAllowed(_))
            ));
        }
    }

    #[test]
    fn rejects_duplicate_unsorted_and_missing_entry_scene() {
        let tree = Tree::new();
        let mut manifest = manifest_for(&tree.0);
        manifest.files.push(manifest.files[0].clone());
        assert!(matches!(
            manifest.validate(),
            Err(GamePackageError::UnsortedOrDuplicatePath(_))
        ));
        manifest.files.clear();
        assert!(matches!(
            manifest.validate(),
            Err(GamePackageError::EntrySceneNotInInventory(_))
        ));
    }

    #[test]
    fn builder_publishes_relocatable_package_and_preserves_existing_destination() {
        let tree = Tree::new();
        let project = tree.0.join("project");
        fs::create_dir_all(project.join("scenes")).expect("scene directory");
        fs::write(project.join("scenes/main.zscene"), r#"{"entities":[]}"#).expect("scene");
        let executable = tree.0.join("z-ideal-game");
        fs::write(&executable, b"runtime-binary").expect("runtime");
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            fs::set_permissions(&executable, fs::Permissions::from_mode(0o755))
                .expect("executable mode");
        }
        let destination = tree.0.join("release/game");
        let result = GamePackageBuilder
            .build(&GamePackageBuildOptions {
                game_name: "Example".to_owned(),
                target_os: std::env::consts::OS.to_owned(),
                target_arch: std::env::consts::ARCH.to_owned(),
                project_root: project,
                entry_scene: "scenes/main.zscene".to_owned(),
                runtime_executable: executable,
                scripts_package: None,
                audio_package: None,
                destination: destination.clone(),
            })
            .expect("build package");
        assert_eq!(result.executable, "bin/z-ideal-game");
        assert_eq!(
            fs::read(destination.join(&result.executable)).expect("runtime copy"),
            b"runtime-binary"
        );
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(destination.join(&result.executable))
                    .expect("runtime metadata")
                    .permissions()
                    .mode()
                    & 0o777,
                0o755
            );
        }
        assert_eq!(
            GamePackageManifest::load(&destination).expect("verify relocated package"),
            result.manifest
        );
        assert!(matches!(
            GamePackageBuilder.build(&GamePackageBuildOptions {
                game_name: "Replacement".to_owned(),
                target_os: std::env::consts::OS.to_owned(),
                target_arch: std::env::consts::ARCH.to_owned(),
                project_root: tree.0.join("project"),
                entry_scene: "scenes/main.zscene".to_owned(),
                runtime_executable: tree.0.join("z-ideal-game"),
                scripts_package: None,
                audio_package: None,
                destination: destination.clone(),
            }),
            Err(GamePackageError::DestinationExists(_))
        ));
        assert_eq!(
            fs::read(destination.join(&result.executable)).expect("preserved runtime"),
            b"runtime-binary"
        );
    }

    #[test]
    fn builder_rolls_back_staging_when_dependency_copy_fails() {
        let tree = Tree::new();
        let project = tree.0.join("project");
        fs::create_dir_all(project.join("scenes")).expect("scene directory");
        fs::write(
            project.join("scenes/main.zscene"),
            r#"{"source_uri":"missing.gltf"}"#,
        )
        .expect("scene");
        let executable = tree.0.join("runtime");
        fs::write(&executable, b"runtime").expect("runtime");
        let destination = tree.0.join("release/game");
        assert!(
            GamePackageBuilder
                .build(&GamePackageBuildOptions {
                    game_name: "Example".to_owned(),
                    target_os: std::env::consts::OS.to_owned(),
                    target_arch: std::env::consts::ARCH.to_owned(),
                    project_root: project,
                    entry_scene: "scenes/main.zscene".to_owned(),
                    runtime_executable: executable,
                    scripts_package: None,
                    audio_package: None,
                    destination: destination.clone(),
                })
                .is_err()
        );
        assert!(!destination.exists());
        let parent = tree.0.join("release");
        assert!(!parent.exists() || fs::read_dir(parent).expect("release directory").count() == 0);
    }
}
