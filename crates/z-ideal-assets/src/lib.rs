//! Asset identity, metadata, dependency tracking, caching, change detection, and importers.
#![forbid(unsafe_code)]
mod audio_build;
mod cache;
mod catalog;
mod change_tracker;
mod game_package;
mod gltf_import;
mod hdri;
mod identity;
mod script;
mod script_build;
pub use audio_build::{
    AUDIO_BUILD_MANIFEST_FILE, AUDIO_BUILD_MANIFEST_VERSION, AUDIO_IMPORTER_ID, AudioAsset,
    AudioBuildError, AudioBuildManifest, AudioBuildPipeline, AudioImporter, CookedAudioEntry,
    MAX_AUDIO_MANIFEST_BYTES, MAX_AUDIO_PACKAGE_FILES, MAX_AUDIO_PACKAGE_SOURCE_BYTES,
    MAX_AUDIO_SOURCE_BYTES,
};
pub use cache::{AssetCache, AssetCacheError, AssetHandle};
pub use catalog::{
    ASSET_CATALOG_SCHEMA_VERSION, ASSET_METADATA_SCHEMA_VERSION, AssetCatalog, AssetCatalogError,
    AssetMetadata, MAX_ASSET_CATALOG_BYTES,
};
pub use change_tracker::{
    AssetChange, AssetChangeKind, AssetChangeLimits, AssetChangeTracker, AssetChangeTrackerError,
    AssetFingerprint,
};
pub use gltf_import::{
    GltfImport, GltfImportError, GltfImportOptions, GltfImporter, ImagePixelFormat, ImportedImage,
    ImportedMaterial, ImportedMesh, ImportedNode, ImportedPrimitive, ImportedScene,
    ImportedTexture, MaterialAlphaMode, PrimitiveTopology, TextureMagFilter, TextureMinFilter,
    TextureWrapMode,
};
pub use hdri::{
    HdrEnvironmentImportError, HdrEnvironmentImportOptions, HdrEnvironmentImporter,
    HdrEnvironmentMap,
};
pub use identity::{AssetId, AssetIdentityError, AssetKind, AssetUri};
pub use script::{
    LUA_SCRIPT_IMPORTER_ID, LuaScriptImporter, MAX_SCRIPT_ASSET_BYTES, SCRIPT_ASSET_API_VERSION,
    ScriptAsset, ScriptAssetImportError,
};
pub use script_build::{
    CookedScriptEntry, MAX_SCRIPT_BUILD_MANIFEST_BYTES, MAX_SCRIPT_PACKAGE_SCRIPTS,
    MAX_SCRIPT_PACKAGE_SOURCE_BYTES, SCRIPT_BUILD_MANIFEST_FILE, SCRIPT_BUILD_MANIFEST_VERSION,
    ScriptBuildError, ScriptBuildManifest, ScriptBuildPipeline,
};
/// Stable package identifier for diagnostics and tooling.
pub const CRATE_NAME: &str = "z-ideal-assets";

pub use game_package::{
    GAME_PACKAGE_MANIFEST_FILE, GAME_PACKAGE_MANIFEST_VERSION, GamePackageBuild,
    GamePackageBuildOptions, GamePackageBuilder, GamePackageError, GamePackageFile,
    GamePackageManifest, MAX_GAME_PACKAGE_FILE_BYTES, MAX_GAME_PACKAGE_FILES,
    MAX_GAME_PACKAGE_MANIFEST_BYTES, MAX_GAME_PACKAGE_TOTAL_BYTES,
    collect_scene_asset_dependencies,
};
