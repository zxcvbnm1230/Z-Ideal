# z-ideal-assets

Renderer-independent asset identity, metadata, dependency tracking, cache ownership, and source import.

## Current contracts

- AssetUri accepts normalized project-relative logical paths and rejects absolute paths, empty components, dot segments, backslashes, NUL, and URI-reserved path characters.
- AssetId is a deterministic 128-bit identifier derived from a stable asset-kind tag and URI. AssetCatalog detects collisions; the hash is not treated as collision-proof.
- AssetMetadata is versioned, rejects unknown serialized fields, records content fingerprints and direct dependencies, and validates identity/importer metadata.
- AssetCatalog supports forward dependency discovery, transactional cycle rejection, deterministic iteration, explicit metadata upsert for changed source fingerprints, and a complete-graph validation step. Its versioned JSON document API sorts entries by stable asset ID, rejects unknown fields and unsupported schema versions, and enforces a 16 MiB read/write bound.
- AssetCache<T> owns strong references. Handles remain valid after cache eviction; duplicate insertion is an explicit error, not an implicit reload.
- AssetChangeTracker computes deterministic content fingerprints for a caller-supplied URI snapshot, reporting added, modified (including same-size edits), and removed sources. Scans reject symlinks and out-of-project paths, enforce per-file and aggregate read budgets, and commit snapshots only after every source was read consistently. FNV-1a is a change-detection fingerprint, not a security hash. Portable standard filesystem APIs do not make the scan race-free against a hostile concurrent filesystem writer; treat project sources as trusted while scanning. The editor has not yet wired this tracker into automatic importer replacement or scene reconciliation.
- GltfImporter reads glTF 2.0 JSON and GLB documents, external/data-URI buffers and images, indexed/non-indexed mesh primitives, optional normals/tangents and UV0/UV1, validated node hierarchies with local TRS transforms and mesh references, scene roots/default scene, texture samplers, and metallic-roughness material factors, all five standard texture slots, per-slot UV-set indices, normal scale, occlusion strength, alpha mode/cutoff, and double-sided state. Core factors are checked for finite values and glTF ranges before import succeeds. Parser-specific types are converted into engine-facing enums and structures.
- GltfImporter::import_with_options enforces source-document, per-external-file, and aggregate external-resource byte limits (64 MiB, 256 MiB, and 512 MiB by default), plus strict image dimensions (16,384 by 16,384), decoded bytes per image (256 MiB), and aggregate decoded image bytes (512 MiB).
- LuaScriptImporter validates bounded UTF-8 Lua source, API version headers and script metadata.
- AudioImporter accepts bounded WAV, MP3, FLAC and OGG encoded sources and records AssetKind::Audio metadata with deterministic FNV-1a content fingerprints. AudioBuildPipeline discovers sources deterministically, rejects symlinks, applies per-file/aggregate/count/depth/entry limits, and transactionally cooks immutable package directories. AudioBuildManifest validates sorted unique entries and verifies source fingerprints when loaded or individually retrieved. FNV-1a is for change detection and accidental modification detection, not cryptographic authenticity.
- ScriptBuildPipeline recursively discovers Lua files in deterministic URI order, rejects symbolic links and invalid logical paths, and enforces per-file, script-count and aggregate-source limits (1 MiB, 16,384 scripts and 256 MiB by default). It cooks source files and a versioned JSON manifest into a new package directory using a sibling staging directory and rename.
- ScriptBuildManifest validates schema/API versions, script metadata, sorted unique URIs and package-relative source paths. Loading a manifest verifies every source file against its recorded content fingerprint and rejects symlinked or out-of-package paths. load_script_asset rechecks an individual source before returning it for ScriptInstance::load_asset.
- HdrEnvironmentImporter decodes Radiance RGBE `.hdr` equirectangular maps to scene-linear RGB32F, preserves radiance above one, requires a 2:1 projection, rejects invalid samples, and enforces encoded-file, dimension, and decoded-storage budgets. Defaults are 256 MiB encoded, 16,384x8,192 pixels, and 512 MiB decoded.

## Unified game package manifest

`GamePackageManifest` is the version-2, renderer-independent package inventory contract. It records canonical target OS (`linux`, `windows`, or `macos`) and architecture (`x86_64` or `aarch64`), a game name, an entry scene, optional cooked Lua/audio package directory references, and a lexicographically sorted inventory of package-relative files with exact byte lengths and FNV-1a 64-bit change-detection fingerprints. `validate` rejects unknown schema versions, unknown JSON fields, unsafe/non-normalized paths, duplicate or unsorted inventory entries, missing entry-scene inventory entries, and file/package size-limit violations. `load` verifies every inventoried regular file before returning the manifest; package roots and all path components reject symbolic links, canonical paths must remain within the package root, and file reads are bounded. The fingerprint is not a cryptographic signature and does not authenticate packages against a malicious author. The GamePackageBuilder records the requested target; the runtime rejects a target OS/architecture mismatch before window creation. Schema version 1 packages must be re-exported. It copies the entry scene and discovered glTF dependency closure, verifies and copies optional cooked Lua/audio packages, stages the supplied target runtime executable at bin/<filename>, writes and reloads the unified manifest, preserves source file permissions (including Unix executable bits), then renames the staging directory into place. Existing destinations are never overwritten. The `z-ideal-export` app provides the command-line front end. The builder is independent of the editor and renderer. FNV-1a remains a change-detection fingerprint, not cryptographic authentication.

## Import boundaries

The importer percent-decodes external URIs, rejects absolute paths, schemes, traversal, queries/fragments, missing resources, and canonical paths outside the source directory before loading buffers/images. Source document reads are bounded while reading. External-file budgets are preflighted from canonical file metadata and enforced again against bytes actually read for both buffers and images. Reads are bounded to the configured per-file limit and aggregate actual bytes are tracked across distinct canonical paths. Canonical path validation still has a symlink/file-replacement time-of-check/time-of-use race. Embedded data URIs and GLB binary chunks are bounded by the source-document limit.

Image dimensions and the exact decoded output byte count are checked before allocating the output pixel buffer; the image decoder also receives matching width, height, and allocation limits. Some decoder-internal temporary allocations use the image library's best-effort max_alloc limit rather than a strict guarantee. Only base64 data URIs are supported for embedded images. Treat imports as trusted project content until external-resource loading is race-resistant. Decoded channel formats and bytes are preserved; color-space interpretation and GPU mip generation are not performed here.

The HDRI importer currently supports Radiance RGBE `.hdr` equirectangular files only; EXR, cubemap source layouts, orientation metadata conversion, and GPU environment preprocessing are not implemented yet. Texture-transform extensions are not interpreted. Per-slot UV-set indices are preserved for UV0 and UV1; references to higher TEXCOORD sets are rejected rather than silently ignored. GPU mesh upload lives in z-ideal-renderer and currently accepts indexed triangle lists with positions, optional normals/tangents, and UV0/UV1. Missing normals and tangents are generated for triangle lists, including tangent handedness for mirrored UV orientation. The runtime crate instantiates imported scene nodes into ECS entities and provides the five-slot metallic-roughness PBR material path. Skins, morph targets, animation playback, and texture-transform extensions remain unsupported.

## Tests

cargo test -p z-ideal-assets --all-features covers bounded HDRI decoding, linear-radiance preservation, projection validation, and encoded/decoded resource budgets, URI validation, stable identities, cache eviction/handle lifetime, metadata round trips, missing dependencies, dependency cycles, glTF and GLB import, decoded image/material texture references, external dependency reporting, path-traversal rejection, source/per-file/aggregate external byte budgets, strict image dimensions, per-image and aggregate decoded-image byte budgets, truncated external buffers, accessors exceeding buffer views, traversal/symlink escapes, malformed images, invalid indices, malformed primitives, topology-specific index counts, deterministic Lua discovery, per-file and aggregate source limits, transactional script package cooking, game-package manifest validation and verification (including schema/path/inventory, missing/modified/symlinked files), transactional game-package assembly, rollback, and destination preservation, cooked-source verification, symlink rejection, and source change tracking for added/modified/removed files, same-size edits, transactional scan failures, per-file/aggregate limits, and symlink rejection.

## Lua script package workflow

Place source files under a project script directory, for example assets/scripts/.
Call ScriptBuildPipeline::discover to import sources without executing them,
or cook to create a package in a destination directory that does not already
exist. The editor executable exposes the same pipeline as
z-ideal-editor-app cook-scripts --source assets/scripts --output build/scripts
(or cargo run -p z-ideal-editor-app -- cook-scripts --source assets/scripts
--output build/scripts). The package contains the original source under scripts/ and a
versioned manifest.json. The default limits are 1 MiB per source, 16,384
scripts, 256 MiB combined source and 16 MiB for the manifest.

ScriptBuildManifest::load validates the manifest and verifies all packaged
source hashes and API versions. Use load_script_asset to retrieve one
verified ScriptAsset, then pass it to ScriptInstance::load_asset in
z-ideal-scripting. Source trees and package directories must remain stable
while they are being read; symlinks are rejected, but portable standard
filesystem APIs do not provide a race-free directory-handle walk against a
concurrently hostile writer. Cooking creates a fresh package and does not
perform incremental updates or overwrite existing packages.

## Audio package workflow

Place supported audio sources under a project audio directory, for example
assets/audio/. Run
z-ideal-editor-app cook-audio --source assets/audio --output build/audio
(or cargo run -p z-ideal-editor-app -- cook-audio --source assets/audio
--output build/audio). The command creates a new package directory containing
audio/<logical-uri> source files and audio-manifest.json. It never overwrites an
existing output directory. Default limits are 64 MiB per file, 512 MiB combined
encoded source, 16,384 audio files, 65,536 inspected filesystem entries, 128
directory levels, and 16 MiB for the manifest.

AudioBuildManifest::load validates the schema and verifies all packaged source
fingerprints. RuntimeAudioPackage::open_cooked uses this manifest and rechecks
the selected source before loading it into the audio decoder. The fingerprint
is non-cryptographic; it is not a signature or a defense against a malicious
package author. The editor's standalone watch-audio command polls source
fingerprints and publishes new immutable package generations; it does not
perform in-place package updates or runtime mounting. Source and package trees
must remain stable while read; portable filesystem path checks cannot eliminate
all races against concurrent
hostile writers.
