//! Versioned asset metadata and deterministic dependency graph validation.
use crate::{AssetId, AssetKind, AssetUri};
use serde::{Deserialize, Serialize};
use std::collections::{BTreeMap, BTreeSet, HashMap};

/// Current serialized asset-metadata schema.
pub const ASSET_METADATA_SCHEMA_VERSION: u32 = 1;
/// Current serialized asset-catalog document schema.
pub const ASSET_CATALOG_SCHEMA_VERSION: u32 = 1;
/// Maximum serialized catalog size accepted by the reader and writer.
pub const MAX_ASSET_CATALOG_BYTES: usize = 16 * 1024 * 1024;

#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct AssetCatalogDocument {
    schema_version: u32,
    entries: Vec<AssetMetadata>,
}

/// Versioned metadata for one imported or source asset.
#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AssetMetadata {
    /// Metadata schema version.
    pub schema_version: u32,
    /// Stable asset identity.
    pub id: AssetId,
    /// Project-relative source URI.
    pub uri: AssetUri,
    /// Asset category.
    pub kind: AssetKind,
    /// Stable content fingerprint, computed by the importer/build pipeline.
    pub content_hash: u64,
    /// Direct dependencies, in deterministic order.
    pub dependencies: BTreeSet<AssetId>,
    /// Importer identifier and version.
    pub importer: String,
}
impl AssetMetadata {
    /// Creates metadata with an identity derived from kind and URI.
    #[must_use]
    pub fn new(
        uri: AssetUri,
        kind: AssetKind,
        content_hash: u64,
        dependencies: BTreeSet<AssetId>,
        importer: impl Into<String>,
    ) -> Self {
        let id = AssetId::from_uri(kind, &uri);
        Self {
            schema_version: ASSET_METADATA_SCHEMA_VERSION,
            id,
            uri,
            kind,
            content_hash,
            dependencies,
            importer: importer.into(),
        }
    }
    /// Validates schema, identity, importer metadata, and direct self-dependencies.
    pub fn validate(&self) -> Result<(), AssetCatalogError> {
        if self.schema_version != ASSET_METADATA_SCHEMA_VERSION {
            return Err(AssetCatalogError::UnsupportedMetadataVersion(
                self.schema_version,
            ));
        }
        if self.id != AssetId::from_uri(self.kind, &self.uri) {
            return Err(AssetCatalogError::IdentityMismatch(self.id));
        }
        if self.importer.trim().is_empty() {
            return Err(AssetCatalogError::MissingImporter(self.id));
        }
        if self.dependencies.contains(&self.id) {
            return Err(AssetCatalogError::DependencyCycle(vec![self.id]));
        }
        Ok(())
    }
}

/// Registry of known assets and their direct dependencies.
#[derive(Debug, Clone, Default)]
pub struct AssetCatalog {
    entries: BTreeMap<AssetId, AssetMetadata>,
}
impl AssetCatalog {
    /// Creates an empty catalog.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }
    /// Registers metadata. A hash collision or conflicting duplicate is rejected.
    pub fn register(&mut self, metadata: AssetMetadata) -> Result<(), AssetCatalogError> {
        metadata.validate()?;
        if let Some(existing) = self.entries.get(&metadata.id) {
            if existing.uri != metadata.uri || existing.kind != metadata.kind {
                return Err(AssetCatalogError::IdentityCollision(metadata.id));
            }
            if existing != &metadata {
                return Err(AssetCatalogError::ConflictingMetadata(metadata.id));
            }
            return Ok(());
        }
        let id = metadata.id;
        self.entries.insert(id, metadata);
        if let Err(error) = self.validate_acyclic() {
            self.entries.remove(&id);
            return Err(error);
        }
        Ok(())
    }
    /// Inserts metadata or replaces the existing record with the same stable identity.
    ///
    /// Replacement is transactional: if the updated dependency graph is cyclic,
    /// the previous record is restored. A different URI or kind with the same ID
    /// remains an identity-collision error.
    pub fn upsert(&mut self, metadata: AssetMetadata) -> Result<(), AssetCatalogError> {
        metadata.validate()?;
        let id = metadata.id;
        if self
            .entries
            .get(&id)
            .is_some_and(|existing| existing.uri != metadata.uri || existing.kind != metadata.kind)
        {
            return Err(AssetCatalogError::IdentityCollision(id));
        }
        let previous = self.entries.insert(id, metadata);
        if let Err(error) = self.validate_acyclic() {
            if let Some(previous) = previous {
                self.entries.insert(id, previous);
            } else {
                self.entries.remove(&id);
            }
            return Err(error);
        }
        Ok(())
    }

    /// Serializes the catalog as a deterministic, versioned JSON document.
    pub fn to_json(&self) -> Result<Vec<u8>, AssetCatalogError> {
        let document = AssetCatalogDocument {
            schema_version: ASSET_CATALOG_SCHEMA_VERSION,
            entries: self.entries.values().cloned().collect(),
        };
        let bytes = serde_json::to_vec_pretty(&document)
            .map_err(|error| AssetCatalogError::Serialization(error.to_string()))?;
        if bytes.len() > MAX_ASSET_CATALOG_BYTES {
            return Err(AssetCatalogError::DocumentTooLarge {
                actual: bytes.len(),
                limit: MAX_ASSET_CATALOG_BYTES,
            });
        }
        Ok(bytes)
    }

    /// Parses and validates a bounded, versioned catalog document.
    ///
    /// Entries are loaded transactionally: malformed metadata, duplicate
    /// identities with conflicting records, or dependency cycles reject the
    /// entire document rather than returning a partial catalog.
    pub fn from_json(bytes: &[u8]) -> Result<Self, AssetCatalogError> {
        if bytes.len() > MAX_ASSET_CATALOG_BYTES {
            return Err(AssetCatalogError::DocumentTooLarge {
                actual: bytes.len(),
                limit: MAX_ASSET_CATALOG_BYTES,
            });
        }
        let document: AssetCatalogDocument = serde_json::from_slice(bytes)
            .map_err(|error| AssetCatalogError::Serialization(error.to_string()))?;
        if document.schema_version != ASSET_CATALOG_SCHEMA_VERSION {
            return Err(AssetCatalogError::UnsupportedCatalogVersion(
                document.schema_version,
            ));
        }
        let mut catalog = Self::new();
        for metadata in document.entries {
            if catalog.entries.contains_key(&metadata.id) {
                return Err(AssetCatalogError::DuplicateEntry(metadata.id));
            }
            catalog.register(metadata)?;
        }
        Ok(catalog)
    }

    /// Looks up metadata by stable ID.
    #[must_use]
    pub fn get(&self, id: AssetId) -> Option<&AssetMetadata> {
        self.entries.get(&id)
    }
    /// Returns catalog entries in stable ID order.
    pub fn entries(&self) -> impl Iterator<Item = &AssetMetadata> {
        self.entries.values()
    }
    /// Rejects dependencies that have not been registered yet.
    pub fn validate_complete(&self) -> Result<(), AssetCatalogError> {
        for metadata in self.entries.values() {
            for dependency in &metadata.dependencies {
                if !self.entries.contains_key(dependency) {
                    return Err(AssetCatalogError::MissingDependency {
                        asset: metadata.id,
                        dependency: *dependency,
                    });
                }
            }
        }
        self.validate_acyclic()
    }
    fn validate_acyclic(&self) -> Result<(), AssetCatalogError> {
        let mut states = HashMap::<AssetId, u8>::new();
        let mut stack = Vec::new();
        for id in self.entries.keys().copied() {
            self.visit(id, &mut states, &mut stack)?;
        }
        Ok(())
    }
    fn visit(
        &self,
        id: AssetId,
        states: &mut HashMap<AssetId, u8>,
        stack: &mut Vec<AssetId>,
    ) -> Result<(), AssetCatalogError> {
        match states.get(&id).copied() {
            Some(2) => return Ok(()),
            Some(1) => {
                let start = stack.iter().position(|entry| *entry == id).unwrap_or(0);
                let mut cycle = stack[start..].to_vec();
                cycle.push(id);
                return Err(AssetCatalogError::DependencyCycle(cycle));
            }
            _ => {}
        }
        states.insert(id, 1);
        stack.push(id);
        if let Some(metadata) = self.entries.get(&id) {
            for dependency in &metadata.dependencies {
                if self.entries.contains_key(dependency) {
                    self.visit(*dependency, states, stack)?;
                }
            }
        }
        stack.pop();
        states.insert(id, 2);
        Ok(())
    }
}

/// Asset catalog validation failures.
#[derive(Debug, Clone, PartialEq, Eq, thiserror::Error)]
pub enum AssetCatalogError {
    /// Serialized catalog document schema is unsupported.
    #[error("unsupported asset catalog schema version {0}")]
    UnsupportedCatalogVersion(u32),
    /// Serialized catalog is malformed or cannot be encoded.
    #[error("asset catalog serialization failed: {0}")]
    Serialization(String),
    /// Serialized catalog exceeds the configured size limit.
    #[error("asset catalog is {actual} bytes; maximum is {limit} bytes")]
    DocumentTooLarge { actual: usize, limit: usize },
    /// Serialized metadata schema is unsupported.
    #[error("unsupported asset metadata schema version {0}")]
    UnsupportedMetadataVersion(u32),
    /// Metadata ID does not match its URI and kind.
    #[error("asset metadata identity does not match its URI and kind: {0:?}")]
    IdentityMismatch(AssetId),
    /// Importer identifier must not be empty.
    #[error("asset metadata has no importer identifier: {0:?}")]
    MissingImporter(AssetId),
    /// Distinct logical assets generated the same ID.
    #[error("asset identity hash collision: {0:?}")]
    IdentityCollision(AssetId),
    /// Same identity was registered with different metadata.
    #[error("asset metadata conflicts with existing entry: {0:?}")]
    ConflictingMetadata(AssetId),
    /// Serialized catalog contains the same stable identity more than once.
    #[error("asset catalog contains a duplicate entry: {0:?}")]
    DuplicateEntry(AssetId),
    /// A referenced dependency has not been registered.
    #[error("asset {asset:?} references missing dependency {dependency:?}")]
    MissingDependency { asset: AssetId, dependency: AssetId },
    /// The dependency graph contains a cycle.
    #[error("asset dependency cycle: {0:?}")]
    DependencyCycle(Vec<AssetId>),
}

#[cfg(test)]
mod tests {
    use super::*;
    fn metadata(uri: &str, dependencies: BTreeSet<AssetId>) -> AssetMetadata {
        AssetMetadata::new(
            AssetUri::new(uri).expect("URI"),
            AssetKind::Mesh,
            42,
            dependencies,
            "test/1",
        )
    }
    #[test]
    fn catalog_requires_complete_dependencies_at_build_validation() {
        let dependency = metadata("textures/albedo.png", BTreeSet::new()).id;
        let root = metadata("models/ship.glb", BTreeSet::from([dependency]));
        let mut catalog = AssetCatalog::new();
        catalog
            .register(root.clone())
            .expect("forward dependency is allowed during discovery");
        assert!(matches!(
            catalog.validate_complete(),
            Err(AssetCatalogError::MissingDependency { .. })
        ));
        catalog
            .register(metadata("textures/albedo.png", BTreeSet::new()))
            .expect("dependency");
        assert!(catalog.validate_complete().is_ok());
    }
    #[test]
    fn dependency_cycles_are_rejected_transactionally() {
        let a = metadata("a", BTreeSet::new());
        let b = metadata("b", BTreeSet::from([a.id]));
        let a = metadata("a", BTreeSet::from([b.id]));
        let mut catalog = AssetCatalog::new();
        catalog.register(b).expect("register first node");
        assert!(matches!(
            catalog.register(a),
            Err(AssetCatalogError::DependencyCycle(_))
        ));
        assert_eq!(catalog.entries().count(), 1);
    }
    #[test]
    fn catalog_json_round_trips_deterministically_and_rejects_invalid_documents() {
        let mut catalog = AssetCatalog::new();
        catalog
            .register(metadata("audio/theme.wav", BTreeSet::new()))
            .expect("register metadata");
        catalog
            .register(metadata("textures/albedo.png", BTreeSet::new()))
            .expect("register second metadata");

        let bytes = catalog.to_json().expect("serialize catalog");
        assert_eq!(
            bytes,
            catalog.to_json().expect("serialize deterministically")
        );
        let restored = AssetCatalog::from_json(&bytes).expect("restore catalog");
        assert_eq!(
            restored.entries().cloned().collect::<Vec<_>>(),
            catalog.entries().cloned().collect::<Vec<_>>()
        );
        assert!(matches!(
            AssetCatalog::from_json(br#"{"schema_version":99,"entries":[]}"#),
            Err(AssetCatalogError::UnsupportedCatalogVersion(99))
        ));
        let serialized = String::from_utf8(bytes.clone()).expect("catalog JSON is UTF-8");
        let entries_start = serialized.find("\"entries\": [").expect("entries array");
        let entry_start =
            serialized[entries_start..].find('{').expect("first entry") + entries_start;
        let entry_end = serialized[entry_start..].find('}').expect("entry end") + entry_start + 1;
        let entries_end = serialized.rfind(']').expect("entries array end");
        let duplicate = format!(
            "{}, {}{}",
            &serialized[..entries_end],
            &serialized[entry_start..entry_end],
            &serialized[entries_end..]
        );
        assert!(matches!(
            AssetCatalog::from_json(duplicate.as_bytes()),
            Err(AssetCatalogError::DuplicateEntry(_))
        ));
        assert!(matches!(
            AssetCatalog::from_json(&vec![b' '; MAX_ASSET_CATALOG_BYTES + 1]),
            Err(AssetCatalogError::DocumentTooLarge { .. })
        ));
    }

    #[test]
    fn catalog_upsert_refreshes_content_metadata_transactionally() {
        let original = metadata("audio/theme.wav", BTreeSet::new());
        let mut catalog = AssetCatalog::new();
        catalog
            .register(original.clone())
            .expect("register initial metadata");

        let mut refreshed = original.clone();
        refreshed.content_hash = 99;
        catalog
            .upsert(refreshed.clone())
            .expect("replace changed fingerprint");
        assert_eq!(catalog.get(original.id), Some(&refreshed));

        let a = metadata("a", BTreeSet::new());
        let b = metadata("b", BTreeSet::from([a.id]));
        catalog.register(a.clone()).expect("register a");
        catalog.register(b.clone()).expect("register b");
        let mut cyclic_a = a.clone();
        cyclic_a.dependencies.insert(b.id);
        assert!(matches!(
            catalog.upsert(cyclic_a),
            Err(AssetCatalogError::DependencyCycle(_))
        ));
        assert_eq!(catalog.get(a.id), Some(&a));
    }

    #[test]
    fn metadata_round_trips_and_rejects_unknown_fields() {
        let metadata = metadata("models/a.glb", BTreeSet::new());
        let json = serde_json::to_string(&metadata).expect("serialize");
        assert_eq!(
            serde_json::from_str::<AssetMetadata>(&json).expect("deserialize"),
            metadata
        );
        assert!(
            serde_json::from_str::<AssetMetadata>(
                &json.replace("\"importer\":", "\"unexpected\":")
            )
            .is_err()
        );
    }
}
