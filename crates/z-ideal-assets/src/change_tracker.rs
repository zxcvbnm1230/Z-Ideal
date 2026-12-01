//! Deterministic, bounded source-asset change detection.
use crate::AssetUri;
use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File},
    io::{self, Read},
    path::Path,
};

/// Content fingerprint used for change detection (not cryptographic integrity).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssetFingerprint {
    /// Source file length in bytes.
    pub byte_len: u64,
    /// Stable FNV-1a 64-bit content hash.
    pub content_hash: u64,
}

/// The kind of source-asset change observed between successful scans.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum AssetChangeKind {
    /// A URI appeared since the previous scan.
    Added,
    /// The bytes at an existing URI changed.
    Modified,
    /// A URI from the previous scan is no longer present.
    Removed,
}

/// One deterministic source-asset change.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct AssetChange {
    /// Project-relative source URI.
    pub uri: AssetUri,
    /// Change category.
    pub kind: AssetChangeKind,
    /// Previous fingerprint, absent for additions.
    pub previous: Option<AssetFingerprint>,
    /// Current fingerprint, absent for removals.
    pub current: Option<AssetFingerprint>,
}

/// Limits applied to one complete source scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct AssetChangeLimits {
    /// Maximum bytes read from one source file.
    pub max_file_bytes: u64,
    /// Maximum aggregate bytes read during one scan.
    pub max_total_bytes: u64,
}

impl Default for AssetChangeLimits {
    fn default() -> Self {
        Self {
            max_file_bytes: 64 * 1024 * 1024,
            max_total_bytes: 512 * 1024 * 1024,
        }
    }
}

/// Tracks bounded content fingerprints for project-relative asset URIs.
///
/// A scan is transactional: if any path is invalid, escapes the project root,
/// exceeds a byte limit, or cannot be read consistently, the previous snapshot
/// remains unchanged. Callers supply the current discovered URI set; URIs omitted
/// from that set are reported as removed. Every supplied file is content-hashed,
/// so same-size edits and coarse filesystem timestamp resolution are handled.
#[derive(Debug)]
pub struct AssetChangeTracker {
    limits: AssetChangeLimits,
    previous: BTreeMap<AssetUri, AssetFingerprint>,
}

impl AssetChangeTracker {
    /// Creates a tracker with explicit per-file and aggregate read limits.
    pub fn new(limits: AssetChangeLimits) -> Result<Self, AssetChangeTrackerError> {
        if limits.max_file_bytes == 0
            || limits.max_total_bytes == 0
            || limits.max_file_bytes > limits.max_total_bytes
        {
            return Err(AssetChangeTrackerError::InvalidLimits);
        }
        Ok(Self {
            limits,
            previous: BTreeMap::new(),
        })
    }

    /// Returns the number of URIs in the last successful snapshot.
    #[must_use]
    pub fn len(&self) -> usize {
        self.previous.len()
    }

    /// Returns whether the last successful snapshot is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.previous.is_empty()
    }

    /// Scans the supplied URI set and commits it only after every file is validated.
    pub fn scan<I>(
        &mut self,
        project_root: &Path,
        assets: I,
    ) -> Result<Vec<AssetChange>, AssetChangeTrackerError>
    where
        I: IntoIterator<Item = AssetUri>,
    {
        let root = project_root
            .canonicalize()
            .map_err(AssetChangeTrackerError::ProjectRoot)?;
        if !root.is_dir() {
            return Err(AssetChangeTrackerError::ProjectRootNotDirectory);
        }

        let mut uris = BTreeSet::new();
        for uri in assets {
            if !uris.insert(uri.clone()) {
                return Err(AssetChangeTrackerError::DuplicateUri(uri));
            }
        }

        let mut next = BTreeMap::new();
        let mut total_bytes = 0_u64;
        for uri in uris {
            let mut path = root.clone();
            for component in uri.as_str().split('/') {
                path.push(component);
                let component_metadata = fs::symlink_metadata(&path).map_err(|source| {
                    AssetChangeTrackerError::ReadSource {
                        uri: uri.clone(),
                        source,
                    }
                })?;
                if component_metadata.file_type().is_symlink() {
                    return Err(AssetChangeTrackerError::SymbolicLink(uri));
                }
            }
            let link_metadata = fs::symlink_metadata(&path).map_err(|source| {
                AssetChangeTrackerError::ReadSource {
                    uri: uri.clone(),
                    source,
                }
            })?;
            if !link_metadata.is_file() {
                return Err(AssetChangeTrackerError::NotRegularFile(uri));
            }
            let canonical =
                path.canonicalize()
                    .map_err(|source| AssetChangeTrackerError::ReadSource {
                        uri: uri.clone(),
                        source,
                    })?;
            if !canonical.starts_with(&root) {
                return Err(AssetChangeTrackerError::OutsideProject(uri));
            }
            let declared_len = link_metadata.len();
            if declared_len > self.limits.max_file_bytes {
                return Err(AssetChangeTrackerError::FileTooLarge {
                    uri,
                    actual: declared_len,
                    limit: self.limits.max_file_bytes,
                });
            }
            total_bytes = total_bytes
                .checked_add(declared_len)
                .ok_or(AssetChangeTrackerError::AggregateTooLarge)?;
            if total_bytes > self.limits.max_total_bytes {
                return Err(AssetChangeTrackerError::AggregateTooLarge);
            }

            let mut file =
                File::open(&canonical).map_err(|source| AssetChangeTrackerError::ReadSource {
                    uri: uri.clone(),
                    source,
                })?;
            let read_limit = self.limits.max_file_bytes.saturating_add(1);
            let capacity = usize::try_from(declared_len).unwrap_or(0);
            let mut bytes = Vec::with_capacity(capacity);
            file.by_ref()
                .take(read_limit)
                .read_to_end(&mut bytes)
                .map_err(|source| AssetChangeTrackerError::ReadSource {
                    uri: uri.clone(),
                    source,
                })?;
            if bytes.len() as u64 > self.limits.max_file_bytes {
                return Err(AssetChangeTrackerError::FileTooLarge {
                    uri,
                    actual: bytes.len() as u64,
                    limit: self.limits.max_file_bytes,
                });
            }
            let after = file
                .metadata()
                .map_err(|source| AssetChangeTrackerError::ReadSource {
                    uri: uri.clone(),
                    source,
                })?;
            if bytes.len() as u64 != declared_len
                || after.len() != declared_len
                || after.modified().ok() != link_metadata.modified().ok()
            {
                return Err(AssetChangeTrackerError::SourceChangedDuringRead(uri));
            }
            next.insert(
                uri,
                AssetFingerprint {
                    byte_len: declared_len,
                    content_hash: fnv1a64(&bytes),
                },
            );
        }

        let mut changes = Vec::new();
        for (uri, current) in &next {
            match self.previous.get(uri).copied() {
                None => changes.push(AssetChange {
                    uri: uri.clone(),
                    kind: AssetChangeKind::Added,
                    previous: None,
                    current: Some(*current),
                }),
                Some(previous) if previous != *current => changes.push(AssetChange {
                    uri: uri.clone(),
                    kind: AssetChangeKind::Modified,
                    previous: Some(previous),
                    current: Some(*current),
                }),
                Some(_) => {}
            }
        }
        for (uri, previous) in &self.previous {
            if !next.contains_key(uri) {
                changes.push(AssetChange {
                    uri: uri.clone(),
                    kind: AssetChangeKind::Removed,
                    previous: Some(*previous),
                    current: None,
                });
            }
        }
        changes.sort_by(|left, right| left.uri.cmp(&right.uri));
        self.previous = next;
        Ok(changes)
    }
}

fn fnv1a64(bytes: &[u8]) -> u64 {
    bytes.iter().fold(0xcbf2_9ce4_8422_2325_u64, |hash, byte| {
        (hash ^ u64::from(*byte)).wrapping_mul(0x0000_0100_0000_01b3)
    })
}

/// Source scanning failures. A failed scan never changes the prior snapshot.
#[derive(Debug, thiserror::Error)]
pub enum AssetChangeTrackerError {
    /// Read limits are zero or the per-file limit exceeds the aggregate limit.
    #[error("asset change tracker limits are invalid")]
    InvalidLimits,
    /// Project root could not be resolved.
    #[error("could not resolve project root: {0}")]
    ProjectRoot(#[source] io::Error),
    /// Project root is not a directory.
    #[error("asset change tracker project root is not a directory")]
    ProjectRootNotDirectory,
    /// A URI was supplied more than once.
    #[error("asset URI was supplied more than once: {0}")]
    DuplicateUri(AssetUri),
    /// A source URI resolves to a symbolic link.
    #[error("asset source is a symbolic link: {0}")]
    SymbolicLink(AssetUri),
    /// A source URI does not resolve to a regular file.
    #[error("asset source is not a regular file: {0}")]
    NotRegularFile(AssetUri),
    /// A source path resolves outside the project root.
    #[error("asset source resolves outside the project root: {0}")]
    OutsideProject(AssetUri),
    /// A source file exceeds its configured read limit.
    #[error("asset source {uri} is {actual} bytes; limit is {limit}")]
    FileTooLarge {
        uri: AssetUri,
        actual: u64,
        limit: u64,
    },
    /// The aggregate scan byte limit was exceeded.
    #[error("aggregate asset scan exceeds its configured byte limit")]
    AggregateTooLarge,
    /// A source changed while its bytes were being read.
    #[error("asset source changed during fingerprinting: {0}")]
    SourceChangedDuringRead(AssetUri),
    /// A source file could not be read.
    #[error("could not read asset source {uri}: {source}")]
    ReadSource {
        uri: AssetUri,
        #[source]
        source: io::Error,
    },
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };

    static NEXT_ROOT: AtomicU64 = AtomicU64::new(0);

    struct TestRoot(PathBuf);
    impl TestRoot {
        fn new() -> Self {
            let id = NEXT_ROOT.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("z-ideal-asset-change-{}-{id}", std::process::id()));
            fs::create_dir_all(&path).expect("create test root");
            Self(path)
        }
    }
    impl Drop for TestRoot {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn uri(value: &str) -> AssetUri {
        AssetUri::new(value).expect("valid URI")
    }

    #[test]
    fn reports_added_modified_and_removed_files_deterministically() {
        let root = TestRoot::new();
        fs::write(root.0.join("a.glb"), b"first").expect("write source");
        fs::write(root.0.join("b.glb"), b"stable").expect("write source");
        let mut tracker = AssetChangeTracker::new(AssetChangeLimits::default()).expect("tracker");

        let first = tracker
            .scan(&root.0, [uri("b.glb"), uri("a.glb")])
            .expect("initial scan");
        assert_eq!(first.len(), 2);
        assert_eq!(first[0].uri, uri("a.glb"));
        assert!(
            first
                .iter()
                .all(|change| change.kind == AssetChangeKind::Added)
        );

        fs::write(root.0.join("a.glb"), b"other").expect("modify same-size source");
        let next = tracker.scan(&root.0, [uri("a.glb")]).expect("second scan");
        assert_eq!(next.len(), 2);
        assert_eq!(next[0].kind, AssetChangeKind::Modified);
        assert_eq!(next[1].kind, AssetChangeKind::Removed);
        assert_eq!(next[1].uri, uri("b.glb"));

        assert!(
            tracker
                .scan(&root.0, [uri("a.glb")])
                .expect("unchanged scan")
                .is_empty()
        );
    }

    #[test]
    fn failed_scan_does_not_commit_partial_snapshot() {
        let root = TestRoot::new();
        fs::write(root.0.join("present.glb"), b"valid").expect("write source");
        let mut tracker = AssetChangeTracker::new(AssetChangeLimits::default()).expect("tracker");
        tracker
            .scan(&root.0, [uri("present.glb")])
            .expect("initial scan");

        let error = tracker.scan(&root.0, [uri("present.glb"), uri("missing.glb")]);
        assert!(matches!(
            error,
            Err(AssetChangeTrackerError::ReadSource { .. })
        ));
        assert_eq!(tracker.len(), 1);
        assert!(
            tracker
                .scan(&root.0, [uri("present.glb")])
                .expect("retry")
                .is_empty()
        );
    }

    #[test]
    fn rejects_duplicate_uris_and_files_over_limits() {
        let root = TestRoot::new();
        fs::write(root.0.join("large.glb"), b"12345").expect("write source");
        let limits = AssetChangeLimits {
            max_file_bytes: 4,
            max_total_bytes: 8,
        };
        let mut tracker = AssetChangeTracker::new(limits).expect("tracker");
        assert!(matches!(
            tracker.scan(&root.0, [uri("large.glb"), uri("large.glb")]),
            Err(AssetChangeTrackerError::DuplicateUri(_))
        ));
        assert!(matches!(
            tracker.scan(&root.0, [uri("large.glb")]),
            Err(AssetChangeTrackerError::FileTooLarge { .. })
        ));
        assert!(tracker.is_empty());
    }

    #[test]
    fn aggregate_limit_rejects_scan_without_committing() {
        let root = TestRoot::new();
        fs::write(root.0.join("a.glb"), b"123").expect("write source");
        fs::write(root.0.join("b.glb"), b"456").expect("write source");
        let limits = AssetChangeLimits {
            max_file_bytes: 4,
            max_total_bytes: 5,
        };
        let mut tracker = AssetChangeTracker::new(limits).expect("tracker");
        assert!(matches!(
            tracker.scan(&root.0, [uri("a.glb"), uri("b.glb")]),
            Err(AssetChangeTrackerError::AggregateTooLarge)
        ));
        assert!(tracker.is_empty());
    }

    #[test]
    fn rejects_symbolic_link_sources() {
        #[cfg(unix)]
        {
            let root = TestRoot::new();
            let outside = TestRoot::new();
            fs::write(outside.0.join("outside.glb"), b"external").expect("write source");
            std::os::unix::fs::symlink(outside.0.join("outside.glb"), root.0.join("link.glb"))
                .expect("create symbolic link");
            let mut tracker =
                AssetChangeTracker::new(AssetChangeLimits::default()).expect("tracker");
            assert!(matches!(
                tracker.scan(&root.0, [uri("link.glb")]),
                Err(AssetChangeTrackerError::SymbolicLink(_))
            ));
        }
    }
}
