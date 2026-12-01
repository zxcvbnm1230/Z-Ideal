# Phase 5 — Editor asset change polling

The editor now initializes an AssetChangeTracker snapshot from the supported
project files discovered under assets/. While the editor is running, it
rescans every two seconds and fingerprints source contents using the bounded
per-file and aggregate budgets from z-ideal-assets.

The Assets panel reports added, modified, and removed project-relative paths.
Same-size edits are detected because the tracker hashes file contents rather
than relying on timestamps. A failed scan does not commit a partial snapshot.
The editor's existing asset browser continues to reject symbolic links and
limits traversal depth and entry count; the tracker independently rejects
symbolic links, non-regular files, out-of-root paths, and read-budget overruns.

This milestone deliberately does not hot-reload imported glTF data. Existing
scene entities retain their imported mesh/material indices and source URI, so
replacing a cached CPU import without a transactional entity reconciliation
could leave stale mesh indices or partially updated scene state. The UI
explicitly tells the user that detected changes have not reloaded imported
instances. Removed source assets are reported but are not silently deleted from
the scene or asset cache.

The scan runs synchronously on the editor thread every two seconds. Content
hashing is bounded to 64 MiB per file and 512 MiB total per scan by default;
large projects may therefore incur noticeable editor work at each scan and
require a future background worker or filesystem notification backend. The
tracker's FNV-1a fingerprint is for change detection, not cryptographic
integrity. Standard filesystem path checks do not eliminate races against a
hostile concurrent filesystem writer; project directories are treated as
trusted during scans.

## Validation

- cargo fmt --all -- --check — passed.
- cargo test -p z-ideal-editor-app --all-features — 27 passed, 0 failed.
- The editor regression verifies same-size content modification and removal
detection through the periodic polling path.
