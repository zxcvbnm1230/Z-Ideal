# Phase 7 — Export and release hardening

**Status: in progress.** Phase 6 was accepted after the user confirmed that an
imported glTF model is visible in the editor viewport on 2026-12-02. Work is
being carried on `dev/phase-7-export-release`; the pre-existing Phase 6 working
tree changes are intentionally preserved.

## Goals and exit gate

- Deterministic asset cooking and one versioned runtime package manifest.
- An editor-free runtime package that contains only runtime-required files.
- A clean-room launch test that does not depend on the editor, source tree, or
  developer machine state.
- Performance profiling and actionable crash diagnostics.
- Dependency/license review and release documentation.
- Reproducible release artifacts and clean-environment launch tests on Windows,
  macOS, and Ubuntu 24.04+.

## Existing implementation audit

The runtime executable is already a separate workspace app (`apps/runtime`)
and depends on `z-ideal-runtime`, not `z-ideal-editor`. It accepts a versioned
scene with `--scene` and a verified Lua package with `--scripts`. It resolves
glTF scene references relative to the scene's project root, rejects canonical
path escapes, bounds import sizes, and renders through the packaged PBR path.

The asset crate already has deterministic, bounded glTF import, a versioned
asset catalog, transactional Lua script cooking, and transactional audio
package cooking. Script and audio packages each have their own manifests and
source fingerprints. The unified game manifest (schema version 2, including target OS and CPU architecture), transactional package builder,
and `z-ideal-export` command-line front end are now implemented. The export
command requires an explicit target runtime executable and already-cooked
optional Lua/audio packages. Runtime scene assets resolve relative to the
packaged entry scene, and package audio is mounted by the runtime startup path.

The existing FNV-1a fingerprints are for deterministic change/tamper detection
only and are not cryptographic package authentication. Release packaging must
not describe them as signatures.

## Work sequence

1. **Export contract:** define a strict, versioned game manifest with a project
   entry scene, runtime-required asset inventory, optional script/audio package
   references, platform/runtime metadata, and deterministic file fingerprints.
   Reject unknown schema versions, duplicate or unsafe paths, missing files,
   symlinks, and mismatched content.
2. **Cooking and assembly:** build a deterministic staging directory, copy/cook
   scene dependencies and supported assets, verify the complete staged package,
   then publish to a new destination without overwriting an existing export.
3. **Runtime integration — initial slice implemented:** `--package` validates
   the complete manifest inventory before window creation and resolves the
   entry scene plus optional Lua and audio packages. The `z-ideal-export`
   command assembles the directory using a supplied target runtime executable.
   The existing `--scene`/`--scripts` development workflow is preserved.
4. **Clean-room tests:** run the exported executable from a relocated package
   with the source project and editor unavailable; cover malformed manifests,
   missing files, modified files, traversal, and symlink escapes.
5. **Release hardening — initial slice implemented:** runtime startup records
   version/OS/architecture/profile and panic diagnostics preserve both tracing
   context and the default panic report. The opt-in `--profile-frames` mode
   reports bounded 300-frame host timing distributions for frame interval,
   simulation, render submission/presentation, and total frame work, plus
   graphics-queue GPU timestamp distributions when supported. Host measurements
   may include presentation waits; GPU timestamps measure recorded GPU commands
   and exclude display scan-out. Cargo-deny policy runs in CI. Representative
   performance baselines, final native Vulkan/GUI dependency review, and
   platform GUI launch validation remain release gates. Every release-matrix
   target now compares its release baseline with a full `cargo clean` rebuild
   before packaging.

## Implemented: game-package manifest contract

`z-ideal-assets` now exposes `GamePackageManifest` and `GamePackageFile` as a
renderer/editor-independent package contract. Version 2 records the target OS and architecture, game name,
entry scene, optional cooked Lua/audio package directory references, and a
lexicographically sorted inventory of package-relative files with exact byte
lengths and FNV-1a 64-bit change-detection fingerprints. `build` scans an
already assembled package tree deterministically, excludes the root manifest,
rejects symbolic links and unsupported filesystem entries, and applies file
count, nesting, per-file, and aggregate byte limits. `write` verifies the
inventory and creates a new manifest without overwriting an existing one.
`load` validates the strict JSON schema and verifies every inventoried file.
Unsafe/non-normalized paths, unknown fields/versions, duplicate or unsorted
paths, absent entry-scene inventory entries, symlinks, missing files, size
mismatches, and content-fingerprint mismatches are explicit errors.

The fingerprint remains non-cryptographic and is not package authentication.
The package root must remain stable while it is scanned or verified; standard
portable path APIs do not eliminate all TOCTOU races against a hostile
concurrent filesystem writer. The runtime now accepts `--package`, validates
the manifest and every inventoried file before window creation, then resolves
the entry scene and optional cooked Lua/audio packages beneath the canonical
package root. The optional audio package is verified, decoded, and mounted
through an explicitly initialized default audio device before window creation.
The `z-ideal-export` command now uses GamePackageBuilder to assemble scene/glTF
dependencies, copy the target runtime executable, optionally include cooked
Lua/audio packages, verify the manifest, and publish a transactional export
directory without overwriting existing output.

## Current implementation sequence

1. **Manifest contract — implemented and workspace-tested.**
2. **Dependency discovery — initial slice implemented:** the asset crate can
   parse a versioned scene document, collect distinct `source_uri` glTF
   references, import each glTF with the existing bounded importer, and return
   its normalized external buffer/image dependency closure in sorted order.
   Project-root escapes, missing files, symlinks, and malformed glTF are
   rejected. GamePackageBuilder stages scene dependencies, optional cooked
   script/audio packages, and an explicitly supplied target runtime executable,
   verifies the unified manifest, and publishes without overwriting an existing
   destination. `apps/export` exposes this as `z-ideal-export`.
3. **Runtime integration — initial slice implemented:** `--package` verifies
   the full manifest inventory before window creation and resolves the entry
   scene plus optional Lua/audio packages. The optional cooked audio package is
   verified and mounted before window creation; preserve `--scene`/`--scripts`
   and `--audio` as the development launch workflow.
4. **Clean-room tests — Linux launch and PBR scene verified:** relocate an
   exported package, hide the source project, import its glTF dependency, and
   render its PBR draw; manifest tampering, missing files, traversal, and
   symlink rejection are covered by package tests. The positive launch smoke
   test runs in Vulkan CI on Linux. Windows/macOS launch validation remains open.
5. **Release hardening — initial slice implemented:** startup build metadata,
   panic diagnostics, opt-in host/GPU timestamp frame distributions, cargo-deny
   policy, and cross-platform CI are in place. Every release-matrix target now
   compares its release baseline with a full `cargo clean` dependency rebuild
   before packaging. Representative performance baselines, final native
   Vulkan/GUI dependency review, Windows/macOS GUI launch, and legal review of
   the declared dual-license distribution remain open.

Cross-platform release executable builds now run on Ubuntu x86_64, Windows
x86_64, macOS arm64, and macOS x86_64 CI runners. Each matrix job creates and
verifies a deterministic ZIP distribution containing the editor, runtime,
exporter, SHA-256 inventory, portable inventory-verification utility, and a
platform-specific runtime-requirements note. These are portable executable
archives, not native installers: platform-native runtime libraries,
signing/notarization, and actual GUI/GPU launch on Windows/macOS remain release
gates.

## Target-platform package metadata

Game package manifest schema version 2 includes required `target_os` and
`target_arch` fields. Accepted OS identifiers are `linux`, `windows`, and
`macos`; accepted architecture identifiers are `x86_64` and `aarch64`. The
export CLI requires explicit target flags so a host-side exporter can assemble
a package for another supported target. The editor's export actions record the
editor host target. Runtime package resolution compares both fields against
its compiled target and fails before window or Vulkan initialization on a
mismatch. Version 1 manifests are intentionally rejected; re-export projects
to create version 2 packages. The target labels are declarations supplied by
the exporter, not binary-format inspection or cryptographic proof that the
copied executable matches the declared target.

## Validation log

- Phase 6 acceptance: user confirmed the loaded glTF model is visible in the
  viewport on 2026-12-02.
- Phase 7 branch created: `dev/phase-7-export-release`.
- Baseline command `cargo test -p z-ideal-assets -p z-ideal-runtime -p
  z-ideal-runtime-app --all-features`: passed. Asset tests: 41 unit and 21
  glTF integration tests; runtime: 206 passed and 2 ignored; runtime app: 10
  passed. Vulkan integration targets remain explicitly ignored unless run on a
  host with the required Vulkan ICD and Khronos validation layer.
- `cargo tree -p z-ideal-runtime-app --depth 1` confirms the packaged runtime
  app has no direct dependency on `z-ideal-editor`.
- `git diff --check`: passed.
- Implemented `GamePackageManifest`/`GamePackageFile` in `z-ideal-assets`,
  including deterministic directory inventory generation, create-new manifest
  writing, strict versioned JSON validation, bounded file verification, and
  symlink/path/fingerprint checks.
- Focused asset validation after implementation: `cargo test -p
  z-ideal-assets --all-features` passed (46 unit tests, 21 glTF integration
  tests, 0 failures).
- `cargo fmt --all -- --check`, `cargo clippy -p z-ideal-assets
  --all-targets --all-features -- -D warnings`, and `git diff --check` passed.
- Full `cargo test --workspace --all-features` passed. Hardware-gated Vulkan
  and native audio tests remain ignored by their explicit environment guards.
- Full `cargo clippy --workspace --all-targets --all-features -- -D warnings`
  passed.
- Runtime `--package` integration added. It validates the complete manifest
  before window creation and resolves the entry scene plus optional Lua package.
  Runtime app tests: 13 passed; runtime-app Clippy with warnings denied passed.
- Runtime audio-package mounting integrated: `--package` resolves the optional
  cooked audio package and verifies/decodes its inventory before mounting it
  through an explicitly opened default audio device. `--audio` exposes the same
  cooked-package mount for development launches. Missing devices and invalid
  audio packages fail clearly rather than silently disabling audio.
- Added `collect_scene_asset_dependencies` to `z-ideal-assets`. It discovers
  scene `source_uri` glTF references and each imported document's external
  buffer/image dependencies, validating project containment and returning a
  deterministic sorted unique path list. Asset tests: 48 unit and 21 glTF
  integration tests passed; the new discovery tests cover stable closure and
  traversal rejection.
- Full `cargo test --workspace --all-features`, full workspace Clippy with
  warnings denied, formatting, and `git diff --check` passed. Vulkan/native
  audio tests requiring unavailable hardware remain explicitly ignored.
- GamePackageBuilder implemented with transactional staging, scene/glTF dependency copying, optional cooked Lua/audio package inclusion, executable staging, manifest verification, and no-overwrite publication. Unit tests cover successful assembly, manifest verification, destination preservation, and staging rollback.
- Export CLI is implemented in `apps/export` as `z-ideal-export`; the editor executable exposes the same builder through `export`; the graphical editor now has an export panel and an end-to-end UI export test. A relocated Linux runtime launch was confirmed through Vulkan first-frame presentation with the source project renamed out of reach. Startup build metadata/panic diagnostics and a cargo-deny CI policy are implemented.

## Command-line export

Build the exporter with `cargo build -p z-ideal-export --release`. Invoke it with:

```sh
z-ideal-export \
  --name "My Game" \
  --project ./my-project \
  --scene scenes/main.zscene \
  --runtime ./target/release/z-ideal-runtime-app \
  --target-os linux \
  --target-arch x86_64 \
  --output ./release/my-game \
  [--scripts ./cooked/scripts] \
  [--audio ./cooked/audio]
```

The output directory must not already exist. `--target-os` must be `linux`, `windows`, or `macos`; `--target-arch` must be `x86_64` or `aarch64`. These values must describe the supplied runtime executable. Optional script/audio directories
must be valid cooked packages. The runtime executable is copied to
`bin/<original-filename>` with source permissions preserved. Start it from the
package root using `./bin/<runtime-filename> --package .` on Unix-like systems.
A successful export is followed by the Linux clean-room smoke test described
below; a package build alone is not evidence of a successful launch.


## Editor command-line export integration

The existing `z-ideal-editor-app` executable now accepts an `export` command
with the same required project, scene, runtime executable, and destination
inputs as `z-ideal-export`, plus optional cooked Lua/audio package directories.
Both front ends call the same `GamePackageBuilder`; this avoids a second export
implementation and makes the workflow available alongside the editor's existing
script/audio cooking commands. The graphical editor also exposes a synchronous export panel for the saved entry scene.

Example:

```sh
z-ideal-editor-app export \
  --name "My Game" \
  --project ./my-project \
  --scene scenes/main.zscene \
  --runtime ./target/release/z-ideal-runtime-app \
  --output ./release/my-game
```


## Editor export and clean-room launch validation

The graphical editor now includes an **Export standalone game** panel. It
accepts a game name, target runtime executable, output directory, and optional
already-cooked Lua/audio package directories. It requires a saved in-project
entry scene and uses the same `GamePackageBuilder` as the command-line tools.
Relative paths resolve from the project root. Export is synchronous in this
initial UI slice, so very large packages may temporarily block editor input.

The builder permits release output directories and the target runtime binary
inside the project tree (for example `build/releases/game` and
`target/release/z-ideal-runtime-app`); it still rejects output nested inside an
optional cooked package input and rejects overlapping package input trees.
Only the entry scene, its discovered glTF dependency closure, cooked optional
packages, and the runtime executable are copied—not the entire project tree.

A repeatable `scripts/phase7-clean-room-smoke.sh` smoke test now runs in the
Vulkan CI workflow after the headless Wayland compositor is started. It builds
and relocates a package containing a camera, a glTF mesh instance, and the
tracked sample glTF fixture; removes access to the source tree; then requires
the runtime to verify the package, import the glTF, record the PBR scene draw,
and present a Vulkan frame. It also mutates a copy of the manifest to a
different target and asserts that the runtime rejects it before creating a
window. Local Linux debug and release runs passed both positive and negative
checks on 2026-12-02. Logs confirmed manifest verification, scene loading,
glTF import, mesh upload,
window creation, Vulkan renderer initialization on an NVIDIA GeForce 940MX,
and a PBR draw and first presented frame. The process is intentionally
terminated after twenty seconds, allowing the profiling smoke to collect GPU
timestamp windows; this verifies clean-room startup, rendering, and profiling
but is not a long-duration stability test.

The runtime now logs version, OS, architecture, and build profile at startup.
Trace-level frame instrumentation records host-side elapsed time for the frame
interval, simulation, render submission/presentation, and total frame work. The
opt-in `--profile-frames` mode summarizes these measurements every 300 frames
and on event-loop exit. When the selected graphics queue supports timestamps,
the window renderer also writes top-of-pipe and bottom-of-pipe timestamp queries
around the frame command buffer and resolves them after the submission fence.
The profile reports GPU command elapsed p50/p95/maximum/mean separately from
host time. Its frame clock starts after window and renderer initialization,
excluding startup time from the first frame interval. Host presentation waits
may be included; GPU timestamps do not measure display scan-out or CPU work.
A panic hook records panic location and payload through tracing while
preserving the platform's default panic output.


## Dependency and license policy

The repository now has a `deny.toml` policy and a dedicated CI audit job using
`cargo-deny`. The local `cargo deny check` completed with advisories, bans,
licenses, and sources all passing; existing duplicate transitive crate versions
were reported as warnings for review. The policy denies yanked crates, unknown
registries/git sources, and licenses outside the explicit permissive/font
allow-list. Workspace-local path dependencies are permitted without semver
constraints; duplicate crate versions remain warnings for review rather than
an automatic failure. The audit must pass in CI before a release is tagged; local
workspace tests and Clippy do not replace the advisory database check.

`cargo-deny` audits third-party dependency metadata; it does not supply the
project's own license texts. The workspace declares `MIT OR Apache-2.0`, but
this repository currently tracks neither `LICENSE-MIT` nor `LICENSE-APACHE`.
Before distribution, the project owner must confirm the intended dual-license
and copyright-holder notice so the canonical license texts and notices can be
added without inventing rights-holder information.


## Cross-platform release build artifacts

The CI release-build matrix compiles the editor, runtime, and exporter in
`--release --locked` mode on Ubuntu 24.04 x86_64, Windows x86_64, macOS arm64,
and macOS x86_64. Artifacts are retained for 14 days for review. The matrix
proves compilation on those hosts; it does not yet certify runtime GPU drivers,
OS-specific dynamic library packaging, code signing, macOS notarization, or
installer quality.

Each matrix job now writes `release-manifest.json` into its isolated release
staging directory after the baseline and clean rebuild comparison. The
deterministic JSON inventory records the platform label, exact executable
filenames, byte lengths, and SHA-256 digests for the editor, runtime, and
exporter. It is uploaded alongside the binaries; the same script's `--verify`
mode checks the downloaded files against that inventory. The digest inventory
is not a digital signature and does not prove that independent clean builds
are byte-for-byte reproducible. The generator rejects missing, symlinked,
non-regular, or concurrently modified executable files, and verification
rejects unsafe manifest paths, malformed fields, missing files, and digest or
size mismatches. Its Python unit tests run in the cross-platform release matrix.

## Latest local validation — 2026-12-02

The following checks were run on the local CachyOS x86_64 host:

- `cargo fmt --all -- --check`: passed.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings`: passed.
- `cargo test --workspace --all-features`: passed. Hardware-gated Vulkan tests and the native audio-device smoke test remain explicitly ignored by the workspace suite.
- `cargo doc --workspace --all-features --no-deps`: passed.
- `cargo deny check`: advisories, bans, licenses, and sources passed. Duplicate transitive crate versions remain warnings and require dependency review.
- `cargo build --locked --release -p z-ideal-editor-app -p z-ideal-runtime-app -p z-ideal-export`: passed.
- `scripts/phase7-clean-room-smoke.sh target/debug/z-ideal-export target/debug/z-ideal-runtime-app`: passed; the relocated package verified, imported the sample glTF, rendered one PBR draw, and presented a Vulkan frame with the source project unavailable.
- `scripts/phase7-clean-room-smoke.sh target/release/z-ideal-export target/release/z-ideal-runtime-app`: passed with the same clean-room assertions using optimized release executables.
- `python3 -m unittest discover -s scripts -p 'test_phase7_release_manifest.py' -v`: 5 passed. Generation, verification, deterministic ordering, malformed manifests, missing files, and modified files are covered.
- `python3 scripts/phase7_release_manifest.py --verify --binary-dir target/release --manifest target/release/release-manifest.json`: passed for all three Linux release executables.
- `git diff --check`: passed.

A local `ldd` inspection of the Linux release runtime showed dependencies on the
system C/C++ runtime libraries (`libc`, `libm`, `libstdc++`, `libgcc_s`) and
the ELF loader. Vulkan is loaded dynamically, so it does not appear as a
`DT_NEEDED` entry; a Vulkan loader and compatible driver remain runtime
requirements. This is a host-specific inventory, not a substitute for clean
Ubuntu, Windows, and macOS package validation.

The Linux release smoke test was run on an NVIDIA GeForce 940MX. It verifies
startup and first-frame presentation only; it is not a sustained stability,
performance benchmark, or platform-wide certification.

## Target metadata follow-up validation — 2026-12-02

- Manifest schema version 2 now requires canonical `target_os` and
  `target_arch` fields. Invalid identifiers are rejected by the asset package
  validator; version 1 packages are rejected rather than silently assumed to
  match the current host.
- `z-ideal-export` requires `--target-os` and `--target-arch`. Editor exports
  record the editor host target. Runtime package resolution rejects target
  mismatches before creating a window or Vulkan device.
- `cargo test -p z-ideal-assets -p z-ideal-runtime-app -p z-ideal-export
  --all-features`: passed (50 asset unit tests, 21 glTF integration tests, 2
  exporter tests, and 14 runtime-app tests).
- `scripts/phase7-clean-room-smoke.sh target/debug/z-ideal-export
  target/debug/z-ideal-runtime-app`: passed with a relocated schema-version-2
  package and first Vulkan PBR frame.
- `cargo fmt --all -- --check`, `cargo clippy --workspace --all-targets
  --all-features -- -D warnings`, `cargo test --workspace --all-features`,
  `cargo doc --workspace --all-features --no-deps`, `cargo deny check`, the
  five release-manifest Python tests, and `git diff --check`: passed. Hardware-
  gated Vulkan integration and native audio-device tests remain explicitly
  ignored unless run on a suitable device. `cargo deny` reports duplicate
  transitive crate versions as warnings; advisories, bans, licenses, and
  sources pass.

- `cargo build --locked --release -p z-ideal-editor-app -p z-ideal-runtime-app
  -p z-ideal-export`: passed after schema version 2 changes.
- Release `scripts/phase7-clean-room-smoke.sh` passed both the positive relocated
  PBR first-frame launch and the negative target-mismatch-before-window check.
  The debug smoke test passed the same positive and negative cases.
- Release manifest generation and verification passed for all three Linux
  executables; the five Python manifest tests passed again.


## Deterministic release archives

The phase7_package_release.py script creates one ZIP per supported CI target:
linux-x86_64, windows-x86_64, macos-arm64, and macos-x86_64. The archive
uses a stable package root, sorted entries, fixed ZIP timestamps, and regular
file permissions. It contains the three release executables, the verified
release-manifest.json, the standalone phase7_release_manifest.py verifier,
and RELEASE-README.txt describing runtime prerequisites and the limits of the
unsigned SHA-256 inventory. Archive creation refuses an existing destination.
The verification mode checks the manifest, exact archive entry set, path types,
and byte-for-byte contents against the validated source files.

The CI release matrix runs all Python release-tool tests, creates and verifies
the archive before upload. These archives improve distribution consistency but
do not bundle the Vulkan loader,
GPU drivers, OS libraries, or vendor components; do not imply that the archive
is a self-contained installer. The archive itself is not signed. Windows/macOS
clean-room launch, native dependency closure, signing, and notarization remain
open.

Local Linux validation on 2026-12-02:
- python3 -m unittest discover -s scripts -p test_phase7_package_release.py -v: 4 passed.
- python3 scripts/phase7_package_release.py --binary-dir target/release --manifest target/release/release-manifest.json --target linux-x86_64 --output target/release/z-ideal-linux-x86_64.zip: passed.
- Matching --verify command: passed; archive contains exactly six expected files and its embedded verifier succeeds after extraction.


## Cross-platform headless package validation

The runtime accepts --validate-package <directory> as a diagnostics and CI
mode. It verifies the complete version-2 manifest inventory and target OS/CPU
architecture, reports the game name and file count, and exits without creating
a window, Vulkan device, or audio device. It cannot replace the normal --package
launch path or certify rendering/audio behavior.

scripts/phase7-cross-platform-package-smoke.py runs on the current host. It
builds a minimal scene with the tracked glTF fixture, invokes the real exporter,
relocates the resulting package, moves the source project out of reach, launches
the runtime copied inside the package in headless validation mode, and confirms
that a deliberately mismatched target is rejected. The four-platform release
matrix runs this smoke test on Ubuntu x86_64, Windows x86_64, macOS arm64, and
macOS x86_64. This checks native executable startup and package verification
on those runners, but not GUI window creation, Vulkan rendering, audio output,
or long-duration runtime stability.


Headless package-validation local result — 2026-12-02:
- cargo test -p z-ideal-runtime-app --all-features: 16 passed.
- cargo build --locked --release -p z-ideal-export -p z-ideal-runtime-app: passed.
- python3 scripts/phase7-cross-platform-package-smoke.py --binary-dir target/release: passed on Linux x86_64. The packaged release runtime validated the relocated package after the source project was moved and rejected a deliberately mismatched target.


Latest validation after headless-mode integration — 2026-12-02:
- cargo fmt --all -- --check: passed.
- cargo clippy -p z-ideal-runtime-app --all-targets --all-features -- -D warnings: passed.
- cargo test --workspace --all-features: passed; Vulkan/GPU and native audio tests remain ignored when their required hardware/device is unavailable.
- python3 -m unittest discover -s scripts -p test_*.py -v: 9 passed.
- cargo build --locked --release -p z-ideal-export -p z-ideal-runtime-app: passed.
- Linux x86_64 release headless package smoke: passed, including relocation, source-project removal, and target-mismatch rejection.
- Linux x86_64 release Vulkan clean-room smoke: passed; the packaged runtime imported the glTF fixture and presented its first PBR frame on NVIDIA GeForce 940MX.
- Linux release ZIP generation and archive verification: passed; extracted embedded verifier also passed.
- git diff --check: passed.


## Cross-platform CI follow-up — 2026-12-02

The first GitHub validation run for commit 698e5bfc exposed a portability bug in
the editor export path. The saved scene path was canonicalized while the
project root retained its original spelling. On macOS this can differ through
the /var to /private/var alias; on Windows canonical path casing can also
differ. A lexical Path::strip_prefix therefore rejected a scene that was
inside the project. Export now canonicalizes both paths, checks containment
against those canonical paths, and passes the canonical project root into the
package builder. The editor export regression test now creates a project-root
symlink alias on Unix so the path-normalization case remains covered.

Local Linux validation after the fix:
- cargo fmt --all -- --check: passed.
- cargo clippy --workspace --all-targets --all-features -- -D warnings: passed.
- cargo test --workspace --all-features: passed; the editor export regression
  test is included (58 editor tests passed, 1 Vulkan-only editor test ignored).
- The focused graphical_export_builds_verified_package_from_saved_scene test
  passed with a symlink-aliased project root.
- git diff --check: passed.

The correction was committed and pushed as 556e508
(Fix cross-platform editor export path validation). New GitHub CI, native
platform, and Vulkan validation runs were triggered by that push. The original
commit 698e5bfc run had passed Linux quality and Vulkan validation, but its
Windows and macOS test jobs failed before the fix. Windows and macOS remain
unvalidated until the new run completes successfully.


Validation rerun for commit 556e508 — 2026-12-02:
- GitHub Native platform validation: passed on Ubuntu 24.04, Windows 2025,
  and macOS 15 Intel. Windows and macOS native audio device lifecycle smoke
  tests passed as well as workspace formatting, Clippy, and tests.
- GitHub Vulkan offscreen validation: passed, including lavapipe offscreen
  readback, runtime renderer checks, Wayland presentation, and relocated
  packaged-runtime clean-room launch.
- GitHub CI quality: Ubuntu 24.04 and macOS quality jobs passed; the Windows
  quality job's formatting, Clippy, tests, and documentation steps also passed.
- GitHub dependency/license policy job passed.
- The four-platform release executable/archive matrix was still running at the
  time of this note; archive and relocated-package results are not yet claimed.


## Native loader requirements audit — 2026-12-02

The runtime uses ash 0.38 with its dynamically loaded Vulkan entry point. Its
platform loader names are explicit in ash's implementation:
- Linux: libvulkan.so.1.
- Windows: vulkan-1.dll.
- macOS: libvulkan.dylib (normally provided by a MoltenVK-compatible Vulkan
  loader installation).

These libraries are loaded at runtime and therefore do not appear in the
static ELF NEEDED list, PE import table, or Mach-O linked-library list. The
release ZIPs do not bundle them. A compatible Vulkan 1.3 driver/ICD is also
required; installing the loader alone is insufficient.

The Linux runtime's winit 0.30 default features include X11 and Wayland, with
dynamic loading enabled for Wayland. The user environment must provide a
supported display server and its system libraries. The miniaudio-backed audio
engine uses native OS audio services; it does not bundle a system audio server
or physical device. Linux ldd inspection of the release executables found only
the standard C/C++ runtime libraries in the static dependency list, so it does
not account for these dynamically loaded backends.

The release README now names the exact Vulkan loader library expected by each
supported target. This is a documented loader prerequisite, not a complete
recursive native dependency closure or a substitute for a clean-machine launch.
The platform release matrix is still the source of truth for build/archive
verification; actual Windows/macOS GUI, Vulkan-driver and audio-device launch
checks remain distinct release gates.


Windows release-packaging follow-up — 2026-12-02:

The release executable build succeeded on Windows, but its packaging-tool test
step found two host-specific issues. First, the manifest hasher compared
lstat(path) timestamps directly with fstat(handle) timestamps; Windows can
report different timestamp precision for those two APIs. It now compares the
opened descriptor's metadata before and after hashing and separately checks
that the path still names the same regular file. Second, Windows rejects
fsync on a read-only file handle; archive publication now opens the temporary
archive read/write before flushing it. These checks remain enabled; no test
was skipped or relaxed.

Local validation after these fixes: all 10 Python release-tool tests pass,
including deterministic ZIP generation, modified-content rejection, symlink
rejection, and target-specific Vulkan-loader documentation. The Windows
release workflow for commit 556e508 predates these fixes and must be rerun.


Native dependency inspection of CI-built artifacts — 2026-12-02:
- Linux x86_64: the CI-built editor and runtime directly need libm, libstdc++,
  libgcc_s, libc, and the ELF dynamic loader. The exporter directly needs
  libgcc_s, libc, and the ELF dynamic loader. No unresolved ldd entries were
  reported. The release manifest, ZIP, and relocated headless package smoke
  all passed on this target.
- macOS arm64: llvm-objdump reports only Apple system libraries and frameworks
  (AppKit, QuartzCore, Foundation, ApplicationServices, CoreGraphics,
  CoreVideo, Carbon, CoreFoundation, ColorSync, CoreServices, libSystem,
  libc++, libobjc, and libiconv) for the editor/runtime; the exporter links
  only libSystem. No third-party linked dylib was found. The release manifest,
  ZIP, and relocated headless package smoke all passed on this target.
- Windows x86_64: executable compilation passed, but the packaging test step
  failed before the upload step, so no Windows binary artifact was available
  for import-table inspection in this run.

These are direct linked-dependency inventories only. They do not enumerate
libraries loaded later through dlopen/LoadLibrary. macOS Intel release
compilation was still running when this note was written.

Linux runtime dynamic-load trace — 2026-12-02:
- `LD_DEBUG=libs` was captured while the relocated runtime presented the glTF
  scene on Wayland with an NVIDIA GeForce 940MX. The runtime dynamically loaded
  `libwayland-client.so.0`, `libxkbcommon.so.0`, and `libvulkan.so.1` even though
  these do not appear in the executable's ELF `DT_NEEDED` entries.
- The Vulkan loader then loaded this host's NVIDIA driver components and
  enumerated installed Intel/Mesa ICDs and layers. The trace also observed
  X11/XCB, DRM, udev, DBus/systemd, SPIR-V Tools, zlib, and zstd shared objects.
  These are host graphics/window-system dependencies and driver components;
  they are not bundled in the release ZIP, and the exact set varies by host,
  selected window backend, installed Vulkan ICDs/layers, and GPU vendor.
- This trace did not initialize runtime audio and does not establish the full
  dynamic-load closure for audio, Windows, or macOS. Those remain open review
  items; no missing direct ELF dependencies were reported by `ldd`.

Release executable compatibility baselines — 2026-12-02:
- Inspected the actual four-target CI artifacts downloaded from run 46843794795
  using `readelf`, `llvm-objdump`, and `llvm-objdump --macho --dylibs-used`.
- Linux x86_64 editor/runtime require GLIBC_2.39 and GLIBCXX_3.4.29 at maximum;
  the exporter requires no GLIBCXX symbol version newer than the C runtime.
  The release bundle therefore requires glibc 2.39 or newer and a compatible
  libstdc++ (GLIBCXX_3.4.29). This matches the Ubuntu 24.04 build baseline.
- Windows x86_64 editor/runtime import MSVCP140.dll, VCRUNTIME140.dll, and
  VCRUNTIME140_1.dll; the exporter imports VCRUNTIME140.dll. The package must
  state the Microsoft Visual C++ 2015–2022 Redistributable (x64) prerequisite.
  The api-ms-win-crt imports are provided by the supported Windows Universal
  CRT; no redistributable DLLs are currently bundled.
- macOS arm64 binaries declare a minimum OS of 11.0; macOS Intel x86_64 binaries
  declare 10.12. Their direct linked dependencies are Apple system libraries
  and frameworks only. These are executable load-command baselines, not the
  effective minimum for an installed Vulkan loader/MoltenVK, nor GUI/GPU launch
  tests on those operating-system versions.
- The generated release README now lists these inspected target-specific
  runtime baselines. They are checked by unit tests so a later package edit
  cannot silently remove the documented prerequisites.

Native audio dynamic-load inspection — commits db06239 and 8694013:
- Windows 2025 x86_64: the native default-device smoke test opened, played its
  test tone through, and shut down the default audio device successfully. A
  PowerShell process-module snapshot while the test ran observed Windows
  system modules including `MMDevApi.dll`, `dsound.dll`, `wdmaud.drv`,
  `winmm.dll`, `winmmbase.dll`, `msdmo.dll`, `ResampleDmo.DLL`, `ucrtbase.dll`,
  and the standard COM, device-enumeration, and system runtime modules. The
  observed modules were all loaded from `C:\Windows\System32` or
  `C:\Windows\SYSTEM32`; no third-party audio DLL was observed.
- macOS 15 Intel: the same native default-device lifecycle test passed with
  `DYLD_PRINT_LIBRARIES=1`. The trace included `AudioUnit`, `AVFoundation`,
  `AVFAudio`, `CoreAudioOrchestration`, `IsolatedCoreAudioClient`, and the
  `CoreAudio.component` implementation, with their transitive Apple system
  frameworks. No third-party audio library was observed.
- macOS 15 arm64: the native default-device lifecycle test also passed; the
  loader trace observed Apple's `CoreAudio.component` implementation.
- These checks exercise miniaudio's native default-device audio path on the
  hosted Windows and both Intel and Apple-silicon macOS runners. They do not
  prove every audio backend or driver on every OS version, nor capture
  dynamically loaded Vulkan/GUI dependencies of the packaged application on
  Windows/macOS.

GPU timestamp profiling validation — 2026-12-02:
- `--profile-frames` now creates a two-query Vulkan timestamp pool only when
  requested and when the selected graphics queue advertises valid timestamp
  bits. It records top-of-pipe and bottom-of-pipe markers around the frame
  command buffer, waits for the submission fence, reads 64-bit results, masks
  counter wrap using the queue's valid-bit width, and converts ticks using the
  physical device's timestamp period. Unsupported queues are reported clearly
  and retain host-only profiling.
- The clean-room smoke now runs for twenty seconds with `--profile-frames` and
  requires at least one non-empty GPU timestamp window, in addition to package,
  scene, PBR draw, and presentation checks.
- Local Linux release validation passed on an NVIDIA GeForce 940MX. Three
  300-frame windows reported GPU elapsed p50 values of 0.711, 1.631, and
  1.809 ms; the corresponding p95 values were 0.819, 1.692, and 1.935 ms.
  Host frame-interval p50 was approximately 16.7 ms. This is a timestamp-path
  smoke using the tiny one-triangle fixture, not a representative performance
  benchmark or a GPU workload baseline.


Validation rerun for commit 2a23691 — 2026-12-02:
- GitHub CI quality passed on Ubuntu 24.04, Windows, and macOS; formatting,
  workspace Clippy, workspace tests, and documentation all passed.
- Dependency/license policy passed.
- Native platform validation passed on Ubuntu 24.04, Windows 2025, and macOS
  15 Intel. Native audio crate and device-lifecycle checks passed on Windows
  and macOS Intel; those hardware-backed steps were skipped on Ubuntu.
- Vulkan validation passed: lavapipe offscreen/readback, runtime renderer
  checks, Wayland presentation, and relocated packaged-runtime clean-room
  launch.
- All four release matrix jobs passed: Linux x86_64, Windows x86_64, macOS
  arm64, and macOS x86_64. Each built the editor/runtime/exporter, passed the
  Python packaging tests, generated and verified the SHA-256 manifest, created
  and verified the ZIP archive, passed relocated headless package validation,
  and uploaded its artifacts.
- These results establish cross-platform compilation, archive integrity, and
  headless package startup. They do not establish GUI/Vulkan/audio launch on
  Windows or macOS, complete recursive native dependency closure, independent
  clean-build reproducibility across platforms, or signing/notarization.

Local frame-profiling validation — 2026-12-02:
- A relocated release package was launched with `--profile-frames` on the
  NVIDIA GeForce 940MX. It presented the glTF PBR scene and emitted three
  complete 300-frame host and GPU timestamp summaries before shutdown.
- The summaries reported frame interval, simulation, render submission/
  presentation, total frame-work, and GPU command elapsed p50/p95/maximum/mean
  values. The tiny fixture is a functional timestamp smoke, not a representative
  performance baseline.

Validation rerun for commit 3bd6b09 — 2026-12-02:
- GitHub CI, native-platform validation, and Vulkan offscreen validation all
  passed. CI passed quality checks on Ubuntu, Windows, and macOS, and built,
  packaged, and headlessly validated all four release targets.
- A controlled Linux x86_64 repeat-build comparison used rustc 1.100.0,
  `SOURCE_DATE_EPOCH` set to the commit timestamp, `CARGO_INCREMENTAL=0`,
  `TZ=UTC`, `LC_ALL=C`, and `cargo build --locked --release`. Two consecutive
  application builds using the same locked dependency outputs were byte-
  identical for all three executables:
  - Editor: `c97bc5a26f2835c61b42901ee0f9812dcbeac2a50c956551764b974aa166c09f`
  - Runtime: `e7b30c22683ad392465a16c9752668d1788eb5ab6a4b49a5fbf4a94eaf5ef66d`
  - Exporter: `471c21b4c5c692f165a16c97590e156bea8e55c671d8d69ca85b92602e2273ca`
- This validates repeated application builds on one Linux host, not independent
  clean dependency builds or cross-platform reproducibility. Those remain open
  release gates.

GPU timestamp implementation validation — 2026-12-02:
- `cargo fmt --all`, renderer/runtime Clippy with `-D warnings`, and targeted
  renderer/runtime tests passed (141 renderer tests and 19 runtime tests).
- The release clean-room smoke passed with `Z_IDEAL_VULKAN_VALIDATION=1` on the
  NVIDIA GeForce 940MX. The packaged glTF PBR frame was presented, the validation
  layer reported no messages during the first PBR frame, and three 300-frame
  windows returned nonzero GPU timestamp samples. The smoke also verified that
  a mismatched package target is rejected before window creation.
- The updated smoke now requires GPU timestamp samples and passed in GitHub
  Vulkan validation run 46852285170 on Mesa llvmpipe (LLVM 20.1.2). Two full
  300-frame windows were captured; the second reported GPU elapsed p50 1.492 ms
  and p95 1.565 ms. This confirms the query path on lavapipe as well as NVIDIA,
  but remains a simple-scene smoke rather than a representative workload.
