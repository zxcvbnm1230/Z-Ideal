# Phase 6 — Audio and editor

**Status:** in progress.

Phase 6 covers miniaudio device/resource lifecycle, spatial audio components,
and the editor hierarchy, inspector, viewport, gizmos, asset browser, and play
mode. The exit gate remains editor authoring workflow integration tests and
stable play/stop state restoration.

## Initial implementation

### Audio core

- The audio crate now uses maudio 0.1.16, a pinned low-level Rust wrapper
  around miniaudio, and opens the default playback device only when AudioEngine::open_default is called.
- AudioEngine owns the native device and software mixer. Explicit shutdown
  stops the device before clearing mixer voices; dropping the engine releases
  the device through maudio's RAII lifecycle.
- AudioClip owns immutable interleaved f32 PCM, with validated mono/stereo
  channel counts, sample-rate bounds, complete frames, finite samples, and a
  64 MiB sample-data cap. The maudio memory decoder converts supported
  encoded inputs to 48 kHz stereo f32, with a 64 MiB encoded-input cap and the
  same decoded-sample cap.
- AudioClipCache shares decoded clips by validated AssetUri. Cache eviction is
  explicit and outstanding Arc handles keep clips alive for active voices;
  loading changed source bytes requires removing the old entry first.
- RuntimeAudioSystem owns an audio engine, decoded clip cache, and entity-to-
  voice mapping. RuntimeSimulation can install an explicitly initialized
  engine, load encoded clips, and automatically synchronize emitters after
  script/physics updates. Unchanged emitter settings retain their voice;
  changed settings restart it; removed emitters stop it. Per-emitter failures
  are returned as frame audio diagnostics.
- The Null backend is an explicit public option for headless execution and
  deterministic runtime integration tests; it exercises the callback/mixer
  without producing audible output.
- AudioVoiceId identifies voices within one engine. Playback supports linear
  gain, bounded pitch, looping, mono-to-stereo duplication, sample-rate
  conversion, a 256-voice limit, voice removal, summation, and output clamping.
- The callback never blocks on the mixer mutex. Contention or poison produces
  silence for that callback buffer.
- Null-backend tests cover device startup/shutdown without physical hardware.

The current audio dependency is maudio 0.1.16, a Rust wrapper around
miniaudio. Its pre-generated binding table covers x86_64 Linux and Windows,
Intel macOS, and Apple Silicon macOS. The Vorbis feature is enabled for OGG
decoding; build-time bindgen is not enabled. The
runtime uses the low-level device and decoder APIs while retaining Z Ideal's
own mixer and voice lifecycle. The Windows, Intel macOS, and Apple Silicon
builds are being validated through the published GitHub workflows.

### Scene and editor audio authoring

- AudioListener and AudioEmitter are versioned-by-component-ID scene component
  types and reject malformed values during world insertion and scene loading.
- AudioEmitter references a normalized project-relative clip URI and validates
  gain, pitch, and attenuation distances.
- RuntimeSimulation registers both built-in audio component types so scenes
  containing them can be loaded into the isolated play world.
- The graphical editor registers the components and provides inspector controls
  for listener activation and emitter URI, gain, pitch, looping, spatial mode,
  and min/max distance. Changes use the bounded scene history and support
  undo/redo.

Runtime emitter-to-voice synchronization now supports both non-spatial and
transform-driven spatial playback. Spatial emitters use world-space positions,
linear attenuation between their min/max distances, and linear stereo balance
relative to the selected listener's normalized world-right axis. The first
active listener by ascending entity slot wins deterministically. Spatial
emitters without an active listener remain silent and report a diagnostic;
non-spatial emitters are unaffected. Movement updates the voice's spatial
settings without restarting its playback cursor. Doppler, occlusion, and
multi-listener mixing remain outstanding. AudioImporter and AudioBuildPipeline
in z-ideal-assets now import bounded WAV, MP3, FLAC, and OGG source bytes, record AssetKind::Audio metadata, and cook a
deterministic versioned audio-manifest.json plus source files into a new
directory using staging and atomic rename. The manifest validates sorted
unique URIs and importer metadata; loading verifies each recorded FNV-1a
content fingerprint. The editor executable exposes cook-audio --source
assets/audio --output build/audio. This fingerprint is non-cryptographic and
is not package authenticity verification. RuntimeAudioPackage::open_cooked
validates the full manifest/source set and rechecks an individual source
before bounded decode; the original manifest-less directory-discovery path
remains available. RuntimeSimulation::load_audio_clip_from_package loads
discovered development assets; the host can use the package API directly for
cooked assets as well.

## Existing editor baseline

The editor already has a native egui shell, project scene loading/saving,
hierarchy selection and reparenting, Transform/camera/physics/glTF/script/audio
inspection, bounded scene undo/redo, asset scanning/import, script diagnostics,
background script package rebuilding, and isolated Play/Stop scene state.

The viewport extracts a runtime RenderSceneSnapshot and draws projected
transform handles for the selected authoring entity. Move handles translate
along world axes with perspective-scaled pointer movement; rotation handles
show projected world-space rings sampled into screen-space segments. A viewport
drag target selects the nearest ring curve and derives its screen-space tangent
for axis rotation; scale handles change one local scale axis using exponential
drag scaling and the entity's hierarchy-composed world orientation. Each drag
is one undoable transaction. The gizmo supports both World and Local spaces for
Move and Rotate; Scale always follows local axes. Rotation-ring interaction and
hierarchy-parented pointer-drag regression coverage are implemented. Imported
glTF scene pixels now render through the packaged PBR offscreen path and are
presented in egui via bounded RGBA8 readback; this synchronous path is throttled
to 30 FPS. Asset change polling detects source changes but automatic reimport
and live scene-instance reconciliation remain outstanding.

## Next milestones

1. Editor-side audio package workflow now supports automatic Play-mode rebuilding and mounting. The GUI worker watches `assets/audio`, debounces source changes, cooks to process- and worker-unique immutable package directories, verifies manifests and fingerprints, and sends generation paths to the UI thread. The UI opens the native device only when a verified generation is ready and mounts it through decode-before-replace semantics; failed device creation or mounting retains the candidate for retry while the previous audio system remains active. Manual mounting of external cooked packages remains available. After successful mounts, retention prunes older completed package directories while preserving the three newest, the active generation, and any pending retry.
2. Transform-driven spatial audio is implemented with documented coordinate,
   distance, attenuation, pan, and listener-selection policies. Remaining audio
   work is native Windows/macOS validation and physical-device smoke testing.
3. Deterministic mixer tests and an ignored native-device smoke test are in
   place. Windows/macOS CI explicitly runs the audio crate and workspace suites,
   plus the native default-device lifecycle smoke test. Actual runner results and
   interactive physical-device output checks remain pending. The general CI
   matrix covers Apple Silicon via macos-latest; the native-device smoke matrix
   uses macos-15-intel to cover the Intel binding path.
4. Rotation-ring curve hit-testing, nearest-axis selection, hierarchy-parented
   pointer drags, and single-transaction undo/redo now have regression coverage.
   Further interaction polish can follow visual viewport presentation.
5. `VulkanOffscreenTarget` now owns an RGBA8 color/depth target and performs
   explicit transfer-to-host readback behind a bounded `ViewportPixels` contract.
   The runtime PBR renderer now exposes both swapchain and offscreen entry points,
   and the editor lazily owns a headless Vulkan device, persistent PBR environment,
   material texture cache, uploaded mesh resources, and a resize-aware offscreen
   target. The editor imports missing project-relative glTF assets, records
   material texture uploads, renders the selected authoring/play scene through
   the packaged PBR pipeline, reads back RGBA8 pixels, and updates the egui
   texture behind the existing OpenGL window. Rendering is throttled to 30 FPS
   because readback waits synchronously on the UI thread. Tests cover channel/
   alpha mapping, texture update/resize, malformed buffers, the 256 MiB limit,
   and an actual imported-scene PBR offscreen pixel frame on the local Vulkan
   ICD with validation enabled. No Vulkan swapchain is mixed with eframe.
6. A transactional save/load/play-stop integration test covers a parented scene
   with an audio emitter. The Assets panel opens `.zscene` files directly through
   the bounded staging loader, with canonical project-root checks and Play-mode
   protection. Script/audio package controls now offer Latest: discovery ignores
   incomplete generations, verifies the newest complete package before mounting,
   and reports a malformed latest generation instead of silently falling back.
   The Assets panel also supports case-insensitive filename search and All,
   Scenes, Models, and Audio filters. Filter behavior has regression coverage.
   The runtime PBR offscreen integration test exercises the same persistent
   PBR renderer and upload bridge used by the editor. An ignored editor-owner
   Vulkan test also passed explicitly. Interactive GUI visual inspection and
   asynchronous readback/pipelining remain follow-up work.

## Validation recorded so far

- audio crate decoder, shared-cache, Null-backend and mixer tests: 12 passed in
  the workspace suite. The ignored native default-device smoke test was also
  explicitly run on the local PipeWire/ALSA output and passed (device open,
  voice start/stop, and shutdown; 150 ms test tone). This verifies the Linux
  device lifecycle; physical audibility still requires a listener's confirmation.
  The native-platform workflow is published; Windows/macOS runner results are pending.
- runtime audio package discovery, symlink rejection, encoded-size limits,
  cooked-manifest verification, packaged-clip-to-scene-playback, and
  transactional package-replacement tests: 6 passed.
- renderer/editor viewport bridge: the regular renderer integration target has
  one passing extent-validation test and one ignored Vulkan readback test; the
  ignored readback test passed on the local Vulkan ICD with no validation-layer
  messages. The runtime PBR integration test
  `pbr_renderer::tests::packaged_pbr_scene_renders_through_offscreen_viewport_bridge`
  passed on the local Vulkan ICD with validation enabled. It renders the imported
  sample glTF through the same `render_pbr_offscreen_frame` API used by the
  editor, including material texture upload, scene mesh upload, PBR descriptors,
  draw submission, and RGBA8 readback.
- asset crate tests: 41 passed, including deterministic versioned catalog
  serialization, transactional catalog upsert, and
  audio importer/build coverage (deterministic cook/load and
  tamper detection / no-overwrite behavior).
- graphical editor app tests: 54 passed and one ignored Vulkan integration test
  (explicitly run and passed on the local Vulkan ICD), including actual editor
  PBR viewport ownership/rendering, RGBA8-to-egui texture upload/update/resize
  validation, malformed viewport-buffer rejection, asset-browser type/search filtering, world/local and hierarchy-parented transform gizmo pointer drags, nearest rotation-ring curve hit testing, verified immutable audio generation publishing and rebuild detection, bounded audio-generation retention, direct project-scene opening with project-root rejection, audio asset scanning,
  persistent catalog round-trip, catalog registration, watch-audio CLI parsing,
  and a combined save/load plus isolated Play/Stop authoring-state round trip;
  the watch command was also smoke-tested by cooking a temporary one-file package.
- runtime audio-focused tests: 5 passed, including deterministic listener
  selection, parent/world-transform positioning, movement updates without voice
  restart, missing-listener behavior, and non-spatial playback. Runtime package
  tests: 6 passed, including transactional package replacement.
- scene crate tests: 51 passed; the built-in scene serialization tests
  round-trip AudioEmitter and AudioListener.
- editor library tests: 27 passed, including hierarchy-composed gizmo orientation and play-session mounting of a cooked
  audio package and playback through an emitter in the isolated runtime world.
- Full workspace validation passed: cargo fmt --all -- --check; cargo clippy
  --workspace --all-targets --all-features -- -D warnings; and
  cargo test --workspace --all-features.
- Encoded PCM WAV decoding, malformed-input rejection, and cache sharing and
  eviction are covered by deterministic audio crate tests.
- The general CI matrix uses macos-latest to validate Apple Silicon bindings;
  the dedicated native-device workflow uses macos-15-intel to validate the
  Intel macOS device path. maudio 0.1.16 documents pre-generated bindings for
  both architectures, but this repository still requires the corresponding
  workflow results before treating both paths as validated.
- Local Linux validation does not establish Windows/macOS native builds or
  physical audio output. The latest published main CI run checked during this
  work (run 46539361520, commit 988fb6f) failed on all three OS jobs: Windows and
  macOS hit a temp-directory canonical-path mismatch in the scene save test, and
  Ubuntu rustdoc rejected two malformed intra-doc links. The current worktree
  fixes the path assertion by comparing canonical paths and changes the two
  references to code spans. The new `native-platform-validation.yml` workflow
  adds Windows 2025 and macOS 15 Intel audio-device smoke tests; remote runner
  results are pending. Interactive speaker checks remain manual. Runtime package
  discovery/loading, versioned manifest cooking,
  and verified source loading are implemented. The editor Assets panel
  discovers WAV, MP3, FLAC, and OGG files, registers metadata in
  `.z-ideal/asset-catalog.json`, and opens `.zscene` project assets through the
  bounded scene loader. During Play, the editor watches
  `assets/audio`, cooks stable source snapshots to unique immutable package
  directories, verifies each manifest and source fingerprint, and automatically
  mounts the published generation on the UI/runtime owner thread. Device-open
  or mount failures retain the candidate directory for retry; package decoding
  completes before the active audio system is replaced. Manual mounting of
  external cooked packages and explicit encoded-byte runtime loading remain
  available. Retention keeps the three most recently modified completed
  generations plus active and pending-retry packages, and skips incomplete
  directories and unrelated files.


## Implementation progress — transform-gizmo foundation

The editor library now provides a tested translation-gizmo operation independent
of the graphical viewport. Local-space deltas follow the entity's local rotation;
world-space deltas are converted through the inverse parent world transform, so
nested entities remain at the intended world-space destination under rotated and
scaled parents. Singular parent matrices, stale entities, missing Transform
components, and non-finite deltas are rejected before mutation. Rotation and
scale are preserved.

The operation is compatible with the existing bounded scene-history model:
callers capture one pre-drag snapshot and commit it after the drag completes.
Regression tests cover local/world translation, rotated and scaled parent
conversion, singular-parent non-mutation, invalid inputs, and undo/redo round-trip.

The graphical editor now provides Move, Rotate, and Scale modes, plus
World/Local space selection for Move and Rotate. World-mode move and rotation
use world axes; local-mode handles follow the entity's hierarchy-composed
orientation and apply local transform deltas. Scale handles modify one local
axis using exponential pointer scaling and hierarchy-composed entity
orientation. One scene snapshot is captured at drag start and committed at drag
completion, so each drag is one undoable operation. Tests cover world/local
move and rotation, scale pointer events, single-entry history, undo restoration,
perspective scaling, camera-facing rotation-handle projection, nearest-ring
curve hit testing, and hierarchy-parented pointer drags. The eframe window
remains OpenGL; the editor's separate headless Vulkan device renders through an
offscreen target and uploads pixels into egui without creating a Vulkan surface
or swapchain for the native window.


## Follow-up implementation — rotation and scale authoring

The editor transform operation API now includes local/world incremental rotation
and component-wise local scale operations in addition to translation. World
rotation composes ancestor rotations from root to parent, excluding scale from
orientation so non-uniform parent scale does not contaminate the rotation delta.
Scale factors are checked for finite input and finite results; negative values
support mirroring. Every operation preserves unrelated transform fields and
rejects invalid inputs before mutation.

The Transform inspector now exposes XYZ Euler rotation in degrees, converting to
and from the normalized quaternion stored in the scene. Translation, rotation,
and scale edits continue to use the existing scene-history snapshot transaction.

Dedicated transform-gizmo operation tests cover local/world translation,
local/world rotation, component scaling, invalid quaternion/scale inputs,
overflow rejection without mutation, and translation history undo/redo. The
graphical app additionally tests camera-axis projection, perspective
world-units-per-pixel scaling, pointer-driven move/rotation/scale, one-entry
history behavior, and camera-facing rotation-handle projection. Vulkan image
presentation is implemented through the offscreen PBR renderer and egui texture
upload; asynchronous readback and frame pipelining remain future work.
