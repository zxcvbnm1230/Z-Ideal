# Phase 5 — Physics and Lua

**Status:** complete.

The Phase 5 physics/Lua public API exit gate is met: every public physics,
`ScriptInstance`, `ScriptHost`, and callback-scoped Lua entry point is mapped to
focused automated tests in `phase-5-api-coverage.md`. The packaged runtime also
has an explicitly executed Vulkan regression for owned PBR descriptor-set reuse
after fence completion. This completion statement is scoped to the Phase 5
roadmap; it does not claim editor Vulkan viewport presentation, hot asset
reimport, untrusted-script sandboxing, or cross-platform physical-GPU validation.

Fixed-step timing, the Box3D world/body adapter,
serializable scene physics components, ECS synchronization, collision filters,
ray/shape queries, overlap queries, contact/sensor event delivery, Lua source
import, and a Lua VM with scene bindings, lifecycle, events, prefab commands
and bounded instruction, elapsed-time, Lua-VM memory and per-callback host
API execution are implemented. Script filesystem discovery and transactional package cooking
are implemented. The runtime simulation coordinator now drives script
lifecycle, fixed-step physics, physics event delivery and diagnostics.
The editor CLI can cook script packages. RuntimeScriptPackage verifies and
loads them, and RuntimeSimulation mounts packages and synchronizes serializable
ScriptSet components into ordered, entity-bound script attachments. The editor
has a bounded diagnostics history model and a polling-based, debounced script
package rebuild scheduler with immutable verified generations; the CLI exposes
watch-scripts. The editor play-mode session composes RuntimeSimulation, verified
package rebuild/mounting and bounded diagnostics history. It can now load a
versioned snapshot of an authoring World into a distinct runtime World identity;
play-mode mutations do not modify the authoring world. Custom serializable
components are supported through an explicit runtime registration callback.
The editor executable now opens a native egui window with Play/Stop controls,
a scene hierarchy listing, trusted Lua source attachment, cooked script-package
mounting, and a bounded script diagnostics panel. Play creates an isolated scene
snapshot; Stop shuts down the play session and preserves diagnostics without
mutating the authoring world.
The editor now loads versioned `.zscene` documents transactionally into a
staging authoring World, with bounded file reads, built-in component registration,
and project-root path validation. Scene documents can be saved and saved-as
through bounded JSON serialization and a same-directory temporary file followed
by rename; project-root containment, `.zscene` extension, and symlink destination
checks are enforced. Its Assets panel scans `assets/` for glTF/GLB and `.zscene`
files, does not follow symbolic links, and bounds traversal depth and entry count.
glTF imports use the existing validated importer, instantiate the selected default
scene into the authoring World, and retain imported CPU assets in an editor-owned
URI-keyed cache. The hierarchy supports selecting, creating, deleting, and reparenting
entities in edit mode. It displays parent/child nesting, supports detaching an
entity to the root, and excludes self/descendant parent candidates so the GUI
cannot request a cycle. The inspector edits validated Transform translation and
scale values, Perspective Camera projection parameters, and supports creating,
removing, and editing RigidBody and primitive Collider components. Camera edits
are reconstructed through the validated camera constructor and submitted through
World validation; invalid values are rejected without replacing the previous component.
Root and child siblings can be reordered with earlier/later controls. The scene
hierarchy stores sibling order and scene serialization preserves it; deleting a
parent promotes its children to roots without changing their relative order.
The inspector edits Transform, Perspective Camera, RigidBody, Collider (including 64-bit hexadecimal collision category/mask filters), Lua Script Set, glTF mesh-instance selection, and glTF node-name components. Imported glTF mesh source URI and source node index remain read-only; mesh selection is constrained to mesh indices in the currently imported source asset, and mesh instances can be removed. glTF node names are trimmed, limited to 1,024 UTF-8 bytes, and reject control characters; removing a name removes its optional component. Bounded scene-snapshot undo/redo covers these edits plus entity creation/deletion, reparenting, and sibling reordering. Broader component editing and automatic asset reimport/scene-instance reconciliation remain outstanding. The editor now polls bounded project asset fingerprints and reports added, modified (including same-size edits), and removed source files without mutating imported scene instances.
The runtime crate's Vulkan scene path records real glTF PBR scene draws into the
acquired Vulkan swapchain framebuffer in integration tests, and the packaged
runtime now uses that path for indexed scene rendering. It uploads persistent
scene meshes and cached material textures, initializes device-owned diffuse and
specular IBL cubes plus neutral shadow/AO targets once, and renders with four
opaque/masked/blended sidedness pipeline variants. The packaged PBR adapter now
retains shader modules, descriptor-set layouts, pipeline layout, graphics pipelines,
pipeline cache, descriptor pool, and scene/material uniform buffers across frames.
Image views and descriptor resource leases remain frame-local. Owned scene/material descriptor sets are allocated for a packaged frame, retained through submission completion, and safely dropped before pool reset. A native-window resize/suspend regression covers the window renderer; the packaged PBR render callback is not yet driven through a compositor resize event. Descriptor sets are not cached across packaged-runtime frames.
The renderer pipeline wrapper
no longer borrows shader modules or the creation render-pass wrapper: it retains
the pipeline layout and compatibility signature, so it can be reused with a
distinct compatible pass after the creation objects are destroyed. Runtime scene asset loading
is bounded to 256 unique glTF documents and 512 MiB of aggregate imported
vertex/index/image payload, with stricter per-document external-resource and
decoded-image budgets; this accounting excludes allocator and metadata overhead.
VulkanWindowRenderer owns persistent depth and command-pool resources, VulkanSceneFrame prepares an owned CPU draw queue, and
VulkanSceneRenderer binds the four opaque/masked and blended sidedness pipeline
variants before indexed mesh draws. Material texture resources can be retained in
an asset-scoped cache, and compatible render-pass pipelines are accepted by the
command recorder. The editor's central panel still does not present those Vulkan
pixels: its eframe glow backend has no supported Vulkan image-sharing path, so a
safe offscreen Vulkan-to-egui presentation bridge remains outstanding. The
window renderer currently waits for each submission before returning; multiple
frames in flight, persistent framebuffer/image-view caching, and GPU-driven
instance/visibility processing are not implemented. Runtime scene mesh upload now
uses one packed staging allocation and one graphics submission per imported mesh
to populate device-local vertex/index buffers, with fence-retained staging lifetime
and explicit transfer-to-vertex-input synchronization.
Automatic asset reimport and scene-instance reconciliation remain outstanding; source change detection is now implemented in the asset crate and polled by the editor. See [phase-5-asset-change-polling.md](phase-5-asset-change-polling.md) for polling behavior, limits, and validation.
The editor now runs debounced script package discovery and cooking on a dedicated
worker while package verification/migration remains on the simulation owner
thread. If `assets/scripts` is absent when Play starts, the GUI polls for its
creation every 500 ms and starts the worker without requiring a Play restart.
The method-by-method physics/Lua public API test-coverage exit gate is met; its
mapping is maintained in `phase-5-api-coverage.md`. Hard deadlines for native host
calls and process isolation remain outstanding, so only trusted developer
scripts are supported.
The per-callback host API quota is 4,096 operations. Component snapshots are
limited to 65,536 entities, 1 MiB per serialized component and 8 MiB aggregate
serialized component data. Those byte limits do not exactly bound Rust heap
overhead for decoded JSON values; the Lua VM allocator quota also excludes
other Rust-side host allocations.

## Roadmap scope

- Box3D adapter, collider/body components, queries and events.
- Fixed-step simulation.
- Lua VM, lifecycle, typed component API, event dispatch and reload-after-shutdown.
- Deferred entity and prefab commands with generation-safe script handles.

**Exit gate:** every public physics and Lua API path is covered by automated
tests. A method-by-method inventory is now recorded in
[`phase-5-api-coverage.md`](phase-5-api-coverage.md), mapping the public physics
world/scene/fixed-step methods, ScriptInstance and ScriptHost methods, and every
callback-scoped Lua entry point to focused tests. The inventory includes positive
and invalid-input paths for handles, descriptors, scene synchronization, queries,
events, lifecycle, component registration/access, prefabs, reload/migration,
limits, and callback-scoped API expiry. The current scripting crate has 87 passing
tests; the audit does not claim hard native-call deadlines or process isolation,
which remain separate requirements. The public API coverage gate is considered
met subject to the targeted and workspace validation commands recorded below.

## Implemented foundation

### Fixed-step accumulator

- FixedStepAccumulator converts frame durations into a bounded count of
  fixed simulation steps.
- The default policy is 16,666,667 ns per step (nearest-nanosecond 60 Hz) and
  at most eight catch-up steps per frame.
- When the catch-up limit is reached, excess whole steps are dropped while the
  fractional remainder is retained for presentation interpolation.
- Pausing clears pending time. Frame time supplied while paused is ignored and
  reported in the plan; resuming starts with an empty accumulator.
- Duration overflow returns a structured error and leaves accumulator state
  unchanged.
- Interpolation is presentation-only and must not be written back into the
  simulation state.

### Box3D backend and world adapter

- ADR-0004 selects exact dependency boxddd 0.4.0, with all backend-specific
  types contained in z-ideal-physics.
- Workspace MSRV is raised from Rust 1.85 to 1.92 to satisfy boxddd's
  documented MSRV. The physics crate's full test suite passes on Rust 1.92;
  the development machine uses Rust 1.100.
- PhysicsWorld owns a native Box3D world and exposes engine math types,
  validated world/body/collider descriptors and world-unique, generation-safe
  body handles.
- Initial primitive colliders are spheres and boxes; body types are static,
  kinematic and dynamic.
- Body plus collider creation is transactional. A failed collider creation
  triggers body rollback, and a rollback failure preserves both errors.
- Stale handles and handles from another PhysicsWorld are rejected.
- PhysicsWorld::step advances one configured fixed step with an explicit
  Box3D solver substep count.
- Body world transforms and linear velocities can be updated through
  validated engine-facing methods.
- The Box3D Foundation freezes process-wide length_units_per_meter at first
  initialization. Conflicting later configurations are returned as errors.

### Scene components and ECS synchronization

- z-ideal-scene provides serializable, validated RigidBody and Collider
  components with stable IDs and strict unknown-field rejection.
- RigidBody captures body type, gravity/damping, sleep and bullet settings,
  and initial linear velocity.
- Collider captures sphere/box geometry, material properties, sensor state,
  event-generation flags and collision category/mask bitsets.
- Newly added category/mask fields default to all bits when loading older
  serialized Collider payloads that predate filtering.
- PhysicsScene owns a PhysicsWorld and a generation-safe mapping from scene
  Entity handles to physics body handles.
- synchronize creates bodies for entities with both components, updates
  static/kinematic transforms, recreates bodies after descriptor changes,
  and destroys bodies after component removal or entity despawn. It validates
  every participating world transform and complete scaled native body/collider
  descriptor before mutating existing native bodies. This rejects invalid
  values introduced through mutable component access without first deleting
  stale bindings; backend failures during subsequent native operations can
  still leave partial synchronization and require a retry.
- writeback_dynamic_transforms copies simulated dynamic poses into scene
  Transform components after fixed simulation steps. Presentation
  interpolation remains separate.
- PhysicsScene composes parent transforms into world-space body poses and
  writes dynamic poses back into local transforms. Dynamic parent/child
  writeback is hierarchy ordered.
- Box colliders bake positive non-uniform world scale into half extents;
  sphere colliders require uniform positive scale. Singular, reflected or
  sheared world transforms are rejected. Dynamic collider rescaling recreates
  the native shape while preserving current pose and linear velocity.
- Entities with only one of RigidBody or Collider do not participate.

### Collision filtering, queries and events

- Collider category and mask bitsets are passed to Box3D shape filters.
  The backend's collision filter rules are used without a separate engine-side
  approximation.
- PhysicsRayCast supports world-space origin/displacement and query category
  and mask bitsets. PhysicsWorld::cast_ray returns world-space points/normals
  and hit fractions, sorted by fraction and then stable engine body handle.
- Convex shape casts and overlap queries support sphere, box and Y-aligned
  capsule proxies with world-space pose, displacement and query filters.
  Casts sort by fraction/handle; overlaps sort by handle. PhysicsScene maps both
  result types to scene entities.
- Contact and sensor begin/end events are copied into owned engine-facing
  snapshots after each successful fixed step.
- Contact pairs are canonicalized by engine body handle. Event ordering is
  deterministic by event kind (contact begin, contact end, sensor begin,
  sensor end), then by handle pair. Sensor/visitor roles remain explicit.
- Shape-to-body mappings preserve retired handles for one step, allowing
  end events after body destruction to retain their original identity.
- PhysicsScene translates physics body handles to scene entities for ray and
  shape-query hits and event snapshots, including the entity identity for a
  body removed during the immediately preceding synchronization.

Weld joints are implemented with world-unique generation-safe handles and automatic invalidation when either connected body is destroyed. Additional joint types, mesh/compound colliders and height fields are not implemented.

### Lua VM, lifecycle and scene API

- ADR-0007 keeps the VM and all bindings in z-ideal-scripting. The runtime pins
  mlua 0.12.3 with vendored Lua 5.4; no host Lua library is required.
- Each ScriptInstance owns one VM and one script table. The lifecycle is
  load, start, fixed_update, update, on_event and shutdown. Callbacks are
  optional; fixed updates are host-driven. Pausing suppresses fixed and
  variable updates while allowing events and shutdown.
- The VM loads table, string, math and UTF-8 libraries. OS, IO, package,
  debug and coroutine libraries are not loaded; dynamic/file loading,
  protected-call helpers, explicit GC controls and console output globals are
  removed. Source is limited to 1 MiB; each chunk/callback has a default
  100,000-instruction budget checked every 1,000 instructions.
- Each VM has a 16 MiB default allocator limit, configurable from 256 KiB to
  64 MiB. This limit excludes Rust-side host allocations. Each chunk/callback
  also has a 50 ms default elapsed-time budget, configurable from 1 ms to 5 s
  and checked every 1,000 VM instructions. The hook cannot interrupt a long
  native host call. Each lifecycle callback has a 4,096-operation native host
  API quota. Callback component snapshots are limited to 65,536 entities,
  1 MiB per serialized component and 8 MiB aggregate serialized data; those
  limits do not exactly bound Rust heap overhead. Run trusted project scripts
  until hard native-call deadlines and a formal trust policy exist.
- Engine API tables are callback-scoped and become invalid after callback
  return. Script instances bind to one opaque World identity; use of another
  World is rejected.
- Scripts can queue entity spawn/destroy/parent changes, read/write validated
  Transform values, and read/write/remove serde-backed registered components.
  Component reads are callback-entry snapshots; writes/removals are deferred.
- Host-registered validated prefabs can be instantiated and destroyed through
  deferred commands. A prefab ticket resolves to its source-entity mapping
  after the callback commits; it cannot be resolved in the same callback.
- A failed Lua callback discards its command buffer. Command application is
  FIFO and sequential, not transactional; a later command failure preserves
  earlier changes and returns partial entity/prefab creation results.
- ScriptHost owns instances attached to live entities, assigns engine.entity,
  supports multiple scripts per entity in insertion order, isolates failures
  into diagnostics and prunes despawned attachments. The runtime crate
  re-exports the host API.
- Events use JSON payloads bounded to 64 KiB and 64 nesting levels, with names
  bounded to 128 bytes. ScriptInstance supports reload only while Loaded or
  Shutdown. The optional save_state(self)/restore_state(self, state) protocol
  migrates JSON-compatible state across VMs with a 1 MiB serialized-state cap;
  both hooks use the normal VM instruction and elapsed-time budgets. ScriptHost
  and RuntimeSimulation expose attached-script reload operations that preserve
  attachment identity, entity/world binding, registered component/prefab APIs,
  and pause state. Failed migration keeps the old shutdown instance attached.
- Focused test counts are maintained by the crate test suites and CI rather
  than frozen here; run the full workspace validation gate for current totals.

### Runtime simulation orchestration

- RuntimeSimulation owns one ECS World, PhysicsScene, ScriptHost and
  FixedStepAccumulator. PhysicsWorldConfig and FixedStepConfig must use the
  same fixed-step duration; mismatches are rejected before native world setup.
- advance starts newly attached scripts, runs fixed_update once per accumulated
  fixed step, synchronizes ECS physics components, steps Box3D, writes dynamic
  transforms back, and dispatches contact/sensor events to all started scripts.
  Variable update runs once after the fixed steps, followed by a final scene
  synchronization for changes made during that callback.
- Physics events use stable scene entity index/generation pairs in their JSON
  payloads. Event names are physics.contact_begin, physics.contact_end,
  physics.sensor_begin and physics.sensor_end.
- Script failures are isolated, returned in RuntimeFrameReport and emitted to
  the z_ideal::script tracing target. Physics failures stop the frame and report
  the planned and fully completed fixed-step counts; any unexecuted planned
  steps are not retried automatically, while the accumulator retains only its
  fractional remainder.
- Pausing coordinates the fixed-step accumulator and ScriptHost. Shutdown,
  application event dispatch, custom script instances and imported ScriptAsset
  attachment are exposed by RuntimeSimulation.
- The packaged runtime application owns RuntimeSimulation for its process
  lifetime and advances it from PlatformEventLoop redraw events. It loads a
  versioned scene document with --scene using a 64 MiB bounded UTF-8 read and
  mounts a verified cooked script package with --scripts before entering the
  event loop. The loop uses a monotonic frame delta, a bounded 16 ms redraw
  cadence and waits while the window is minimized.
- The runtime now creates a persistent Vulkan window renderer with a color+depth
  swapchain pass. `WindowFrameRecorder` and `render_frame_with` connect caller-owned
  resource barriers and draw recording to the acquired window framebuffer, while
  the renderer owns acquisition, submission, fence completion and presentation.
  A D32_SFLOAT depth attachment is allocated for each submitted frame. Shared
  Arc-backed device ownership and a compatible scene render pass allow pipeline
  resources to be prepared without self-referential structs or borrowing the
  mutable window renderer. `VulkanSceneFrame::new` extracts an explicitly selected
  ECS camera and prepares an owned CPU-only `PbrSceneRenderQueue`; `render_vulkan_scene_frame`
  records that queue with persistent `VulkanSceneMeshes`, the four-variant glTF PBR
  pipeline, and caller-bound scene/material descriptors into the actual swapchain frame.
  The packaged runtime now submits indexed glTF PBR draws into the acquired
  swapchain framebuffer; the editor still does not present Vulkan scene pixels.
  The packaged app resolves scene-referenced glTF URIs beneath the project root,
  rejects symlink escapes, imports unique assets into AssetCache<GltfImport>,
  selects the first perspective camera, and uploads persistent VulkanSceneMeshes.
  It also owns an asset-scoped GltfMaterialTextureCache and uploads unique semantic
  textures outside the render pass. Device-owned diffuse/specular IBL cubes and
  neutral shadow/AO images and samplers are initialized once. The packaged
  `PbrEnvironment` retains shader modules, the pipeline cache, descriptor-set
  layouts and pool, pipeline layout, four compatible PBR pipeline variants, and
  scene/material uniform buffers. Owned scene/material descriptor sets are
  allocated for each frame and released only after its synchronous submission
  fence completes; descriptor-resource leases retain referenced buffers, views,
  and samplers through that fence. The next frame may reset and reuse the pool.
  Descriptor sets are not cached across packaged-runtime frames. Extent-only
  swapchain resizes preserve compatible pipeline objects, while incompatible
  render-pass signatures trigger pipeline replacement. The window renderer's
  native resize/suspend/restore path is tested; driving the packaged PBR render
  callback through a compositor resize remains a separate integration test.
  PBR queue preparation groups opaque/masked draws by pipeline sidedness and
  imported material identity, keeps per-primitive descriptor binding available for
  per-instance descriptor overrides, and sorts blended draws back-to-front by camera-space object
  origin. Pipeline/viewport/scissor changes are emitted only when the pipeline variant
  changes. This remains a CPU draw-queue path; GPU-driven static geometry, visibility
  culling, and instance-buffer compaction are not implemented.

### Script asset discovery and cooking

- ScriptBuildPipeline recursively discovers Lua sources and sorts them by
  normalized project-relative URI. Symbolic links, invalid UTF-8 paths,
  malformed/unsupported API headers and invalid source are errors.
- Per-file source reads are bounded to the importer limit (1 MiB by default),
  and packages are capped at 16,384 scripts and 256 MiB combined source.
- Cooking writes original source files plus a versioned manifest.json into a
  unique sibling staging directory, then publishes the completed directory
  with a rename. The destination must not already exist; incremental updates
  and overwrite are intentionally unsupported.
- Manifest loading validates schema/API versions, script-kind/importer metadata,
  sorted unique URIs, dependency closure and exact package-relative paths.
  Every source is re-imported and checked against its recorded content hash.
  Symlinked package roots, manifests and sources are rejected.
- ScriptBuildManifest::load_script_asset loads and re-verifies an individual
  source for ScriptInstance::load_asset. The editor executable exposes
  cook-scripts --source <directory> --output <new-directory>.
- RuntimeScriptPackage::open validates the manifest and all source hashes;
  load_asset re-verifies each selected source. RuntimeSimulation can attach a
  verified package asset explicitly or mount a package for scene-driven
  attachment.
- Runtime registers ScriptSet as a scene component. Its ScriptReference values
  store up to 64 unique logical URIs in deterministic attachment order; disabled
  references are ignored. advance verifies/loads all newly referenced assets,
  batch-validates and attaches them, then orderly detaches removed, disabled or
  replaced references. If old-script shutdown fails, the new attachments stay
  recorded and are not duplicated on retry; the old attachment remains for
  orderly shutdown retry. Package-managed scripts are distinct from direct
  ScriptHost attachments. Missing packages, missing URIs, source tampering and
  shutdown failures are explicit errors.
- Portable standard filesystem APIs cannot provide a race-free directory walk
  against a concurrently hostile writer. Source and package trees must remain
  stable while discovery/loading runs; symlinks are rejected.

## Current verification environment

The current development host is Linux x86_64 with Intel and NVIDIA Vulkan
ICDs, an active Wayland desktop session and the Khronos validation layer.
`rustup` is installed; the local toolchain currently has only the
`x86_64-unknown-linux-gnu` target. The eight ignored Vulkan integration tests
were explicitly run with validation enabled on the NVIDIA GeForce 940MX:
offscreen rendering/readback, HDR environment upload, four runtime scene/PBR
pipeline tests, SSAO compute/readback, and Wayland swapchain/depth presentation
all passed. The Wayland swapchain test exercised both the low-level depth framebuffer and
`VulkanWindowRenderer` depth-backed presentation path without validation errors. The dedicated GitHub Actions workflow now uses a headless
Weston Wayland compositor rather than Xvfb/X11. Windows and macOS quality
checks are run through GitHub Actions; those runners are not reproduced on
this Linux host. This local report does not establish physical-GPU coverage on
other vendors or platforms.

The editor executable now uses egui/eframe with a native winit window and
OpenGL UI backend. Linux builds enable Wayland without requiring X11. This UI
backend is separate from the engine's Vulkan renderer; no Vulkan scene viewport
is integrated into the editor window yet.

On 2026-11-28, the local workspace validation gate passed:
`cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets --all-features -- -D warnings`,
and `cargo test --workspace --all-features` (495 passed, 8 ignored).
The explicit `cargo test --workspace --all-features -- --ignored` run also
passed all eight Vulkan integration tests with validation enabled. These are
local Linux/NVIDIA results, not Windows/macOS or other-vendor GPU validation.

On 2026-11-29, the workspace validation gate passed again:
`cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets --all-features -- -D warnings`,
and `cargo test --workspace --all-features` (584 passed, 9 ignored). The
`vulkan_ray_query` integration test was explicitly rerun with
`--ignored --nocapture` and passed on the local NVIDIA GeForce 940MX, including
primary BVH parity, first-bounce shading, secondary-ray/throughput parity, and
Khronos validation. Other ignored GPU tests were not rerun as part of this
change. These are local Linux/NVIDIA results, not Windows/macOS or other-vendor
GPU validation.

## Backend evaluation

boxddd is an experimental 0.x safe wrapper over Box3D. Its documented native
desktop support covers Windows, Linux and macOS; its safe API uses opaque
owner-scoped IDs and fallible operations. The competing box3d-rust crate is a
pure-Rust port with a direct C-mirror API. The selected integration prioritizes
the safe, ergonomic wrapper boundary. Exact dependency versions are pinned.
A cross-platform workspace validation workflow is configured for Ubuntu 24.04,
Windows, and macOS; hosted-runner results are established when CI executes. The
dedicated Vulkan workflow continues to exercise the Linux software Vulkan path.

## Follow-on work outside the Phase 5 exit gate

The Phase 5 physics/Lua API coverage gate is complete. The following items are
explicitly deferred rather than silently treated as delivered:

- Additional physics joints, mesh/compound colliders, and height fields require
  separately specified scene and physics contracts. Weld joints and primitive
  sphere/box colliders are implemented.
- Untrusted Lua execution still requires hard deadlines for native host calls,
  complete Rust-side allocation accounting, and process isolation. The current
  policy permits only trusted developer-controlled project scripts in-process;
  package hashes provide integrity checking, not publisher authentication.
- The editor does not yet present Vulkan scene pixels in its egui viewport. The
  packaged runtime does render indexed glTF PBR scenes to its acquired swapchain
  framebuffer. Editor viewport presentation is a separate integration task.
- Asset change polling reports added, modified, and removed sources but does not
  automatically replace imported assets or reconcile live scene instances.
- The packaged runtime currently uses a built-in neutral studio environment,
  neutral shadow/AO targets, one directional light, and the existing bounded
  local-light path. Project-selected environment loading, actual shadow-map
  rendering, and automatic SSAO composition in the packaged app remain follow-on
  integration work. The renderer window path waits for submission completion;
  multiple frames in flight and GPU-driven visibility/instance processing are
  not part of this phase.
- The window renderer's native resize, suspend, and restore paths have Vulkan
  integration coverage. A separate packaged-PBR callback regression that drives
  a compositor resize and checks pipeline compatibility replacement remains
  desirable, but is not required for the physics/Lua API exit gate.

Package-generation replacement and ScriptSet synchronization are implemented
with verification and migration preparation before replacement. Their behavior
is convergent across arbitrary user shutdown callbacks, not a strict atomic
transaction: a failed shutdown preserves the old attachment for retry while the
new set remains recorded without duplicate attachment on subsequent attempts.

## Vulkan secondary-bounce sampling extension

The runtime now includes `VulkanSecondaryBounceRenderer`, a six-storage-buffer
compute pass that samples cosine-weighted diffuse or GGX NDF reflection from
primary-hit records. It accepts validated per-triangle material records and
caller-supplied explicit random samples, evaluates the full diffuse/GGX mixture
PDF, writes a scale-offset continuation ray and its linear RGB throughput, and
marks misses/null samples invalid. Its 64-byte output records are decoded through
`decode_secondary_bounce`; they are not directly interchangeable with the
32-byte packed ray array used by the BVH query shader. The CPU BSDF API now also
exposes explicit-sample evaluation so the GPU shader can be compared against an
identical random input. The Vulkan integration regression dispatches primary BVH
queries, first-hit shading, and secondary-ray sampling on one device, compares
the secondary ray and throughput against the CPU reference, verifies miss
handling, and checks Khronos validation diagnostics. This is a secondary-ray
generation stage, not a complete GPU path tracer. The fixed-index queue-step
stage described below now carries continuation rays and throughput between
dispatches and accumulates per-bounce surface radiance, but the caller must
still schedule BVH traversal, first-hit shading, environment-miss evaluation,
and secondary sampling for each bounce. Direct-light/environment next-event
estimation and MIS remain outstanding; Russian roulette is now a separate GPU stage.

## Progressive GPU radiance accumulation extension

The runtime now includes `VulkanProgressiveRadianceAccumulator`, a three-storage-
buffer compute pass that consumes one finite non-negative linear RGB sample per
pixel, updates a persistent 32-byte sum/count record, and writes the resolved
arithmetic mean. Its 16-byte push-constant ABI includes pixel count and an
explicit reset flag. Reset initializes the record without reading old buffer
contents; subsequent dispatches require an explicit compute-write to
compute-read/write dependency on the persistent state buffer. The shader marks
invalid prior state, invalid sample values, sum overflow, and sample-count
overflow, and the Rust readback decoders reject those records rather than
silently exposing invalid radiance. The caller owns descriptors, sample uploads,
resource lifetime through submission completion, and inter-dispatch barriers.
The ignored Vulkan regression consumes first-bounce output, dispatches one reset
sample and one continuation sample, then verifies per-pixel count, sum, and
resolved average on the local GPU with Khronos validation. This pass does not
generate camera samples, schedule path bounces, tone-map, or denoise.


## GPU path-queue step extension

The runtime now includes `VulkanPathQueueStep` and
`path_queue_step.comp`, a seven-storage-buffer compute stage that advances a
fixed-index batch by one bounce. It consumes the 64-byte secondary-ray records,
current path throughput, this-bounce linear radiance, and accumulated radiance;
it writes a 32-byte BVH-compatible continuation-ray array, next throughput,
and next accumulated radiance. Each path retains its pixel/ray index, so this
stage does not compact queues or require indirect dispatch. Inactive paths
write zero rays and zero throughput. Invalid numeric state, malformed active
continuations, and overflow write explicit alpha=-1 error sentinels rather than
being silently accepted. Host-write and prior-compute dependencies are recorded
before reads, and output compute-write dependencies are recorded for the next
stage and host-read visibility is established for readback. The stage now rejects aliased Vulkan buffer handles across all seven
bindings before recording, preventing an output write from racing an input read
or another output. The caller owns ping-pong buffers, descriptor updates, per-bounce BVH /
shading / secondary-sampling dispatches, and termination policy. The Vulkan
regression executes the new stage after first-bounce shading and secondary-ray
sampling, validates the continuation-ray ABI, throughput multiplication, and
radiance accumulation on the local NVIDIA GPU, and checks Khronos validation.
This is a queue-advancement primitive, not yet an automatically scheduled
multi-bounce path tracer. Environment miss contribution, Russian-roulette
termination, luminance-weighted environment sampling, and environment-proposal
NEE are implemented as separate GPU stages. Complementary BSDF-proposal MIS on
environment misses is now a separate GPU stage. Emissive-triangle NEE and complementary BSDF-hit emitter weighting are
provided as separate stages; automatic orchestration remains outstanding.

On 2026-11-29, `cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets --all-features -- -D warnings`, and
`cargo test --workspace --all-features` passed after the progressive
accumulation addition. The explicit `vulkan_ray_query` ignored integration test
also passed on the local NVIDIA GeForce 940MX with Khronos validation enabled.
These results establish local Linux/NVIDIA coverage only, not Windows/macOS or
other-vendor GPU coverage.


After the GPU path-queue step extension on 2026-11-29, the local validation
gate passed: `cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets --all-features -- -D warnings`,
and `cargo test --workspace --all-features` (589 passed, 0 failed, 9 ignored).
The ignored `vulkan_ray_query` integration test was explicitly run with
`--ignored --nocapture` and passed on the local NVIDIA GeForce 940MX with
Khronos validation enabled, including the new path-queue dispatch. The ignored
GPU tests for other subsystems were not rerun in this change. These results
establish local Linux/NVIDIA coverage only, not Windows/macOS or other-vendor
GPU coverage. `git diff --check` also passed.


## GPU Russian-roulette termination milestone (2026-11-29)

Added `path_roulette.comp` and the runtime API in
`path_roulette_gpu.rs`. The five-buffer compute stage consumes the current
BVH-compatible ray, RGB throughput, and an explicit per-path random sample,
then writes either the unchanged ray with unbiased reweighted throughput or
zeroed inactive outputs. Its survival probability matches the CPU reference:
maximum throughput channel clamped to [0.05, 0.95]. Invalid samples, malformed
rays, invalid throughput, and non-finite reweighting produce an explicit
error sentinel. The caller decides the configured start bounce and owns
random-number generation and ping-pong buffer scheduling.

Five unit tests cover deterministic CPU reference behavior, probability
clamps, termination boundaries, invalid values, and shader reflection. The
ignored Vulkan integration test dispatches the shader on the local NVIDIA GPU
and checks a survivor, a terminated path, an inactive slot, CPU parity, and
Khronos validation. This does not complete GPU multi-bounce orchestration:
the caller still owns the repeated BVH/shading/secondary-ray/queue dispatches.
GPU environment miss evaluation, luminance-weighted environment sampling, and
environment-proposal next-event estimation are available as separate stages.
Complementary BSDF-proposal MIS weighting on GPU environment misses is now
implemented as a separate stage. Emissive-triangle NEE and complementary BSDF-hit emitter weighting are
provided as separate stages; automated multi-bounce orchestration remains outstanding.


## GPU HDR environment miss-evaluation milestone (2026-11-29)

Added `path_environment_miss.comp` and
`path_environment_miss_gpu.rs`. The four-buffer compute stage evaluates
linear-RGB lat-long environment radiance for missed ray records and preserves
surface-hit radiance. It consumes BVH-compatible rays and hit records, an
explicitly encoded environment texel buffer, and a read/write bounce-radiance
buffer. Its coordinate convention matches the CPU `PathEnvironmentMap`:
Y-up directions, longitude from atan2(z, x), horizontal wrap, vertical clamp,
and bilinear filtering around texel centers. Zero-direction inactive slots are
left untouched; invalid active directions or sampled radiance write an error
sentinel. The pass is suitable for dispatch after each bounce's BVH query. The
separate environment NEE stage now evaluates sampled environment directions;
complementary MIS weighting on escaped BSDF paths remains outstanding.

Two focused unit tests cover the std430 pixel encoding and shader reflection.
The ignored Vulkan ray-query integration test now dispatches the environment
pass after first-bounce shading, checks that hit radiance remains unchanged,
compares the miss result with CPU `PathEnvironmentMap::evaluate`, and verifies
Khronos validation. On 2026-11-29, `cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets --all-features -- -D warnings`, and
`cargo test --workspace --all-features` all passed (596 passed, 0 failed,
9 ignored). The ignored `vulkan_ray_query` test was explicitly run with
`--ignored --nocapture` and passed on the local NVIDIA GPU with Khronos
validation enabled. These results establish local Linux/NVIDIA coverage only,
not Windows/macOS or other-vendor GPU coverage; `git diff --check` also passed.


## GPU HDR environment importance-sampling milestone (2026-11-29)

Added `path_environment_sample.comp` and `path_environment_sample_gpu.rs`,
exposing `VulkanPathEnvironmentSampler`. The four-buffer stage consumes
row-major environment texels, a normalized cumulative distribution, explicit
random triplets, and writes 48-byte direction/radiance/PDF records. The CDF is
encoded as high/low f32 pairs from the CPU map's f64 cumulative weights, avoiding
a shader-float64 requirement while retaining substantially more precision than
a single-float CDF. Selection uses the first cumulative value strictly greater
than the target, longitude is jittered within the selected column, and cosine
theta is jittered uniformly over the selected row's solid angle. This matches
the CPU `PathEnvironmentMap::sample` distribution, including its black-map
uniform-solid-angle fallback and bilinear radiance evaluation. Invalid random
inputs or invalid outputs produce a PDF=-1 sentinel.

Unit tests cover high/low CDF encoding, the all-black fallback distribution,
and shader reflection. The ignored Vulkan ray-query regression dispatches the
new stage and compares four explicit GPU samples against the CPU reference for
direction, radiance, and PDF. Validation was run on the local Linux/NVIDIA GPU
with Khronos validation enabled. This is proposal generation only; environment
visibility, NEE, and balance weighting are implemented in the following
milestone. Complementary BSDF-miss weighting and automatic multi-bounce
orchestration remain unimplemented.

Validation on 2026-11-29: `cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets --all-features -- -D warnings`, and
`cargo test --workspace --all-features` passed (599 passed, 0 failed, 9
ignored). The ignored `vulkan_ray_query` integration test was explicitly run
with `--ignored --nocapture` and passed on the local Linux/NVIDIA GPU with
Khronos validation enabled. `git diff --check` passed. This establishes local
Linux/NVIDIA coverage only, not Windows/macOS or other-vendor GPU coverage.


## GPU environment next-event estimation milestone (2026-11-29)

Added `path_environment_nee.comp` and `path_environment_nee_gpu.rs`, exposing
`VulkanPathEnvironmentNee` and the deterministic CPU reference
`evaluate_path_environment_nee`. The compute pass consumes triangles, incoming
rays, hit records, per-triangle materials, flattened BVH nodes and primitive
indices, 48-byte environment samples, and writes one RGBA contribution per
path. Its push constants carry the four fixed batch/BVH counts.

For each surface hit, the shader face-forwards the geometric normal toward the
view, evaluates the same metallic-roughness diffuse/GGX BRDF and full mixture
PDF as the CPU reference, traces a scale-aware normal-offset BVH visibility
ray, and evaluates the environment estimator with balance-heuristic weight
`p_env / (p_env + p_bsdf)`. Occluded and below-hemisphere proposals write valid
zero contributions; primary misses write zero; malformed active records write
an alpha=-1 sentinel. The output is intended to be added to the current bounce
radiance before path-queue advancement.

Four unit tests cover visible contribution, occlusion, invalid inputs, and
shader reflection. The ignored Vulkan ray-query integration test checks an
occluded surface sample, a visible surface sample, and a primary miss against
the CPU reference on the local NVIDIA GPU, with Khronos validation enabled.
The complementary BSDF-proposal weight for escaped environment paths is now
implemented by a separate `VulkanPathEnvironmentMissMis` pass. Its four-buffer
contract consumes rays, hit records, per-path BSDF/environment solid-angle PDFs,
and the read/write bounce-radiance buffer. The 16-byte PDF record stores
`p_bsdf` and `p_env` in its first two floats and requires two zero reserved
floats. The pass applies `p_bsdf / (p_bsdf + p_env)` only to active miss records,
preserving hit radiance and inactive slots. Invalid PDFs or radiance produce
an alpha=-1 sentinel. `PathEnvironmentMissProposalPdfs`, its encoder, and the
CPU `path_environment_miss_mis_weight` reference validate the record contract.
The caller must supply densities from the exact matching BSDF and environment
sampling distributions, in solid-angle units, and dispatch this stage after
environment miss evaluation. Together with environment NEE's complementary
`p_env / (p_env + p_bsdf)` weight, both environment estimators now use the
balance heuristic. Emissive-triangle NEE and complementary BSDF-hit emitter weighting are
provided as separate stages; automatic multi-bounce orchestration remains outstanding.


Validation after the GPU environment NEE addition on 2026-11-29: `cargo fmt
--all -- --check`, `cargo clippy --workspace --all-targets --all-features -- -D
warnings`, and `cargo test --workspace --all-features` passed (603 passed, 0
failed, 9 ignored). The ignored `vulkan_ray_query` test was explicitly run with
`--ignored --nocapture` and passed on the local Linux/NVIDIA GPU with Khronos
validation enabled, including the visible/occluded environment NEE cases.
`git diff --check` passed. Other ignored Vulkan suites were not run as part of
this validation; other platforms and GPU vendors remain unverified.


## GPU complementary environment-miss MIS milestone (2026-11-29)

Added `path_environment_miss_mis.comp` and
`path_environment_miss_mis_gpu.rs`, exposing
`VulkanPathEnvironmentMissMis`, `PathEnvironmentMissProposalPdfs`,
`encode_path_environment_miss_pdfs`, and the CPU reference
`path_environment_miss_mis_weight`. The four-buffer compute stage reads the
current rays, hit records, one 16-byte per-path PDF pair (`p_bsdf`, `p_env`,
two reserved zero floats), and read/writes bounce radiance. For active misses
it applies `p_bsdf / (p_bsdf + p_env)` to the environment radiance. Surface-hit
radiance and inactive zero-direction slots are preserved; invalid records write
an alpha=-1 sentinel. The caller supplies the two solid-angle densities from
the same BSDF and environment proposal distributions used to generate the path.

The ignored Vulkan ray-query regression dispatches this stage after environment
miss evaluation and compares the weighted GPU radiance with the CPU balance
weight, while checking that hit radiance remains unchanged. Four focused unit
tests cover the formula, invalid PDFs, std430 encoding, and shader reflection.

Validation after the complementary environment-miss MIS addition on
2026-11-29: `cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets --all-features -- -D warnings`, and
`cargo test --workspace --all-features` passed (607 passed, 0 failed, 9
ignored). The ignored `vulkan_ray_query` test was explicitly run with
`--ignored --nocapture` and passed on the local Linux/NVIDIA GeForce 940MX
with Khronos validation enabled, including the complementary miss-MIS dispatch.
`git diff --check` passed. Other ignored Vulkan suites were not rerun, and
other platforms and GPU vendors remain unverified.


## GPU emissive-triangle NEE milestone (2026-11-29)

Added `path_emissive_nee.comp` and `path_emissive_nee_gpu.rs`, exposing
`VulkanPathEmissiveNee`, `PathEmissiveTriangleSample`,
`sample_path_emissive_triangle`, `encode_path_emissive_samples`, and the CPU
reference `evaluate_path_emissive_nee`. The sample ABI is 64 bytes (four
std430 vec4 values): sampled world-space position, unit geometric normal,
emitted linear RGB radiance, and area-domain proposal density. The density in
`pdf_area.x` includes the discrete emitter-selection probability. The helper
selects uniformly among emissive triangles and samples uniformly over the
selected triangle's area, matching the CPU path integrator's proposal and
returning `1 / (emitter_count * area)`. Sample generation remains caller-side;
the GPU stage consumes one prepared record per path.

The eight-buffer compute stage evaluates the same metallic-roughness diffuse/GGX
BRDF and full mixture PDF as the environment NEE shader, converts area PDF to
solid-angle density (`distance_squared * pdf_area / abs(dot(n_light, -wi))`),
traces a bounded BVH visibility ray ending before the sampled emitter, and
uses balance weight `p_light / (p_light + p_bsdf)`. It treats emissive triangles
as two-sided, consistent with `trace_path`. Visible, occluded, and miss cases
are covered; invalid active sample data produces the alpha=-1 sentinel.

Six unit tests cover the MIS contribution, occlusion reference, invalid records,
sample encoding, uniform-by-count/area proposal, and shader reflection. A new
ignored Vulkan regression creates a floor/emitter scene, dispatches the compute
stage on the local Linux/NVIDIA GPU with Khronos validation enabled, compares
the result with the CPU reference, and verifies a miss record remains zero.

This completes the emitter-proposal NEE contribution side. Complementary
weighting when a BSDF continuation hits an emitter is provided by the separate
`VulkanPathEmissiveHitMis` stage documented below. GPU-side emitter
selection/random point generation is provided by the separate GPU sampling
stage documented below; automatic multi-bounce orchestration remains outstanding.


Validation after the emissive-triangle NEE addition on 2026-11-29:
`cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets --all-features -- -D warnings`, and
`cargo test --workspace --all-features` passed (613 passed, 0 failed, 10
ignored). Both ignored tests in `vulkan_ray_query` were explicitly run with
`--ignored --nocapture` across this and the immediately preceding environment
MIS milestone; the new `emissive_triangle_nee_compute_matches_cpu_reference`
regression passed on the local Linux/NVIDIA GeForce 940MX with Khronos
validation enabled. `git diff --check` passed. Other ignored Vulkan suites,
other platforms, and other GPU vendors remain unverified.


## GPU complementary emissive-hit MIS milestone (2026-11-29)

Added `path_emissive_hit_mis.comp` and `path_emissive_hit_mis_gpu.rs`, exposing
`VulkanPathEmissiveHitMis`, `PathEmissiveHitMisInput`, its 32-byte encoder, and
the CPU reference `path_emissive_hit_mis_weight`. Each path record carries the
exact previous surface position before ray-origin offset, the BSDF solid-angle
PDF, and a primary/continuation flag. The six-buffer compute stage reads the
current ray and hit, resolves the emissive triangle and its area/geometric
normal, computes the competing uniform-emitter-area solid-angle PDF, and
weights only a dedicated unweighted emissive-contribution buffer by
`p_bsdf / (p_bsdf + p_light)`. Primary camera hits are left unchanged.

The emissive contribution is deliberately separate from total bounce radiance:
scaling a combined radiance buffer would incorrectly weight environment and
direct-light terms as if they were BSDF-hit emission. The caller must supply
exact previous surface positions and matching BSDF PDFs, maintain a separate
emissive contribution buffer, and add the weighted result to path radiance.
Emitter selection/random point generation is provided by the separate GPU
sampling stage documented below; automatic multi-bounce dispatch remains caller-owned.

Six focused unit tests cover the balance formula, primary-hit and grazing-hit
behavior, invalid geometry/PDF input, record encoding, and shader reflection. The new
ignored Vulkan regression dispatches the shader on the local NVIDIA GPU,
compares secondary-hit radiance with the CPU reference, confirms primary-hit
radiance is unchanged, and checks Khronos validation.

Validation after the emissive-hit MIS milestone on 2026-11-29:
`cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets --all-features -- -D warnings`, and
`cargo test --workspace --all-features` all passed. The workspace run reported
619 passed, 0 failed, and 8 ignored Vulkan integration tests. The new
`vulkan_emissive_hit_mis` ignored test was explicitly run with
`--ignored --nocapture` and passed on the local Linux/NVIDIA GeForce 940MX with
Khronos validation enabled. Both ignored tests in `vulkan_ray_query` were also
explicitly run and passed on that GPU. `git diff --check` passed. Other ignored
Vulkan suites, Windows/macOS, and other GPU vendors remain unverified.


## GPU emissive-triangle sampling milestone (2026-11-29)

Added `path_emissive_sample.comp` and `path_emissive_sample_gpu.rs`, exposing
`VulkanPathEmissiveSampler`, `PathEmissiveSampleParameters`,
`encode_path_emissive_random_samples`, and `decode_path_emissive_sample`. The
four-buffer compute stage consumes the scene's 48-byte triangle records,
32-byte material records, and one 16-byte random triplet per path; it writes
one 64-byte sampled-emitter record per path. It uses the same uniform discrete
emitter selection and uniform-area barycentric mapping as the CPU
`sample_path_emissive_triangle` reference. `pdf_area.x` is
`1 / (emitter_count * selected_triangle_area)`.

Invalid material data, malformed emissive geometry, invalid random samples,
and non-finite output produce an explicit negative-PDF error sentinel. A scene
with no emissive triangles produces an all-zero record, decoded as `None`; the
emissive NEE shader now treats that record as a zero contribution instead of
reporting an error. This keeps scenes without emissive geometry valid inputs.

The initial shader counts and selects emitters by scanning the full triangle
array per path, so its work is O(path_count * triangle_count). This is a
correctness-first implementation; a compact emitter table or prefix structure
is needed before scaling to large scenes. The caller still owns random-number
generation, descriptor/resource lifetime, and scheduling. The ignored Vulkan
regression compares sampled positions, normals, emitted radiance, and area PDFs
against the CPU reference and checks Khronos validation. The dedicated lavapipe
workflow now runs this regression and the complementary emissive-hit MIS
regression as separate required steps.

Three focused unit tests cover shader reflection, random-input validation,
and no-emitter/invalid readback decoding. The new `vulkan_emissive_sample`
integration regression was run on the local Linux/NVIDIA GPU with Khronos
validation enabled and passed. Automatic multi-bounce dispatch orchestration
remains outstanding.

Validation after the GPU emissive-triangle sampling milestone on 2026-11-29:
`cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets --all-features -- -D warnings`, and
`cargo test --workspace --all-features` passed. The workspace run reported
622 passed, 0 failed, and 12 ignored tests. The new
`vulkan_emissive_sample` regression passed when explicitly run with
`--ignored --nocapture`; the existing `vulkan_emissive_hit_mis` regression and
both `vulkan_ray_query` regressions also passed on the local Linux/NVIDIA GPU
with Khronos validation enabled. `git diff --check` passed. The other ignored
Vulkan suites, Windows/macOS, and other GPU vendors remain unverified.


## Path-queue buffer aliasing regression (2026-11-29)

Hardened `VulkanPathQueueStep::record` to reject any duplicate Vulkan buffer
handle among its four read bindings and three write bindings. The shader reads
all current-state arrays while writing next-state arrays; an aliased binding
would make the result dependent on invocation scheduling and could overwrite a
value before another invocation reads it. The validation is performed before
barriers, pipeline binding, or dispatch. Unit tests cover unique bindings and
duplicates in input/output and output/output positions. This closes one unsafe
configuration at the stage boundary; it does not replace the still-outstanding
owner for ping-pong allocation, descriptor rebinding, and multi-stage scheduling.


## First GPU path-queue ping-pong edge (2026-11-29)

Extended the ignored `vulkan_ray_query` integration regression beyond isolated
stage execution. After secondary-ray generation and the path-queue advancement
dispatch, it now rebinds the BVH query descriptor set to the queue output ray
buffer, dispatches a second BVH query, and compares every active queued path's
hit/miss result, primitive index, distance, and barycentrics against
`CpuBvh::trace`. Inactive queue slots are verified to remain misses. This
exercises the compute-write-to-compute-read dependency recorded by the queue
step, a descriptor-set rebind, a second compute dispatch, and a real alternate
ray buffer without CPU readback/re-upload between the queue step and second
query. The ignored regression passed on the local NVIDIA GPU with Khronos
validation enabled. The descriptor rebind and stage recording are still
explicit test/caller operations; automated ownership of ping-pong resources,
per-bounce stage sequencing, direct-light contribution composition, and
termination remains outstanding.

Validation after the path-queue ping-pong regression on 2026-11-29:

- `cargo fmt --all -- --check` — passed.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings` — passed.
- `cargo test --workspace --all-features` — 627 passed, 0 failed, 12 ignored.
- `cargo test -p z-ideal-runtime --all-features --test vulkan_ray_query -- --ignored --nocapture` — 2 passed, including the second-bounce ping-pong query.
- `cargo test -p z-ideal-runtime --all-features --test vulkan_emissive_sample -- --ignored --nocapture` — 1 passed.
- `cargo test -p z-ideal-runtime --all-features --test vulkan_emissive_hit_mis -- --ignored --nocapture` — 1 passed.
- `git diff --check` — passed.

The explicitly run Vulkan regressions used the connected local Linux/NVIDIA
machine with Khronos validation enabled. Other ignored Vulkan suites, Windows,
macOS, Ubuntu 24.04, and other GPU vendors were not validated in this run.


## GPU path-tracing dispatch planner milestone (2026-11-29)

Added `PathTraceDispatchPlan`, a deterministic CPU-side schedule for the
currently implemented GPU path stages. It emits one ray-query/transport
iteration per configured scattering depth plus the terminal surface/miss
evaluation iteration. The plan orders emissive-hit MIS, environment miss and
complementary miss MIS, environment/emitter proposal generation, both NEE
evaluations, secondary BSDF sampling, queue advancement, and optional Russian
roulette. Each record includes the bounce index and input/output ray-buffer
slot, so the queue/roulette ping-pong parity is explicit. The schedule ends
with one progressive-radiance accumulation stage after terminal query evaluation,
using the final fixed-index path radiance samples.

The planner validates non-empty queues and uses a bounded, fallible reservation
for its dispatch list. Unit tests cover empty queues, zero-bounce terminal-only
plans, max-depth handling through `PathTraceConfig`, roulette threshold
placement, terminal iteration behavior, and ping-pong parity. This is not a GPU
coordinator: it does not allocate or own GPU resources, build descriptors,
generate random streams, record command buffers, submit work, or discover early
termination. Callers still perform those operations and must ensure the planned
stage ordering matches the resources and data they provide.

The planner regression coverage now exhaustively iterates every supported bounce
depth and every valid one-based Russian-roulette threshold (plus roulette
disabled). For each generated plan it checks the exact stage sequence per
iteration, stable parity for read-only stages, alternating parity for queue and
roulette writes, a single final accumulation dispatch, and final-slot parity.
This is CPU schedule verification; it does not substitute for GPU execution
coverage of every multi-bounce combination.


The planner was then extended to include progressive radiance accumulation as
one final dispatch after all bounce iterations. Its test verifies the stage is
last and that it consumes the actual final ray-buffer parity after any roulette
transitions. Validation on 2026-11-29: `cargo fmt --all -- --check`,
`cargo clippy --workspace --all-targets --all-features -- -D warnings`,
and `cargo test --workspace --all-features` all passed (627 passed, 0 failed,
12 ignored); `git diff --check` passed. Vulkan integration tests were not
rerun for this planner-only change; the previous GPU validation results above
remain the latest GPU execution evidence.


## Persistent GPU path-queue storage milestone (2026-11-29)

Added `VulkanPathQueueResources`, a runtime-owned persistent resource bundle for
fixed-index path transport. It allocates two 32-byte ray arrays, two 16-byte
throughput arrays, two 16-byte accumulated-radiance arrays, one 64-byte
secondary-ray array, and one 16-byte current-bounce-radiance array per path.
All buffers are storage-capable, device-local, and explicitly zero-initialized
through one packed host-visible staging allocation and a synchronous transfer
submission. A transfer-to-compute barrier is recorded before the initialization
submission completes. The primary ray queue is initialized with an exact-size
staging upload and a second synchronous transfer submission. Slot accessors
correspond to the `PathTraceDispatchPlan` ping-pong parity.

The new ignored Vulkan integration regression checks actual allocations,
capacities, storage usage, parity-slot bounds, primary-ray initialization, and
rejection of a truncated initial queue. Unit tests cover record-size arithmetic
and deterministic zero initialization.

This is a resource-ownership slice, not an automatic coordinator. The caller
still owns stage-specific descriptor layouts/pools/leases, random and proposal
buffers, later command recording/submission, inter-dispatch synchronization,
and queue reuse. Initial allocation and primary-ray upload are synchronous and
wait for their own fences; this is intentionally simple rather than suitable
for per-frame streaming. Persistent descriptor management remains future work.


## Path queue descriptor binding milestone (2026-11-29)

Added exact descriptor-layout and descriptor-pool configuration helpers for
the seven-storage-buffer path-queue-step shader ABI. The binding helper selects
current and next ping-pong parity from `VulkanPathQueueResources`, writes the
secondary-ray, throughput, bounce-radiance, accumulated-radiance, and next-state
buffers in shader binding order, rejects invalid parity or incompatible layouts,
and returns a `DescriptorResourceLease` retaining all seven resources. The
lease prevents descriptor mutation while it is borrowed and the renderer
submission layer retains it through fence completion.

Unit tests verify the seven-binding layout and exact pool capacity. A Vulkan
integration test allocates the actual layout/pool/set, binds both ping-pong
parities, checks the retained resource count, and checks invalid-parity rejection.
The helper intentionally borrows caller-owned layout/pool/set objects; it does
not create a self-referential owner or claim to synchronize GPU work. Command
recording, barriers, submission, and lifetime of the layout/pool/set remain the
caller's responsibility.


## Path queue descriptor-set wrapper milestone (2026-11-29)

Added `VulkanPathQueueStepDescriptorSet`, a lifetime-correct owner for one
queue-step descriptor set. Construction borrows an externally owned descriptor
pool and layout, validates the exact seven-storage-buffer shader ABI before
allocation, and stores the set with those borrow lifetimes. `write_for_parity`
updates the set for either ping-pong slot and returns the existing seven-buffer
resource lease. This removes repeated raw allocation/binding boilerplate while
avoiding a self-referential object that would own a pool/layout and a set
borrowing those same fields.

The Vulkan integration regression now uses the wrapper to allocate and update
both parities, and verifies that invalid parity is rejected. The wrapper does
not own the pool or layout, add synchronization, or coordinate the other path
tracing stages.

Validation after the path queue descriptor-set wrapper milestone on
2026-11-29:

- `cargo fmt --all -- --check` — passed.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings` — passed.
- `cargo test --workspace --all-features` — 631 passed, 0 failed, 13 ignored.
- `cargo test -p z-ideal-runtime --all-features --test vulkan_ray_query persistent_path_queue_descriptor_set_retains_all_parity_resources -- --ignored --nocapture` — passed on the local Linux/NVIDIA GPU with Khronos validation enabled.
- `git diff --check` — passed.

Windows, macOS, Ubuntu 24.04, other GPU vendors, and the remaining ignored
Vulkan tests were not validated in this run. The repository already contained
uncommitted changes before this milestone; they were preserved and no commit
was created.


## Persistent path-queue dispatch integration milestone (2026-11-29)

Added `VulkanPathQueueStep::record_for_parity`, which takes the active
descriptor-set lease, persistent `VulkanPathQueueResources`, and current
ping-pong slot. It derives the secondary-ray, current throughput, bounce
radiance, current accumulated radiance, and three next-state buffers directly
from the resource bundle, and dispatches exactly `path_count` invocations. This
removes the need for callers to manually pass seven buffer references and a
separate path count. The caller must bind the descriptor set for the same
parity through `VulkanPathQueueStepDescriptorSet::write_for_parity`.

The existing ignored Vulkan descriptor integration test now creates the real
compute pipeline and records/submits the queue step through this convenience
path. It waits for the fence before releasing the descriptor lease, exercising
the descriptor/resource lifetime through actual GPU execution. The queue-step
recording path establishes host/compute visibility for its input buffers and
compute visibility for its outputs. It does not schedule the surrounding path
stages or own command submission.

Validation after the persistent path-queue dispatch integration milestone on
2026-11-29:

- `cargo fmt --all -- --check` — passed.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings` — passed.
- `cargo test --workspace --all-features` — 631 passed, 0 failed, 13 ignored.
- `cargo test -p z-ideal-runtime --all-features --test vulkan_ray_query persistent_path_queue_descriptor_set_retains_all_parity_resources -- --ignored --nocapture` — passed on the local Linux/NVIDIA GPU with Khronos validation enabled.
- `git diff --check` — passed.

The remaining ignored Vulkan integration tests, Windows, macOS, Ubuntu 24.04,
and other GPU vendors were not validated in this run. Existing uncommitted
work was preserved; no commit was created.


## Queue descriptor parity is now checked at dispatch (2026-11-29)

`VulkanPathQueueStepDescriptorSet::write_for_parity` now returns a
`PathQueueStepDescriptorLease` that retains the seven bound buffers and carries
the exact current ping-pong slot used to write the descriptor set.
`VulkanPathQueueStep::record_for_parity` accepts that typed lease and compares
its parity tag with the requested slot before recording barriers, pipeline binds,
or dispatch commands. A mismatch returns
`PathQueueStepError::DescriptorParityMismatch`; callers no longer need to rely
only on a documentation precondition to keep descriptor selection and planner
parity synchronized. The underlying renderer lease continues to block descriptor
updates and retains resources through submission fence completion.

The Vulkan regression deliberately passes a parity-zero lease with a parity-one
request, verifies the structured error, then records and submits the valid
parity-zero dispatch using the same still-live lease. This confirms rejection
happens before command recording mutates the command buffer. This hardens the
queue-step boundary but does not yet coordinate descriptor parity for the other
path-tracing stages or provide a full planner-driven command recorder.


## Queue advancement now consumes a planner entry (2026-11-29)

The persistent queue-step descriptor and recording APIs now have plan-aware
entry points. `VulkanPathQueueStepDescriptorSet::write_for_plan_dispatch`
accepts a `PathTraceDispatchPlan` and dispatch index, verifies the plan's path
count matches `VulkanPathQueueResources`, requires the selected stage to be
`PathQueueAdvance`, and checks that its input/output parity is a valid
zero-to-one or one-to-zero transition. It writes descriptors for the planned
input slot and returns the parity-tagged resource lease.

`VulkanPathQueueStep::record_plan_dispatch` repeats the plan/resource/stage
validation at the command-recording boundary and delegates to the existing
queue-step recorder. The lease's parity is checked before command recording.
The API therefore avoids callers manually translating a planner entry into a
slot number and rejects an out-of-range index, wrong stage, invalid parity, or
path-count mismatch with a structured error.

The Vulkan regression now builds a real `PathTraceDispatchPlan`, locates its
queue-advance entry, verifies wrong-stage and wrong-path-count rejection,
records the selected planned queue step, submits it, and waits for completion.
This is a vertical integration of the planner with the queue-advance stage; it
does not claim a full planner-driven recorder. Ray queries, shading, sampling,
MIS, roulette, and accumulation still require their own stage-specific
descriptor/resource adapters and explicit inter-stage synchronization.


## Compact GPU emissive-triangle lookup milestone (2026-11-29)

Replaced the per-path full-scene emitter counting and selection scans with a
compact u32 index table. `encode_path_emissive_triangle_indices` validates the
complete material array, validates geometry for every emissive triangle, checks
matching BVH/material counts, and emits original triangle indices in source order.
The emissive sampler now has five storage-buffer bindings: triangle records,
material records, random samples, compact emitter indices, and output records.
`PathEmissiveSampleParameters` carries `emitter_count` in the former reserved
ABI slot. The shader chooses one index directly, bounds-checks it, validates
the selected material and triangle geometry, and computes the same uniform
emitter-selection/uniform-area PDF as before. The per-path selection/evaluation
work is now O(1), or O(path_count) for a dispatch, following an O(triangle_count)
CPU table build; table storage is four bytes per emitter. The caller must keep
the table consistent with the uploaded triangle/material ordering and rebuild
it when emissive assignments or triangle ordering change.

Unit coverage checks stable source indices, empty tables, invalid materials,
and five-binding shader reflection. The ignored Vulkan sampling regression
was updated for the new descriptor ABI and passed on Linux/NVIDIA with
Khronos validation enabled; it continues comparing GPU samples against the
CPU reference and checks the no-emitter path.



## Plan-aware BVH ray-query recording milestone (2026-11-29)

Added `VulkanBvhRayQueryRenderer::record_plan_dispatch`. It validates that the
selected planner entry exists, is a `BvhRayQuery` stage, has a legal input ray
slot, and matches the ray count represented by the plan. Invalid stages and
path-count mismatches are rejected before any commands are recorded. The
caller must bind the descriptor set to the ray buffer selected by the planned
input parity and retain both the descriptor lease and immutable BVH resource
owner through submission.

The plan-aware query path now makes hit records visible to both subsequent
compute shader reads and host reads. This is necessary for the planned
compute-only sequence: a host-read-only destination dependency would not make
shader writes available to the next compute stage. The existing standalone
`record` API retains its compute-to-host visibility behavior.

The ignored `vulkan_ray_query` integration regression now builds a real
terminal-only dispatch plan, verifies wrong-stage and path-count rejection,
records its BVH query entry, submits the command buffer, waits for completion,
and compares GPU hits with the CPU BVH reference. The plan-aware method remains
a stage adapter: descriptor rebinding, input ray-slot selection, BVH upload
barriers, shading-stage orchestration, and submission remain caller-owned.


## Plan-aware direct-light NEE milestone (2026-11-29)

Added plan-entry adapters for environment and emissive-triangle next-event
estimation: `VulkanPathEnvironmentNee::record_plan_dispatch` and
`VulkanPathEmissiveNee::record_plan_dispatch`. They require the corresponding
`EnvironmentNee` or `EmissiveNee` stage, a valid non-writing ray-buffer parity,
and an exact match between the plan path count and the NEE parameter ray count.
Invalid indices, stages, parity metadata, and count mismatches are rejected
before the existing recorder records commands.

Both existing NEE recorders already publish output radiance to subsequent
compute reads and host reads. Their output dependencies are retained. The
Vulkan regressions now build actual terminal-bounce plans, verify wrong-stage
and path-count rejection, and execute the valid planned NEE dispatch before
comparing results with the CPU reference. The adapters do not own descriptors,
choose resources for the plan, or submit command buffers; a full stage
coordinator remains future work.


## Plan-aware proposal sampling milestone (2026-11-29)

Added plan-entry adapters to both proposal sampling passes:
`VulkanPathEnvironmentSampler::record_plan_dispatch` for luminance-weighted
environment sampling and `VulkanPathEmissiveSampler::record_plan_dispatch`
for emissive-triangle sampling. Each requires the matching `EnvironmentSample`
or `EmissiveSample` stage, unchanged and valid ray-buffer parity metadata, and
an exact match between the plan path count and the sample count. Invalid
indices, stages, and counts fail before command recording.

The emissive sampling Vulkan regression now records from a real plan and
checks wrong-stage and count-mismatch rejection before GPU execution. Its
GPU-generated samples continue to be compared against the CPU reference. The
environment sampling adapter is compile-checked in this pass; no dedicated
Vulkan environment-sampling integration regression currently exists. Both
adapters reuse the existing sampling recorders and barriers; descriptors,
resource selection, and command submission remain caller-managed.


## Plan-aware multiple-importance-sampling milestone (2026-11-29)

Added `VulkanPathEmissiveHitMis::record_plan_dispatch` and
`VulkanPathEnvironmentMissMis::record_plan_dispatch`. The adapters require the
matching `EmissiveHitMis` or `EnvironmentMissMis` plan stage, a valid unchanged
ray-slot parity, and a ray count equal to the plan's fixed path count. Invalid
indices, stages, parity metadata, and counts are rejected before command
recording. Existing recorders continue to validate buffer usage, capacity, and
non-aliasing and to publish radiance writes to subsequent compute and host
reads.

The emissive-hit MIS Vulkan regression uses a real dispatch plan, verifies
wrong-stage and path-count rejection, and executes the valid planned dispatch
before comparing GPU output with the CPU balance-heuristic reference. The
existing `vulkan_ray_query` integration regression now does the same for
environment-miss MIS: it rejects a non-MIS plan entry and a mismatched path
count before recording the valid planned dispatch, then compares weighted GPU
radiance with the CPU balance-heuristic reference. Both adapters leave
descriptor/resource selection and submission to the caller.


## Plan-aware continuation and roulette milestone (2026-11-29)

Added `VulkanSecondaryBounceRenderer::record_plan_dispatch` and
`VulkanPathRoulette::record_plan_dispatch`. The continuation adapter requires
a `SecondaryBounce` entry, matching fixed path count, a valid input slot, and
an unchanged output slot. The roulette adapter requires a `RussianRoulette`
entry, matching path count, valid input/output slots, and an actual ping-pong
transition. Both reject invalid indices, wrong stages, and count/parity
mismatches before invoking their existing recorders.

The ignored Vulkan ray-query integration regression now builds real plans for
both stages, checks wrong-stage and path-count rejection, and records the
valid planned dispatches. The GPU continuation and roulette outputs continue
to be checked against their existing CPU/reference expectations. These
adapters validate planner metadata only: callers remain responsible for
binding descriptors to the corresponding physical parity buffers, retaining
resources through submission, and ordering commands. They do not provide a
complete path-stage coordinator.


## Plan-aware progressive accumulation milestone (2026-11-29)

Added `VulkanProgressiveRadianceAccumulator::record_plan_dispatch`. It rejects
out-of-range dispatch indices, non-accumulation stages, path-count/pixel-count
mismatches, invalid ray parity, and parity-changing accumulation entries
before delegating to the existing recorder. The Vulkan BVH/first-bounce
integration regression now uses a real zero-bounce terminal plan for both
progressive samples and verifies wrong-stage and count mismatch rejection
before recording valid samples. Existing GPU readback checks still validate
accumulated sample counts and resolved radiance.

This remains a plan-validation adapter rather than a complete executor. The
caller must bind the final planned radiance parity, initialize persistent
accumulation state, insert dependencies between repeated accumulation
commands, retain descriptor/resource leases through submission, and submit
commands in plan order.


## Plan-aware environment-miss recording milestone (2026-11-29)

Added `VulkanPathEnvironmentMiss::record_plan_dispatch` to connect the
HDR-environment miss-evaluation pass to `PathTraceDispatchPlan`. The adapter
requires the selected entry to be `EnvironmentMiss`, checks the plan path count
against `PathEnvironmentMissParameters::ray_count`, and validates that the
stage preserves a legal ray-buffer parity. It rejects invalid metadata before
delegating to the existing Vulkan recorder, so the shader's buffer validation
and synchronization behavior remain unchanged.

The Vulkan ray-query regression now uses a real terminal-only plan for the
miss-evaluation dispatch and verifies rejection of a wrong stage and a
path-count mismatch before recording the valid dispatch. Descriptor bindings,
physical buffer selection, command ordering, and submission remain caller-owned;
this adapter does not establish that the supplied descriptors correspond to
the selected plan parity.


## Plan-aware environment-sampling Vulkan regression (2026-11-29)

Extended the real HDR environment importance-sampling Vulkan regression to use
`VulkanPathEnvironmentSampler::record_plan_dispatch` with a terminal-only
`PathTraceDispatchPlan`. The test verifies that a non-sampling stage and a
sample-count mismatch are rejected before recording, then dispatches the valid
`EnvironmentSample` entry and retains the existing GPU-versus-CPU checks for
direction, radiance, and solid-angle PDF.

The adapter checks plan metadata only. Environment pixels, CDF, random samples,
and output descriptors remain explicitly supplied by the caller; descriptor
contents, physical resource selection, command ordering, and submission are
not coordinated by the planner.

## Device-local path-queue storage milestone (2026-11-29)

Replaced the path-queue bundle's host-visible storage allocations with
`DEVICE_LOCAL` storage buffers carrying `TRANSFER_DST` usage. Construction
packs deterministic zero records into one host-visible staging buffer, records
all eight buffer copies and transfer-write-to-compute-read/write barriers in a
single compute-capable queue submission, and waits for its fence before
releasing the staging buffer and command pool. Initial primary-ray data now
uses a separate exact-size staging buffer and synchronous transfer submission;
it no longer attempts to map device-local memory. A missing compute-capable
queue and upload timeout are surfaced as structured resource errors.

The ignored Vulkan allocation regression now asserts device-local placement
and transfer-destination usage for every owned buffer, then performs the
primary-ray upload. The descriptor-retention Vulkan regression was also rerun
against the new device-local buffers. Both tests passed on the connected
Linux/NVIDIA GeForce 940MX system with validation enabled. The resource owner
still does not coordinate later dispatch submissions or queue reuse; callers
must preserve buffer/descriptor lifetimes and establish inter-dispatch
synchronization. Initial allocation and ray upload are deliberately synchronous
and should not be used as a per-frame streaming path.


## Device-local immutable BVH upload milestone (2026-11-29)

`VulkanBvhBuffers::upload` now creates device-local storage buffers for the
flattened BVH nodes, triangle records, and primitive-index array. The three
encoded payloads are packed into one host-visible staging allocation; one
compute-queue submission copies all three arrays and records transfer-write to
compute-shader-read barriers. The upload waits for its fence before staging
resources and the temporary command pool are released. Empty BVHs retain valid
minimum-size storage descriptors and are initialized with deterministic zero
records. The shader and descriptor ABI are unchanged.

The ignored Vulkan ray-query integration test now checks device-local memory
properties and transfer-destination usage for both empty and populated BVHs,
then continues to compare GPU query results and subsequent path stages with
the CPU reference. The upload is synchronous and intended for immutable scene
BVHs, not per-frame refits or streaming. The caller still owns query-ray/hit
buffers, descriptor leases, and command submission. Asynchronous BVH updates,
refit uploads, and a reusable upload scheduler remain future work.


## Russian-roulette radiance parity preservation (2026-11-29)

The planner treats a roulette dispatch as a ping-pong transition for the active
ray slot. The previous roulette shader only copied rays and throughput, leaving
the accumulated-radiance array in the pre-roulette slot. That made the next
queue-advance stage or final progressive accumulation read stale radiance when
roulette was enabled. Expanded the roulette shader ABI from five to seven
storage bindings: it now reads accumulated radiance from the input parity and
writes the same validated value to the output parity for surviving, terminated,
and already-inactive paths. Invalid radiance produces the same per-record error
sentinel as other invalid roulette inputs. The recorder validates storage usage,
capacity, non-aliasing, and host/compute visibility for both radiance buffers.

The Vulkan regression initializes distinct non-zero accumulated-radiance
records and checks that all values survive the roulette parity transition for
a survivor, a terminated path, and an inactive path. This closes the radiance
parity gap without changing the CPU roulette probability or throughput rule.


## Coherent path-queue parity views (2026-11-29)

Added `VulkanPathQueueResources::slot` and the borrowed `PathQueueSlot` view.
The view exposes the ray, throughput, and accumulated-radiance buffers together
under one validated slot index, returning `None` for any index outside the two
owned ping-pong slots. Queue-step descriptor construction now obtains both
current and next resource groups through these views instead of independently
indexing each buffer array. The planner's parity documentation now explicitly
covers rays, throughput, and accumulated radiance as one logical slot. This
makes accidental cross-parity combinations harder to express in callers that
consume multiple active-queue arrays; the Vulkan resource test checks the view
against each underlying buffer and rejects an out-of-range slot.

The view borrows the persistent resource owner and does not own GPU resources,
retain descriptor leases, or prove that submitted work has completed. Callers
must continue retaining the parent resource bundle through fence completion
and synchronizing writes before reusing either slot. Focused queue tests and
full workspace validation are recorded with this milestone.


## Plan-bound Russian-roulette descriptor leases (2026-11-29)

Added a dedicated seven-storage-buffer descriptor ABI for `path_roulette.comp`,
with `VulkanPathRouletteDescriptorSet` and `PathRouletteDescriptorLease`. The
plan-aware writer validates the selected dispatch is `RussianRoulette`, checks
the plan path count against the persistent queue, and binds input and output
rays, throughput, and accumulated radiance from the two `PathQueueSlot` views,
plus the caller-owned random-sample buffer. The lease retains all seven buffers
and records the selected parity and Vulkan buffer identities.

Added `VulkanPathRoulette::record_plan_dispatch_with_resources`, which checks
the plan entry, both parity slots, path count, queue-buffer identities, and
random-buffer identity before recording the stage. A descriptor lease written
for a different queue bundle is rejected before command recording. The caller
still owns the random sequence, inter-stage barriers, command ordering, and
submission/fence lifetime.

Validation includes a descriptor ABI unit test and an ignored Vulkan integration
test that constructs the descriptor set, records a planned roulette dispatch,
and verifies a lease from a different resource bundle is rejected.


## Plan-bound secondary-bounce descriptor leases (2026-11-29)

Added the six-storage-buffer descriptor ABI for `secondary_bounce.comp`,
including `VulkanSecondaryBounceDescriptorSet` and
`SecondaryBounceDescriptorLease`. The plan-aware descriptor writer selects the
active ray buffer from the dispatch's input parity and binds it with the
caller-owned triangle, hit, material, and random-sample buffers, plus the
persistent path queue's secondary-ray output buffer. The lease retains all six
resources and records the selected input parity and physical buffer identities.

Added `VulkanSecondaryBounceRenderer::record_plan_dispatch_with_resources`,
which validates the typed lease against the exact queue and scene buffers before
delegating to the existing plan-aware recorder. This prevents accidentally
using a descriptor set prepared for another queue bundle or scene inputs.
Input uploads, producer-to-compute dependencies, command ordering, and fence
completion remain caller responsibilities.


## Central path-trace execution and fence-backed retention (2026-11-29)

Added `PathTraceExecutionCoordinator` as the single ordered command-recording
path for every entry in `PathTraceDispatchPlan`. Callers provide a parallel
`PathTraceStageCommand` table containing each stage's pipeline, layout,
resource-retaining descriptor lease, push-constant payload, dispatch dimensions,
and declared buffer accesses. The coordinator rejects missing/extra commands,
stage-order mismatches, zero dispatch dimensions, invalid storage-buffer access
declarations, pipeline/layout mismatches, descriptor sets allocated from a
layout other than pipeline set zero, malformed or uncovered push-constant writes,
and descriptor leases whose retained buffer
identities do not exactly match the stage's declared resources. Buffer identity
inspection is provided by `DescriptorSetLeaseRef::buffer_ids`; non-buffer
resources are explicitly rejected by this buffer-only executor.

Inter-stage dependencies are derived centrally. A compute barrier is emitted for
write-to-read, read-to-write, and write-to-write hazards on the same Vulkan buffer;
read-to-read uses remain unordered. The coordinator binds each stage's pipeline
and descriptor lease, writes its push constants, and records its dispatch in plan
order. The renderer's command recording retains the bound pipelines, descriptor
leases, and their referenced buffers in the executable command buffer. The
existing `VulkanQueue::submit` / `VulkanSubmission` fence contract therefore
keeps those resources alive until completion rather than requiring callers to
manually hold every descriptor lease through a synchronous wait.

This closes the central recording, buffer-hazard, descriptor-identity, and
submission-retention gaps for a single compute queue. Callers still prepare the
stage-specific pipeline/descriptor/push-constant metadata and must declare every
descriptor buffer. First-use host-write and transfer-write producers can be
declared per resource (`read_after_host_write`, `read_write_after_host_write`,
`read_after_transfer_write`, and `read_write_after_transfer_write`); the
coordinator emits the matching producer-to-compute barrier before that resource's
first planned use. Subsequent uses are tracked as compute accesses. Cross-queue
semaphore/ownership transfers and image/sampler descriptor resources remain
explicit caller responsibilities.
Unit tests cover hazard classification and stable plan indexing. The ignored
`vulkan_path_trace_execution` regression was also run on the available Vulkan
host: it records every stage kind in a one-bounce/roulette plan through a
validation-enabled compute pipeline, rejects a descriptor lease from a different
buffer, checks the final increment count after fence completion, and reports no
Khronos validation errors. This validates the coordinator's command/barrier/
descriptor/fence plumbing; an end-to-end run using every production path-stage
shader and its real scene descriptors remains a separate integration milestone.


## Stage descriptor identity validation follow-up (2026-11-30)

Extended exact descriptor-resource identity validation beyond roulette and
secondary-bounce recording. Environment miss and miss-MIS, environment sampling
and NEE, emissive sampling and NEE, emissive-hit MIS, and progressive radiance
accumulation now compare the unique retained storage-buffer handle set in the
resource lease against the explicit buffer arguments before recording. Missing,
extra, or unexpected non-buffer descriptor resources return a structured
stage-specific descriptor mismatch error. Duplicate descriptor bindings to one
physical buffer are normalized consistently with the central coordinator.
Progressive accumulation now accepts its sample buffer explicitly, making all
three shader bindings part of the validation contract rather than leaving the
sample input opaque inside the lease. Shared tests cover duplicate-binding
normalization and missing/extra/non-buffer rejection; the Vulkan coordinator
regression exercises an actual mismatched resource lease and late-table
preflight. The plan-aware BVH query adapter also takes the selected ray buffer explicitly
and validates the exact five-buffer descriptor identity set: the three immutable
BVH arrays, planned ray input, and hit output. Its Vulkan regression now rejects
a deliberately substituted hit buffer before recording, then validates the
correct descriptor/resource combination.


## Path dispatch workgroup sizing helper (2026-11-30)

Added `PathTraceDispatchPlan::workgroups_1d(local_size_x)` so stage-binding
code can derive the X workgroup count from the plan's fixed path count using
the shader's reflected local X size. It rounds up for partially filled final
workgroups and returns a one-dimensional dispatch shape. A zero local size is
rejected with `InvalidLocalWorkgroupSize`; callers remain responsible for
supplying the correct reflected local size and shaders remain responsible for
bounds-checking inactive invocations. Unit coverage exercises exact and rounded
division, several local sizes, and the invalid zero-size case. This is a small
production-binding primitive, not automatic construction of stage descriptors
or a full production path-tracing submission.


## Centralized first-use producer visibility (2026-11-30)

Extended `PathTraceResourceAccess` with explicit first-use declarations for
host-written and transfer-uploaded buffers, in both read-only and read/write
forms. The coordinator imports that producer stage/access into its preflighted
barrier schedule: HOST_WRITE-to-compute or TRANSFER_WRITE-to-compute is emitted
once, before the buffer's first planned use. Later dependencies for the same
buffer are derived from its preceding compute access, so the initial producer
metadata is not replayed at every stage. Duplicate declarations for one buffer
may merge access masks, but conflicting producer declarations are rejected during
preflight.

The coordinator Vulkan regression now marks its host-initialized storage buffer
with `read_write_after_host_write`, exercising the host-to-compute barrier in a
validation-enabled submission. Unit coverage verifies host, transfer, and later
compute dependency selection. This does not provide cross-queue semaphores or
queue-family ownership transfers; those still require explicit external
synchronization and remain outside the single-queue coordinator.


## Reflected compute workgroup sizing (2026-11-30)

Extended shader reflection with `ShaderReflection::local_workgroup_size`, parsed
from SPIR-V `OpExecutionMode LocalSize`. Compute modules must expose one
non-zero local invocation size; non-compute modules expose `None`. Added
`PathTraceDispatchPlan::workgroups_for_shader`, which reads this reflection and
computes rounded-up X workgroups for the fixed path count. It rejects non-compute
shaders and non-one-dimensional local layouts (`local_size_y` or `local_size_z`
other than one), matching the path shaders' X-indexed invocation contract. Tests
cover SPIR-V reflection and plan-derived dispatch sizing. This removes the need
for stage-binding code to hand-copy local-size constants, but callers still supply
the actual stage pipeline, descriptors, push constants, resources, and reflected
shader used for each dispatch.


## Coordinator derives dispatch dimensions from pipeline reflection (2026-11-30)

VulkanComputePipeline::local_workgroup_size() now exposes the local
invocation dimensions of the SPIR-V shader module retained by that pipeline.
PathTraceStageCommand no longer accepts caller-supplied workgroup dimensions.
During whole-plan preflight, PathTraceExecutionCoordinator derives the
one-dimensional dispatch count from the plan's fixed path count and the
pipeline's reflected X local size. Missing local-size metadata, zero X size,
or Y/Z dimensions other than one are rejected before any command is recorded.
The rounded-up final workgroup may contain inactive lanes, so shader path-count
bounds checks remain required. This removes one more duplicated stage-binding
input and ensures the central executor uses the exact shader interface attached
to the pipeline.


## Plan-derived stage command construction (2026-11-30)

PathTraceStageCommand::for_dispatch now constructs each command from the
dispatch plan and its index. The constructor derives the stage identity from
the plan entry; callers provide the pipeline, descriptor lease, push constants,
and declared resources, but no longer provide a separate stage or pipeline
layout. Each command retains its originating dispatch index, and recording
checks both that index and the planned stage. This rejects reordering even
when two entries share the same stage at different bounce depths. Recording
always uses the exact layout retained by the supplied compute pipeline. An
out-of-range dispatch index returns DispatchIndexOutOfRange. The
Vulkan coordinator regression now exercises the out-of-range constructor case
alongside the existing descriptor identity and preflight checks. Unit coverage
also verifies that repeated-stage commands cannot be swapped across plan indices.

This narrows metadata duplication but does not yet build real stage pipelines
or descriptor leases from the path-queue resource bundle. Production stage
binding and end-to-end multi-bounce execution remain outstanding.


## Reflected push-constant payload validation (2026-11-30)

`VulkanComputePipeline::push_constant_size` exposes the push-constant block
size reflected from the shader module retained by the pipeline. The path-trace
coordinator now requires every command payload to match that size exactly.
A missing payload for a shader that declares a block, excess bytes, or a
payload for a shader with no block is rejected during whole-plan preflight.
Non-empty payloads must additionally be four-byte aligned, target the compute
stage, and be fully covered by the pipeline layout ranges. This closes a gap
where a byte slice could fit a layout while still disagreeing with the actual
shader ABI. Unit and Vulkan coordinator regressions cover both missing and
malformed payloads.


## Central stage-to-pipeline registry (2026-11-30)

`PathTracePipelineSet` holds one retained compute pipeline for each of the
thirteen supported path stages in a documented stable order.
`PathTraceStageCommand::for_dispatch` now takes this registry instead of an
arbitrary pipeline reference; it selects the pipeline using the stage at the
requested plan index. This prevents accidentally pairing a stage's descriptor
lease with a different stage pipeline. Unit coverage asserts that all twelve
stage variants map to unique registry slots, and the Vulkan coordinator test
constructs commands through the registry. `PathTraceDispatchStage::ALL` is the
single public stage-order list used by the pipeline and descriptor setup helpers.


## Complete stage pipeline and descriptor arena setup (2026-11-30)

Added `compile_path_trace_shader_modules`, which compiles and creates all thirteen
Vulkan compute shader modules in the same stable order as
`PathTraceDispatchStage::ALL`. `PathTraceDescriptorLayoutSet::create_vulkan_layouts`
creates the matching Vulkan descriptor-set layouts, and
`create_pipeline_layouts` derives each pipeline's push-constant range from that
stage module's reflected ABI. `VulkanPathTracePipelines` then creates and owns all
thirteen compute pipelines while borrowing the shader-module and pipeline-layout
arrays that they depend on. Its `registry` method supplies the coordinator's
stage-indexed borrowed view. This avoids self-referential ownership while making
the module/layout/pipeline lifetime contract explicit.

Added `VulkanPathTraceDescriptorPools`, which creates one descriptor pool per
stage with capacity derived from the actual dispatch count in a plan. Stages not
used by a plan have no pool. `allocate_plan_sets` allocates one descriptor set per
dispatch and returns them in plan order; the pool set owns the underlying Vulkan
pools, while each set wrapper borrows its pool and matching layout. Resource leases
must still be attached to recorded commands so referenced buffers survive until
the submission fence completes.

Added `PathTraceSceneBindings`, a validated, stage-independent map of caller-owned
scene and sampling buffers. It rejects duplicate semantic roles and all roles
owned by the persistent ping-pong queue. `PathTraceStageResources::from_plan_dispatch_with_scene`
selects only the resources required by a stage's ABI, then injects the queue-owned
buffers selected by the plan's parity. Missing scene roles fail before descriptor
writes. The existing explicit per-stage resource constructor remains available.

Vulkan regressions now create all thirteen shader modules, descriptor layouts,
pipeline layouts, and compute pipelines; allocate descriptor sets for every
planned dispatch in a multi-bounce plan with roulette; and verify the shared scene
map's binding, duplicate-role, queue-override, and missing-role behavior. These
checks run with the Khronos validation layer and passed on the available Vulkan
runner. A further regression builds the complete two-scattering-event plan with
roulette enabled, allocates every stage descriptor set, resolves every dispatch
from one shared scene map plus the persistent queue, and records the complete plan
through the real thirteen-pipeline registry. The test uses initialized storage
buffers to validate descriptor identity, push-constant coverage, command ordering,
and derived barriers; it deliberately does not submit the synthetic scene data for
shader execution. The final GPU image versus CPU integrator comparison and
end-to-end populated-scene upload/execution remain open.


## Primary path-queue initialization (2026-11-30)

Added `VulkanPathQueueResources::write_primary_paths` as the correct initial
state transition for a path-tracing invocation. It requires exactly one
validated renderer `Ray` per fixed queue slot and packs three arrays into one
staging allocation: 32-byte GPU rays, 16-byte unit-throughput records
`(1, 1, 1, 0)`, and 16-byte zero-radiance records. One transfer submission
copies the arrays into parity slot zero and establishes transfer-write to
compute read/write visibility before waiting for the fence. The existing
`write_initial_rays` remains a lower-level ray-query helper; it deliberately
does not claim to initialize the other path-state arrays.

Unit tests verify the std430 byte offsets and values for two paths and reject
mismatched ray counts. A validation-enabled Vulkan integration test exercises
the packed upload and reports no validation errors. This closes the primary
queue initialization gap, but it does not yet provide random-stream generation,
all scene/transient resource uploads, complete stage parameter binding, GPU
submission of the full multi-bounce plan, or final-image comparison against
`trace_path`.


## Persistent path-trace scene uploads and stage parameters (2026-11-30)

Added VulkanPathTraceSceneResources as the retained owner for immutable scene
inputs shared by all stages in one render invocation. It validates that the
PathMaterial array exactly matches the original CpuBvh triangle order, reuses
VulkanBvhBuffers for flattened nodes/triangles/primitive IDs, and uploads
materials, linear HDR environment texels, normalized high/low environment CDF
entries, and compact emissive triangle indices into device-local storage.
Empty emitter tables still receive a valid four-byte storage allocation while
the exposed emitter count remains zero. Upload staging memory, command buffers,
and command pools remain alive until their transfer fences signal. The owner
exposes validated semantic bindings for the seven immutable scene roles:
BvhNodes, Triangles, PrimitiveIndices, Materials, EnvironmentPixels,
EnvironmentCdf, and EmitterIndices. Per-path hits, random samples, NEE outputs,
and bounce-local radiance remain separate invocation resources. Previous-vertex
MIS state is owned by the persistent path queue and produced by secondary-bounce
sampling.

Added path_trace_stage_push_constants, which derives the exact 16-byte
push-constant payload for any planned stage from the dispatch plan and retained
scene. It centralizes BVH, triangle, primitive, emitter, environment, and path
counts; derives terminal-bounce environment-miss inclusion from the plan; and
applies the configured secondary-ray maximum distance and progressive reset
flag. The only caller-controlled stage values are max_ray_distance and
reset_accumulation. Invalid distances and dispatch indices are rejected.

Validation includes a Vulkan integration test that uploads a populated
one-triangle emissive scene and HDR environment, assembles the seven semantic
scene bindings, derives push constants for every dispatch in a multi-bounce
plan including roulette and terminal accumulation, and reports no Vulkan
validation errors. This is still resource and parameter preparation, not yet
full stage execution: per-bounce transient buffer allocation, random sample
scheduling compatible with the CPU integrator, full command submission, image
readback, and image comparison remain outstanding.


## Per-bounce previous-vertex state and environment-miss MIS (2026-11-30)

Extended persistent VulkanPathQueueResources with one 32-byte previous-vertex
record per path. Construction and every write_primary_paths call initialize
this state to the primary-camera sentinel. The secondary-bounce shader now writes
the exact unoffset hit position, the full diffuse/GGX mixture PDF, and a
previous-surface flag alongside its continuation ray. Invalid, missed, and null
continuations clear both outputs. The secondary-bounce descriptor ABI now has
seven storage bindings, and the typed recorder retains and validates both
outputs through the dispatch.

Environment-miss MIS no longer consumes an externally prefilled pair of PDFs.
It reads the queue-owned previous-vertex record and retained normalized
high/low environment CDF, maps the escaped ray direction to a lat-long texel,
and computes that texel's probability divided by its exact solid angle. Primary
camera misses retain full environment weight. A zero-probability environment
texel is valid and gives the BSDF proposal full weight. The environment-miss
evaluation shader now leaves surface-hit radiance untouched rather than clearing
contributions from earlier lighting stages.

The validation-enabled bvh_ray_query_and_first_bounce_compute_match_cpu_reference
Vulkan test exercises environment-miss evaluation, environment MIS against the
CPU environment PDF, secondary-bounce generation, and CPU/GPU comparison of
the produced previous surface position and BSDF mixture PDF. It passed on the
available Vulkan device with no validation-layer errors.

This closes the previous-vertex and environment-PDF producer gaps, but does not
complete full GPU path tracing. Generating and uploading GPU random streams
from the fixed packet schedule, submitting the complete multi-bounce plan, and
final-image comparison against trace_path remain outstanding.


## Fixed per-bounce random-input schedule (2026-11-30)

Added `PathBounceSamples` and `PathSampler::next_bounce_samples` as a fixed
ten-value packet for one surface event. Its stable slots are three environment
values, three emissive-light values, three BSDF values, and one roulette value.
The CPU reference now reserves the complete packet at each surface hit and
passes the corresponding slot explicitly to each sampling operation. Constant
environments use the first two environment values; HDR maps use all three.
Emitter-free scenes, terminal surfaces, and disabled roulette still reserve
their slots, preventing conditional stages from shifting the random inputs
assigned to later bounces.

The packet layout is now a stable CPU sampling contract. Added
`encode_path_bounce_sample_buffers` to validate packets and produce four
independent 16-byte-per-path std430 arrays for environment, emitter, BSDF, and
roulette descriptors. The encoder rejects non-finite or out-of-range values
and preserves the stage slot ordering. `VulkanPathQueueResources` now retains four matching device-local sample
buffers and exposes `write_bounce_samples`, which validates and uploads one
packet per path through a single staging allocation and transfer submission.
The upload waits for its fence, so staging ownership is explicit. A validation-
enabled Vulkan integration test covers this upload path. The caller must upload
before recording the consuming bounce and must not overwrite the buffers while
an earlier dispatch can still read them. Automatic per-bounce orchestration,
submission of the complete plan, and final CPU/GPU image parity remain open.


## Deterministic GPU bounce-packet generation (2026-11-30)

Added `generate_path_bounce_samples`, which builds one fixed ten-value packet
for each path slot at a selected progressive sample and zero-based bounce. Its
PCG seed and sequence derivation match the CPU reference image sampler. To
produce bounce `n`, it advances each path's sampler through the preceding `n`
fixed packets and reserves the next packet. This means the GPU input schedule is
not dependent on thread scheduling or conditional shader-stage execution, and
its values correspond to the same per-pixel CPU stream. Empty path sets and
host allocation failures are reported.

`VulkanPathQueueResources::generate_and_write_bounce_samples` now combines this
generation with the existing synchronous staging upload, so callers can request
a specific progressive sample/bounce without constructing packet arrays. Unit
tests compare generated packets with independently advanced CPU reference
streams for multiple paths and bounces, and the validation-enabled Vulkan
upload test exercises both explicit packet upload and generated packet upload.

This provides deterministic sample generation and transfer, but the caller
still schedules each upload around dispatch execution. Complete multi-bounce
command orchestration, submission/fence ownership across the full plan, GPU
radiance readback, and quantitative CPU/GPU image comparison remain outstanding.


## Full-plan queue submission and fence lifetime regression (2026-11-30)

The real-pipeline multi-bounce integration regression now submits the complete
plan-recorded primary command buffer to the compute queue and waits on its
fence, instead of ending recording and immediately dropping the executable
command buffer. The test keeps the descriptor-set arena and leases, scene and
queue buffers, stage resource maps, pipeline registry and owners, shader
modules, pipeline layouts, and descriptor layouts alive until the submission
fence reports `Signaled`. It then releases the submission before dropping the
external owners. This exercises the renderer's fence-backed retention path
across all planned stage dispatches and validates the full command stream under
Khronos validation.

This closes the previous record-only gap for submission and lifetime ordering.
The current fixture still uses zero-filled synthetic scene-role buffers and
zero-valued stage parameters; it validates command execution and ownership,
not physically meaningful radiance. Per-bounce sample-buffer versioning and
readback/quantitative comparison with `trace_path` remain outstanding.


## Bounce-local random-input ownership and semantic descriptor binding (2026-11-30)

`VulkanPathQueueResources::new_for_plan` now allocates a distinct set of
environment-proposal, emissive-proposal, BSDF-continuation, and roulette random
input buffers for every query iteration (`max_bounces + 1`). The queue owner
retains all sets through submission completion. The indexed upload API writes
the deterministic CPU-compatible sample packet into the matching bounce set,
so later uploads cannot overwrite data referenced by earlier dispatches in the
same command buffer. The original `new` and first-bounce accessors remain
available for single-bounce callers.

The reflected semantic binding schema now distinguishes the four random-input
roles instead of using one ambiguous `RandomSamples` role. Plan-based resource
resolution selects the role-specific buffer using the dispatch's zero-based
bounce index for environment sampling, emissive sampling, BSDF continuation,
and Russian roulette. The complete-plan Vulkan regression uploads deterministic
samples for every planned bounce before recording, and a dedicated regression
checks that each stage resolves to the correct distinct buffer for each bounce.

This closes the random-input overwrite/binding gap for full-plan submission.
Scene resources in the existing complete-plan fixture are still synthetic;
physical GPU radiance comparison against `trace_path` remains outstanding.


## Scene-backed terminal GPU radiance readback and CPU reference comparison (2026-11-30)

Added the ignored Vulkan regression
`complete_gpu_path_radiance_matches_cpu_trace_path_reference`. It uploads an
actual CPU BVH, source-ordered material array, and constant linear environment;
initializes three primary paths; derives all terminal-stage push constants from
the real scene and plan; builds reflected descriptors for every planned stage;
records the complete zero-scattering terminal plan through the coordinator;
submits it and waits for the fence; and reads the final resolved linear RGB
records from host-visible storage. Two rays hit the emissive triangle and one
misses to the environment. Each GPU channel is compared against an independent
CPU `trace_path` result with a 1e-4 absolute tolerance, and the resolved alpha
marker is validated. Khronos validation errors are rejected.

This is the first scene-backed end-to-end GPU radiance parity slice, covering
primary emissive hits and environment misses through terminal accumulation. It
does not yet validate secondary scattering, Russian roulette, non-terminal
queue advancement, environment/emitter NEE with nonzero BSDF response, or
progressive multi-sample accumulation. The full multi-bounce submission test
continues to validate stage ordering and retained ownership independently.


## Scene-backed secondary-bounce GPU radiance parity (2026-11-30)

Added the ignored Vulkan integration regression
`complete_gpu_secondary_bounce_radiance_matches_cpu_trace_path_reference`.
It submits the complete one-scattering-event plan against an uploaded CPU BVH,
a diffuse material, and a constant one-texel lat-long environment. Three
fixed-index paths cover primary surface hits and a primary environment miss.
The surface-hit paths exercise environment NEE, BSDF continuation, non-terminal
radiance accumulation, ping-pong queue advancement, and terminal secondary-ray
environment misses. The primary-miss path verifies that already accumulated
environment radiance survives the non-terminal queue step.

The CPU comparison uses `trace_path_with_environment_map`, not the constant-
environment convenience API, so both sides consume the same lat-long proposal
and deterministic sample mapping. Each resolved RGB channel is compared with
an absolute tolerance of 1e-4, the resolved alpha marker is checked, and the
test rejects Khronos validation errors. The regression passed on the available
Vulkan device.

This test exposed an inactive-slot issue: after a path terminated, the queue
step wrote a zero-direction ray, but later planned stages still dispatched that
fixed slot and correctly rejected the malformed ray. `path_queue_step.comp` now
writes a finite sentinel ray for inactive slots while keeping throughput zero.
The later stages can therefore validate their inputs, and zero throughput
ensures that sentinel work contributes no radiance. The test includes a primary
miss to guard this queue-advance behavior.

This advances end-to-end numerical parity through one diffuse scattering event
and queue advancement. Russian-roulette parity, nonzero emissive NEE, deeper
multi-bounce scenes, and progressive multi-sample accumulation remain open.


## Scene-backed Russian-roulette GPU parity (2026-11-30)

Added the ignored Vulkan integration regression
`complete_gpu_russian_roulette_radiance_matches_cpu_trace_path_reference`.
It reuses the scene-backed one-scattering fixture and enables Russian roulette
at the first scattering event. The GPU runs the complete plan, including
ping-pong queue advancement and roulette, then reads back resolved radiance.
The CPU comparison uses `trace_path_with_environment_map`; all resolved RGB
channels must match within 1e-4 absolute tolerance. The deterministic sample
fixture additionally asserts that at least one path survives roulette and at
least one path terminates, so both branches are covered by the same test.

This uncovered a contract mismatch between queue advancement and roulette:
inactive slots now carry a finite sentinel ray so later planned stages can
validate fixed-index dispatches, while the roulette shader previously required
inactive input rays to be all-zero and emitted another zero ray. The roulette
shader now validates the finite sentinel for zero-throughput slots and writes
the same sentinel on output, preserving zero throughput and accumulated
radiance. This keeps terminated paths inert while allowing subsequent stages
to validate their input records.

The Vulkan regression passed on the available device, including Khronos
validation inspection. Roulette's survival and termination behavior is now
covered end-to-end against the CPU reference for this one-scattering fixture.
Deeper-scattering roulette, emissive next-event estimation parity, and
progressive multi-sample accumulation remain outstanding.


## 2026-11-30 — Scene-backed emissive NEE parity

- Added `complete_gpu_emissive_nee_radiance_matches_cpu_trace_path_reference`, using a diffuse receiver and a separate emissive triangle in the uploaded BVH/material scene.
- The test uses a black environment and confirms the CPU path receives nonzero radiance while its secondary ray misses, isolating direct emitter sampling. It compares the complete GPU result against `trace_path_with_environment_map` at `1e-4` absolute tolerance per RGB channel.
- Fixed the GPU shadow-ray visibility limit: because the origin is offset along the geometric normal, the target emitter intersection advances by `epsilon / cos(theta)` along the light ray. The previous `distance - epsilon` limit could include the sampled emitter as a blocker and suppress direct-light NEE.
- The new scene-backed Vulkan parity test passes. Broader multi-bounce emitter configurations and progressive multi-sample image comparisons remain outstanding.


## 2026-11-30 — End-to-end two-sample progressive GPU parity

- Extended the scene-backed terminal path fixture into `complete_gpu_two_sample_progressive_radiance_matches_cpu_trace_path_reference`. It submits the complete planned GPU path twice for each fixed-index pixel, with sample indices 0 and 1.
- The first invocation resets accumulation; the second keeps the same accumulation and resolved buffers, resets only per-invocation scratch, rebuilds the descriptor/resource map, and inserts explicit compute-write to compute-read/write dependencies for persistent state.
- After both submission fences signal, the regression checks the GPU accumulation count is two and compares both accumulated sums and resolved averages against two independently seeded CPU `trace_path` evaluations at `1e-4` absolute tolerance.
- The fixture uses deterministic terminal emissive hits and environment misses. This validates repeated full-plan submission, sample-index progression, persistent-state ownership, synchronization, and averaging; it does not yet demonstrate stochastic image convergence or multi-bounce progressive accumulation.


## Vulkan CI coverage for complete path-tracing execution (2026-11-30)

- Added the ignored `vulkan_path_trace_execution` integration suite to the existing Mesa lavapipe / Khronos validation workflow. CI now exercises the complete planned path-tracing stage sequence, queue resources, scene-backed GPU readback, and the CPU-reference parity regressions rather than relying only on the separate first-bounce ray-query suite.
- The suite remains explicitly hardware/ICD-gated and is invoked with `--ignored --nocapture`, matching the workflow's other Vulkan integration tests. The local Vulkan run is used to verify the same command before relying on CI.


## Cross-platform native validation (2026-11-30)

- Added `.github/workflows/native-platform-validation.yml` with Ubuntu 24.04, Windows 2025, and macOS 15 runners. Each runner checks formatting, runs workspace Clippy with all targets/features and warnings denied, and executes the all-feature workspace tests.
- Linux installs the window-system development headers required by the native editor/runtime dependencies before building. Vulkan hardware/validation coverage remains in the separate lavapipe workflow.
- This makes the documented Box3D desktop support matrix an automated build-and-test gate; actual hosted-runner results will be known when the workflow executes in CI.


## glTF mesh-instance inspector editing (2026-11-30)

- Extended the editor's glTF Node inspector to select among the mesh indices in the currently imported source asset and to remove a `GltfMeshInstance` component. The source URI and source-node index remain read-only, avoiding an unsupported reassignment that could point at unrelated node metadata.
- Mesh-index changes are validated against the imported asset before the scene snapshot is committed; invalid or unavailable source assets leave the previous component unchanged. Both edits participate in the existing bounded scene undo/redo history.
- Added an editor regression covering missing source assets, out-of-range mesh indices, unchanged scene state after invalid edits, component removal, and undo/redo restoration.
- Validation: the targeted editor-app regression passed. Full workspace formatting, Clippy, and test validation is run for this follow-up.

## Bounded source asset change tracking (2026-11-30)

- Added `AssetChangeTracker` to `z-ideal-assets`. It fingerprints caller-supplied project-relative source URIs by content, so same-size changes are detected without relying on filesystem timestamp resolution.
- The scan rejects duplicate URIs, symlinks in any path component, non-regular files, paths outside the canonical project root, oversized files, and aggregate read-budget overruns. A scan is transactional: read/validation failure preserves the previous snapshot instead of emitting false removals.
- Added deterministic added/modified/removed events and regression tests for same-size edits, deletion, no-op scans, failed-scan rollback, duplicate paths, per-file and aggregate limits, and symlink rejection.
- Validation: `cargo fmt --all -- --check`, `cargo test -p z-ideal-assets --all-features` (37 unit tests and 21 importer integration tests), and `cargo clippy -p z-ideal-assets --all-targets --all-features -- -D warnings` passed.
- This is the change-detection primitive only. Editor polling, importer replacement, scene-instance reconciliation, and dependency-driven reimport remain outstanding; no automatic reimport is claimed.

## Physical-GPU Vulkan validation and inactive queue sentinel parity (2026-11-30)

- Ran the ignored Vulkan runtime integration suites with `VK_LAYER_KHRONOS_validation` enabled on both locally installed physical devices: Intel HD Graphics 620 (Mesa 26.3.1) and NVIDIA GeForce 940MX (driver 580.196.07).
- On each device, all 29 ignored runtime Vulkan integration tests passed: emissive hit MIS, emissive sampling, 17 complete multi-bounce/progressive path-tracing tests, five ray-query/queue tests, four scene/PBR/shadow tests, and SSAO.
- On each device, both renderer offscreen integration tests also passed: HDR environment upload and deterministic triangle draw/copy/readback. The renderer offscreen test exercised the Intel shared graphics/transfer queue and NVIDIA distinct graphics/transfer queue ownership path.
- The broader run exposed stale assertions in the ray-query/roulette integration test: terminated fixed-index slots are intentionally represented by a finite +Z sentinel ray with zero throughput, not an all-zero ray. The fixture now supplies that sentinel for an already-inactive input, and assertions verify the sentinel ABI while retaining radiance and zero throughput. This preserves the shader's documented invariant and fixes the test rather than weakening validation.
- Validation: `cargo fmt --all -- --check`, full workspace Clippy with all targets/features and warnings denied, and `cargo test --workspace --all-features` passed. The workspace test command leaves hardware-only Vulkan tests ignored by default; the commands above explicitly ran the hardware suites on both GPUs.
- Platform scope: these physical-GPU runs are on Linux only. Windows/macOS GPU execution and additional vendor/architecture coverage still require dedicated hardware runners; the existing cross-platform CI workflow does not substitute for those runs.


## Editor asset-change polling milestone (2026-11-30)

The editor now establishes an initial bounded asset fingerprint snapshot when
it starts and polls supported files under assets/ every two seconds. Added,
modified, and removed source URIs are surfaced in the Assets panel. Since the
fingerprint is content-based, same-size edits are detected. Failed scans retain
the prior committed snapshot. The existing bounded browser scan and the asset
tracker both reject symlinks and out-of-project paths.

This is detection and notification, not hot reload. Imported glTF scene entities
continue referencing their existing source URI and mesh/material indices. The
editor does not replace cached imports or mutate scene instances automatically;
that requires a transactional reconciliation design. Polling currently hashes
sources synchronously on the UI thread, with default 64 MiB per-file and 512 MiB
aggregate read limits, so a background worker or filesystem notification
backend is still needed for large projects. FNV-1a is a change fingerprint, not
a cryptographic integrity primitive.

Validation on 2026-11-30: editor app tests passed (27/27),
`cargo fmt --all -- --check` passed, workspace Clippy with all targets/features
and warnings denied passed, `cargo test --workspace --all-features` passed, and
`git diff --check` passed. Hardware-only Vulkan tests remain ignored by the
ordinary workspace test command and must be run explicitly on GPU runners.


## Graphics-pipeline lifetime decoupling milestone (2026-11-30)

VulkanGraphicsPipeline no longer borrows the shader modules or render-pass
wrapper used to create it. Pipeline creation still validates both shader
interfaces and the render-pass subpass, then stores the render-pass compatibility
signature alongside the pipeline and retains the pipeline layout. Command
recording validates the active render pass against that signature. The temporary
shader modules and creation render pass can therefore be destroyed immediately
after pipeline creation, and the pipeline can be recorded in a distinct but
compatible render pass. This removes unnecessary lifetime coupling and provides
the resource-lifetime contract needed for resize-compatible pipeline reuse.

The pipeline layout and all descriptor-set layouts referenced by it must still
outlive the pipeline. The runtime PBR adapter still constructs shader modules,
layouts, descriptors, and pipelines in its per-frame path; no application-owned
persistent PBR pipeline/layout/descriptor cache is claimed by this change.

Validation: `cargo fmt --all -- --check`, workspace Clippy with all targets/features
and warnings denied, `cargo test --workspace --all-features`, and `git diff --check`
all passed. Renderer/runtime Vulkan integration targets compile. The offscreen triangle integration test
was run with Khronos validation enabled on Intel HD Graphics 620 (graphics and
transfer queue family 0) and NVIDIA GeForce 940MX (graphics family 0, transfer
family 1). On both devices it successfully created the pipeline against a
temporary compatible pass, destroyed that pass and both shader modules, then
recorded and read back the expected image using the framebuffer's separate pass.



## Persistent PBR pipeline-cache milestone (2026-11-30)

The packaged runtime now owns device-scoped vertex/fragment `VulkanShaderModule`s
and one `VulkanPipelineCache` inside `PbrEnvironment`. Shader modules are created
once per runtime device rather than recreated on every frame. All four
opaque/blended and single-/double-sided PBR variants are created through
`VulkanSceneRenderer::new_with_cache`, so subsequent frame pipeline creation calls
reuse the same Vulkan driver cache. The runtime loads the cache from the platform cache directory (or the
Z_IDEAL_PBR_PIPELINE_CACHE override) and saves it atomically when the environment
is dropped. Missing, unreadable, or driver-rejected cache data falls back to a new
empty cache. Vulkan validates the implementation-defined cache header against the
active implementation; cache access is externally synchronized by the current
single-threaded runtime event loop. After the first successful four-variant pipeline
creation, the runtime checkpoints the cache immediately as well as on environment
destruction, so a normal process crash after first use does not discard all first-run
compilation work.

This is a pipeline-compilation cache, not yet a persistent object cache. The runtime
now also retains the material and scene descriptor-set layouts and a reusable
descriptor pool across frames. The pool is reset only after the previous synchronous
frame submission completes, and its capacity grows when a scene introduces more
materials. Descriptor sets are reallocated and rewritten from that pool each frame.
The runtime still creates and destroys the four `VkPipeline` objects, pipeline layout,
and per-frame uniform buffers on every PBR frame. The application-level persistent
PBR pipeline/layout/descriptor-set cache and resize-aware target recreation remain
unfinished. Do not interpret this milestone as completion of the persistent-PBR
phase requirement.

The Vulkan offscreen integration test now creates a graphics pipeline using the
cache and verifies that the implementation returns non-empty cache data. It remains
an ignored hardware test requiring a Vulkan ICD and Khronos validation layer.


## Focused Phase 5 validation rerun (2026-11-30)

The current working tree was revalidated on the connected Linux/NVIDIA GeForce 940MX with the Khronos validation layer available:

- `cargo fmt --all -- --check` — passed.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings` — passed.
- `cargo test --workspace --all-features` — passed. Hardware-gated Vulkan tests remain ignored by this default command.
- Explicit Vulkan runs passed: renderer offscreen draw/readback (1), HDR environment upload (1), runtime PBR/scene/shadow rendering (4), complete path-tracing execution and CPU-reference parity (17), persistent path-queue/descriptor and roulette lease checks (3), and Wayland swapchain presentation (1): 27 tests passed, 0 failed.

This rerun confirms the current Linux NVIDIA path for the listed cases; it is not a fresh Windows/macOS run or a multi-vendor rerun. The renderer still has no resize-event integration regression that changes the native window extent, and the packaged PBR adapter still recreates its four `VkPipeline` objects and `VkPipelineLayout` per frame. Pipeline-cache reuse must not be counted as persistent pipeline-object reuse. Persistent pipeline/layout ownership, frame-reusable uniform/descriptor resources, and resize-aware PBR target recreation remain open.

## Persistent packaged-runtime PBR pipelines (2026-11-30)

Replaced the packaged PBR frame-local pipeline/layout construction with persistent
ownership. `VulkanPipelineLayout` is now device-owned and retains copied descriptor
layout handles and binding signatures rather than borrowing source layout wrappers.
Graphics pipelines can either borrow a layout for scoped use or retain an `Arc` to
an owned layout. `VulkanSceneRenderer::new_owned_with_cache` creates the four glTF
material variants while retaining the shared layout.

`PbrEnvironment` now creates and stores the pipeline layout once, then lazily creates
and retains the four actual graphics pipelines on the first compatible swapchain
render pass. Each frame checks the render-pass compatibility signature: an extent-only
resize reuses the existing `VkPipeline` objects, while a changed attachment format or
subpass compatibility causes a replacement set to be built using the persistent
`VkPipelineCache`. The cache is checkpointed after a successful compatibility-variant
creation. The integration regression now exercises the owned-layout path, renders
through a distinct compatible render pass, and verifies an attachment-format change
is detected as incompatible.

This closes persistent PBR pipeline/layout ownership. Descriptor sets and uniform
buffers are still recreated per frame (the pool itself is persistent and reset only
after synchronous submission completion). A live-window resize regression that drives
actual extent changes through PBR presentation remains open; Windows/macOS and other
GPU vendors also remain unvalidated.

Validation on the connected CachyOS/NVIDIA GeForce 940MX with Khronos validation:

- `cargo fmt --all -- --check` — passed.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings` — passed.
- `cargo test --workspace --all-features` — passed; hardware-gated Vulkan tests remain ignored by default.
- Explicit Vulkan integration runs — 29 passed, 0 failed: offscreen rendering (1), HDR environment upload (1), PBR/scene/shadow rendering (4), path-tracing execution/parity (17), ray-query/path-queue checks (5), and Wayland swapchain presentation (1).
- `git diff --check` — passed.


## Persistent PBR uniform-buffer reuse (2026-11-30)

The packaged PBR environment now owns a 432-byte scene uniform buffer from
initialization onward and lazily retains 112-byte material uniform buffers keyed
by (AssetUri, material_index). Each frame updates these existing host-visible
buffers rather than allocating replacements. Material buffers whose keys are no
longer present in the current material set are pruned; this happens while the
uniform-buffer cache is locked and after the prior synchronous frame submission
has completed. The cache lock remains held through submission completion, so a
second render call cannot overwrite uniform data still referenced by in-flight
GPU work. VulkanBuffer::new_owned is now public so application-owned caches can
retain a buffer together with shared logical-device ownership.

Descriptor sets and descriptor resource leases are still frame-local. The
current safe descriptor-set wrapper borrows its descriptor pool and layout, so
retaining set wrappers inside the same owner as their pool would require a
separate owned-set API rather than extending lifetimes or resetting sets while
they may be in use. Persistent descriptor-set allocation/reuse remains the next
renderer-resource milestone. A live-window resize regression and platform/vendor
coverage also remain open.

Validation on the connected CachyOS/NVIDIA GeForce 940MX with Khronos
validation enabled:

- cargo fmt --all -- --check — passed.
- cargo clippy --workspace --all-targets --all-features -- -D warnings — passed.
- cargo test --workspace --all-features — passed; hardware-gated Vulkan tests remain ignored by default.
- cargo test -p z-ideal-runtime --all-features --test vulkan_scene -- --ignored --nocapture — 4 passed, 0 failed.
- cargo test -p z-ideal-renderer --all-features --test vulkan_offscreen -- --ignored --nocapture — 1 passed, 0 failed.
- git diff --check — passed.

These GPU tests validate the shared PBR descriptor/shader/pipeline path and the
renderer offscreen path, but they do not yet exercise multiple packaged-runtime
frames while asserting uniform-buffer handle reuse. That application-level
multi-frame regression remains to be added with the persistent descriptor-set
work.

## PBR descriptor-set reuse after completed submissions (2026-11-30)

Extended the Vulkan PBR integration regression to retain one scene descriptor set
and one scene uniform buffer across two frame updates. The first frame keeps the
descriptor resource lease alive through command submission and waits for its
fence. Only after completion does the test drop the old lease, rewrite the same
descriptor set with updated camera data, and verify that both the Vulkan
descriptor-set handle and uniform-buffer handle are unchanged. The Khronos
validation layer reports no errors for this reuse sequence.

This validates the renderer's safe update-after-completion contract and provides
a regression for the intended persistent-set lifecycle. It does not yet move
descriptor-set ownership into the packaged runtime's PbrEnvironment; that
application-level cache still requires an owned descriptor-set/pool/layout
lifetime design. The packaged runtime continues to allocate its descriptor sets
from the persistent pool each frame and reset the pool only after synchronous
submission completion.


## Persistent window renderer suspend/restore regression (2026-11-30)

Extended the ignored Wayland/Vulkan presentation integration test to exercise the
persistent window renderer across three presented frames, a zero-sized extent,
and restoration to the original drawable extent. The test verifies that zero
extent suspends rendering without attempting presentation, restoring a nonzero
extent recreates swapchain/depth resources, and a subsequent frame presents
successfully. This covers the renderer's minimize/restore resource path; it does
not simulate a compositor-driven change to a different nonzero native window size
or exercise the packaged PBR application's pipeline rebuild callback.


## Persistent window renderer native resize regression (2026-11-30)

Extended the ignored Wayland/Vulkan presentation integration test to request a
96x64 native window size after the renderer has already presented three frames
at 64x64. The test waits for the compositor's `Resized` event, verifies the
actual window dimensions, passes that event extent to `VulkanWindowRenderer::resize`,
and confirms a frame presents after swapchain/depth recreation. It then repeats
the zero-sized suspend and nonzero restore path at the resized extent. A five-second
timeout makes a missing compositor resize event fail explicitly rather than hang.

The first run exposed a test-harness lifetime error: the winit window was being
dropped before the Vulkan renderer that owns a surface created from its native
handles. The test now explicitly drops the renderer before the window on completion,
and declares them in the same safe destruction order for timeout/error cleanup.
This is a test ownership correction, not a change to the renderer's native-window
ownership contract.

Validation on CachyOS / NVIDIA GeForce 940MX with Khronos validation enabled:
`cargo test -p z-ideal-renderer --all-features --test vulkan_swapchain -- --ignored --nocapture`
passed (1 test). This exercises a real compositor-driven nonzero resize, swapchain
recreation, post-resize presentation, suspend, and restoration. It does not yet
exercise the packaged PBR runtime's resize callback or pipeline compatibility rebuild.


## PBR pipeline compatibility rebuild regression (2026-11-30)

Extended `gltf_pbr_material_descriptors_and_shader_pipeline_record_validation_clean`
to create a second four-variant `VulkanSceneRenderer` against a render pass whose
color attachment format differs from the original. The test verifies that the
original renderer rejects the changed compatibility signature, the replacement
renderer accepts it, and the replacement still rejects the original format. This
exercises actual Vulkan graphics-pipeline creation for the incompatible target
using the same retained pipeline layout, shader modules, and device pipeline cache.

The same GPU test now also advances the descriptor-update portion through a second
frame: after the first submission fence signals, it drops the material lease, rewrites
the same material descriptor set and uniform buffer, and verifies both Vulkan handles
remain unchanged. It performs the corresponding scene-set/scene-buffer rewrite and
handle checks. This covers safe material as well as scene uniform-buffer reuse at the
renderer/runtime helper boundary; it does not imply that the packaged `PbrEnvironment`
retains descriptor sets across frames.

This validates the renderer-level rebuild operation used by the packaged PBR
resize path. It does not invoke the private `apps/runtime` `PbrEnvironment::render`
callback end-to-end or recreate a native swapchain with a different attachment
format; those remain distinct integration coverage gaps.


## Packaged PBR owned descriptor sets and post-fence reuse (2026-11-30)

Added `VulkanDescriptorPool::allocate_set_owned` and `VulkanDescriptorSetOwned`.
The owned set retains shared ownership of its `Arc`-owned pool and descriptor-set
layout, so it can be stored with longer-lived resource owners without extending
borrowed lifetimes or leaking Vulkan handles. The wrapper drops its internal borrowed
set view before releasing the pool/layout owners and exposes descriptor writes without
mutable access to that internal wrapper. The existing borrowed `allocate_set` API
remains unchanged. Descriptor resource leases continue to hold all referenced buffers,
image views, and samplers and remain attached to command submissions until their fences
complete.

The packaged `PbrEnvironment` retains its material/scene layouts and descriptor pool,
but allocates fresh owned material and scene descriptor sets for each frame. The frame
keeps descriptor-resource leases alive through the synchronous submission fence and
drops its set wrappers after completion. The next frame can then reset and reuse the
pool; when concurrent material capacity grows, the environment replaces the pool.

The GPU integration regression constructs the packaged `PbrEnvironment`, writes and
binds its owned scene descriptor set in a real compute submission, waits for the fence,
rewrites and submits the same set again, and verifies that its handle remains stable.
It also checks owned material-set identity during that reuse sequence and verifies pool
growth after the frame-owned sets have been dropped. This validates safe reuse after
fence completion and pool/layout ownership. It does not claim descriptor sets are
cached across packaged-runtime frames; the runtime allocates fresh sets per frame.


## Phase 5 completion validation (2026-11-30)

The final local workspace gate passed on CachyOS Linux x86_64 with the NVIDIA
GeForce 940MX and Khronos Vulkan validation available:

- `cargo fmt --all -- --check` — passed.
- `cargo clippy --workspace --all-targets --all-features -- -D warnings` — passed.
- `cargo test --workspace --all-features` — passed; hardware-gated Vulkan tests
  remain ignored by default.
- `cargo test -p z-ideal-physics --all-features` — 59 passed.
- `cargo test -p z-ideal-scripting --all-features` — 87 passed.
- `Z_IDEAL_VULKAN_VALIDATION=1 cargo test -p z-ideal-runtime-app --all-features packaged_pbr_environment_reuses_owned_sets_after_submission_fence -- --ignored --nocapture` — 1 passed. This constructs the packaged `PbrEnvironment`, allocates its owned scene/material sets, writes and binds the scene set for a real submission, waits for the fence, rewrites and resubmits the same set, verifies stable set handles, then verifies pool reset/reuse and capacity growth.
- `git diff --check` — passed.

The packaged-runtime test establishes safe owned descriptor-set reuse after
submission completion. The runtime still allocates fresh sets for each packaged
frame; cross-frame descriptor-set caching is not claimed. Windows/macOS builds
and physical-GPU behavior on other vendors require their configured CI/hardware
runners and were not executed locally in this validation run.
