# Phase 5 — Physics and Lua

**Status:** in progress. Fixed-step timing, the Box3D world/body adapter,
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
The inspector edits Transform, Perspective Camera, RigidBody, and Collider components; bounded scene-snapshot undo/redo now covers these edits plus entity creation/deletion, reparenting, and sibling reordering. Broader component editing and asset reimport/change tracking remain outstanding.
The runtime crate's Vulkan scene path records real glTF PBR scene draws into the
acquired Vulkan swapchain framebuffer in integration tests, and the packaged
runtime now uses that path for indexed scene rendering. It uploads persistent
scene meshes and cached material textures, initializes device-owned diffuse and
specular IBL cubes plus neutral shadow/AO targets once, and renders with four
opaque/masked/blended sidedness pipeline variants. The current adapter still
creates image views, descriptor sets, shader modules, pipeline layout and PBR
pipelines in a per-frame scope; persistent owned pipeline/layout/descriptor
resources and resize-aware reuse remain outstanding. Runtime scene asset loading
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
Asset reimport/change tracking also remain outstanding.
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
  neutral shadow/AO images and samplers are initialized once. The current frame
  adapter still creates image views, descriptor sets, shader modules, pipeline
  layout and four PBR pipelines per frame to respect the renderer's borrowed-resource
  lifetimes; reusable owned pipeline/layout/descriptor resources and resize-aware
  target reuse remain outstanding.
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

## Backend evaluation

boxddd is an experimental 0.x safe wrapper over Box3D. Its documented native
desktop support covers Windows, Linux and macOS; its safe API uses opaque
owner-scoped IDs and fallible operations. The competing box3d-rust crate is a
pure-Rust port with a direct C-mirror API. The selected integration prioritizes
the safe, ergonomic wrapper boundary. Exact dependency versions are pinned.
Native build and runtime behavior must continue to be verified by CI on all
supported desktop targets.

## Remaining work

- Add joints, mesh/compound colliders and height fields only when their public
  scene/physics contracts are specified.
- Complete packaged-runtime rendering architecture: the packaged runtime now
  calls render_vulkan_scene_frame and submits indexed glTF PBR draws into the
  acquired swapchain framebuffer. Scene-referenced glTF import/cache population,
  project-root/symlink validation, camera selection, persistent GPU mesh upload,
  asset-scoped semantic material texture caching, neutral studio diffuse/specular
  IBL, and persistent neutral shadow/AO images and samplers are integrated. The
  four PBR variants cover opaque/masked and blended sidedness; material/scene
  descriptor sets, image views, shader modules, pipeline layout and pipelines are
  still created in a per-frame scope. Persistent owned descriptor/pipeline resources,
  swapchain-compatibility-aware pipeline reuse, and resize-aware target reuse remain
  outstanding. The editor's Vulkan-to-egui viewport presentation also remains
  outstanding.
  EditorPlaySession
  supplies the simulation/package/diagnostics orchestration
  API and can create an isolated runtime scene snapshot from the authoring World.
  The graphical shell now provides Play/Stop controls, diagnostics presentation,
  hierarchy parent/child display, reparenting, root/child sibling reordering,
  Transform editing, and validated RigidBody/Collider component editing. Scene
  save and save-as are available. Bounded snapshot undo/redo covers the currently
  supported inspector and hierarchy operations; broader component editing and
  Vulkan viewport rendering remain outstanding.
  The GUI now cooks changed Lua packages on a
  background worker and marshals generation paths to the play-mode owner thread
  for verification and state-preserving mount.
- Add hard deadlines for native host calls and process isolation before
  supporting untrusted scripts. The scripting README now defines the current
  trust policy: only developer-controlled trusted project scripts may execute
  in-process; cooked-package integrity is not publisher authentication. The
  4,096-operation per-callback host API quota and component snapshot
  entity/serialized-byte limits are implemented, but they do not provide a
  complete bound on Rust heap usage for every host operation.
- The package-generation replacement path now verifies/loads every currently
  attached ScriptSet asset before shutdown, then prepares every migrated VM
  before swapping the group. Failed migration keeps the previous package and
  all old attachments (shutdown) available for retry; successful replacement
  preserves attachment IDs and reports replacement-start diagnostics. ScriptSet
  synchronization verifies and loads every newly requested package asset,
  then uses ScriptHost::attach_many to validate and attach the complete new set
  before retiring stale attachments. A shutdown failure retains the old set
  while the already-recorded new set remains attached; retries do not duplicate
  new attachments. Missing/corrupt assets and invalid batch entries leave the
  previous set untouched. The method is convergent rather than a strict atomic
  transaction across arbitrary user shutdown callbacks.
