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
watch-scripts. The editor play-mode session now composes RuntimeSimulation, verified package
rebuild/mounting and bounded diagnostics history. A graphical diagnostics
window and packaged scene rendering and graphical editor integration remain outstanding, as do
hard deadlines for native host calls.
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
tests. This gate is not yet met; the current audit has added regression coverage
for malformed Lua Transform values, unknown component IDs, hierarchy-cycle
rejection, explicit errors when scene query/event results reference physics
bodies that have no scene-entity mapping, and independent invalid-field checks
for world, rigid-body and collider descriptors. The remaining public API surface
still requires a method-by-method coverage review before this gate can be marked
met.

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
  versioned scene document with --scene and mounts a verified cooked script
  package with --scripts before entering the event loop. The loop uses a
  monotonic frame delta, a bounded 16 ms redraw cadence and waits while the
  window is minimized.
- The runtime now creates a persistent Vulkan window renderer. Shared Arc-backed
  device/surface/swapchain/scheduler/render-pass ownership removes the earlier
  self-referential lifetime obstacle without unsafe code. The initial renderer
  records a clear-only swapchain render pass, submits it with per-frame
  synchronization, waits for completion, and presents. Resize, zero extent,
  out-of-date and suboptimal paths are handled. MeshGpu/VulkanSceneMeshes now
  retain shared ownership of the logical device through their GPU buffers, so
  uploaded scene geometry can be held as persistent runtime state without a
  self-referential device borrow. The packaged runtime still does not populate
  an imported-asset cache, create the PBR target/descriptors, or connect ECS
  scene extraction to swapchain draw submission.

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
all passed. The Wayland swapchain test submitted and presented a frame without
validation errors. The dedicated GitHub Actions workflow now uses a headless
Weston Wayland compositor rather than Xvfb/X11. Windows and macOS quality
checks are run through GitHub Actions; those runners are not reproduced on
this Linux host. This local report does not establish physical-GPU coverage on
other vendors or platforms.

The current repository also has no GUI framework dependency. The editor
executable remains a CLI tool; adding a graphical editor requires selecting
and integrating an actual GUI architecture rather than treating the existing
play-session model as a graphical interface.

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
- Connect runtime scene rendering to Vulkan: populate/import the runtime asset
  cache, create the PBR render target and descriptor resources, connect camera
  and ECS mesh/material extraction to draw-list generation, and submit those
  draws from the packaged runtime. Persistent mesh GPU residency is now
  supported by device-owning buffers and VulkanSceneMeshes, but is not yet
  integrated into the runtime application's frame loop. Add scene/play controls
  and a graphical diagnostics window to the editor;
  EditorPlaySession currently supplies the simulation/package/diagnostics
  orchestration API, while the editor executable still exposes a standalone
  watch-scripts CLI rather than a GUI.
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
