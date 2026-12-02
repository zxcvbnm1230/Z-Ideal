# Z Ideal editor tooling

The editor crate owns authoring workflows and editor-only presentation state. It must not be a dependency of `z-ideal-runtime`.

## Script diagnostics

`ScriptDiagnosticsPanel` is the bounded history model for an editor diagnostics view. The runtime remains responsible for executing scripts and produces `ScriptDiagnostic` values in `RuntimeFrameReport::script_diagnostics` (or from explicit event/shutdown operations). The editor forwards those values to `ScriptDiagnosticsPanel::extend` in their supplied order.

The panel retains the newest 256 diagnostics by default. Capacity is explicitly configurable with a non-zero value. Oldest entries are evicted when full, and the cumulative eviction count is exposed so a UI can communicate that older messages are no longer retained. `clear` resets both retained entries and the eviction count. The model does not execute scripts, mutate runtime state, or classify severity that the runtime diagnostic contract does not provide.

The library provides the diagnostics data model; the `z-ideal-editor-app` graphical frontend renders the retained message, lifecycle phase, script attachment ID, and generation-safe entity identity, and exposes the eviction count and clear action.

## Automatic script package rebuilding

`ScriptPackageBuildScheduler` polls a project script directory, imports and fingerprints every Lua source, debounces changes, cooks into a unique immutable generation directory, verifies the package, and checks that the source tree remained stable during cooking. It detects content changes independently of file size and timestamp granularity. Failed builds do not replace or delete the last successful generation. A published `ScriptPackageBuild` exposes a verified `RuntimeScriptPackage` that can be mounted into `RuntimeSimulation`.

The scheduler is synchronous and must be polled by its owner. It deliberately does not create a hidden worker thread. The editor executable exposes `watch-scripts --source <directory> --output <package-root> [--debounce-ms <milliseconds>]`; it polls at 100 ms intervals and publishes each successful generation under a unique child directory. The command reports build failures and continues watching. Stop it with Ctrl-C.

The standalone watcher is a development workflow and does not itself own a runtime simulation. `EditorPlaySession::poll_script_changes` integrates the same scheduler synchronously for non-GUI callers. The graphical editor runs its own scheduler on a dedicated worker thread, sends only immutable package paths and generation IDs across the channel, then verifies and mounts each generation on the play-mode owner thread. This keeps filesystem discovery, hashing, cooking and verification off the UI thread while preserving runtime ownership of script migration and attachment replacement.

## Editor play-mode session

EditorPlaySession composes RuntimeSimulation, the debounced script-package
scheduler, and bounded script-diagnostics history. Polling mounts only verified
immutable package generations. On replacement, RuntimeSimulation loads all
currently attached ScriptSet assets and prepares their state migrations before
swapping the package-managed attachment group. Successful replacement retains
attachment IDs; failed preparation leaves the previous package mounted and
its attachments available in Shutdown state for retry. Direct script
attachments remain independent.

The session records script diagnostics produced by frame advancement, event
dispatch, and shutdown. Package mounting failures retain the candidate
immutable package path for a later retry. `mount_script_package_generation_from_path`
records worker-published generation IDs, and `retry_pending_package` retries
validation or migration without repeating source discovery or cooking.
Replacement uses the runtime's optional state migration hooks; failed migrations
are surfaced and retained for retry.

## Isolated play-mode scene state

`EditorPlaySession::new_from_world` serializes a validated authoring `World` to
its versioned `SceneDocument` and loads that document into the fresh
`RuntimeSimulation` world. The runtime world has a distinct `WorldIdentity` and
new runtime entity handles. Simulation/script/physics mutations therefore do
not mutate the authoring world; stopping the session shuts down runtime-owned
attachments while the original authoring world remains intact.

Projects with custom serializable component types must use
`EditorPlaySession::new_from_world_with_components` and register those types
on the fresh runtime world before the scene document is loaded. Missing
component registrations and invalid scene documents are explicit errors.
This API provides scene-state isolation, not yet a graphical play/stop UI.

## Graphical editor shell

Launching `z-ideal-editor-app` without a subcommand opens the native egui editor
window. The editor shell provides Play and Stop controls, a scene hierarchy
listing, cooked script/audio package mount fields with a Latest action that finds
and verifies the newest complete editor-generated package, and a script
diagnostics panel.
Play serializes the current authoring world and creates an isolated
`EditorPlaySession`; Stop runs script shutdown, retains shutdown diagnostics for
inspection, and releases the runtime session without changing the authoring
world. The diagnostics panel displays lifecycle phase, attachment ID,
generation-safe entity index/generation, and the runtime-provided message. It
shows the bounded-history eviction count and clears both the visible history and
the active session's history.

The initial graphical shell creates a minimal authoring scene with one camera.
The Project scene field loads a versioned `.zscene` JSON document into a staging
World with the editor's built-in serializable component registrations. The
current authoring World is replaced only after parsing, schema validation,
component decoding and hierarchy validation all succeed. Scene input is bounded
to 16 MiB and canonical paths must remain inside the project root. Project scene
loading is disabled during play mode; custom component types not registered by
the editor are reported as load errors rather than discarded.

The Assets panel scans `assets/` for `.gltf`, `.glb`, `.zscene`, `.wav`, `.mp3`,
`.flac` and `.ogg` files, sorts entries deterministically, does not follow
symbolic links, and enforces depth and entry-count limits. Filename search is
case-insensitive and combines with All, Scenes, Models, and Audio type filters;
filtering does not alter the project catalog or filesystem. Scene documents expose
an Open action that loads the selected project asset through the same bounded,
versioned staging path as the Project scene field; opening is disabled during
Play and canonical paths must remain inside the project root. glTF Import uses
the existing bounded glTF importer and transactionally instantiates the declared
default glTF scene into the authoring World. Imported CPU asset data is retained in an editor-owned cache keyed by
project-relative `AssetUri`. The hierarchy supports nested parent/child
display, selection, creation, deletion, reparenting, and detaching entities to
the root. The inspector edits Transform translation/scale, Perspective Camera
projection parameters, validated RigidBody and primitive Collider settings,
glTF node names and read-only source mesh metadata, and ordered Lua Script Set references. Script references use the same package-relative
AssetUri namespace as the Lua cooker (relative to `assets/scripts/` in the graphical
editor), can be moved within attachment order, individually
enabled/disabled, and removed; the
runtime ScriptSet component enforces unique references and its per-entity
reference limit. These changes use the same bounded scene-history path as other
inspector edits. Camera projection edits are
reconstructed through the validated camera constructor; invalid component edits
leave the last valid value intact. The hierarchy exposes earlier/later controls
for reordering both root entities and children without changing their parent.
Sibling order is stored in the scene hierarchy and preserved by scene
serialization; when a parent is deleted, its children are promoted to the root
in their existing sibling order.

The editor now provides bounded scene undo/redo for entity creation/deletion,
reparenting, sibling reordering, Transform edits, and camera, RigidBody,
Collider (including 64-bit hexadecimal collision category/mask filters), glTF node-name, and Lua Script Set inspector edits. glTF node names
are trimmed, limited to 1,024 UTF-8 bytes, and reject control characters; an
empty name removes the optional name component. Imported mesh source URI, mesh
index, and source node index are shown as read-only metadata. SceneHistory stores versioned scene
snapshots, retains at most 128 snapshots and 64 MiB of serialized data by
default, evicts oldest history when bounded capacity is reached, and clears
redo history after a new edit. Undo/redo restores through the scene loader's
staging path. Because restoration rebuilds entity handles, the GUI clears
selection and viewport-camera selections after each restore. Scene file loading
starts a fresh history. Additional renderer/material and custom component
editing, plus asset reimport/change tracking, remain outstanding. Scene save and
save-as use bounded serialization and project-root/symlink checks. During Play
mode, the GUI watches `assets/scripts`.
If the directory is absent when Play starts, the GUI checks for its creation every
500 ms and starts the worker once it appears; this does not require restarting Play.
A dedicated worker polls and cooks immutable generations with a 250 ms debounce;
the UI thread receives generation notifications and performs package mounting
and script state migration. Rebuild failures are shown in the editor status area
and repeated identical errors are suppressed until the build state changes.
Stopping Play requests worker shutdown; an already-running filesystem cook is
allowed to finish without accessing editor state, and a disconnected UI channel
causes the worker to exit.

The central panel now selects a live `PerspectiveCamera` from the active
world (authoring world in Edit mode, isolated runtime world in Play mode) and
extracts a `RenderSceneSnapshot` through the same `extract_render_scene` contract
used by runtime rendering. It reports extracted mesh-instance and imported-asset
counts, and invalidates a stale camera selection when the active world changes or
the selected camera is deleted. Imported glTF scenes are rendered through the
runtime's packaged PBR renderer into the offscreen viewport target; the resulting
pixels are uploaded into the egui texture beneath the transform gizmo. The
renderer uses the same material and pipeline implementation as the packaged
runtime, not a synthetic preview.

The editor uses a CPU-backed presentation boundary rather than attempting
to share Vulkan images with eframe's OpenGL (`glow`) renderer. The renderer's
`VulkanOffscreenTarget` returns tightly packed RGBA8 `ViewportPixels` after a
fence-backed transfer/readback. The editor's `ViewportPresentation` validates
the byte count, creates an egui texture, updates that texture in place for
same-sized frames, and recreates it when the extent changes. The image is shown
with aspect ratio preserved and bounded viewport height. Tests cover exact
RGBA8 channel/alpha mapping, same-size updates, resize, malformed-buffer
rejection without discarding the last valid texture, and the 256 MiB presentation
budget.

The editor lazily owns a headless `VulkanContext`, persistent runtime
`PbrEnvironment`, material texture cache, uploaded scene meshes, and a
resize-aware `VulkanOffscreenTarget`. When a scene references glTF meshes, the
editor resolves project-relative source URIs, imports missing CPU assets through
the bounded importer, uploads material textures, and invokes the runtime's
packaged PBR offscreen renderer. Fence-backed RGBA8 readback is then uploaded to
the egui texture and painted behind the transform gizmo in the same viewport
rectangle. Mesh and texture resources persist across frames; mesh uploads are
replaced when the scene's referenced mesh set changes, and the offscreen target
is recreated when the viewport extent changes. Rendering is throttled to 30
frames per second to limit synchronous readback stalls. The PBR scene/readback
path has both a runtime PBR validation-layer integration test and an editor-owner
Vulkan integration test; both were explicitly run and passed on the local Vulkan
ICD. The current implementation performs rendering and readback on the UI thread;
asynchronous frame pipelining remains future performance work. No
Vulkan swapchain is created for the eframe OpenGL window.

The UI uses egui/eframe with its OpenGL (`glow`) backend and winit Wayland
window integration on Linux. Windows and macOS builds use eframe's native
platform backends, subject to CI verification.

## Audio asset catalog and package watch

Audio files in the Assets panel expose a Register action. It reads at most the
importer's 64 MiB per-source limit, validates the logical URI relative to
`assets/`, imports metadata through `AudioImporter`, and registers the metadata
in the editor-owned `AssetCatalog`. The catalog is persisted as a bounded,
versioned JSON document at `.z-ideal/asset-catalog.json`; editor startup loads
and validates it, and each registration writes a staged file and atomically
publishes the updated catalog. The panel lists cataloged audio URIs and their
FNV-1a change-detection fingerprints. Registration does not decode audio or
create an AudioEmitter; scene emitters continue to reference normalized URIs
such as `audio/music/theme.ogg`.

The editor executable exposes
`watch-audio --source assets/audio --output build/audio [--debounce-ms 250]`.
It publishes an initial package and then polls the bounded audio source set
every two seconds. Changes are compared by URI, encoded length and FNV-1a
fingerprint; after the debounce interval, a successful cook is published under
a new immutable `generation-NNNNNNNN` directory. Failed scans retain the last
valid snapshot, and failed builds are retried without replacing earlier
packages. The output root must be outside the watched source directory. This
standalone watcher does not automatically mount packages into a running
RuntimeSimulation or remove old generations; hosts own package selection and
retention. Fingerprints detect accidental edits and are not cryptographic.

During graphical Play mode, a dedicated audio worker watches `assets/audio`
with a 250 ms debounce, cooks stable snapshots into process- and worker-unique
immutable directories under `build/editor-audio-packages`, verifies the cooked
manifest and source fingerprints, and sends only the published path and
generation to the UI thread. The UI thread opens the default audio device and
mounts the package through the runtime's decode-before-replace path. If device
creation or mounting fails, the verified candidate path is retained and
retried; the previously mounted audio system remains active. If the source
directory does not exist at Play start, the editor checks for its creation
periodically. The worker is stopped with Play mode. After a successful
mount, the editor prunes older completed generations under its dedicated output
directory, retaining the three most recently modified generations plus any
currently mounted or pending-retry package. In-progress directories without a
manifest, unrelated directories, and external package paths are not removed.
The Latest action scans the dedicated output directory, ignores incomplete
folders, verifies the newest complete manifest/source set, and mounts it through
the same decode-before-replace path; a malformed newest generation is reported
rather than silently falling back. Manual mounting of an external cooked package
is still supported.

## Audio authoring components

The graphical editor registers the scene AudioListener and AudioEmitter
components and exposes them in the entity inspector. Listener activation and
emitter clip URI, gain, pitch, looping, spatial mode, and attenuation distances
are validated by the scene component contract. Inspector changes are captured
by bounded scene history and support undo/redo.

These controls author scene data. RuntimeSimulation synchronizes emitters
against hierarchy-composed transforms, applies distance attenuation and stereo
panning, and selects the active listener deterministically. The runtime can
discover and load bounded WAV, MP3, FLAC, and OGG assets from a package
directory through RuntimeAudioPackage. During graphical Play mode, the editor
automatically watches `assets/audio`, cooks and verifies immutable generations,
and mounts them through the runtime's decode-before-replace path. Failed device
creation or package mounting retains the candidate for retry without replacing
the currently active audio system. After a successful mount, old completed
generations are pruned while retaining the three newest plus active and pending
packages. Manual mounting of an external cooked package remains available.
The audio device and PCM playback contracts are documented in
crates/z-ideal-audio/README.md.


## Transform-gizmo operation foundation

The editor library exposes `translate_entity` and `TransformGizmoSpace`
for hierarchy-aware translation-gizmo interactions. Local-space deltas are
rotated by the entity's local rotation. World-space deltas are applied to the
entity's world position and converted back through the inverse parent world
matrix. Singular or non-finite parent transforms are rejected before mutation.
The operation preserves rotation and scale and rejects stale entities, missing
Transform components, and non-finite deltas.

The operations are deliberately separate from egui pointer handling and scene
history. The graphical editor provides Move, Rotate, and Scale modes: world-axis
translation uses perspective-scaled pointer movement, world-axis rotation uses
sampled projected rotation rings and nearest-curve tangent dragging, and
local-axis scale uses exponential drag scaling. Rotation ring hit testing
selects the closest axis curve within a bounded pointer tolerance. The scale
handles are projected through the hierarchy-composed entity world orientation,
excluding parent scale. One `SceneSnapshot` is committed when each drag ends,
avoiding one undo entry per pointer movement. Move and Rotate support both
World and Local spaces; Scale is local-axis aligned. Vulkan viewport pixel
presentation remains outstanding.


## Rotation and scale authoring

The transform-gizmo operation module also exposes `rotate_entity`,
`scale_entity`, and `entity_world_rotation`. Rotation supports local and world
coordinate frames; world rotation composes ancestor local rotations in hierarchy
order and deliberately does not interpret non-uniform scale as orientation.
Scale applies finite component-wise factors in local axes, including negative
factors for mirroring. `entity_world_rotation` provides the corresponding
hierarchy-composed orientation for projecting local scale handles. All operations
preserve the other transform fields and validate before mutation.

The Transform inspector exposes XYZ Euler rotation in degrees alongside
translation and scale. Euler values are a human-editable representation only;
the scene continues to store a normalized quaternion. As with other inspector
edits, a successful edit is recorded in scene history.
