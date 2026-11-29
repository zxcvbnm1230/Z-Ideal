# z-ideal-scripting

The scripting crate owns the Lua VM boundary. Lua values and functions remain
inside this crate. Scripts communicate with the ECS through generation-safe
entity userdata, a typed component registry, and scoped command APIs.

## Script source assets

The assets crate provides LuaScriptImporter for caller-supplied source bytes.
It accepts project-relative .lua URIs, valid UTF-8, and source up to 1 MiB.
An optional first-line header of the form -- z-ideal-script-api: 1 declares
the API version; omitting it selects the current version. Unsupported or
malformed versions are rejected during import.

The importer returns ScriptAsset with the original source, logical URI,
version and deterministic 64-bit FNV-1a content fingerprint. Its metadata is
registered as AssetKind::Script with importer ID z-ideal-lua/1 and no implicit
dependencies. The fingerprint is non-cryptographic and must not be used for
authenticity decisions. Import does not compile or execute Lua. The runtime
compiles an imported asset through ScriptInstance::load_asset before attaching
it to ScriptHost. ScriptBuildPipeline in the assets crate discovers and cooks
these assets into a versioned package. ScriptBuildManifest::load verifies
package metadata and source fingerprints; load_script_asset retrieves an
individual verified asset for ScriptInstance::load_asset. Bytecode generation
is not implemented; the runtime compiles source when loading an instance.

## Runtime and lifecycle

The runtime pins **mlua 0.12.3** with **Lua 5.4** built from vendored sources.
No host Lua installation is required.

Each `ScriptInstance` owns one Lua VM and one script table. A source chunk must
return a table with optional lifecycle functions:

```lua
return {
    start = function(self, engine)
        self.elapsed = 0.0
        self.root = engine.entities.spawn()
    end,

    fixed_update = function(self, fixed_delta_seconds, engine)
        self.elapsed = self.elapsed + fixed_delta_seconds
    end,

    update = function(self, delta_seconds, engine)
        -- Frame/presentation-oriented script work.
    end,

    on_event = function(self, event_name, payload, engine)
        -- Handle a bounded JSON event.
    end,

    shutdown = function(self, engine)
        engine.entities.destroy(self.root)
    end,
}
```

The supported lifecycle is `load -> start -> fixed_update* -> update* ->
event* -> shutdown`. All callbacks are optional. Update/event callbacks are
only legal after start. Delta values are seconds and must be finite and
non-negative. Fixed updates are driven by the host; ScriptInstance does not
own a timestep accumulator. Pausing suppresses fixed and variable update
callbacks, but events and shutdown remain available.

The script table is passed as the first callback argument. The scoped engine
API table is the second argument to start/shutdown, and the third argument to
fixed_update/update. Event callbacks receive name and payload before the API
table. The API table expires when that callback returns; retaining it and
calling it later returns an error.

Use `start_with_world`, `fixed_update_with_world`, `update_with_world`,
`dispatch_event_with_world` and `shutdown_with_world` to enable scene access.
The instance binds to the identity of the first World it uses and rejects
later calls with another World. Scene replacement preserves World identity,
while ordinary scene loading invalidates prior live entity generations.

The VM and script table are owned by ScriptInstance. The VM is not Send or Sync
and must be driven on its owning engine thread.

## Lua scene API

- `engine.entities.spawn()` queues an entity creation and returns opaque
  userdata. The handle is remapped to a generation-safe runtime entity after
  commit and can be retained on the script table.
- `engine.entities.destroy(entity)` queues entity destruction.
- `engine.entities.set_parent(child, parent_or_nil)` queues a hierarchy
  change; nil makes the child a root.
- `engine.transforms.get(entity)` reads the local Transform snapshot captured
  at callback entry. It returns nil when the live entity has no Transform and
  reports an error for stale handles.
- `engine.transforms.set(entity, transform)` queues a validated Transform
  replacement. The table requires `translation={x,y,z}`,
  `rotation={x,y,z,w}` and `scale={x,y,z}` arrays.
- `engine.components.get(entity, component_id)` reads a registered component
  as a JSON-compatible Lua value. Missing components return nil.
- `engine.components.set(entity, component_id, value)` deserializes and
  queues a component replacement. World insertion performs the component's
  normal validation before commit.
- `engine.components.remove(entity, component_id)` queues component removal.

Register user component types on the ScriptInstance with
`register_component::<T>()`, and also register them in every World with
`World::register_component::<T>()`. Component IDs are stable serialized IDs,
not Rust type names. Lua component values use serde-compatible JSON types;
unknown IDs, invalid fields and invalid component values are errors. Component
reads are callback-entry snapshots; writes/removals are deferred.

Transform values are local-space. Z Ideal uses a right-handed coordinate
system, +Y up and -Z forward. Quaternion arrays use x,y,z,w order. The math
layer validates finite translation/scale and finite non-zero rotation, which
is normalized before insertion. The host must register Transform in the World
before scripts can set it.

## Prefabs

The host registers validated prefabs by name with
`ScriptInstance::register_prefab`.

- `engine.prefabs.instantiate(name)` queues an instance and returns an opaque
  ticket.
- `engine.prefabs.entity(ticket, source_entity_id)` resolves one entity from
  a committed instance. A ticket cannot be resolved during the same callback
  that queued instantiation; resolve it in a later callback.
- `engine.prefabs.destroy(ticket)` queues destruction of all entities in the
  instance. The ticket becomes invalid after successful command application.

Prefab instantiation itself is transactional and preserves runtime handles
for existing scene entities. A failed later command in the same command buffer
can still leave earlier successful commands committed; partial results retain
the prefab ticket mapping so the host/script can recover.

## Command semantics

Each callback receives a fresh command buffer. Commands are applied FIFO after
the Lua callback succeeds. A Lua error discards that callback's buffer. The
scene command buffer itself is sequential, not transactional: if a queued
command fails during application, earlier commands remain applied and later
commands are discarded. Errors include partial entity/prefab creation results
where available. A start callback is considered started after Lua succeeds
even if subsequent command application reports an error, avoiding accidental
replay of the callback's side effects.

Transform and generic component reads are snapshots from callback entry;
writes are deferred until after the callback. A set followed by a get in the
same callback therefore reads the pre-callback value.

## Events, reload and API version

Events are dispatched through the optional
`on_event(self, event_name, json_payload, engine)` callback. Names are limited
to 128 bytes, serialized JSON payloads to 64 KiB and nesting depth to 64.
Events remain dispatchable while updates are paused.

An attached script receives its generation-safe attachment handle as
`engine.entity`. It is available only while the callback-scoped engine API is
active; scripts that are not attached to an entity do not receive this field.

`Z_IDEAL_SCRIPT_API_VERSION` reports API version 1. Reload replaces the VM and
script state only while the instance is Loaded or Shutdown. A Started script
must first be shut down; use the world-aware shutdown method when it owns scene
resources. Ordinary reload starts with fresh script-table state. The optional
`save_state(self)` and `restore_state(self, state)` hooks support bounded
JSON-compatible migration, including batch migration of package-managed
attachments; see Script state migration below.

## Execution boundary

The VM loads Lua's table, string, math and UTF-8 libraries in addition to the
language base environment. OS, IO, package, debug and coroutine libraries are
not loaded. File/dynamic loading helpers, protected-call helpers (pcall and
xpcall), explicit garbage-collector controls and console output globals are
removed from the base environment. Source is limited to 1 MiB. Each top-level
chunk and lifecycle callback has an independent instruction budget (100,000
by default, capped at 100,000,000), checked every 1,000 Lua VM instructions.
Each VM also has a per-instance allocator limit (16 MiB by default, configurable
from 256 KiB through 64 MiB). Each chunk and callback also has a 50 ms elapsed
time budget by default, configurable from 1 ms through 5 s and checked at the
same instruction-hook interval. Each lifecycle callback receives a fresh
native engine API quota of 4,096 operations; calls beyond that quota fail the
callback and discard its uncommitted scene commands. Work expanded by prefab
destruction is charged per affected entity against the same quota. Callback
component snapshots reject more than 65,536 entities, any single serialized
component larger than 1 MiB, or more than 8 MiB of aggregate serialized
component data. The byte limits bound serialized input, not the exact Rust
heap footprint of the resulting JSON value tree. Allocation, elapsed-time,
or host API quota exhaustion returns an execution error and discards that
callback's uncommitted scene commands.
The memory_used_bytes, memory_limit_bytes and time_budget accessors expose
runtime budget diagnostics.
This allocator limit does not include Rust-side component snapshots or other
host allocations. Protected calls are unavailable so a script cannot catch
and suppress instruction-budget, time-budget or allocation errors.

**This is not a hostile-code sandbox.** The elapsed-time check cannot
interrupt a long-running native host call. Native host APIs are quota-limited
to 4,096 operations per callback, and component snapshots have entity-count
and serialized-byte limits, but these do not provide an exact bound on Rust
heap overhead or the data volume of every individual host operation. The time
budget is therefore a soft Lua-execution bound, not a hard callback deadline.

### Script trust policy

The current in-process Lua runtime is intended only for trusted project code
controlled by the game developer. A cooked package, valid manifest, or source
fingerprint establishes integrity/consistency for the package workflow; it does
not establish publisher identity or make its scripts safe. Do not execute
scripts downloaded from users, mods, marketplaces, network peers, or other
untrusted sources in the game process. Do not treat removal of Lua's OS/IO
libraries as an operating-system security boundary.

Untrusted scripting requires a separately designed isolation boundary (for
example, a restricted worker process with an explicit IPC contract, OS-level
resource limits and termination supervision). That facility is not implemented
by this crate. Hard deadlines for native host calls, complete host-allocation
accounting and process isolation remain prerequisites before claiming support
for hostile scripts.

## Runtime integration and remaining work

`z-ideal-runtime` integrates `ScriptHost` into the fixed-step simulation. Its
serializable `ScriptSet` component stores ordered project-relative script URIs;
a verified `RuntimeScriptPackage` supplies the cooked sources. Runtime
simulation synchronizes package-managed attachments with scene changes,
starts scripts before simulation, dispatches fixed updates at the physics
fixed-step boundary, dispatches frame updates and physics events, and shuts
scripts down during orderly teardown. Script failures are returned in
`RuntimeFrameReport::script_diagnostics` and emitted through structured runtime
logging; one script failure does not prevent other attached scripts from
running.

The editor crate now provides a bounded diagnostics history model, a
poll-driven debounced package rebuild scheduler, and an EditorPlaySession that
composes simulation, package publication and diagnostics. The editor executable
still does not provide a graphical play/stop workflow or diagnostics window.
The runtime window renderer currently presents clear-only frames; ECS scene
extraction, persistent GPU resource residency, materials and draw submission
remain separate renderer integration work. Hard deadlines for native host calls
are not implemented: the elapsed-time budget is checked at Lua instruction-hook
intervals and cannot interrupt a long native call. The host API operation quota
does not bound data volume for every individual operation. Only trusted
project scripts should be executed until a formal trust policy and stronger
native-call controls are in place.

## Script state migration

A script can opt into hot-reload state migration by returning a JSON-compatible
value from save_state(self) and implementing restore_state(self, state) in
the replacement source. ScriptInstance::reload_with_state runs both hooks
under the VM's normal instruction and elapsed-time budgets, limits serialized
migration data to 1 MiB, and commits the replacement only after restore succeeds.
ScriptHost::reload_with_state preserves the attachment ID, entity/world binding,
component and prefab registries, and pause state, then starts the replacement.
Missing hooks are permitted and correspond to JSON null/no restoration.
The ordinary reload methods intentionally create fresh script-table state.

ScriptHost::reload_many_with_state prepares every replacement VM and migration
before swapping any attachment. A batch migration failure leaves all original
instances attached (in Shutdown state) so the complete batch can be retried;
replacement start failures are reported as diagnostics after the batch swap.


## Scene API edge-case contract

The scene API treats pending entities as callback-local handles: component and
transform reads return `nil` until the callback commits their spawn commands.
`entities.set_parent(child, nil)` detaches a child. Existing-entity reads reject
stale handles immediately; queued writes/removals are validated when the
callback command buffer is applied and can therefore report a command-application
error after earlier FIFO commands have succeeded. Prefab tickets resolve only
after the callback commits; unknown prefab names/source entity IDs and attempts
to destroy a pending ticket are explicit script errors.
