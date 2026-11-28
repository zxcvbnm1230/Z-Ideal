# Z Ideal editor tooling

The editor crate owns authoring workflows and editor-only presentation state. It must not be a dependency of `z-ideal-runtime`.

## Script diagnostics

`ScriptDiagnosticsPanel` is the bounded history model for an editor diagnostics view. The runtime remains responsible for executing scripts and produces `ScriptDiagnostic` values in `RuntimeFrameReport::script_diagnostics` (or from explicit event/shutdown operations). The editor forwards those values to `ScriptDiagnosticsPanel::extend` in their supplied order.

The panel retains the newest 256 diagnostics by default. Capacity is explicitly configurable with a non-zero value. Oldest entries are evicted when full, and the cumulative eviction count is exposed so a UI can communicate that older messages are no longer retained. `clear` resets both retained entries and the eviction count. The model does not execute scripts, mutate runtime state, or classify severity that the runtime diagnostic contract does not provide.

This crate currently provides the diagnostics data model, not a graphical diagnostics window. A GUI frontend must render the retained source message, lifecycle phase, script attachment ID, and generation-safe entity identity, and should expose the eviction count and clear action.

## Automatic script package rebuilding

`ScriptPackageBuildScheduler` polls a project script directory, imports and fingerprints every Lua source, debounces changes, cooks into a unique immutable generation directory, verifies the package, and checks that the source tree remained stable during cooking. It detects content changes independently of file size and timestamp granularity. Failed builds do not replace or delete the last successful generation. A published `ScriptPackageBuild` exposes a verified `RuntimeScriptPackage` that can be mounted into `RuntimeSimulation`.

The scheduler is synchronous and must be polled by its owner. It deliberately does not create a hidden worker thread. The editor executable exposes `watch-scripts --source <directory> --output <package-root> [--debounce-ms <milliseconds>]`; it polls at 100 ms intervals and publishes each successful generation under a unique child directory. The command reports build failures and continues watching. Stop it with Ctrl-C.

The watcher is a development workflow, not yet part of a graphical editor project session. A future GUI frontend should own the scheduler on a worker, marshal completed package results onto its main thread, and decide when to mount a new generation into play mode. Existing runtime script instances are not hot-reloaded or state-migrated by package publication.

## Editor play-mode session

EditorPlaySession composes RuntimeSimulation, the debounced script-package
scheduler, and bounded script-diagnostics history. Polling mounts only verified
immutable package generations. On replacement, RuntimeSimulation shuts down
and detaches package-managed scripts before switching generations; scene
ScriptSet attachments are resolved against the newly mounted package on the
next simulation advance. Direct script attachments remain independent.

The session records script diagnostics produced by frame advancement, event
dispatch, and shutdown. Package mounting failures retain the candidate
immutable package path for a later retry. Discovery, hashing, cooking and
verification are synchronous in poll_script_changes; a graphical editor
should perform that work on a worker and return the verified package to the
play-mode owner thread. Running-script state migration is not provided.
