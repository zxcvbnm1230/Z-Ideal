# Z Ideal Implementation Roadmap

This is a dependency-ordered roadmap, not a claim that these systems are already implemented.

## Phase 0 — Project foundation
- Cargo workspace, stable toolchain, formatting/lint/test CI.
- `AGENTS.md`, subsystem skills, architecture decision records.
- Structured logging, error conventions, configuration, build metadata.
- Cross-platform build smoke tests.

**Exit gate:** clean workspace builds on Windows, macOS, and Ubuntu 24.04+; CI gates are active.

## Phase 1 — Core, math, ECS, and scenes
- Math types and coordinate conventions.
- Generation-safe entities and component storage.
- Transform hierarchy and deterministic scheduling.
- Scene serialization, validation, and versioning.
- Prefab creation and instantiation.

**Exit gate:** exhaustive ECS/scene unit and integration tests; round-trip and migration fixtures.

## Phase 2 — Platform and Vulkan foundation
- Window/input/platform layer.
- Vulkan instance/device/queue selection.
- Validation layers, swapchain lifecycle, resource wrappers.
- Shader compilation and reflection pipeline.
**Validated and merged to main.** See [Phase 2 implementation and validation notes](phase-2-platform-vulkan.md).

**Exit gate:** stable startup/shutdown, resize/recreation, validation-clean smoke test on each supported platform.

## Phase 3 — Asset pipeline and first renderer

**Complete and validated.** See [Phase 3 status](phase-3-assets-and-first-renderer.md).
- glTF 2.0/GLB import, textures, material conversion.
- Asset handles, cache, dependency graph and metadata.
- Mesh rendering, camera, depth, HDR target and tone mapping.

**Exit gate:** deterministic sample scene rendering and robust malformed-asset handling.

## Phase 4 — PBR and lighting

**Complete and validated.** See [Phase 4 status](phase-4-pbr-and-lighting.md).
- Metallic-roughness materials and texture slots.
- HDRI import, irradiance and prefiltered environment maps.
- Directional/point/spot lighting as scoped.
- Filtered shadow maps and SSAO.

**Exit gate:** reference scenes and image regression tests with documented tolerances.

## Phase 5 — Physics and Lua

**Complete and validated.** See [Phase 5 implementation notes](phase-5-physics-and-lua.md) and the [public API coverage audit](phase-5-api-coverage.md).
- Box3D adapter, collider/body components, queries and events.
- Fixed-step simulation.
- Lua VM, script assets, lifecycle, entity/component API.
- Prefab spawn and entity create/destroy commands.

**Exit gate:** every public physics and Lua API path covered by automated tests.

This gate is met: the method-by-method audit maps the public physics, scripting,
and callback-scoped Lua surface to focused positive and invalid-input tests; the
full workspace formatting, Clippy, and test gates pass. Hardware-gated packaged
PBR descriptor reuse is additionally covered by an explicitly run Vulkan
validation test. Cross-platform CI is configured for Ubuntu 24.04, Windows, and
macOS; this local validation run was performed on Linux/NVIDIA.

## Phase 6 — Audio and editor

**Complete and manually accepted.** See [Phase 6 implementation notes](phase-6-audio-and-editor.md).

- miniaudio device and resource lifecycle.
- Spatial audio components.
- Editor hierarchy, inspector, viewport, gizmos, asset browser and play mode.

The audio device/mixer, bounded in-memory decoding and decoded-clip cache,
serialized listener/emitter components, editor inspector integration, and
transform-driven spatial runtime emitter-to-voice synchronization are
implemented. Audio source importing, versioned package cooking, and verified
runtime manifest loading are also implemented. The Assets panel discovers
supported audio files and persists metadata in `.z-ideal/asset-catalog.json`;
the `watch-audio` command publishes immutable package generations after
debounced fingerprint changes. During Play, the editor automatically mounts
verified watcher generations, retries device-open or mount failures, and prunes
old completed packages while preserving recent, active, and pending generations.
The editor has Move/Rotate/Scale pointer gizmo modes, World/Local Move and
Rotate spaces, sampled rotation rings with nearest-curve tangent dragging, and
single-transaction undo/redo. Hierarchy-parented pointer drags have regression
coverage. Transform-driven spatial mixing uses deterministic active-listener
selection, world-space linear attenuation, and listener-relative stereo balance.
The Vulkan RGBA8 offscreen readback, packaged PBR offscreen renderer, and egui
CPU texture-upload path are integrated: the editor owns a headless Vulkan device,
persistent PBR/material/mesh resources, and a resize-aware offscreen target, then
renders selected glTF scenes into the egui texture. The PBR scene pixel test
passes on the local Vulkan ICD with validation enabled. Readback is synchronous
and UI-thread-bound, so asynchronous frame pipelining and interactive visual
inspection remain. The Assets panel supports filename search and type filters in
addition to scene opening, glTF import, and audio registration. General CI and
native-platform CI now pass across Ubuntu, Windows 2025, and macOS (Apple Silicon
and Intel); native audio device lifecycle smoke tests pass on Windows and Intel
macOS. The editor's split inspector/viewport layout and empty-state guidance
have been visually smoke-tested on KDE Wayland. The local one-second native tone
was audibly confirmed by the user on 2026-12-01. The user confirmed the imported
glTF model is visible in the editor viewport on 2026-12-02.

**Exit gate:** editor authoring and PBR viewport pixel tests, stable play/stop state restoration, Windows/macOS native audio CI, local physical-device audio output, and loaded-glTF viewport inspection all pass.

## Phase 7 — Export and release hardening

**In progress.** See [Phase 7 implementation notes](phase-7-export-and-release.md).
- Asset cooking and runtime manifest.
- Editor-free runtime packaging.
- Clean-room launch tests, headless cross-platform package validation, and deterministic per-platform release ZIP archives.
- Performance profiling, crash diagnostics, dependency/license review and release documentation.

**Exit gate:** reproducible release artifacts and clean-environment tests on all supported platforms, including verified distribution archives, native dependency closure, and required signing/notarization.

A phase exits only when its tests, documentation, and platform requirements are met. See `docs/adr` for architectural decisions.
