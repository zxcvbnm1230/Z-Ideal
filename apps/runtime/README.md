# z-ideal-runtime-app

The packaged runtime executable owns a RuntimeSimulation for its full process
lifetime and runs it from the cross-platform z-ideal-platform winit event
loop. It creates the native window on resumed, advances simulation on
RedrawRequested using a monotonic elapsed duration, requests subsequent
redraws at a bounded 16 ms cadence while active, and waits without spinning
while minimized, and shuts down script attachments on event-loop exit.
Platform and simulation errors are propagated to the process exit status.

At startup, --validate-package accepts a game package directory and verifies the full manifest inventory and target compatibility without creating a window, Vulkan device, or audio device; this is intended for package diagnostics and headless CI. --package accepts a game package directory. Before creating the native window or Vulkan device, the runtime loads and strictly validates game-manifest.json (schema version 2), rejects target OS/architecture mismatches before window creation, and verifies every inventoried file (including exact byte size and FNV-1a change-detection fingerprint), and resolves the manifest entry scene plus optional cooked Lua and audio packages beneath the canonical package root. Optional audio is verified and decoded before playback is mounted; a missing or unavailable audio device fails startup rather than silently disabling audio. A package cannot be combined with --scene, --scripts, or --audio. The existing development workflow accepts --scene, --scripts, and --audio independently. The manifest fingerprint is not cryptographic authentication. The `z-ideal-export` workspace command assembles packages from an explicit target runtime executable; run the packaged executable from the package root with `./bin/<runtime-filename> --package .` on Unix-like systems (use the corresponding executable path on other platforms). Add `--profile-frames` to report 300-frame host timing windows and graphics-queue GPU timestamp distributions (p50/p95/maximum/mean) when the selected Vulkan queue supports timestamp queries. Host render time may include CPU submission and presentation waits; GPU timestamp time measures recorded GPU commands and excludes display scan-out.

At startup, --scene loads a versioned ECS scene JSON document, --scripts
opens and verifies a cooked Lua script package, and --audio opens and verifies
a cooked audio package. Scene input is read with a
64 MiB hard byte limit and must be valid UTF-8 before deserialization. The
script package is mounted before scene entities are loaded, so ScriptSet
attachments resolve during the first simulation frame. Built-in Transform,
perspective camera, physics, script-set, and glTF scene-reference component
schemas are registered by the runtime simulation.

The scene file's parent directory is treated as the project asset root; when
the scene path is a bare filename, the current directory is used. Every
distinct glTF URI referenced by scene mesh instances is resolved beneath that
root, canonicalized to reject symlink escapes, imported through the bounded
glTF importer, and inserted into an AssetCache<GltfImport> under its stable
mesh asset ID. Runtime loading caps scenes at 256 unique glTF assets, limits
per-asset external resources and decoded images, and caps aggregate imported
vertex/index/image payload storage at 512 MiB. This payload accounting does not
include allocator overhead, strings, node/material metadata, or GPU allocations.
A scene with mesh instances must contain a perspective camera.
After Vulkan device creation, the runtime extracts that camera's render snapshot
and uploads the referenced primitives into persistent VulkanSceneMeshes. It also
builds an asset-scoped GltfMaterialTextureCache and material-to-texture-set map.
Texture images are retained with shared logical-device ownership, deduplicated by
asset URI, texture index, and color-space use, and include explicit neutral fallback
textures for absent glTF material slots.

The runtime creates a persistent Vulkan presentation context, swapchain, frame
scheduler and color/depth render pass for its native window. On the first acquired
frame, all unique cached material textures are uploaded outside the render pass.
Subsequent frames extract the current ECS camera/mesh state, allocate and write frame-local
material and scene descriptor sets, create the four fixed-function PBR variants against a
swapchain-compatible pass when needed, and invoke render_vulkan_scene_frame to record
indexed glTF PBR draws into the acquired swapchain framebuffer. The descriptor-set
wrappers own shared references to their pool and layouts. Each frame allocates its own
material and scene sets from the retained pool. Descriptor-resource leases retain the
referenced buffers, image views, and samplers through the synchronous submission fence;
frame-owned sets are dropped after completion, before the next pool reset. Pool growth
replaces the pool when concurrent material capacity increases. Descriptor sets are not
cached across packaged-runtime frames. Immutable environment cubes remain owned by the
runtime until renderer teardown. Resize, zero-sized/minimized windows, out-of-date acquisition and
suboptimal presentation are handled by the window renderer.

The packaged path currently uses a built-in neutral studio HDRI for diffuse/specular
IBL, one directional light, a neutral depth map with directional shadows disabled,
and a neutral AO map with AO strength disabled. Project-selected HDR environments,
actual directional shadow-map rendering, and the SSAO compute pass are not yet
connected to this app path. Material textures, uploaded scene meshes, the GPU irradiance/specular cube images,
and the neutral shadow/AO images and samplers are persistent. All environment and
neutral-target image uploads/initialization happen once during runtime renderer
initialization. Shader compilation and CPU IBL convolution are cached process-wide.
Neutral-target and environment cube views, descriptor sets, and descriptor-resource
leases remain frame-scoped; leases are released only after the synchronous submission
fence completes. Shader modules, pipeline layout, descriptor pool/layouts and four PBR
pipelines are retained by the packaged PBR environment. Set Z_IDEAL_VULKAN_VALIDATION=1 to enable Khronos validation
for the packaged runtime. The first PBR frame logs its indexed draw count and
reports any validation-layer messages.

Runtime audio can be enabled by explicitly installing an AudioEngine on
RuntimeSimulation. RuntimeAudioPackage::open_cooked verifies a versioned
audio-manifest.json and every source fingerprint before exposing the package;
load_clip rechecks the selected source before bounded miniaudio decoding.
AudioBuildPipeline and the editor executable's cook-audio command create these
packages from WAV, MP3, FLAC, and OGG source files. RuntimeAudioPackage::open
also retains directory discovery for development packages without a manifest.
AudioEmitter components synchronize to non-spatial voices on frame advancement.
Package cooking rejects symlinks and bounds filesystem entries (65,536), files
(16,384), nesting depth (128), each encoded file (64 MiB), and aggregate
encoded sources (512 MiB). The FNV-1a fingerprint detects accidental changes;
it is not cryptographic authentication. The executable does not automatically
mount an audio package; the host application must call the runtime API.

The editor's Vulkan scene viewport is not integrated yet.


## Release diagnostics

The runtime writes its version, target operating system, architecture, and
build profile at startup. Panics are recorded through tracing with source
location and payload while retaining the platform's default panic output. For
useful crash reports, capture stderr and rerun with `RUST_BACKTRACE=1`; do not
include private project assets or secrets in submitted logs.

Use `z-ideal-runtime-app --package ./release/game --profile-frames` to enable
bounded host-side frame profiling. The runtime reports one summary every 300
frames and a final partial window on event-loop exit. The frame clock starts
after window and renderer initialization, so startup time is excluded from the
first frame interval. Each summary includes p50, p95, maximum, and mean
wall-clock elapsed time for the frame interval, simulation, render
submission/presentation, and total frame work. These
measurements can include time spent waiting for presentation; they do not
measure process CPU consumption or GPU execution time. The flag can also be
combined with the development `--scene`, `--scripts`, and `--audio` options,
but not with headless `--validate-package`.
