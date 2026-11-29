# z-ideal-runtime-app

The packaged runtime executable owns a RuntimeSimulation for its full process
lifetime and runs it from the cross-platform z-ideal-platform winit event
loop. It creates the native window on resumed, advances simulation on
RedrawRequested using a monotonic elapsed duration, requests subsequent
redraws at a bounded 16 ms cadence while active, and waits without spinning
while minimized, and shuts down script attachments on event-loop exit.
Platform and simulation errors are propagated to the process exit status.

At startup, --scene loads a versioned ECS scene JSON document and --scripts
opens and verifies a cooked Lua script package. Scene input is read with a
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
Subsequent frames extract the current ECS camera/mesh state, build material and scene
descriptor sets, create the four fixed-function PBR variants against a swapchain-
compatible pass, and invoke render_vulkan_scene_frame to record indexed glTF PBR
draws into the acquired swapchain framebuffer. The frame submission waits for its
fence before scoped descriptor, shader and pipeline resources are released; immutable
environment cubes remain owned by the runtime until renderer teardown. Resize,
zero-sized/minimized windows, out-of-date acquisition and
suboptimal presentation are handled by the window renderer.

The packaged path currently uses a built-in neutral studio HDRI for diffuse/specular
IBL, one directional light, a neutral depth map with directional shadows disabled,
and a neutral AO map with AO strength disabled. Project-selected HDR environments,
actual directional shadow-map rendering, and the SSAO compute pass are not yet
connected to this app path. Material textures, uploaded scene meshes, the GPU irradiance/specular cube images,
and the neutral shadow/AO images and samplers are persistent. All environment and
neutral-target image uploads/initialization happen once during runtime renderer
initialization. Shader compilation and CPU IBL convolution are cached process-wide.
Neutral-target views, descriptor sets, shader modules, pipeline layout and four PBR
pipelines are still created in the per-frame scope. This remains a correctness-first
integration slice, not the final performance/ownership architecture; persistent
owned pipeline/layout/descriptor resources are the next rendering milestone. Set Z_IDEAL_VULKAN_VALIDATION=1 to enable Khronos validation
for the packaged runtime. The first PBR frame logs its indexed draw count and
reports any validation-layer messages.

The editor's Vulkan scene viewport is not integrated yet.
