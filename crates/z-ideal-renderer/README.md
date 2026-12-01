# z-ideal-renderer

The renderer owns Vulkan instance/device bootstrap, window surfaces, swapchains,
frame synchronization, command recording, render passes, framebuffers, shaders,
pipelines and GPU resources.

## Persistent window presentation

VulkanContext::new_for_window creates a presentation-capable device and
surface. The context exposes a shared device owner for long-lived scheduler
objects, and create_swapchain returns an independently owned swapchain that
retains its device and surface. VulkanFrameScheduler retains its device and
reusable synchronization primitives. VulkanRenderPass and framebuffer owners
retain their parent device, so these objects can be stored in an application
renderer without self-referential Rust structs or unsafe lifetime extensions.

VulkanWindowRenderer composes those owners for one winit window. It handles
zero-sized extents, swapchain recreation, image acquisition, a color+depth
render pass, queue submission, fence completion and presentation. The D32_SFLOAT
depth image is persistently owned by the window renderer and reused across frames;
it is recreated transactionally when the drawable extent changes. The renderer
also retains a resettable graphics command pool and one primary command buffer;
the command buffer is reset and rerecorded only after the prior frame submission
has completed. This avoids command-pool creation and command-buffer allocation in
the frame loop. Command recording also tracks vertex/index buffer bindings and
suppresses redundant binds when consecutive draws reuse the same buffers. A
lightweight image view and framebuffer wrapper remain scoped to each acquired
frame, so their attachment borrows cannot outlive the depth image.
Unsupported depth formats fail explicitly during image/framebuffer creation.

`WindowFrameRecorder` and `render_frame_with` let a higher-level runtime record
resource barriers and scene draws into the actual acquired swapchain framebuffer.
`VulkanGraphicsPipeline` owns its compiled pipeline independently of the shader
module and render-pass wrapper used at creation. It retains its pipeline layout
and a validated render-pass compatibility signature, allowing the shader modules
and temporary creation pass to be destroyed and the pipeline to be bound inside a
distinct compatible pass after swapchain recreation. `VulkanPipelineLayout::new_owned`
retains shared device ownership and copies descriptor-layout handles/signatures, so
an application can share the layout with persistent graphics pipelines without a
self-referential owner. The source descriptor-set layouts must remain alive for the
lifetime of descriptor sets allocated from them. `VulkanPipelineLayout` itself is
device-owned and no longer carries Rust borrows of those source layout wrappers. `VulkanSceneRenderer::new_owned_with_cache`
retains the shared layout and all four glTF material variants; its compatibility
query lets the runtime reuse those pipelines across extent-only swapchain recreation
and rebuild them if attachment compatibility changes. The packaged PBR runtime now
creates the shared pipeline layout once and lazily creates/caches the four actual
`VkPipeline` objects on first render; extent-only resizes reuse them, while a changed
attachment compatibility signature causes a rebuild. Material and scene uniform buffers
are retained across frames (material buffers are keyed by asset URI/material index). The
descriptor pool and layouts are retained, while each frame allocates fresh owned sets and
keeps descriptor resource leases alive through its submission fence. Descriptor-set layouts can also be created with
shared device ownership via `VulkanDescriptorSetLayout::new_owned`; the packaged PBR
environment retains its material and scene layouts across frames.
The runtime also supplies a persistent device pipeline cache to amortize repeated
pipeline compilation.
`VulkanDescriptorPool::new_owned` creates a descriptor pool with shared device
ownership. `VulkanDescriptorPool::allocate_set_owned`, available on an `Arc`-owned
static pool and layout, returns a `VulkanDescriptorSetOwned` that retains both owners
until the set is dropped. The owned wrapper exposes descriptor writes and read-only
layout/handle access without exposing mutable access to its internal borrowed wrapper. The borrowed `allocate_set` API remains available. Pool reset
requires exclusive access to the pool and caller-proven GPU completion; owned sets keep
the pool shared and therefore prevent reset while they remain alive. Descriptor resource
leases still retain the exact buffers, image views, and samplers through submission
completion.

The packaged PBR environment retains its descriptor pool and layouts. It allocates
owned scene/material descriptor sets for each frame, then drops those sets only after
the synchronous submission fence has completed. The next frame may reset and reuse the
pool after the frame-owned set wrappers are gone. Pool capacity grows when the maximum
concurrent material count increases. This establishes safe owned-set lifetimes and
post-fence pool reuse; descriptor sets are not cached across packaged-runtime frames.

`VulkanPipelineCache` is a device-owned `VkPipelineCache` that can be reused across
pipeline creation calls; `VulkanGraphicsPipeline::new_with_cache` and
`VulkanSceneRenderer::new_with_cache` accept it explicitly. Cache data can be queried, loaded, and atomically saved by callers. Vulkan
validates implementation-defined cache data when it is loaded; applications should
still scope files to the intended device/driver and treat rejected data as a cache
miss. The cache does not retain `VkPipeline` objects or replace application-level
pipeline/layout/descriptor caches. Cache access must be externally synchronized if pipelines are created from
multiple threads. The callback runs inside the renderer-owned color+depth pass, and submission is
waited before returning. `device_owner` provides shared device ownership, while
`drawable_extent` reports the current pixel extent (zero while suspended) and
`create_compatible_scene_render_pass` creates a render-pass-compatible pass so
persistent pipeline objects can be built without borrowing the mutable window
renderer. Runtime scene code should derive dynamic viewport/scissor state from
that extent after every resize. Command recording validates Vulkan render-pass compatibility (attachment
formats/sample counts, subpass attachment references, and dependency count/flags), not raw
handle identity; load/store operations, initial/final layouts, dependency stage/access masks,
and preserve attachments do not affect that compatibility check. `render_clear_frame`
remains the explicit clear-only convenience path.

`VulkanImage::new_owned`, `VulkanSampler::new_owned`, and
`VulkanShaderModule::new_owned` retain an `Arc` owner of the logical device for
long-lived GPU resources. `VulkanTexture2D::{new_owned,from_import_owned,from_hdr_environment_owned}`
retain an `Arc` owner of the logical device and return resources that can be stored
in application-owned caches without borrowing the renderer. The ordinary constructors
remain available with their existing borrow-scoped types. Owned texture uploads accept
shorter-lived command recordings while checking device identity; the caller still
keeps the owned texture alive through submission completion. Image views remain
borrowed from their image, preserving view-before-image destruction order. Descriptor
resource leases retain the exact buffer, image-view, and sampler objects they reference;
`DescriptorSetLeaseRef` exposes lease-scoped opaque identities and image descriptor
layouts so higher-level coordinators can validate resource declarations without
extending raw-handle lifetimes. These accessors are valid only while the lease remains
alive; they do not perform synchronization or layout transitions.

## CPU-backed viewport readback

`VulkanOffscreenTarget` owns a single-sample RGBA8 color image, D32 depth image,
render pass, host-visible transfer buffer, and reusable command pool/buffer. Its
synchronous `render_clear_and_readback` path records the clear, image-to-buffer
copy, transfer-to-host barrier, queue submission, and fence wait before returning
owned tightly packed `ViewportPixels`. Dimensions are non-zero and the RGBA8
allocation is capped at 256 MiB. The returned bytes are row-major in Vulkan image
row order; callers own display encoding and vertical-orientation policy. This
provides a backend-neutral CPU upload boundary for UI renderers such as eframe's
OpenGL backend without creating a Vulkan swapchain for the UI window.

The `render_with` callback records caller-owned scene commands inside the
offscreen color/depth pass before the target performs the transfer/readback. The
runtime's packaged PBR recorder uses this path to draw imported glTF scenes with
the same material descriptors and four pipeline variants as window rendering.
The editor owns a headless Vulkan device and persistent PBR/material/mesh
resources, then uploads the returned pixels into its eframe egui texture; the
native editor window remains OpenGL and has no Vulkan surface or swapchain.
Deterministic clear/readback and imported-scene PBR pixel tests run on Vulkan
hosts. The synchronous fence wait is a correctness baseline; asynchronous
readback/frame pipelining remains outstanding.

## Path-tracing acceleration foundation

The renderer exposes a deterministic CPU BVH reference implementation (`CpuBvh`) with a flattened 48-byte node layout, stable source primitive IDs, validated normalized rays, AABB traversal, and nearest two-sided triangle intersections. The runtime consumes its flattened node, triangle, and primitive-index arrays through a Vulkan compute ray-query stage and compares GPU hit records against this CPU reference in an ignored validation-layer integration test. This is an acceleration and first-bounce shading foundation only: it does not create Vulkan hardware acceleration structures or provide multi-bounce global illumination. The current builder uses median centroid splits and leaves of up to four triangles; a surface-area heuristic builder remains future work.

## Validation

Window/swapchain tests are integration tests and require a working display,
Vulkan driver and VK_LAYER_KHRONOS_validation. The Linux presentation test
uses Wayland and requires a running Wayland compositor. The Vulkan validation
workflow starts a headless Weston compositor; local runs can use the current
Wayland desktop session. Environments without these prerequisites must report
those tests as unavailable rather than treating ignored tests as passed.


### Device-local indexed mesh uploads

MeshGpu::upload_batch validates a batch of triangle primitives, packs their vertex/index payloads into one host-visible staging allocation, allocates device-local vertex/index destinations, and records all copies in one graphics-queue submission. A transfer-write to vertex-input barrier is recorded after the copies. Staging and destination buffers are retained by the fence-backed submission until its completion is acknowledged. Runtime scene mesh resolution uses this batched path; the single-primitive MeshGpu::upload API remains available as a direct host-visible upload path. The runtime's explicit pre-draw barrier orders the completed transfer writes before subsequent vertex/index reads.


Compute shader reflection includes the SPIR-V `LocalSize` execution mode as
`ShaderReflection::local_workgroup_size`. This lets dispatch planners derive
workgroup counts from the compiled shader interface instead of repeating GLSL
local-size constants in host code. Non-compute shaders expose no local workgroup
size.


## Reflected descriptor-set layouts

DescriptorSetLayoutConfig::from_shader_reflections derives a sorted set layout
from compiled shader reflection. It merges matching bindings across shader stages
by combining stage visibility and rejects conflicting descriptor types or array
lengths. Bindings belonging to other set indices are ignored, allowing callers to
derive each set independently without duplicating GLSL binding declarations in
Rust. DescriptorPoolConfig::for_layout also derives checked descriptor-type capacities
for multiple copies of one layout. Resource writes and access/synchronization declarations remain explicit;
reflection describes the interface, not the resources to bind or their hazards.
