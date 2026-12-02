# z-ideal-runtime

Editor-independent runtime integration for loading engine assets into a game world.

## glTF scene instantiation

`instantiate_gltf_scene` and `instantiate_default_gltf_scene` convert a CPU-side `GltfImport` into ECS entities. Each selected source node receives a validated local `Transform`; node parentage is reproduced in the world hierarchy. Optional names are stored in `GltfNodeName`. Nodes with a mesh receive `GltfMeshInstance`, which records the project-relative source URI, source mesh-table index, and source node index.

The caller owns the imported asset and the `World`. The ECS component stores a logical URI and indices, not a pointer or borrowed reference, so asset lifetime remains explicit and the renderer can resolve the mesh data through the asset system. A `GltfSceneInstance` provides deterministic source-node-to-entity mappings.

The operation validates the selected reachable hierarchy before creating entities. If an ECS operation fails during creation, entities created by that operation are despawned in reverse creation order. Component registration remains in the world, as component registries are world-level schema state.

## Primary perspective-camera rays

`generate_perspective_camera_rays` converts an explicit view/projection pair and non-zero target extent into a row-major array of normalized world-space rays, one per pixel center. It unprojects the Vulkan zero-to-one far clip plane, applies the inverse view transform, and validates matrices, the distance interval, and allocation. The caller supplies the ray interval and owns scheduling/upload of the resulting array. This is a CPU ray-generation stage; it does not yet perform material evaluation, lighting, sampling, or radiance accumulation.

## Renderer-neutral scene extraction

`extract_render_scene(&World, camera_entity)` creates an owned `RenderSceneSnapshot` for a caller-selected perspective camera. It contains the camera view and Vulkan-compatible projection matrices plus mesh-instance records in deterministic entity order. Each mesh record contains its entity, source asset URI/index reference, and composed object-to-world matrix. Camera and mesh transforms include ancestor transforms.

Camera selection is explicit when multiple cameras exist. Extraction rejects missing cameras, non-invertible/non-finite camera transforms, invalid projections, and non-finite mesh world transforms. The snapshot owns its mesh references and matrices and does not borrow the world. It deliberately contains no Vulkan handles or renderer backend types.

## Vulkan scene mesh adapter

`VulkanSceneMeshes::upload` resolves the distinct `(AssetUri, mesh_index)` references in a snapshot against an `AssetCache<GltfImport>`, using the stable `AssetKind::Mesh` identity. It uploads every primitive in each referenced imported mesh through `MeshGpu::upload_batch`. Each imported mesh uses one packed host-visible staging allocation and one graphics-queue submission to populate device-local vertex/index buffers. Each GPU buffer retains shared ownership of its logical Vulkan device, so the completed scene-mesh adapter is persistent runtime state and does not borrow the device owner's stack frame. Missing assets, missing or ambiguous mesh indices, empty meshes, and unsupported/malformed primitives are returned as explicit errors; partial GPU allocations are dropped if construction fails.

The adapter retains strong `AssetHandle<GltfImport>` values for the imported assets and owns the resulting `MeshGpu` resources. Each mesh buffer retains shared ownership of the logical Vulkan device, so the adapter may outlive the caller's device handle; dropping the adapter releases its buffers before releasing their final device owners. The upload submission records transfer-write visibility before vertex/index input. Call `record_upload_barriers` outside the consuming render pass to order completed transfer writes before later graphics draws; Vulkan does not permit this ordinary barrier inside a render pass. Then bind a compatible graphics pipeline inside the render pass and call `record_draws` to draw every primitive for each snapshot instance using the snapshot view-projection matrix and each instance's model matrix. `record_draws_with_materials` adds a per-primitive callback with the pinned optional `ImportedMaterial`, allowing callers to bind the appropriate material descriptors immediately before each draw.

The caller must bind a graphics pipeline compatible with MeshGpu::vertex_binding, MeshGpu::vertex_attributes, and the selected draw API's push-constant range. record_draws and record_draws_with_materials use the 64-byte MVP range. record_pbr_draws_with_materials uses the five-attribute position/UV0/normal/tangent/UV1 vertex format and a 128-byte vertex push-constant range containing MVP followed by model matrix. `build_pbr_render_queue` converts a `RenderSceneSnapshot` into an owned CPU-only `PbrSceneRenderQueue`; it copies asset/material identities, transforms, and camera-space depth, so the queue no longer borrows ECS entities or the source snapshot. Opaque/masked draws are grouped by single-/double-sided pipeline variant and imported material identity; blended draws remain after opaque draws and sort far-to-near by transformed object origin. Non-finite transforms and depths are rejected before recording. The queue is the explicit frontend/backend boundary: `VulkanSceneFrame::new` prepares it before command recording, while the Vulkan backend resolves GPU mesh/material resources and emits indexed draws. This is an adaptation of the frontend/backend split, draw-call processing, and separate instance-data management described in Saber's [REAC 2025 Swarm Engine presentation](https://enginearchitecture.org/downloads/REAC_2025_Saber.pdf), not a reproduction of its proprietary implementation. `VulkanSceneRenderer` owns four compatible fixed-function pipeline variants (opaque/masked or blended, each single- or double-sided), binds the scene descriptor set once, and changes pipeline/viewport/scissor only when the active variant changes. The material callback still runs for every primitive so applications can select per-instance descriptor overrides; fixed-function alpha/sidedness state continues to follow the imported material. The renderer borrows the pipeline layout, shader modules, and render pass; target/framebuffer, descriptor allocation, scene/material resource lifetime, and frame synchronization remain explicit. Object-origin transparency sorting is a deterministic approximation; intersecting or unusually large transparent meshes may need application-specific bounds sorting. GPU-driven static geometry, visibility culling, and instance-buffer compaction are not implemented by this queue.

## ECS scene submission to a Vulkan window

`VulkanSceneFrame::new` extracts renderer-neutral ECS state from an explicitly
selected camera and builds an owned `PbrSceneRenderQueue` before backend recording.
`render_vulkan_scene_frame` consumes that prepared queue, persistent `VulkanSceneMeshes`,
the four-variant `VulkanSceneRenderer`, a scene descriptor lease, and a per-primitive
material binder to record one acquired `VulkanWindowRenderer` frame. It records mesh transfer-write visibility barriers before
the render pass, begins the renderer-owned color+depth swapchain pass, records the
PBR indexed draws, ends the pass, submits, waits for completion, and presents. A
missing/invalid selected camera or unresolved GPU mesh is an explicit error. The
returned draw count is present only when a frame was actually recorded; suspended,
skipped, and swapchain-recreation outcomes are distinguished.

`render_vulkan_material_texture_upload_frame` and
`render_vulkan_material_texture_upload_offscreen_frame` are the packaged-runtime
and editor bootstrap paths for `GltfMaterialTextureCache`: they record every unique
cached texture upload and transition before the clear/presentation pass. They do
not draw scene geometry.

The packaged executable now follows that bootstrap frame with the real
`render_pbr_window_frame` path; the editor uses `render_pbr_offscreen_frame`
with the same PBR resources and draw queue. The runtime crate's `pbr_renderer` module owns
`PbrEnvironment` and builds the set-0 material descriptors and set-1 scene
descriptor, creates the neutral IBL, shadow and AO inputs, creates the PBR shaders
and four compatible pipeline variants, and supplies a material binder for each
indexed primitive draw. It exposes both swapchain and CPU-presentable offscreen
entry points, so editor and packaged runtime share the same PBR implementation. The current neutral
inputs disable shadow and AO contributions; a built-in neutral studio environment
provides diffuse and specular IBL, and one directional light illuminates the scene.
Project HDR environment selection, actual shadow-map rendering and SSAO dispatch
remain follow-up integration work.

The application keeps uploaded scene meshes, material textures, GPU
irradiance/specular cube images, and neutral shadow/AO images and samplers persistent.
The environment cubes and neutral targets use shared logical-device ownership and
are uploaded/initialized once during runtime renderer initialization; CPU shader
compilation and IBL convolution are cached as well. The current application adapter
still constructs neutral-target views, descriptor sets, shader modules, pipeline
layout and PBR pipelines in a per-frame scope so that the existing borrowed-resource
API can guarantee teardown after the synchronous frame fence. This is a
correctness-first bridge, not the final performance architecture; persistent
owned pipeline/layout/descriptor resources and resize-aware render-target reuse
remain outstanding. The generic helper continues to require the
caller to populate `AssetCache<GltfImport>`, create persistent
`VulkanSceneMeshes::upload` resources, create a compatible scene render pass from
`VulkanWindowRenderer::create_compatible_scene_render_pass`, build the PBR shaders,
descriptor layouts and pipeline with `gltf_pbr_window_pipeline_config`, and provide
a live set-1 scene descriptor plus a set-0 material binder.

`VulkanWindowRenderer` persistently owns a D32_SFLOAT depth image alongside its
color+depth render pass. It reuses that image across serialized submissions and
recreates it transactionally when the drawable extent changes; the image view and
framebuffer are scoped to each acquired frame. Depth-tested opaque/masked and
transparent PBR variants therefore share a compatible window render pass.
`VulkanSceneViewport::from_extent` builds matching full-target dynamic viewport and
scissor state from the current non-zero pixel extent, while
`VulkanWindowRenderer::drawable_extent` reports zero dimensions during suspension.
PBR queue preparation groups opaque/masked primitives by pipeline sidedness and
material identity, then submits blended primitives in camera-space back-to-front
order. Stable sorting preserves source order for equal-depth blended draws. The sort
uses object origins rather than geometry bounds, so intersecting or unusually large
transparent meshes may need a more specialized ordering policy.

## Standard glTF metallic-roughness PBR

GltfMaterialTextureSet::from_import creates five semantic texture resources for an imported material. Base-color and emissive use sRGB; metallic-roughness, normal, and occlusion use linear formats. When one source texture is used in both color spaces it is uploaded separately for each semantic use. Absent slots receive explicit glTF-neutral 1x1 textures: white base color, white metallic-roughness, tangent-space neutral normal, white occlusion, and black emissive. `GltfMaterialTextureCache::material_set` builds persistent material sets backed by shared textures, deduplicated by asset URI, texture index, and color-space use; fallback images are shared when their semantic pixel values match. `VulkanTexture2D::from_import_owned` and `new_owned` retain the logical device through Arc ownership, allowing those textures to live in the application without borrowing its renderer. `GltfMaterialTextureCache::record_uploads` records each unique cached upload once outside a render pass; `GltfMaterialTextureSet::record_upload` also deduplicates shared slots within one set. `create_views` creates borrowed image views from the owned textures.

write_gltf_material_descriptors writes the complete 112-byte std140 material block—including the emissive UV-set vector at byte offset 80 and Principled clearcoat/IOR controls at byte offset 96—and all five combined-image-sampler descriptors. Its uniform-buffer size check and descriptor range both cover all 112 bytes, so every field read by the fragment shader is within the declared descriptor range. write_gltf_material_descriptors_with_uniform accepts explicit clearcoat weight, clearcoat roughness, and dielectric IOR values; the glTF-default wrapper uses clearcoat 0, clearcoat roughness 0.2, and IOR 1.5. The descriptor layout is fixed: set 0 binding 0 is a fragment-visible uniform buffer; bindings 1 through 5 are fragment-visible combined image samplers in base-color, metallic-roughness, normal, occlusion, emissive order. The helper requires all five explicit resources, validates the layout and buffer size, and returns the renderer's resource lease. Keep the lease alive through command recording/submission; the renderer retains it until the submission fence completes. write_gltf_pbr_scene_descriptor writes the 432-byte scene block at set 1 binding 0 (camera position, one directional light, light color, optional ambient fill, environment intensity, maximum specular LOD, four local lights, the column-major directional-light view-projection matrix, and shadow bias/strength plus SSAO strength controls). Bindings 1 and 2 are diffuse irradiance and GGX-prefiltered specular cube samplers; binding 3 is a comparison-sampled directional depth map, and binding 4 is the screen-space AO output. GltfPbrEnvironmentResources groups the four borrowed view/sampler pairs. The descriptor lease retains all four views and samplers; keep the owning images, cube resources, and samplers alive through submission completion.

compile_gltf_pbr_shaders compiles and reflects the checked-in GLSL pair. The fragment shader implements a Cook-Torrance metallic-roughness direct-light BRDF, normal mapping, occlusion strength, emissive factor, alpha-mask discard, and double-sided normal orientation. apply_gltf_material_pipeline_state selects back-face culling or no culling, enables conventional source-alpha blending for BLEND materials, and disables depth writes for BLEND. The caller remains responsible for partitioning/sorting transparent instances, choosing depth-test policy and a depth attachment, render-pass/framebuffer setup, descriptor allocation, frame synchronization, and tone mapping.

Mesh upload now carries UV0, UV1, normals, and tangents. Missing normals are generated from indexed triangle faces. Missing tangents are generated from positions and UV0, including mirrored-UV handedness; when the normal texture selects UV1 the PBR shader derives its tangent frame from screen-space derivatives. Only UV0 and UV1 are supported; TEXCOORD_2+ and KHR_texture_transform are explicitly unsupported. The current PBR lighting model supports one directional light, up to four caller-ordered point or spot lights, an optional constant ambient fill term, and image-based lighting from diffuse irradiance and GGX-prefiltered specular cube maps. Point and spot lights use an explicit finite range, inverse-square attenuation with a smooth range fade, and spot cone smoothstep between outer and inner cosine thresholds. The four-light bound makes per-fragment work deterministic and bounded. Diffuse IBL divides the stored hemispherical irradiance integral by PI; specular IBL samples the roughness-selected mip and uses an analytic split-sum approximation rather than a BRDF integration LUT. Environment intensity and maximum specular LOD are explicit scene-uniform values. Point/spot shadow maps, cascades, and clustered/multiple-light evaluation beyond the four explicit local lights are not implemented. Screen-space AO is evaluated by the separate compute pass and can be composed into ambient/IBL lighting. The runtime PBR material contract additionally exposes a Principled dielectric IOR and a Disney-style GTR1 clearcoat lobe for direct lighting and environment reflections. Standard glTF materials retain the glTF-compatible defaults (IOR 1.5, clearcoat 0). The explicit-uniform descriptor writer accepts clearcoat weight, clearcoat roughness, and IOR overrides. Transmission, sheen, volume, subsurface scattering, specular extensions, and integration of the CPU reference path tracer into the real-time Vulkan PBR pipeline remain unimplemented.

The PBR Vulkan regression imports the checked-in five-slot sample, creates semantic GPU textures and neutral fallbacks, writes two distinct metallic-roughness material descriptor sets (the second exercises nonzero clearcoat, non-default clearcoat roughness, and IOR 1.33) and the scene descriptor, uploads diffuse irradiance and GGX specular mips, records a directional shadow depth pass and fixed 0.5 AO input, renders two side-by-side material variants under one directional, one point, and one spot light, creates the four-variant runtime PBR renderer against a distinct but Vulkan-compatible render pass, records indexed scene draws inside the active framebuffer pass, reads back a lit pixel and a clear pixel, compares the full 32x32 RGBA8 result against `tests/fixtures/pbr_reference.rgba8` (exact alpha, 16/255 per-channel tolerance, at most 16 outlier pixels), and checks Khronos validation diagnostics. This also guards the renderer's render-pass compatibility validation against regressions to raw-handle identity checks. The golden exercises directional PCF and the PBR screen-space AO sampling path with a fixed AO input. The separate HDR/tone-map regression continues to validate imported base-color rendering and deterministic pixel readback. VulkanHdrColorTarget provides a validated floating-point attachment/sampled image; render-pass/framebuffer setup and the tone-mapping pass remain caller-owned.


## Physics and Lua runtime simulation

`RuntimeSimulation` owns the ECS world, `PhysicsScene`, fixed-step
accumulator and `ScriptHost`. The physics and runtime fixed-step durations must
match at construction. Each frame synchronizes scene physics state, runs
script fixed updates at the fixed-step boundary, advances physics, writes back
dynamic transforms and dispatches physics events; variable script updates run
once per frame. The returned `RuntimeFrameReport` includes fixed-step counts,
interpolation alpha, dropped time, physics events and source-aware script
diagnostics. Frame-delta overflow is preflighted before script attachment,
lifecycle callbacks or physics synchronization, so a rejected duration cannot
partially start scripts or mutate the scene. Script callback failures are logged
and reported without preventing unrelated scripts from updating.

Script attachments can be created from imported assets or a verified cooked
`RuntimeScriptPackage`. Scene-driven attachments use the versioned
`z-ideal.runtime.script_set` component, whose ordered logical URIs are
synchronized against the mounted package. Replacing or unmounting a package
shuts down and detaches its managed scripts before changing the active package;
direct host attachments are preserved. ScriptSet changes are observed during
runtime frame synchronization. Newly requested package assets are verified,
loaded and batch-attached before stale attachments are shut down. The batch
validates all target entities, VM states, world bindings and attachment IDs
before inserting any new attachment. If an old script's shutdown fails, the
new set remains recorded and attached while the old set is retained for retry;
subsequent synchronization does not duplicate the new attachments. Missing or
corrupt new references leave the previous set untouched. File watching, automatic
recooking, editor play-mode controls and editor diagnostics presentation remain
editor/tooling responsibilities and are not implemented by this runtime crate.

## Vulkan regression coverage

The ignored vulkan_scene integration tests exercise mesh-reference resolution, upload lifetime and error paths (including releasing the caller-owned logical-device handle before the persistent scene-mesh adapter), the full PBR descriptor/pipeline/draw contract, and an end-to-end imported sample scene. The sample test imports tests/fixtures/sample_scene.gltf, instantiates its default scene into an ECS world, extracts a camera snapshot, resolves its imported base-color material and texture, uploads the referenced mesh and sRGB texture with generated mip levels, writes the combined image sampler and base-color factor descriptors, renders to a floating-point HDR target, tone maps through a fullscreen Reinhard pass into an sRGB RGBA8 target, reads the pixels back, and checks known center and clear pixels. A separate 7x3 texture upload exercises non-power-of-two mip generation.

Run these tests on a Vulkan host with the Khronos validation layer:

cargo test -p z-ideal-runtime --test vulkan_scene --all-features -- --ignored --nocapture


## Depth-only shadow rendering

compile_shadow_shaders compiles the depth-only vertex/fragment shader pair. VulkanShadowRenderer creates a graphics pipeline for a caller-supplied depth-only render pass and records the scene meshes using a light-camera RenderSceneSnapshot. The pipeline consumes the same 64-byte MVP push-constant contract as the basic mesh draw path. The caller explicitly owns the depth image/view, depth-only render pass/framebuffer, comparison sampler, descriptor resources, and synchronization. A perspective light camera supports a spot-light shadow view; an orthographic light camera supports a directional-light view. This pass is single-view and does not implement point-light cubemap shadows. The PBR shader consumes this directional depth map with a 3x3 percentage-closer filter (PCF), caller-supplied light view-projection matrix, depth bias, and shadow strength. The caller must transition the depth image to DEPTH_STENCIL_READ_ONLY_OPTIMAL and bind a comparison sampler. Point/spot shadows, cascades, and shadow-map allocation remain caller/application responsibilities.


## Screen-space ambient occlusion

`compile_ssao_shader` compiles the deterministic 8x8 compute shader. `VulkanSsaoRenderer` dispatches an eight-direction, depth-reconstructed SSAO estimator into a caller-owned `R32_SFLOAT` storage image. `SsaoParameters` supplies a column-major inverse Vulkan projection matrix, pixel/world sample radii, depth bias, intensity, and exact input/output extent. `write_ssao_descriptors` validates the depth sampler/view, storage output view, uniform buffer, and descriptor layout, and returns a resource lease. The dispatch transitions the output from `GENERAL` to `SHADER_READ_ONLY_OPTIMAL` for a fragment-stage consumer; callers transition it back to `GENERAL` before reuse. The depth input must already be in `DEPTH_STENCIL_READ_ONLY_OPTIMAL`. If compute and graphics use different queue families, callers must perform the required queue-family ownership transfers for the depth and output images. The PBR scene descriptor accepts the AO output at set 1 binding 4; the scene uniform's final shadow parameter controls AO strength in the range 0..=1.

The ignored `vulkan_ssao` integration test renders a synthetic depth discontinuity, dispatches SSAO on a compute-capable Vulkan queue, reads the output back, verifies that the occluder produces measurable AO while all values remain finite and in [0,1], and checks Khronos validation diagnostics. Run it with `cargo test -p z-ideal-runtime --all-features --test vulkan_ssao -- --ignored --nocapture` on a Vulkan host.

## Attached script reload

RuntimeSimulation exposes `reload_script` and `reload_script_with_state` for
individual ScriptHost attachment IDs. State-preserving reload uses optional
`save_state(self)` and `restore_state(self, state)` hooks, retains the attachment
ID and entity/world binding, carries registered component/prefab APIs and
pause state into the replacement, and starts the new VM before succeeding.

Package generation replacement uses
`RuntimeSimulation::mount_script_package_with_state`. It verifies/loads all
currently attached ScriptSet assets first, then asks ScriptHost to prepare every
VM/state migration before swapping the group. A failed migration keeps the old
package mounted and old attachments present in Shutdown state for retry;
successful replacement preserves attachment IDs. Start failures after the
batch swap are returned as diagnostics rather than rolling the group back.

## First-bounce GPU shading pass

`compile_first_bounce_shader` compiles and reflects the Vulkan compute shader. `VulkanFirstBounceRenderer` records one shading invocation per ray, reading triangle geometry, rays, BVH hit records, one material record per original triangle, flattened BVH nodes, primitive indices, and a caller-owned directional-light array, then writing linear RGBA radiance records. Its eight set-0 storage bindings are triangles, rays, hits, materials, BVH nodes, primitive indices, directional lights, and output. `GpuPathDirectionalLight` is a 32-byte std430 record; its constructor validates finite non-negative radiance and a normalized direction. `FirstBounceParameters` is a 64-byte push-constant ABI containing ray, triangle, node, primitive, and light counts, explicit alignment padding, ambient radiance, and reserved space. The caller must allocate a light buffer containing at least `light_count` validated records and owns all buffer uploads, descriptors, upload barriers, submission completion, and readback. The shader sums each light's independent GGX direct term and traces a normal-offset, scale-aware directional shadow ray through the same flattened BVH for each contributing light. Ambient and emissive contributions are evaluated once; misses and degenerate triangles write zero radiance. The ignored Vulkan integration test dispatches primary BVH traversal and first-bounce shading on the same device, compares hit metadata and linear RGB output against CPU references using two lights, and includes a blocker that occludes one light while leaving the other visible. Texture sampling, interpolated normals, secondary rays, and accumulation are not yet implemented.

## First-bounce path-tracing reference

evaluate_first_bounce is a deterministic CPU reference for first-hit shading. It evaluates linear-space emissive radiance, a constant ambient diffuse term, and one directional-light Cook-Torrance GGX metallic-roughness term using a flat triangle geometric normal. evaluate_first_bounce_with_lights sums any number of directional-light terms while evaluating ambient and emissive contributions once. evaluate_first_bounce_with_bvh and evaluate_first_bounce_with_bvh_and_lights additionally trace scale-aware, normal-offset shadow rays through the CPU BVH and suppress only occluded direct-light terms. PathMaterial and PathDirectionalLight make the input units and ranges explicit; invalid material/light/hit data and degenerate triangles are errors. CPU tests cover additive lights, independent BVH visibility, clear/blocked paths, self-occlusion, and invalid primitive references. The GPU first-bounce shader consumes a caller-owned array of validated directional-light records and traverses the same flattened BVH independently for each light's shadow visibility; the ignored Vulkan integration test checks CPU/GPU parity with two lights and a blocker affecting only one. GPU texture sampling, interpolated vertex normals, secondary rays, and accumulation remain unimplemented.

## Deterministic secondary-ray sampling foundation

`PathSampler` provides reproducible PCG32 streams from an explicit seed and sequence. It exposes uniform scalar and 2D samples and can generate cosine-weighted hemisphere directions through `sample_cosine_weighted`. The standalone `sample_cosine_weighted_hemisphere` function maps a caller-provided unit-square sample into a normalized world-space direction around a validated unit normal and returns the matching solid-angle PDF, `max(dot(normal, direction), 0) / PI`. Inputs outside the half-open unit square, non-finite values, and non-normalized normals are errors. `spawn_secondary_ray` validates a parent hit, offsets the new origin to the geometric-normal side selected by the outgoing direction using a scale-aware epsilon, and returns a bounded normalized ray. These primitives are also used by the CPU reference path integrator described below, which adds BSDF importance sampling, path throughput, bounded scattering depth, Russian roulette, direct-light MIS, and radiance accumulation.

## Metallic-roughness BSDF sampling foundation

`evaluate_metallic_roughness_bsdf` evaluates the CPU isotropic GGX metallic-roughness BRDF in linear space and returns its solid-angle PDF. `sample_metallic_roughness_bsdf` uses the deterministic `PathSampler` to draw from a fixed mixture of cosine-weighted diffuse and GGX normal-distribution-function reflection. Each returned sample contains the evaluated BRDF, the full mixture PDF, and the Monte Carlo throughput weight `f * max(dot(n, wi), 0) / pdf`. GGX reflections that fall below the geometric hemisphere are retained as zero-throughput null samples so their probability is not silently renormalized. The sampler currently uses a normal-distribution-function half-vector distribution rather than a visible-normal distribution; this is a valid but potentially higher-variance choice at grazing angles. Surface emission and direct-light MIS are handled by the path integrator rather than this BSDF API; texture/normal mapping and GPU BSDF parity remain unimplemented.

## CPU reference path integrator

`trace_path` traces one deterministic CPU path sample through `CpuBvh`, with one `PathMaterial` per original triangle ID. It accumulates emissive radiance from BSDF-hit surfaces and performs next-event estimation by selecting one emissive triangle uniformly by emitter count, then sampling a point uniformly over its area. Direct emitter connections use BVH visibility and balance-heuristic multiple-importance sampling against the diffuse/GGX BSDF mixture; BSDF-hit emitter radiance uses the complementary MIS weight. The constant environment is also sampled uniformly over the sphere for next-event estimation, with BVH visibility and complementary MIS weighting on BSDF escape. PathEnvironmentMap::new accepts a row-major, linear-RGB lat-long map and builds a luminance-times-texel-solid-angle CDF; trace_path_with_environment_map uses it for importance-sampled environment NEE and the matching environment PDF on BSDF escape. Sampling is uniform in solid angle within each selected texel, so the reported PDF is piecewise constant per texel and remains well-defined near the poles. A fully black map uses a uniform-solid-angle distribution. Emissive triangles are treated as two-sided. Continuation directions use the full-mixture BSDF PDF and throughput weight. `PathTraceConfig` bounds scattering events to `MAX_PATH_BOUNCES` (64) and optionally enables Russian roulette from a selected one-based scattering event. `PathTraceResult` reports radiance, surface intersections, roulette termination, and environment escape. Inputs and intermediate transport values are validated; materials must exactly match the BVH's original triangle array. Luminance-weighted HDR environment importance sampling is available through the explicit map API. A deterministic image-level regression renders a 16x16 diffuse plane with 128 samples per pixel for both constant and uniform HDR environments, then compares their mean linear radiance against numerical hemisphere integration of the same BSDF. This guards estimator convergence and constant/HDR distribution agreement; it is a regression test, not a production image renderer. Image decoding/loading beyond the existing HDR asset importer, analytic directional/point-light sampling, textured/interpolated normals, and GPU multi-bounce execution are not implemented.

## BVH ray-query compute foundation

`compile_bvh_ray_query_shader` compiles and reflects a Vulkan compute shader for nearest-hit traversal of the renderer's flattened CPU BVH. Its five set-0 storage-buffer bindings are the 48-byte BVH node array, 48-byte triangle array, primitive-index array, 32-byte ray array, and 32-byte hit array; a 16-byte push-constant block supplies node, triangle, and ray counts. The shader performs slab AABB tests and two-sided Möller–Trumbore triangle intersections and writes the closest primitive ID and barycentric coordinates.

The runtime API exposes std430-compatible GPU record types and encoders (`encode_bvh_nodes`, `encode_bvh_triangles`, `encode_bvh_primitive_indices`, and `encode_query_rays`), `decode_ray_hit`, and `VulkanBvhRayQueryRenderer`. The renderer validates its reflected pipeline interface, records descriptor binding and compute dispatch, and inserts a compute-write to host-read barrier for the output buffer. The caller owns buffer allocation/upload, descriptor updates, and host-write to compute-read dependencies. The output buffer must be a sufficiently large host-visible readback storage buffer. This is a ray-query foundation, not a path tracer: it does not evaluate materials, sample lights, trace secondary bounces, or accumulate radiance.

The ignored integration test `vulkan_ray_query::bvh_ray_query_compute_matches_cpu_reference_for_hit_and_miss` uploads a multi-node BVH and ray batch, dispatches through `VulkanBvhRayQueryRenderer`, reads GPU hit records, and compares hit/miss state, primitive IDs, distance, and barycentric coordinates with `CpuBvh::trace`. It also checks that the Khronos validation layer reports no errors. Run it on a Vulkan host with:

```sh
cargo test -p z-ideal-runtime --all-features --test vulkan_ray_query -- --ignored --nocapture
```

## GPU multi-bounce path-tracing progress

### Per-bounce radiance combination

The dispatch plan now inserts PathRadianceAccumulate after both next-event
evaluation stages on every bounce, including the terminal bounce. It combines
the emissive-hit result and the environment/emissive NEE contributions after
weighting them by the current path throughput. On non-terminal bounces, the
queue-advance stage still adds throughput-weighted environment-miss radiance
while producing the next queue slot. On the terminal bounce,
PathRadianceAccumulateParameters::for_plan_dispatch enables the environment
miss input because no queue-advance stage follows. The environment-miss shader
clears its per-path output for surface hits and inactive slots so a reused
bounce-radiance buffer cannot leak a previous iteration's value.

The accumulator consumes caller-provided emissive-hit and NEE buffers plus the
plan-owned throughput, accumulated-radiance, and bounce-radiance queue buffers.
Its shader interface is reflected with the other stage layouts; command recording
and complete scene-resource assembly remain responsibilities of the executor.

The emissive-hit MIS stage now writes a complete per-path output record on every
invocation. It clears misses and non-emissive hits itself, preserves full material
emission for primary camera hits, and applies the balance-heuristic weight to
secondary BSDF-hit emission. It no longer reads a prefilled emission value from
its output buffer, so callers may allocate/clear that buffer without depending on
an earlier producer to seed emissive radiance.
A zero-emitter scene is also a valid input: the stage writes zero emissive
contribution for every path instead of rejecting the dispatch.

The ignored Vulkan integration test `radiance_accumulation_compute_matches_cpu_reference_for_terminal_and_nonterminal_bounces`
executes the accumulator on two deterministic path records and compares GPU readback
against the CPU throughput-weighted sum with and without terminal-bounce miss radiance.
It also checks the output alpha marker and Vulkan validation-layer errors. Run it on a
Vulkan host with:

```sh
cargo test -p z-ideal-runtime --all-features --test vulkan_path_trace_execution radiance_accumulation_compute_matches_cpu_reference_for_terminal_and_nonterminal_bounces -- --ignored --nocapture
```


### Dispatch parameter and shader ABI validation

Queue advancement exposes `PathQueueStepParameters::for_plan_dispatch`, which
returns a zero-reserved, path-count-matched parameter block only for an actual
`PathQueueAdvance` entry. The queue-step, roulette, secondary-bounce, and
progressive-radiance shaders also reject invalid reserved push-constant fields
inside the shader. This keeps the ABI defensive even when callers record stages
through the generic path-trace coordinator rather than a stage-specific recorder.


## Multi-bounce path-tracing execution setup

The runtime exposes a complete stage setup sequence:

1. Compile the stage descriptor schemas with `PathTraceDescriptorLayoutSet::compile`.
2. Create the thirteen Vulkan descriptor layouts with `create_vulkan_layouts`.
3. Compile/create shader modules with `compile_path_trace_shader_modules`.
4. Create pipeline layouts from reflected push-constant sizes with `create_pipeline_layouts`.
5. Create and retain all stage pipelines in `VulkanPathTracePipelines` and borrow its `registry` for command construction.
6. Create plan-sized per-stage descriptor pools with `VulkanPathTraceDescriptorPools::new`, then allocate one descriptor set per plan dispatch with `allocate_plan_sets`.
7. Build one `PathTraceSceneBindings` map and resolve each dispatch through `PathTraceStageResources::from_plan_dispatch_with_scene`; this injects queue buffers using the plan's ping-pong parity.
8. Write each stage's semantic resources to its descriptor set, create `PathTraceStageCommand` entries in plan order, and record them with `PathTraceExecutionCoordinator`.

The shader modules and pipeline-layout arrays must outlive `VulkanPathTracePipelines`;
the descriptor-layout array must outlive its pipeline layouts; and descriptor pools,
scene buffers, path queues, and descriptor resource leases must remain alive through
submission completion. The coordinator derives inter-dispatch buffer/image hazards
and preflights the entire command table before recording.

The full-plan integration path now submits the recorded primary command buffer
and waits for its fence. Descriptor leases, pipeline owners, scene and queue
buffers, shader modules, layouts, and descriptor pools remain alive until that
fence signals. `VulkanPathQueueResources::new_for_plan` allocates separate
random-input buffer sets for every query iteration, and plan-based descriptor
resolution binds the environment, emitter, BSDF, and roulette inputs using the
dispatch bounce index. The complete-plan test generates deterministic samples
for every bounce before recording, so later host uploads cannot overwrite data
read by earlier dispatches in the same command stream.

The synthetic complete-plan fixture remains useful for checking stage ordering
and retained resource lifetimes, but it is no longer the only end-to-end check.
The scene-backed terminal and one-scattering-event regressions below now read
back resolved radiance and compare it against the CPU path integrator.


The ignored Vulkan integration test
`records_complete_multibounce_plan_with_real_stage_pipelines_and_scene_descriptors`
exercises the full setup, records and submits a complete multi-bounce command
buffer with real stage pipelines, plan-sized descriptor sets, shared scene
bindings, ping-pong queue resources, bounce-local random inputs, reflected push
constants, and coordinator-derived barriers. It waits for the submission fence
before releasing any retained resources. Its scene-role buffers and push
constants are still synthetic, so it validates execution and lifetime rather
than physically meaningful radiance.
Run it on a Vulkan host with:

```sh
cargo test -p z-ideal-runtime --all-features --test vulkan_path_trace_execution records_complete_multibounce_plan_with_real_stage_pipelines_and_scene_descriptors -- --ignored --nocapture
```


### Primary path-queue initialization

Use `VulkanPathQueueResources::write_primary_paths` before the first path
dispatch. It uploads the camera-ray records into parity slot zero, initializes
per-path throughput to linear RGB `(1, 1, 1)`, clears accumulated radiance, and resets previous-vertex MIS state
in one packed staging allocation and one ordered transfer submission. The
method validates that exactly one ray is supplied per queue slot and waits for
the upload fence before releasing staging resources. The lower-level
`write_initial_rays` method remains available for ray-query-only callers, but
does not initialize path throughput or accumulated radiance and is not a
complete path-integrator initialization operation.


### Persistent path-trace scene resources

Create one VulkanPathTraceSceneResources with the CPU BVH, source-ordered
PathMaterial array, and linear PathEnvironmentMap before recording a render
plan. The owner uploads and retains the immutable BVH arrays, materials,
environment texels and importance CDF, and compact emitter-index table. Call
bindings() to obtain a validated PathTraceSceneBindings map containing the
seven immutable scene roles. Keep the scene owner alive through all descriptor
leases and GPU submissions that reference its buffers.

Use path_trace_stage_push_constants for each dispatch index. It derives all
stage counts and terminal-bounce flags from the plan and scene, and encodes the
16-byte ABI for all thirteen stages. PathTraceStageParameterConfig supplies the
secondary-ray maximum distance and progressive accumulation reset flag.


### Per-bounce MIS state and environment proposal PDFs

The persistent path queue now owns a 32-byte previous-vertex record per path.
`write_primary_paths` clears these records along with ray/throughput/radiance
state. Every valid `SecondaryBounce` writes the exact, unoffset surface position
and the full diffuse/GGX mixture PDF used for its continuation; misses and null
continuations clear the record. The following bounce's emissive-hit MIS stage
uses this state for the competing uniform-emitter proposal.

Environment-miss MIS reads the same previous-vertex record and the retained
normalized high/low environment CDF. It derives the direction's texel probability
and lat-long texel solid angle directly, so the environment PDF matches the
importance sampler rather than relying on a separately prefilled PDF buffer.
A primary camera miss keeps full environment radiance, and a zero-probability
environment texel correctly gives the BSDF proposal full weight. The environment
miss evaluation stage also preserves radiance already written for surface hits.

These changes close the per-bounce previous-vertex and environment-PDF producer
gaps. Bounce-local random inputs are now generated from the same deterministic
CPU sampler stream and bound by stage role and dispatch bounce index. Full-plan
submission and fence-backed lifetime are exercised by the Vulkan integration
test. Scene-backed terminal and one-scattering-event execution, final radiance
readback, and per-path quantitative comparisons against the CPU path integrator
are covered by the Vulkan regressions below. Deeper scattering, roulette, and
progressive multi-sample image parity remain outstanding.


### Bounce-local random-input ownership

Use `VulkanPathQueueResources::new_for_plan` rather than `new` for a complete
plan. It allocates one environment, emitter, BSDF, and roulette random-input
buffer set per planned query iteration. Call
`generate_and_write_bounce_samples(sample_index, bounce_index)` for every
planned bounce before recording the full command buffer. The plan resolver
selects the matching buffer through four distinct semantic descriptor roles;
all sample buffers remain owned by the queue resource bundle until the full
submission completes. `new` remains the one-set convenience constructor for
single-bounce or isolated-stage use.


### Scene-backed terminal GPU radiance parity

The ignored Vulkan test
`complete_gpu_path_radiance_matches_cpu_trace_path_reference` runs the complete
zero-scattering terminal plan against an uploaded BVH, material, and constant
linear environment. It exercises both primary emissive hits and environment
misses, submits the real stage pipelines, waits for completion, reads resolved
GPU radiance, and compares each RGB channel with CPU `trace_path` using a
1e-4 absolute tolerance. It validates Khronos diagnostics as well. Secondary
scattering, roulette, non-terminal queue advancement, nonzero-BSDF NEE, and
progressive multi-sample parity remain follow-up coverage. Run it on a Vulkan
host with:

```sh
cargo test -p z-ideal-runtime --all-features --test vulkan_path_trace_execution complete_gpu_path_radiance_matches_cpu_trace_path_reference -- --ignored --nocapture
```


### Scene-backed secondary-bounce GPU radiance parity

The ignored Vulkan test
`complete_gpu_secondary_bounce_radiance_matches_cpu_trace_path_reference`
executes a complete one-scattering-event plan against a real uploaded BVH,
diffuse material, and constant one-texel lat-long environment. It covers
primary surface hits, environment next-event estimation, BSDF continuation,
non-terminal radiance accumulation, ping-pong queue advancement, terminal
secondary-ray misses, and primary misses carried through the queue. The CPU
reference uses `trace_path_with_environment_map`, matching the GPU's lat-long
proposal and per-sample mapping. All resolved RGB channels are compared at
1e-4 absolute tolerance, and Vulkan validation errors fail the test.

Inactive fixed-index paths retain zero throughput and a finite sentinel ray
when the queue advances. This lets later unconditional plan stages validate
their ray records while zero throughput prevents those slots from contributing
radiance. Run the regression on a Vulkan host with:

```sh
cargo test -p z-ideal-runtime --all-features --test vulkan_path_trace_execution complete_gpu_secondary_bounce_radiance_matches_cpu_trace_path_reference -- --ignored --nocapture
```


### Scene-backed Russian-roulette GPU parity

The ignored Vulkan regression
`complete_gpu_russian_roulette_radiance_matches_cpu_trace_path_reference`
uses the same real-BVH diffuse-scene fixture as the one-scattering parity test,
but enables roulette at the first scattering event. It compares the final
resolved GPU radiance against `trace_path_with_environment_map` at 1e-4
absolute tolerance and asserts that the deterministic fixture exercises both
roulette survival and termination. The queue's zero-throughput sentinel is
preserved by the roulette stage, allowing the remainder of the fixed-index
plan to execute safely after either queue advancement or roulette termination.
Run it on a Vulkan host with:

```sh
cargo test -p z-ideal-runtime --all-features --test vulkan_path_trace_execution complete_gpu_russian_roulette_radiance_matches_cpu_trace_path_reference -- --ignored --nocapture
```


### Scene-backed emissive NEE GPU parity

`complete_gpu_emissive_nee_radiance_matches_cpu_trace_path_reference` adds a real two-triangle scene with a diffuse receiver and a separate emissive triangle. It uses a black environment so the receiver's direct emitter connection is the only radiance source, verifies the CPU reference actually receives nonzero emitter lighting, and compares every resolved GPU RGB channel against `trace_path_with_environment_map` at `1e-4` absolute tolerance. The full planned compute flow, scene uploads, descriptors, queue resources, submission fence, and readback are exercised.

The test exposed a shadow-ray self-occlusion error in the GPU emissive NEE shader. Its ray origin is offset along the geometric normal, so the sampled emitter's intersection advances by `epsilon / cos(theta)` along the light direction, not simply `epsilon`. The old `distance - epsilon` limit could therefore still include the sampled emitter triangle as an occluder. The shader now ends the visibility interval before that target surface using the normal-projected offset. The CPU/GPU scene-backed emitter test passes with the same strict radiance tolerance.


### End-to-end two-sample progressive GPU parity

`complete_gpu_two_sample_progressive_radiance_matches_cpu_trace_path_reference` now submits the complete scene-backed terminal path plan twice for the same fixed-index pixels, using independent deterministic sample indices. The first invocation resets persistent accumulation; the second preserves it and uses an explicit compute-write to compute-read/write dependency before accumulation. Per-invocation scratch is reset and descriptors/resource maps are rebuilt between submissions, while the accumulation and resolved buffers remain alive. After both fences signal, the test verifies each pixel's accumulation count is exactly two and compares both the stored radiance sum and resolved average against the sum/average of two separately seeded CPU `trace_path` evaluations at `1e-4` absolute tolerance.

This covers repeated full-plan submission and persistent GPU accumulation state for the terminal scene-backed fixture. The fixture's terminal emissive-hit and environment-miss radiance is deterministic, so it validates sample indexing, state retention, synchronization, counts, and averaging but does not yet measure stochastic image convergence or multi-bounce progressive variance.


`RuntimeSimulation::mount_audio_package` accepts a verified
`RuntimeAudioPackage` and an explicitly initialized `AudioEngine`. It prepares
a separate audio system and decodes every package asset before shutting down
and replacing the previously installed system. Verification or decode errors
leave the old system active. This API does not select package generations or
open a device implicitly; those decisions belong to the host.


## Spatial audio

RuntimeSimulation derives spatial emitter and listener poses from the scene's
world transforms after script/physics updates. It uses right-handed engine
coordinates (+Y up, -Z forward), Euclidean world-space distance, linear
attenuation (full gain through min_distance, then linearly to silence at
max_distance), and linear stereo balance from the listener's normalized world
right axis. The first active AudioListener by ascending entity slot is selected
deterministically. A spatial emitter without an active listener is not played
and reports a frame diagnostic; non-spatial emitters are unaffected.

Movement updates attenuation and pan on the existing voice without restarting
playback. Doppler, occlusion, and multi-listener mixing are not implemented.
