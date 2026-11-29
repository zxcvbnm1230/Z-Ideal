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

`render_vulkan_material_texture_upload_frame` is the packaged-runtime bootstrap
path for `GltfMaterialTextureCache`: it records every unique cached texture upload
and transition before beginning the swapchain render pass, then submits and presents
that bootstrap frame. It does not draw scene geometry.

The packaged executable now follows that bootstrap frame with the real
`render_vulkan_scene_frame` path. Its application-side `pbr.rs` currently builds
the set-0 material descriptors and set-1 scene descriptor, creates the neutral IBL,
shadow and AO inputs, creates the PBR shaders and four compatible pipeline variants,
and supplies a material binder for each indexed primitive draw. The current neutral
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
