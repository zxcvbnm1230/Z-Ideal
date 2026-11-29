//! Vulkan resource resolution for renderer-neutral runtime scene snapshots.
use std::collections::{BTreeMap, BTreeSet};

use ash::vk;
use z_ideal_assets::{
    AssetCache, AssetHandle, AssetId, AssetKind, AssetUri, GltfImport, ImportedMaterial,
    MaterialAlphaMode,
};
use z_ideal_renderer::{
    BufferBarrier, CommandBufferRecording, MeshDrawError, MeshGpu, MeshUploadError,
    TextureColorSpace, VulkanDevice, VulkanError, VulkanPipelineLayout,
};

use crate::RenderSceneSnapshot;
use z_ideal_math::{Mat4, Vec3};

type MeshKey = (AssetUri, usize);
type PrimitiveKey = (AssetUri, usize, usize);

#[derive(Clone)]
struct PbrDraw {
    source_uri: AssetUri,
    mesh_index: usize,
    primitive_index: usize,
    model: Mat4,
    material_key: Option<(AssetUri, usize)>,
    alpha_blended: bool,
    double_sided: bool,
    view_depth: f32,
}

/// CPU-side PBR draw queue produced by the scene frontend and consumed by the Vulkan backend.
///
/// The queue owns compact draw-request data rather than borrowing ECS entities or imported
/// material objects. It contains no Vulkan handles, so it can cross the frontend/backend
/// boundary and remain valid independently of the source snapshot's lifetime.
pub struct PbrSceneRenderQueue {
    view_projection: Mat4,
    draws: Vec<PbrDraw>,
}

impl PbrSceneRenderQueue {
    /// Returns the number of primitive draw requests in this prepared queue.
    #[must_use]
    pub fn len(&self) -> usize {
        self.draws.len()
    }

    /// Returns whether this queue contains no primitive draw requests.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.draws.is_empty()
    }
}

fn sort_pbr_draws(draws: &mut [PbrDraw]) -> Result<(), VulkanSceneMeshesError> {
    if draws
        .iter()
        .any(|draw| !draw.model.is_finite() || !draw.view_depth.is_finite())
    {
        return Err(VulkanSceneMeshesError::NonFiniteTransparentSort);
    }

    // Opaque/masked draws are grouped by fixed-function pipeline variant and material
    // so the backend can avoid redundant pipeline and descriptor binds. Sorting is
    // stable within a group. Blended draws remain back-to-front and are never reordered
    // by material because that would violate alpha compositing order.
    draws.sort_by(
        |left, right| match (left.alpha_blended, right.alpha_blended) {
            (false, false) => left
                .double_sided
                .cmp(&right.double_sided)
                .then_with(|| left.material_key.cmp(&right.material_key)),
            (false, true) => std::cmp::Ordering::Less,
            (true, false) => std::cmp::Ordering::Greater,
            (true, true) => left.view_depth.total_cmp(&right.view_depth),
        },
    );
    Ok(())
}

/// Semantic role of one imported glTF material texture slot.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GltfMaterialTextureSlot {
    /// Base color is sampled with the sRGB transfer function.
    BaseColor,
    /// Metallic and roughness channels are linear data.
    MetallicRoughness,
    /// Tangent-space normal data is linear.
    Normal,
    /// Occlusion data is linear.
    Occlusion,
    /// Emissive color is sampled with the sRGB transfer function.
    Emissive,
}

/// Resolved texture input for one primitive material.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct GltfMaterialTextureBinding {
    /// Material slot receiving this texture.
    pub slot: GltfMaterialTextureSlot,
    /// Index in the imported asset's texture table.
    pub texture_index: usize,
    /// Required GPU sampling interpretation for this semantic.
    pub color_space: TextureColorSpace,
    /// glTF texture-coordinate set selected by this material slot.
    pub tex_coord: u32,
}

/// Owns uploaded GPU primitives and pins their imported CPU assets.
///
/// Each uploaded buffer retains shared ownership of the logical Vulkan device, so
/// this adapter can be stored as persistent runtime state without borrowing the
/// stack frame that created it. This adapter does not create a pipeline or render
/// pass; callers bind their compatible pipeline and own viewport, scissor, and
/// submission policy.
pub struct VulkanSceneMeshes {
    assets: BTreeMap<AssetUri, AssetHandle<GltfImport>>,
    meshes: BTreeMap<PrimitiveKey, MeshGpu>,
    primitive_counts: BTreeMap<MeshKey, usize>,
}

impl VulkanSceneMeshes {
    /// Resolves every distinct mesh referenced by the snapshot and uploads its primitives.
    ///
    /// Asset IDs use the `Mesh` kind and the URI stored in each ECS mesh instance.
    /// Construction is transactional: if resolution or any primitive upload fails,
    /// already-created temporary GPU resources are dropped and no partial adapter is returned.
    pub fn upload(
        device: &VulkanDevice,
        cache: &AssetCache<GltfImport>,
        snapshot: &RenderSceneSnapshot,
    ) -> Result<Self, VulkanSceneMeshesError> {
        let required_meshes: BTreeSet<MeshKey> = snapshot
            .meshes
            .iter()
            .map(|instance| {
                (
                    instance.source.source_uri.clone(),
                    instance.source.mesh_index,
                )
            })
            .collect();

        let mut assets = BTreeMap::new();
        let mut meshes = BTreeMap::new();
        let mut primitive_counts = BTreeMap::new();

        for (uri, mesh_index) in required_meshes {
            let asset_id = AssetId::from_uri(AssetKind::Mesh, &uri);
            let handle = cache
                .get(asset_id)
                .ok_or_else(|| VulkanSceneMeshesError::MissingAsset { uri: uri.clone() })?;
            let matching_meshes: Vec<_> = handle
                .get()
                .meshes
                .iter()
                .filter(|mesh| mesh.source_index == mesh_index)
                .collect();
            let imported_mesh = match matching_meshes.as_slice() {
                [] => {
                    return Err(VulkanSceneMeshesError::MissingMesh { uri, mesh_index });
                }
                [mesh] => *mesh,
                _ => {
                    return Err(VulkanSceneMeshesError::AmbiguousMesh { uri, mesh_index });
                }
            };
            if imported_mesh.primitives.is_empty() {
                return Err(VulkanSceneMeshesError::EmptyMesh { uri, mesh_index });
            }

            for (primitive_index, primitive) in imported_mesh.primitives.iter().enumerate() {
                if primitive.mode != z_ideal_assets::PrimitiveTopology::Triangles {
                    return Err(VulkanSceneMeshesError::PrimitiveUpload {
                        uri: uri.clone(),
                        mesh_index,
                        primitive_index,
                        source: MeshUploadError::UnsupportedTopology(primitive.mode),
                    });
                }
            }
            let primitives: Vec<_> = imported_mesh.primitives.iter().collect();
            let uploaded = MeshGpu::upload_batch(device, &primitives).map_err(|source| {
                VulkanSceneMeshesError::MeshBatchUpload {
                    uri: uri.clone(),
                    mesh_index,
                    source,
                }
            })?;

            let primitive_count = uploaded.len();
            for (primitive_index, gpu_mesh) in uploaded.into_iter().enumerate() {
                meshes.insert((uri.clone(), mesh_index, primitive_index), gpu_mesh);
            }
            primitive_counts.insert((uri.clone(), mesh_index), primitive_count);
            assets.insert(uri, handle);
        }

        Ok(Self {
            assets,
            meshes,
            primitive_counts,
        })
    }

    /// Records transfer-write visibility for all uploaded vertex and index buffers.
    ///
    /// Batched mesh uploads already record this dependency before their upload
    /// submission completes. This explicit barrier also orders those writes before
    /// later graphics draws on the same queue. Call it before the consuming render
    /// pass; Vulkan does not permit this ordinary pipeline barrier inside a pass.
    pub fn record_upload_barriers<'device, 'recording, 'pool>(
        &'recording self,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), VulkanSceneMeshesError> {
        let mut barriers = Vec::new();
        for mesh in self.meshes.values() {
            barriers.push(BufferBarrier {
                buffer: mesh.vertex_buffer(),
                source_access: vk::AccessFlags::TRANSFER_WRITE,
                destination_access: vk::AccessFlags::VERTEX_ATTRIBUTE_READ,
                offset: 0,
                size: vk::WHOLE_SIZE,
            });
            barriers.push(BufferBarrier {
                buffer: mesh.index_buffer(),
                source_access: vk::AccessFlags::TRANSFER_WRITE,
                destination_access: vk::AccessFlags::INDEX_READ,
                offset: 0,
                size: vk::WHOLE_SIZE,
            });
        }
        if !barriers.is_empty() {
            recording.pipeline_barrier(
                vk::PipelineStageFlags::TRANSFER,
                vk::PipelineStageFlags::VERTEX_INPUT,
                vk::DependencyFlags::empty(),
                &barriers,
                &[],
            )?;
        }
        Ok(())
    }

    /// Records every snapshot mesh primitive as an indexed draw.
    ///
    /// The caller must record `record_upload_barriers` before the consuming render
    /// pass, then bind a graphics pipeline compatible with `MeshGpu::vertex_binding`,
    /// `MeshGpu::vertex_attributes`, and the 64-byte vertex push-constant range
    /// before calling this method.
    ///
    /// Returns the number of indexed primitive draws recorded.
    pub fn record_draws<'device, 'recording, 'pool>(
        &'recording self,
        snapshot: &RenderSceneSnapshot,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
        layout: &'recording VulkanPipelineLayout<'_, 'device>,
    ) -> Result<usize, VulkanSceneMeshesError> {
        self.record_draws_with_materials(snapshot, recording, layout, |_, _, _| Ok(()))
    }

    /// Records every snapshot mesh primitive using the 64-byte transform contract.
    ///
    /// This is used by depth-only passes whose vertex shader needs only MVP and does
    /// not consume world-space model data. The caller binds a compatible pipeline.
    pub fn record_shadow_draws<'device, 'recording, 'pool>(
        &'recording self,
        snapshot: &RenderSceneSnapshot,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
        layout: &'recording VulkanPipelineLayout<'_, 'device>,
    ) -> Result<usize, VulkanSceneMeshesError> {
        let view_projection = snapshot.projection * snapshot.view;
        if !view_projection.is_finite() {
            return Err(VulkanSceneMeshesError::NonFiniteViewProjection);
        }
        let mut draw_count = 0;
        for instance in &snapshot.meshes {
            let mesh_key = (
                instance.source.source_uri.clone(),
                instance.source.mesh_index,
            );
            let primitive_count =
                self.primitive_counts
                    .get(&mesh_key)
                    .copied()
                    .ok_or_else(|| VulkanSceneMeshesError::MeshNotUploaded {
                        uri: instance.source.source_uri.clone(),
                        mesh_index: instance.source.mesh_index,
                    })?;
            for primitive_index in 0..primitive_count {
                let key = (
                    instance.source.source_uri.clone(),
                    instance.source.mesh_index,
                    primitive_index,
                );
                let mesh = self.meshes.get(&key).ok_or_else(|| {
                    VulkanSceneMeshesError::PrimitiveNotUploaded {
                        uri: key.0.clone(),
                        mesh_index: key.1,
                        primitive_index,
                    }
                })?;
                mesh.record_draw(recording, layout, view_projection, instance.model)?;
                draw_count += 1;
            }
        }
        Ok(draw_count)
    }

    /// Records every primitive while invoking a caller-provided material binder before each draw.
    ///
    /// The callback receives the optional imported material pinned by this adapter and can
    /// update/bind its descriptor set for the current primitive. Returning a Vulkan error
    /// aborts recording immediately; the caller must discard the incomplete command buffer.
    pub fn record_draws_with_materials<'device, 'recording, 'pool, F>(
        &'recording self,
        snapshot: &RenderSceneSnapshot,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
        layout: &'recording VulkanPipelineLayout<'_, 'device>,
        mut bind_material: F,
    ) -> Result<usize, VulkanSceneMeshesError>
    where
        F: FnMut(
            Option<&'recording ImportedMaterial>,
            &mut CommandBufferRecording<'recording, 'pool, 'device>,
            &'recording VulkanPipelineLayout<'_, 'device>,
        ) -> Result<(), VulkanError>,
    {
        let view_projection = snapshot.projection * snapshot.view;
        if !view_projection.is_finite() {
            return Err(VulkanSceneMeshesError::NonFiniteViewProjection);
        }

        if snapshot.meshes.is_empty() {
            return Ok(0);
        }

        let mut draw_count = 0;
        for instance in &snapshot.meshes {
            let mesh_key = (
                instance.source.source_uri.clone(),
                instance.source.mesh_index,
            );
            let primitive_count =
                self.primitive_counts
                    .get(&mesh_key)
                    .copied()
                    .ok_or_else(|| VulkanSceneMeshesError::MeshNotUploaded {
                        uri: instance.source.source_uri.clone(),
                        mesh_index: instance.source.mesh_index,
                    })?;
            for primitive_index in 0..primitive_count {
                let key = (
                    instance.source.source_uri.clone(),
                    instance.source.mesh_index,
                    primitive_index,
                );
                let mesh = self.meshes.get(&key).ok_or_else(|| {
                    VulkanSceneMeshesError::PrimitiveNotUploaded {
                        uri: key.0.clone(),
                        mesh_index: key.1,
                        primitive_index,
                    }
                })?;
                let material = self.material_for_primitive(
                    &instance.source.source_uri,
                    instance.source.mesh_index,
                    primitive_index,
                )?;
                bind_material(material, recording, layout)?;
                mesh.record_draw(recording, layout, view_projection, instance.model)?;
                draw_count += 1;
            }
        }
        Ok(draw_count)
    }

    /// Records PBR draws with a caller-provided material binder for each primitive.
    ///
    /// The active pipeline must use MeshGpu's five-attribute vertex layout and a
    /// 128-byte vertex push-constant range containing MVP followed by model matrix.
    /// The callback is invoked for every primitive so callers can select per-instance
    /// material descriptor overrides. Opaque and masked draws are grouped by pipeline sidedness
    /// and imported material; blended draws remain back-to-front by transformed object
    /// origin. This is an object-origin approximation; intersecting transparent geometry
    /// may need application-specific sorting.
    pub fn record_pbr_draws_with_materials<'device, 'recording, 'pool, 'layouts, F>(
        &'recording self,
        snapshot: &RenderSceneSnapshot,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
        layout: &'recording VulkanPipelineLayout<'layouts, 'device>,
        bind_material: F,
    ) -> Result<usize, VulkanSceneMeshesError>
    where
        F: FnMut(
            Option<&'recording ImportedMaterial>,
            &mut CommandBufferRecording<'recording, 'pool, 'device>,
            &'recording VulkanPipelineLayout<'layouts, 'device>,
        ) -> Result<(), VulkanError>,
    {
        let queue = self.build_pbr_render_queue(snapshot)?;
        self.record_pbr_draw_queue(&queue, recording, layout, bind_material)
    }

    /// Records a CPU-prepared PBR queue against persistent uploaded mesh resources.
    ///
    /// Material references are resolved only at backend recording time. The callback
    /// runs for every primitive so per-instance material overrides remain possible.
    pub fn record_pbr_draw_queue<'device, 'recording, 'pool, 'layouts, F>(
        &'recording self,
        queue: &PbrSceneRenderQueue,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
        layout: &'recording VulkanPipelineLayout<'layouts, 'device>,
        mut bind_material: F,
    ) -> Result<usize, VulkanSceneMeshesError>
    where
        F: FnMut(
            Option<&'recording ImportedMaterial>,
            &mut CommandBufferRecording<'recording, 'pool, 'device>,
            &'recording VulkanPipelineLayout<'layouts, 'device>,
        ) -> Result<(), VulkanError>,
    {
        let mut draw_count = 0;
        for draw in &queue.draws {
            let key = (
                draw.source_uri.clone(),
                draw.mesh_index,
                draw.primitive_index,
            );
            let mesh = self.meshes.get(&key).ok_or_else(|| {
                VulkanSceneMeshesError::PrimitiveNotUploaded {
                    uri: key.0.clone(),
                    mesh_index: key.1,
                    primitive_index: draw.primitive_index,
                }
            })?;
            let material = self.material_for_primitive(
                &draw.source_uri,
                draw.mesh_index,
                draw.primitive_index,
            )?;
            bind_material(material, recording, layout)?;
            mesh.record_draw_pbr(recording, layout, queue.view_projection, draw.model)?;
            draw_count += 1;
        }
        Ok(draw_count)
    }

    /// Builds the backend draw queue from an immutable frontend scene snapshot.
    ///
    /// Opaque and masked requests are grouped by pipeline sidedness and imported
    /// material identity; blended requests are kept in far-to-near order. The
    /// returned queue owns CPU draw data and contains no Vulkan handles or borrows.
    pub fn build_pbr_render_queue(
        &self,
        snapshot: &RenderSceneSnapshot,
    ) -> Result<PbrSceneRenderQueue, VulkanSceneMeshesError> {
        let view_projection = snapshot.projection * snapshot.view;
        if !view_projection.is_finite() {
            return Err(VulkanSceneMeshesError::NonFiniteViewProjection);
        }
        if !snapshot.view.is_finite() {
            return Err(VulkanSceneMeshesError::NonFiniteTransparentSort);
        }

        let mut draws = Vec::new();
        for instance in &snapshot.meshes {
            let mesh_key = (
                instance.source.source_uri.clone(),
                instance.source.mesh_index,
            );
            let primitive_count =
                self.primitive_counts
                    .get(&mesh_key)
                    .copied()
                    .ok_or_else(|| VulkanSceneMeshesError::MeshNotUploaded {
                        uri: instance.source.source_uri.clone(),
                        mesh_index: instance.source.mesh_index,
                    })?;
            draws
                .try_reserve(primitive_count)
                .map_err(|error| VulkanSceneMeshesError::HostAllocation(error.to_string()))?;
            let view_position = snapshot
                .view
                .transform_point3(instance.model.transform_point3(Vec3::ZERO));
            if !instance.model.is_finite() || !view_position.is_finite() {
                return Err(VulkanSceneMeshesError::NonFiniteTransparentSort);
            }
            for primitive_index in 0..primitive_count {
                let material = self.material_for_primitive(
                    &instance.source.source_uri,
                    instance.source.mesh_index,
                    primitive_index,
                )?;
                let material_key = self.material_key_for_primitive(
                    &instance.source.source_uri,
                    instance.source.mesh_index,
                    primitive_index,
                )?;
                draws.push(PbrDraw {
                    source_uri: instance.source.source_uri.clone(),
                    mesh_index: instance.source.mesh_index,
                    primitive_index,
                    model: instance.model,
                    material_key,
                    alpha_blended: material
                        .is_some_and(|material| material.alpha_mode == MaterialAlphaMode::Blend),
                    double_sided: material.is_some_and(|material| material.double_sided),
                    view_depth: view_position.z,
                });
            }
        }
        sort_pbr_draws(&mut draws)?;
        Ok(PbrSceneRenderQueue {
            view_projection,
            draws,
        })
    }

    /// Returns the imported CPU asset pinned for a project-relative source URI.
    #[must_use]
    pub fn imported_asset(&self, uri: &AssetUri) -> Option<&GltfImport> {
        self.assets.get(uri).map(AssetHandle::get)
    }

    /// Resolves the optional imported material assigned to one uploaded primitive.
    ///
    /// The returned material borrows the asset handle pinned by this adapter.
    pub fn material_for_primitive(
        &self,
        uri: &AssetUri,
        mesh_index: usize,
        primitive_index: usize,
    ) -> Result<Option<&ImportedMaterial>, VulkanSceneMeshesError> {
        let asset = self
            .assets
            .get(uri)
            .ok_or_else(|| VulkanSceneMeshesError::MissingAsset { uri: uri.clone() })?
            .get();
        let mesh = asset
            .meshes
            .iter()
            .find(|mesh| mesh.source_index == mesh_index)
            .ok_or_else(|| VulkanSceneMeshesError::MissingMesh {
                uri: uri.clone(),
                mesh_index,
            })?;
        let primitive = mesh.primitives.get(primitive_index).ok_or_else(|| {
            VulkanSceneMeshesError::MissingPrimitive {
                uri: uri.clone(),
                mesh_index,
                primitive_index,
            }
        })?;
        let Some(material_index) = primitive.material_index else {
            return Ok(None);
        };
        asset
            .materials
            .get(material_index)
            .map(Some)
            .ok_or_else(|| VulkanSceneMeshesError::MissingMaterial {
                uri: uri.clone(),
                mesh_index,
                primitive_index,
                material_index,
            })
    }

    fn material_key_for_primitive(
        &self,
        uri: &AssetUri,
        mesh_index: usize,
        primitive_index: usize,
    ) -> Result<Option<(AssetUri, usize)>, VulkanSceneMeshesError> {
        let asset = self
            .assets
            .get(uri)
            .ok_or_else(|| VulkanSceneMeshesError::MissingAsset { uri: uri.clone() })?
            .get();
        let mesh = asset
            .meshes
            .iter()
            .find(|mesh| mesh.source_index == mesh_index)
            .ok_or_else(|| VulkanSceneMeshesError::MissingMesh {
                uri: uri.clone(),
                mesh_index,
            })?;
        let primitive = mesh.primitives.get(primitive_index).ok_or_else(|| {
            VulkanSceneMeshesError::MissingPrimitive {
                uri: uri.clone(),
                mesh_index,
                primitive_index,
            }
        })?;
        let Some(material_index) = primitive.material_index else {
            return Ok(None);
        };
        if asset.materials.get(material_index).is_none() {
            return Err(VulkanSceneMeshesError::MissingMaterial {
                uri: uri.clone(),
                mesh_index,
                primitive_index,
                material_index,
            });
        }
        Ok(Some((uri.clone(), material_index)))
    }

    /// Resolves all populated standard glTF metallic-roughness texture slots for a primitive.
    ///
    /// Base-color and emissive slots require sRGB uploads; metallic-roughness, normal,
    /// and occlusion slots require linear uploads. A texture used by multiple semantic
    /// slots may therefore need separate GPU image resources for the two color spaces.
    /// This mesh adapter currently imports only UV0; nonzero texture-coordinate sets
    /// are reported as unsupported instead of silently sampling the wrong coordinates.
    pub fn material_texture_bindings_for_primitive(
        &self,
        uri: &AssetUri,
        mesh_index: usize,
        primitive_index: usize,
    ) -> Result<Vec<GltfMaterialTextureBinding>, VulkanSceneMeshesError> {
        let asset = self
            .assets
            .get(uri)
            .ok_or_else(|| VulkanSceneMeshesError::MissingAsset { uri: uri.clone() })?
            .get();
        let Some(material) = self.material_for_primitive(uri, mesh_index, primitive_index)? else {
            return Ok(Vec::new());
        };
        resolve_material_texture_bindings(asset, material, uri, mesh_index, primitive_index)
    }

    /// Returns the number of distinct GPU primitives owned by this adapter.
    #[must_use]
    pub fn primitive_count(&self) -> usize {
        self.meshes.len()
    }

    /// Returns the number of imported glTF assets pinned by this adapter.
    #[must_use]
    pub fn asset_count(&self) -> usize {
        self.assets.len()
    }
}

fn resolve_material_texture_bindings(
    asset: &GltfImport,
    material: &ImportedMaterial,
    uri: &AssetUri,
    mesh_index: usize,
    primitive_index: usize,
) -> Result<Vec<GltfMaterialTextureBinding>, VulkanSceneMeshesError> {
    let slots = [
        (
            GltfMaterialTextureSlot::BaseColor,
            material.base_color_texture,
            material.base_color_tex_coord,
            TextureColorSpace::Srgb,
        ),
        (
            GltfMaterialTextureSlot::MetallicRoughness,
            material.metallic_roughness_texture,
            material.metallic_roughness_tex_coord,
            TextureColorSpace::Linear,
        ),
        (
            GltfMaterialTextureSlot::Normal,
            material.normal_texture,
            material.normal_tex_coord,
            TextureColorSpace::Linear,
        ),
        (
            GltfMaterialTextureSlot::Occlusion,
            material.occlusion_texture,
            material.occlusion_tex_coord,
            TextureColorSpace::Linear,
        ),
        (
            GltfMaterialTextureSlot::Emissive,
            material.emissive_texture,
            material.emissive_tex_coord,
            TextureColorSpace::Srgb,
        ),
    ];
    let mut bindings = Vec::new();
    for (slot, texture_index, tex_coord, color_space) in slots {
        let Some(texture_index) = texture_index else {
            continue;
        };
        if tex_coord > 1 {
            return Err(VulkanSceneMeshesError::UnsupportedTextureCoordinateSet {
                uri: uri.clone(),
                mesh_index,
                primitive_index,
                slot,
                tex_coord,
            });
        }
        let texture = asset.textures.get(texture_index).ok_or_else(|| {
            VulkanSceneMeshesError::MissingMaterialTexture {
                uri: uri.clone(),
                mesh_index,
                primitive_index,
                texture_index,
            }
        })?;
        if asset.images.get(texture.source_image).is_none() {
            return Err(VulkanSceneMeshesError::MissingMaterialImage {
                uri: uri.clone(),
                mesh_index,
                primitive_index,
                image_index: texture.source_image,
            });
        }
        bindings.push(GltfMaterialTextureBinding {
            slot,
            texture_index,
            color_space,
            tex_coord,
        });
    }
    Ok(bindings)
}

/// Failures while resolving imported mesh data and creating or recording GPU resources.
#[derive(Debug, thiserror::Error)]
pub enum VulkanSceneMeshesError {
    /// Batched device-local upload failed for one imported mesh.
    #[error("failed to upload mesh {mesh_index} from asset {uri}: {source}")]
    MeshBatchUpload {
        uri: AssetUri,
        mesh_index: usize,
        #[source]
        source: MeshUploadError,
    },
    /// A referenced source asset is not present in the supplied typed cache.
    #[error("mesh asset {uri} is not present in the asset cache")]
    MissingAsset { uri: AssetUri },
    /// The imported asset does not contain the requested source mesh index.
    #[error("asset {uri} does not contain mesh index {mesh_index}")]
    MissingMesh { uri: AssetUri, mesh_index: usize },
    /// The imported asset contains duplicate source mesh indices.
    #[error("asset {uri} contains more than one mesh with source index {mesh_index}")]
    AmbiguousMesh { uri: AssetUri, mesh_index: usize },
    /// The requested source primitive index is outside the imported mesh.
    #[error("asset {uri} mesh {mesh_index} does not contain primitive {primitive_index}")]
    MissingPrimitive {
        uri: AssetUri,
        mesh_index: usize,
        primitive_index: usize,
    },
    /// The imported primitive refers to a missing material table entry.
    #[error(
        "asset {uri} mesh {mesh_index} primitive {primitive_index} refers to missing material {material_index}"
    )]
    MissingMaterial {
        uri: AssetUri,
        mesh_index: usize,
        primitive_index: usize,
        material_index: usize,
    },
    /// The referenced imported mesh contains no primitives.
    #[error("asset {uri} mesh {mesh_index} contains no primitives")]
    EmptyMesh { uri: AssetUri, mesh_index: usize },
    /// Upload of one imported primitive failed.
    #[error("could not upload asset {uri} mesh {mesh_index} primitive {primitive_index}: {source}")]
    PrimitiveUpload {
        uri: AssetUri,
        mesh_index: usize,
        primitive_index: usize,
        #[source]
        source: MeshUploadError,
    },
    /// Temporary host-side storage for an upload could not be reserved.
    #[error("could not reserve scene mesh upload storage: {0}")]
    HostAllocation(String),
    /// The snapshot references a mesh that this adapter did not upload.
    #[error("GPU resources for asset {uri} mesh {mesh_index} were not uploaded")]
    MeshNotUploaded { uri: AssetUri, mesh_index: usize },
    /// The adapter is missing one primitive from a previously uploaded mesh.
    #[error(
        "GPU resources for asset {uri} mesh {mesh_index} primitive {primitive_index} are missing"
    )]
    PrimitiveNotUploaded {
        uri: AssetUri,
        mesh_index: usize,
        primitive_index: usize,
    },
    /// A material texture uses a UV set beyond the UV0/UV1 attributes carried by MeshGpu.
    #[error(
        "asset {uri} mesh {mesh_index} primitive {primitive_index} uses unsupported texCoord {tex_coord} for {slot:?}"
    )]
    UnsupportedTextureCoordinateSet {
        uri: AssetUri,
        mesh_index: usize,
        primitive_index: usize,
        slot: GltfMaterialTextureSlot,
        tex_coord: u32,
    },
    /// A material references a missing imported texture table entry.
    #[error(
        "asset {uri} mesh {mesh_index} primitive {primitive_index} refers to missing texture {texture_index}"
    )]
    MissingMaterialTexture {
        uri: AssetUri,
        mesh_index: usize,
        primitive_index: usize,
        texture_index: usize,
    },
    /// A material texture refers to a missing decoded image.
    #[error(
        "asset {uri} mesh {mesh_index} primitive {primitive_index} texture refers to missing image {image_index}"
    )]
    MissingMaterialImage {
        uri: AssetUri,
        mesh_index: usize,
        primitive_index: usize,
        image_index: usize,
    },
    /// The combined camera view-projection matrix is not finite.
    #[error("scene camera view-projection matrix is not finite")]
    NonFiniteViewProjection,
    /// Transparent sorting encountered a non-finite camera or mesh transform.
    #[error("transparent scene sorting requires finite camera and mesh transforms")]
    NonFiniteTransparentSort,
    /// A draw operation rejected its transform or command recording.
    #[error(transparent)]
    Draw(#[from] MeshDrawError),
    /// Vulkan command recording or synchronization failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

#[cfg(test)]
mod tests {
    use super::*;
    use z_ideal_assets::{
        ImagePixelFormat, ImportedImage, ImportedTexture, MaterialAlphaMode, TextureWrapMode,
    };

    fn imported_asset() -> GltfImport {
        GltfImport {
            source_path: "models/material.gltf".into(),
            meshes: Vec::new(),
            nodes: Vec::new(),
            scenes: Vec::new(),
            default_scene: None,
            materials: Vec::new(),
            textures: vec![ImportedTexture {
                source_image: 0,
                mag_filter: None,
                min_filter: None,
                wrap_s: TextureWrapMode::Repeat,
                wrap_t: TextureWrapMode::Repeat,
            }],
            images: vec![ImportedImage {
                width: 1,
                height: 1,
                format: ImagePixelFormat::Rgba8,
                pixels: vec![255; 4],
            }],
            dependency_uris: Vec::new(),
        }
    }

    fn imported_material() -> ImportedMaterial {
        ImportedMaterial {
            name: None,
            base_color_factor: [1.0; 4],
            metallic_factor: 1.0,
            roughness_factor: 1.0,
            base_color_texture: Some(0),
            base_color_tex_coord: 0,
            metallic_roughness_texture: Some(0),
            metallic_roughness_tex_coord: 0,
            normal_texture: Some(0),
            normal_tex_coord: 0,
            normal_scale: 1.0,
            occlusion_texture: Some(0),
            occlusion_tex_coord: 0,
            occlusion_strength: 1.0,
            emissive_texture: Some(0),
            emissive_tex_coord: 0,
            emissive_factor: [0.0; 3],
            alpha_mode: MaterialAlphaMode::Opaque,
            alpha_cutoff: 0.5,
            double_sided: false,
        }
    }

    #[test]
    fn pbr_draw_queue_groups_opaque_materials_and_sorts_blended_back_to_front() {
        use z_ideal_math::Mat4;

        let uri = AssetUri::new("models/order.gltf").expect("asset URI");
        let draw = |material_index, alpha_blended, view_depth| PbrDraw {
            source_uri: uri.clone(),
            mesh_index: 0,
            primitive_index: 0,
            model: Mat4::from_translation(Vec3::new(0.0, 0.0, view_depth)),
            material_key: Some((uri.clone(), material_index)),
            alpha_blended,
            double_sided: false,
            view_depth,
        };
        let mut draws = [
            draw(2, true, -2.0),
            draw(1, false, -1.0),
            draw(2, true, -10.0),
            draw(0, false, -8.0),
        ];

        sort_pbr_draws(&mut draws).expect("sort material draw order");

        assert_eq!(draws[0].material_key, Some((uri.clone(), 0)));
        assert_eq!(draws[1].material_key, Some((uri.clone(), 1)));
        assert_eq!(draws[2].view_depth, -10.0);
        assert_eq!(draws[3].view_depth, -2.0);
    }

    #[test]
    fn blended_draws_at_equal_depth_preserve_source_order() {
        use z_ideal_math::Mat4;

        let uri = AssetUri::new("models/transparency.gltf").expect("asset URI");
        let draw = |primitive_index, material_index| PbrDraw {
            source_uri: uri.clone(),
            mesh_index: 0,
            primitive_index,
            model: Mat4::IDENTITY,
            material_key: Some((uri.clone(), material_index)),
            alpha_blended: true,
            double_sided: false,
            view_depth: -4.0,
        };
        let mut draws = [draw(2, 2), draw(0, 0), draw(1, 1)];

        sort_pbr_draws(&mut draws).expect("sort equal-depth blended draws");

        assert_eq!(
            draws
                .iter()
                .map(|draw| draw.primitive_index)
                .collect::<Vec<_>>(),
            vec![2, 0, 1],
            "stable ordering avoids introducing arbitrary compositing changes for equal depths"
        );
    }

    #[test]
    fn pbr_draw_queue_groups_pipeline_variants_before_materials() {
        use z_ideal_math::Mat4;

        let uri = AssetUri::new("models/variants.gltf").expect("asset URI");
        let draw = |material_index, double_sided| PbrDraw {
            source_uri: uri.clone(),
            mesh_index: 0,
            primitive_index: 0,
            model: Mat4::IDENTITY,
            material_key: Some((uri.clone(), material_index)),
            alpha_blended: false,
            double_sided,
            view_depth: 0.0,
        };
        let mut draws = [
            draw(0, true),
            draw(2, false),
            draw(1, false),
            draw(0, false),
        ];

        sort_pbr_draws(&mut draws).expect("sort pipeline variants");

        assert_eq!(
            draws
                .iter()
                .map(|draw| (
                    draw.double_sided,
                    draw.material_key.as_ref().map(|key| key.1)
                ))
                .collect::<Vec<_>>(),
            vec![
                (false, Some(0)),
                (false, Some(1)),
                (false, Some(2)),
                (true, Some(0))
            ]
        );
    }

    #[test]
    fn pbr_draw_order_rejects_non_finite_mesh_transforms() {
        use z_ideal_math::Mat4;

        let uri = AssetUri::new("models/invalid.gltf").expect("asset URI");
        let mut draws = [PbrDraw {
            source_uri: uri.clone(),
            mesh_index: 0,
            primitive_index: 0,
            model: Mat4::from_cols_array(&[f32::NAN; 16]),
            material_key: Some((uri, 0)),
            alpha_blended: false,
            double_sided: false,
            view_depth: 0.0,
        }];

        assert!(matches!(
            sort_pbr_draws(&mut draws),
            Err(VulkanSceneMeshesError::NonFiniteTransparentSort)
        ));
    }

    #[test]
    fn resolves_all_five_standard_texture_slots_with_semantic_color_spaces() {
        let asset = imported_asset();
        let material = imported_material();
        let uri = AssetUri::new("models/material.gltf").expect("valid asset URI");
        let bindings =
            resolve_material_texture_bindings(&asset, &material, &uri, 0, 0).expect("bindings");
        assert_eq!(
            bindings
                .iter()
                .map(|binding| (binding.slot, binding.color_space))
                .collect::<Vec<_>>(),
            vec![
                (GltfMaterialTextureSlot::BaseColor, TextureColorSpace::Srgb),
                (
                    GltfMaterialTextureSlot::MetallicRoughness,
                    TextureColorSpace::Linear
                ),
                (GltfMaterialTextureSlot::Normal, TextureColorSpace::Linear),
                (
                    GltfMaterialTextureSlot::Occlusion,
                    TextureColorSpace::Linear
                ),
                (GltfMaterialTextureSlot::Emissive, TextureColorSpace::Srgb),
            ]
        );
    }

    #[test]
    fn accepts_uv1_and_rejects_uv_sets_beyond_the_mesh_vertex_format() {
        let asset = imported_asset();
        let mut material = imported_material();
        material.normal_tex_coord = 1;
        let uri = AssetUri::new("models/material.gltf").expect("valid asset URI");
        assert!(resolve_material_texture_bindings(&asset, &material, &uri, 0, 0).is_ok());
        material.normal_tex_coord = 2;
        assert!(matches!(
            resolve_material_texture_bindings(&asset, &material, &uri, 0, 0),
            Err(VulkanSceneMeshesError::UnsupportedTextureCoordinateSet {
                slot: GltfMaterialTextureSlot::Normal,
                tex_coord: 2,
                ..
            })
        ));
    }
}
