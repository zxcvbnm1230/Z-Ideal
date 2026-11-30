//! Persistent Vulkan uploads for immutable path-tracing scene data.
use ash::vk;
use thiserror::Error;
use z_ideal_renderer::{
    BufferBarrier, BufferConfig, BufferMemoryLocation, CommandPoolConfig, CpuBvh, FenceWaitResult,
    VulkanBuffer, VulkanCommandPool, VulkanDevice, VulkanError, VulkanQueue,
};

use crate::{
    PathEmissiveSampleError, PathEnvironmentMap, PathEnvironmentMissError,
    PathEnvironmentSampleError, PathMaterial, PathTraceBindingRole, PathTraceBufferBinding,
    PathTraceSceneBindings, PathTraceStageResourcesError, SecondaryBounceError, VulkanBvhBuffers,
    encode_path_emissive_triangle_indices, encode_path_environment_pixels,
    encode_path_environment_sampling_cdf, encode_path_materials,
};

/// Errors while validating and uploading the immutable scene inputs for path tracing.
#[derive(Debug, Error)]
pub enum PathTraceSceneResourcesError {
    /// Scene material order must match the BVH's original triangle order.
    #[error("path-tracing material count must equal the BVH triangle count")]
    MaterialCountMismatch,
    /// Host-side packing allocation failed.
    #[error("path-tracing scene upload allocation failed")]
    AllocationFailed,
    /// The compute queue required to order scene uploads is unavailable.
    #[error("path-tracing scene upload requires a compute-capable queue")]
    NoComputeQueue,
    /// A scene upload did not complete before its fence wait returned.
    #[error("path-tracing scene upload did not complete")]
    UploadTimeout,
    /// Existing BVH upload failed.
    #[error(transparent)]
    Bvh(#[from] crate::BvhRayQueryError),
    /// Material packing or validation failed.
    #[error(transparent)]
    Material(#[from] SecondaryBounceError),
    /// Environment pixel packing failed.
    #[error(transparent)]
    EnvironmentPixels(#[from] PathEnvironmentMissError),
    /// Environment CDF packing failed.
    #[error(transparent)]
    EnvironmentCdf(#[from] PathEnvironmentSampleError),
    /// Emissive triangle validation or packing failed.
    #[error(transparent)]
    Emitters(#[from] PathEmissiveSampleError),
    /// Semantic scene bindings could not be assembled.
    #[error(transparent)]
    Bindings(#[from] PathTraceStageResourcesError),
    /// Vulkan allocation, command recording, or submission failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Retained immutable GPU resources shared by every dispatch in one path-trace scene.
///
/// Geometry, primitive indices, materials, environment radiance/CDF, and the
/// compact emissive-triangle index table are uploaded once and kept alive by this
/// owner. Per-path hits, random samples, NEE outputs, previous vertices, and
/// bounce-local radiance remain invocation resources and are deliberately not
/// hidden inside this scene object.
pub struct VulkanPathTraceSceneResources<'device> {
    bvh: VulkanBvhBuffers<'device>,
    materials: VulkanBuffer<'device>,
    environment_pixels: VulkanBuffer<'device>,
    environment_cdf: VulkanBuffer<'device>,
    emitter_indices: VulkanBuffer<'device>,
    material_count: u32,
    environment_width: u32,
    environment_height: u32,
    emitter_count: u32,
}

impl<'device> VulkanPathTraceSceneResources<'device> {
    /// Validates, packs, and uploads immutable geometry/material/environment inputs.
    ///
    /// Material index i is required to describe original BVH triangle i; the
    /// compact emitter index table preserves that same ordering. Every storage
    /// buffer is device-local. Host-visible staging memory and its command pool
    /// remain alive until the transfer fence signals.
    pub fn upload(
        device: &'device VulkanDevice,
        bvh: &CpuBvh,
        materials: &[PathMaterial],
        environment: &PathEnvironmentMap,
    ) -> Result<Self, PathTraceSceneResourcesError> {
        if materials.len() != bvh.triangles().len() {
            return Err(PathTraceSceneResourcesError::MaterialCountMismatch);
        }
        let material_count = u32::try_from(materials.len())
            .map_err(|_| PathTraceSceneResourcesError::AllocationFailed)?;
        let environment_width = environment.width();
        let environment_height = environment.height();
        let material_data = encode_path_materials(materials)?;
        let environment_pixel_data = encode_path_environment_pixels(environment)?;
        let environment_cdf_data = encode_path_environment_sampling_cdf(environment)?;
        let emitter_data = encode_path_emissive_triangle_indices(bvh, materials)?;
        let emitter_count = u32::try_from(emitter_data.len() / 4)
            .map_err(|_| PathTraceSceneResourcesError::AllocationFailed)?;

        let bvh_buffers = VulkanBvhBuffers::upload(device, bvh)?;
        let mut buffers = create_storage_buffers(
            device,
            [
                material_data.len(),
                environment_pixel_data.len(),
                environment_cdf_data.len(),
                emitter_data.len(),
            ],
        )?;
        upload_storage_buffers(
            device,
            [
                material_data.as_slice(),
                environment_pixel_data.as_slice(),
                environment_cdf_data.as_slice(),
                emitter_data.as_slice(),
            ],
            [&buffers[0], &buffers[1], &buffers[2], &buffers[3]],
        )?;

        let emitter_indices = buffers
            .pop()
            .ok_or(PathTraceSceneResourcesError::AllocationFailed)?;
        let environment_cdf = buffers
            .pop()
            .ok_or(PathTraceSceneResourcesError::AllocationFailed)?;
        let environment_pixels = buffers
            .pop()
            .ok_or(PathTraceSceneResourcesError::AllocationFailed)?;
        let materials_buffer = buffers
            .pop()
            .ok_or(PathTraceSceneResourcesError::AllocationFailed)?;

        Ok(Self {
            bvh: bvh_buffers,
            materials: materials_buffer,
            environment_pixels,
            environment_cdf,
            emitter_indices,
            material_count,
            environment_width,
            environment_height,
            emitter_count,
        })
    }

    /// Returns the number of source-ordered triangle/material records.
    #[must_use]
    pub const fn material_count(&self) -> u32 {
        self.material_count
    }

    /// Returns the lat-long environment dimensions.
    #[must_use]
    pub const fn environment_dimensions(&self) -> [u32; 2] {
        [self.environment_width, self.environment_height]
    }

    /// Returns the number of emissive triangles in the compact sampling table.
    #[must_use]
    pub const fn emitter_count(&self) -> u32 {
        self.emitter_count
    }

    /// Returns the immutable GPU BVH resources.
    #[must_use]
    pub const fn bvh(&self) -> &VulkanBvhBuffers<'device> {
        &self.bvh
    }

    /// Returns the uploaded per-triangle material records.
    #[must_use]
    pub const fn materials(&self) -> &VulkanBuffer<'device> {
        &self.materials
    }

    /// Returns the uploaded linear HDR environment texels.
    #[must_use]
    pub const fn environment_pixels(&self) -> &VulkanBuffer<'device> {
        &self.environment_pixels
    }

    /// Returns the uploaded normalized high/low environment sampling CDF.
    #[must_use]
    pub const fn environment_cdf(&self) -> &VulkanBuffer<'device> {
        &self.environment_cdf
    }

    /// Returns the compact source-ordered emissive triangle indices.
    #[must_use]
    pub const fn emitter_indices(&self) -> &VulkanBuffer<'device> {
        &self.emitter_indices
    }

    /// Builds the validated stage-independent bindings for this scene.
    ///
    /// The returned map borrows these buffers; retain this scene owner through
    /// descriptor writes, command submission, and completion of all GPU work.
    pub fn bindings(
        &self,
    ) -> Result<PathTraceSceneBindings<'_, 'device>, PathTraceSceneResourcesError> {
        let resources = [
            PathTraceBufferBinding::after_transfer_write(
                PathTraceBindingRole::BvhNodes,
                self.bvh.nodes(),
            ),
            PathTraceBufferBinding::after_transfer_write(
                PathTraceBindingRole::Triangles,
                self.bvh.triangles(),
            ),
            PathTraceBufferBinding::after_transfer_write(
                PathTraceBindingRole::PrimitiveIndices,
                self.bvh.primitive_indices(),
            ),
            PathTraceBufferBinding::after_transfer_write(
                PathTraceBindingRole::Materials,
                &self.materials,
            ),
            PathTraceBufferBinding::after_transfer_write(
                PathTraceBindingRole::EnvironmentPixels,
                &self.environment_pixels,
            ),
            PathTraceBufferBinding::after_transfer_write(
                PathTraceBindingRole::EnvironmentCdf,
                &self.environment_cdf,
            ),
            PathTraceBufferBinding::after_transfer_write(
                PathTraceBindingRole::EmitterIndices,
                &self.emitter_indices,
            ),
        ];
        Ok(PathTraceSceneBindings::new(&resources)?)
    }
}

fn create_storage_buffers<'device>(
    device: &'device VulkanDevice,
    lengths: [usize; 4],
) -> Result<Vec<VulkanBuffer<'device>>, PathTraceSceneResourcesError> {
    let mut buffers = Vec::new();
    buffers
        .try_reserve_exact(lengths.len())
        .map_err(|_| PathTraceSceneResourcesError::AllocationFailed)?;
    for length in lengths {
        let size = u64::try_from(length)
            .map_err(|_| PathTraceSceneResourcesError::AllocationFailed)?
            .max(4);
        buffers.push(VulkanBuffer::new(
            device,
            BufferConfig {
                size,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
                memory: BufferMemoryLocation::DeviceLocal,
            },
        )?);
    }
    Ok(buffers)
}

fn upload_storage_buffers<'device>(
    device: &'device VulkanDevice,
    payloads: [&[u8]; 4],
    destinations: [&VulkanBuffer<'device>; 4],
) -> Result<(), PathTraceSceneResourcesError> {
    let mut sizes = [0_u64; 4];
    let mut offsets = [0_u64; 4];
    let mut staging_size = 0_u64;
    for index in 0..4 {
        sizes[index] = u64::try_from(payloads[index].len())
            .map_err(|_| PathTraceSceneResourcesError::AllocationFailed)?
            .max(4);
        offsets[index] = staging_size;
        staging_size = staging_size
            .checked_add(sizes[index])
            .ok_or(PathTraceSceneResourcesError::AllocationFailed)?;
    }
    let staging_length = usize::try_from(staging_size)
        .map_err(|_| PathTraceSceneResourcesError::AllocationFailed)?;
    let mut staging_data = Vec::new();
    staging_data
        .try_reserve_exact(staging_length)
        .map_err(|_| PathTraceSceneResourcesError::AllocationFailed)?;
    for payload in payloads {
        staging_data.extend_from_slice(payload);
        if payload.is_empty() {
            staging_data.extend_from_slice(&[0; 4]);
        }
    }
    let mut staging = VulkanBuffer::new(
        device,
        BufferConfig {
            size: staging_size,
            usage: vk::BufferUsageFlags::TRANSFER_SRC,
            memory: BufferMemoryLocation::Upload,
        },
    )?;
    staging.write(0, &staging_data)?;

    let queue = VulkanQueue::compute(device).ok_or(PathTraceSceneResourcesError::NoComputeQueue)?;
    let pool = VulkanCommandPool::new_for_queue(device, &queue, CommandPoolConfig::default())?;
    let mut command_buffer = pool.allocate_primary()?;
    let mut recording = command_buffer.begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)?;
    let mut barriers = Vec::new();
    barriers
        .try_reserve_exact(destinations.len())
        .map_err(|_| PathTraceSceneResourcesError::AllocationFailed)?;
    for index in 0..destinations.len() {
        recording.copy_buffer(
            &staging,
            destinations[index],
            &[vk::BufferCopy {
                src_offset: offsets[index],
                dst_offset: 0,
                size: sizes[index],
            }],
        )?;
        barriers.push(BufferBarrier {
            buffer: destinations[index],
            source_access: vk::AccessFlags::TRANSFER_WRITE,
            destination_access: vk::AccessFlags::SHADER_READ,
            offset: 0,
            size: vk::WHOLE_SIZE,
        });
    }
    recording.pipeline_barrier(
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::COMPUTE_SHADER,
        vk::DependencyFlags::empty(),
        &barriers,
        &[],
    )?;
    let executable = recording.end()?;
    let mut submission = queue.submit(executable, &[], &[], &[])?;
    if submission.wait(u64::MAX)? != FenceWaitResult::Signaled {
        return Err(PathTraceSceneResourcesError::UploadTimeout);
    }
    drop(submission);
    drop(pool);
    Ok(())
}
