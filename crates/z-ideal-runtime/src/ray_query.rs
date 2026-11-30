//! GPU BVH ray-query compute pass and explicit std430 storage-buffer ABI.
use crate::path_trace_execution::descriptor_matches_buffers;
use crate::{PathTraceDispatchPlan, PathTraceDispatchStage};
use ash::vk;
use thiserror::Error;
use z_ideal_renderer::{
    BufferBarrier, BufferConfig, BufferMemoryLocation, CommandBufferRecording, CommandPoolConfig,
    CompiledShader, CpuBvh, DescriptorSetLeaseRef, FenceWaitResult, Ray, RayHit,
    ShaderCompileConfig, ShaderStage, VulkanBuffer, VulkanCommandPool, VulkanComputePipeline,
    VulkanDevice, VulkanError, VulkanPipelineLayout, VulkanQueue, VulkanShaderModule, compile_glsl,
};

/// Compute shader for nearest-hit traversal of the renderer's flattened BVH.
pub const BVH_RAY_QUERY_COMPUTE_SHADER: &str = include_str!("../shaders/bvh_ray_query.comp");

/// Compiles and reflects the GPU BVH ray-query shader.
pub fn compile_bvh_ray_query_shader() -> Result<CompiledShader, VulkanError> {
    let mut config = ShaderCompileConfig::new(ShaderStage::Compute);
    config.source_name = "z-ideal/bvh_ray_query.comp".to_owned();
    compile_glsl(BVH_RAY_QUERY_COMPUTE_SHADER, &config)
}

/// GPU triangle storage layout: three std430 vec4 values (48 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct GpuTriangle {
    /// First vertex; W is padding.
    pub a: [f32; 4],
    /// Second vertex; W is padding.
    pub b: [f32; 4],
    /// Third vertex; W is padding.
    pub c: [f32; 4],
}

/// GPU ray storage layout: origin/minimum and normalized direction/maximum (32 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct GpuRay {
    /// XYZ origin and minimum hit distance.
    pub origin_min: [f32; 4],
    /// XYZ normalized direction and maximum hit distance.
    pub direction_max: [f32; 4],
}

impl From<Ray> for GpuRay {
    fn from(ray: Ray) -> Self {
        let origin = ray.origin();
        let direction = ray.direction();
        Self {
            origin_min: [origin[0], origin[1], origin[2], ray.min_distance()],
            direction_max: [direction[0], direction[1], direction[2], ray.max_distance()],
        }
    }
}

/// GPU hit storage layout: result vec4 followed by metadata uvec4 (32 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct GpuRayHit {
    /// Distance, barycentric U, barycentric V, and reserved padding.
    pub result: [f32; 4],
    /// Original primitive index, hit flag, and reserved padding.
    pub metadata: [u32; 4],
}

/// Encodes BVH nodes into their exact 48-byte std430 storage representation.
#[must_use]
pub fn encode_bvh_nodes(bvh: &CpuBvh) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(bvh.nodes().len() * 48);
    for node in bvh.nodes() {
        push_f32(&mut bytes, &node.bounds_min);
        push_f32(&mut bytes, &node.bounds_max);
        push_u32(&mut bytes, &node.metadata);
    }
    bytes
}

/// Encodes triangles into their exact 48-byte std430 storage representation.
#[must_use]
pub fn encode_bvh_triangles(bvh: &CpuBvh) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(bvh.triangles().len() * 48);
    for triangle in bvh.triangles() {
        push_f32(
            &mut bytes,
            &[triangle.a[0], triangle.a[1], triangle.a[2], 0.0],
        );
        push_f32(
            &mut bytes,
            &[triangle.b[0], triangle.b[1], triangle.b[2], 0.0],
        );
        push_f32(
            &mut bytes,
            &[triangle.c[0], triangle.c[1], triangle.c[2], 0.0],
        );
    }
    bytes
}

/// Encodes original primitive IDs into a std430 uint array.
#[must_use]
pub fn encode_bvh_primitive_indices(bvh: &CpuBvh) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(bvh.primitive_indices().len() * 4);
    push_u32(&mut bytes, bvh.primitive_indices());
    bytes
}

/// Encodes query rays into their exact 32-byte std430 storage representation.
#[must_use]
pub fn encode_query_rays(rays: &[Ray]) -> Vec<u8> {
    let mut bytes = Vec::with_capacity(rays.len() * 32);
    for ray in rays {
        let gpu_ray = GpuRay::from(*ray);
        push_f32(&mut bytes, &gpu_ray.origin_min);
        push_f32(&mut bytes, &gpu_ray.direction_max);
    }
    bytes
}

/// Decodes one 32-byte GPU hit record.
pub fn decode_ray_hit(bytes: &[u8]) -> Result<Option<RayHit>, BvhRayQueryError> {
    if bytes.len() != 32 {
        return Err(BvhRayQueryError::InvalidHitData);
    }
    if read_u32(bytes, 20) == 0 {
        return Ok(None);
    }
    Ok(Some(RayHit {
        distance: read_f32(bytes, 0),
        barycentric_u: read_f32(bytes, 4),
        barycentric_v: read_f32(bytes, 8),
        primitive_index: read_u32(bytes, 16),
    }))
}

/// Errors in the GPU BVH ray-query contract.
#[derive(Debug, Error)]
pub enum BvhRayQueryError {
    /// Query counts must describe a non-empty batch and a complete BVH.
    #[error("BVH ray-query counts must describe a non-empty batch and a complete BVH")]
    InvalidQueryCounts,
    /// Hit readback data must be exactly one 32-byte record.
    #[error("GPU ray-hit data must contain exactly 32 bytes")]
    InvalidHitData,
    /// Output buffer must be host-visible readback storage with enough space.
    #[error("GPU ray-query output buffer must be a sufficiently large readback storage buffer")]
    InvalidOutputBuffer,
    /// A CPU BVH count cannot be represented by the GPU query ABI.
    #[error("CPU BVH counts exceed the GPU query ABI")]
    CountOverflow,
    /// The descriptor lease must retain the selected BVH, ray, and hit buffers.
    #[error("BVH query descriptor resources do not match the selected buffers")]
    DescriptorResourceMismatch,
    /// The selected dispatch does not describe this ray-query batch.
    #[error("path-tracing plan entry is not a compatible BVH ray-query dispatch")]
    InvalidPlanDispatch,
    /// Host allocation for packed BVH staging data failed.
    #[error("BVH staging allocation failed")]
    AllocationFailed,
    /// The selected device does not expose a compute-capable queue for upload ordering.
    #[error("BVH staging upload requires a compute-capable queue")]
    NoComputeQueue,
    /// A synchronous upload did not complete before its wait deadline.
    #[error("BVH upload did not complete before the wait deadline")]
    UploadTimeout,
    /// Vulkan pipeline creation, command recording, or synchronization failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Uploaded, reusable storage buffers for one immutable CPU BVH.
///
/// The buffers use device-local storage and are populated through one packed
/// host-visible staging allocation and a synchronous compute-queue submission.
/// The upload command establishes transfer-write to compute-read visibility and
/// waits for its fence before releasing staging resources. The caller keeps this
/// immutable owner alive through every submission that references it.
pub struct VulkanBvhBuffers<'device> {
    nodes: VulkanBuffer<'device>,
    triangles: VulkanBuffer<'device>,
    primitive_indices: VulkanBuffer<'device>,
    node_count: u32,
    triangle_count: u32,
    primitive_count: u32,
}

impl<'device> VulkanBvhBuffers<'device> {
    /// Encodes and uploads one CPU BVH into three storage buffers.
    pub fn upload(device: &'device VulkanDevice, bvh: &CpuBvh) -> Result<Self, BvhRayQueryError> {
        let node_count =
            u32::try_from(bvh.nodes().len()).map_err(|_| BvhRayQueryError::CountOverflow)?;
        let triangle_count =
            u32::try_from(bvh.triangles().len()).map_err(|_| BvhRayQueryError::CountOverflow)?;
        let primitive_count = u32::try_from(bvh.primitive_indices().len())
            .map_err(|_| BvhRayQueryError::CountOverflow)?;
        let node_data = encode_bvh_nodes(bvh);
        let triangle_data = encode_bvh_triangles(bvh);
        let primitive_data = encode_bvh_primitive_indices(bvh);
        let nodes = create_device_storage_buffer(device, node_data.len())?;
        let triangles = create_device_storage_buffer(device, triangle_data.len())?;
        let primitive_indices = create_device_storage_buffer(device, primitive_data.len())?;
        upload_bvh_buffers(
            device,
            &node_data,
            &triangle_data,
            &primitive_data,
            &nodes,
            &triangles,
            &primitive_indices,
        )?;
        Ok(Self {
            nodes,
            triangles,
            primitive_indices,
            node_count,
            triangle_count,
            primitive_count,
        })
    }

    /// Node storage buffer for descriptor binding 0 of the ray-query shader.
    #[must_use]
    pub const fn nodes(&self) -> &VulkanBuffer<'device> {
        &self.nodes
    }

    /// Triangle storage buffer for descriptor binding 1 of the ray-query shader.
    #[must_use]
    pub const fn triangles(&self) -> &VulkanBuffer<'device> {
        &self.triangles
    }

    /// Original primitive-index storage buffer for descriptor binding 2.
    #[must_use]
    pub const fn primitive_indices(&self) -> &VulkanBuffer<'device> {
        &self.primitive_indices
    }

    /// Number of flattened BVH nodes.
    #[must_use]
    pub const fn node_count(&self) -> u32 {
        self.node_count
    }

    /// Number of original triangle records.
    #[must_use]
    pub const fn triangle_count(&self) -> u32 {
        self.triangle_count
    }

    /// Number of primitive-index entries.
    #[must_use]
    pub const fn primitive_count(&self) -> u32 {
        self.primitive_count
    }

    /// Records an explicit transfer-write to compute-read dependency for all BVH arrays.
    ///
    /// The initial upload already records this dependency and waits for completion;
    /// this method is useful when a caller wants the dependency visible in its own
    /// command stream before the first BVH query.
    pub fn record_upload_barrier<'recording, 'pool>(
        &'recording self,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), BvhRayQueryError> {
        recording.pipeline_barrier(
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[
                BufferBarrier {
                    buffer: &self.nodes,
                    source_access: vk::AccessFlags::TRANSFER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: &self.triangles,
                    source_access: vk::AccessFlags::TRANSFER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: &self.primitive_indices,
                    source_access: vk::AccessFlags::TRANSFER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
            ],
            &[],
        )?;
        Ok(())
    }
}

fn create_device_storage_buffer<'device>(
    device: &'device VulkanDevice,
    data_size: usize,
) -> Result<VulkanBuffer<'device>, BvhRayQueryError> {
    let size = u64::try_from(data_size)
        .map_err(|_| BvhRayQueryError::CountOverflow)?
        .max(4);
    Ok(VulkanBuffer::new(
        device,
        BufferConfig {
            // Empty BVHs still need valid storage descriptors; the shader exits
            // before reading any array when node_count is zero.
            size,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            memory: BufferMemoryLocation::DeviceLocal,
        },
    )?)
}

fn upload_bvh_buffers<'device>(
    device: &'device VulkanDevice,
    node_data: &[u8],
    triangle_data: &[u8],
    primitive_data: &[u8],
    nodes: &VulkanBuffer<'device>,
    triangles: &VulkanBuffer<'device>,
    primitive_indices: &VulkanBuffer<'device>,
) -> Result<(), BvhRayQueryError> {
    let payloads = [node_data, triangle_data, primitive_data];
    let destinations = [nodes, triangles, primitive_indices];
    let sizes = [
        u64::try_from(node_data.len())
            .map_err(|_| BvhRayQueryError::CountOverflow)?
            .max(4),
        u64::try_from(triangle_data.len())
            .map_err(|_| BvhRayQueryError::CountOverflow)?
            .max(4),
        u64::try_from(primitive_data.len())
            .map_err(|_| BvhRayQueryError::CountOverflow)?
            .max(4),
    ];
    let mut offsets = [0_u64; 3];
    let mut staging_size = 0_u64;
    for (index, size) in sizes.iter().copied().enumerate() {
        offsets[index] = staging_size;
        staging_size = staging_size
            .checked_add(size)
            .ok_or(BvhRayQueryError::CountOverflow)?;
    }
    let staging_length =
        usize::try_from(staging_size).map_err(|_| BvhRayQueryError::CountOverflow)?;
    let mut staging_data = Vec::new();
    staging_data
        .try_reserve_exact(staging_length)
        .map_err(|_| BvhRayQueryError::AllocationFailed)?;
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

    let queue = VulkanQueue::compute(device).ok_or(BvhRayQueryError::NoComputeQueue)?;
    let pool = VulkanCommandPool::new_for_queue(device, &queue, CommandPoolConfig::default())?;
    let mut command_buffer = pool.allocate_primary()?;
    let mut recording = command_buffer.begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)?;
    let mut barriers = Vec::new();
    barriers
        .try_reserve_exact(destinations.len())
        .map_err(|_| BvhRayQueryError::AllocationFailed)?;
    for ((destination, offset), size) in destinations.iter().zip(offsets).zip(sizes) {
        recording.copy_buffer(
            &staging,
            destination,
            &[vk::BufferCopy {
                src_offset: offset,
                dst_offset: 0,
                size,
            }],
        )?;
        barriers.push(BufferBarrier {
            buffer: destination,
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
        return Err(BvhRayQueryError::UploadTimeout);
    }
    drop(submission);
    drop(pool);
    Ok(())
}

/// Reusable Vulkan compute pipeline for nearest-hit traversal of a flattened BVH.
pub struct VulkanBvhRayQueryRenderer<'pipeline, 'layouts, 'device> {
    layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
    pipeline: VulkanComputePipeline<'pipeline, 'layouts, 'device>,
}

impl<'pipeline, 'layouts, 'device> VulkanBvhRayQueryRenderer<'pipeline, 'layouts, 'device> {
    /// Creates the compute pipeline after validating the shader/layout interface.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
        shader: &'pipeline VulkanShaderModule<'device>,
    ) -> Result<Self, BvhRayQueryError> {
        Ok(Self {
            layout,
            pipeline: VulkanComputePipeline::new(layout, shader)?,
        })
    }

    /// Records a BVH query selected from a path-tracing plan.
    ///
    /// The plan path count must match `ray_count`, and the selected stage must be
    /// `BvhRayQuery`. Its input parity is validated as a legal queue slot. The
    /// caller must bind the ray descriptor to that planned input slot and retain
    /// the descriptor lease and BVH owner through submission. The output barrier
    /// makes hit records visible to both subsequent compute reads and host reads.
    #[allow(clippy::too_many_arguments)]
    pub fn record_plan_dispatch<'recording, 'pool>(
        &'recording self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        bvh: &'recording VulkanBvhBuffers<'device>,
        ray_count: u32,
        ray_buffer: &'recording VulkanBuffer<'device>,
        hit_buffer: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), BvhRayQueryError> {
        if plan.path_count() != ray_count {
            return Err(BvhRayQueryError::InvalidPlanDispatch);
        }
        if !descriptor_matches_buffers(
            &descriptor_set,
            &[
                bvh.nodes(),
                bvh.triangles(),
                bvh.primitive_indices(),
                ray_buffer,
                hit_buffer,
            ],
        ) {
            return Err(BvhRayQueryError::DescriptorResourceMismatch);
        }
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(BvhRayQueryError::InvalidPlanDispatch)?;
        if dispatch.stage != PathTraceDispatchStage::BvhRayQuery
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer != dispatch.input_ray_buffer
        {
            return Err(BvhRayQueryError::InvalidPlanDispatch);
        }
        self.record_with_visibility(
            descriptor_set,
            bvh.node_count(),
            bvh.triangle_count(),
            ray_count,
            hit_buffer,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
            vk::AccessFlags::SHADER_READ | vk::AccessFlags::HOST_READ,
            recording,
        )
    }

    /// Records one query batch and makes the output hit buffer visible to host reads.
    ///
    /// The caller must upload the ray input, write all five storage-buffer
    /// descriptors, and establish the ray buffer's producer-to-compute dependency
    /// before this call. `VulkanBvhBuffers` has already uploaded its immutable arrays
    /// through a fence-complete staging submission; `record_upload_barrier` can add
    /// an explicit transfer-to-compute dependency to this command stream.
    /// The descriptor lease and hit buffer must remain valid through recording; the
    /// command submission retains the descriptor lease and referenced resources.
    pub fn record<'recording, 'pool>(
        &'recording self,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        node_count: u32,
        triangle_count: u32,
        ray_count: u32,
        hit_buffer: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), BvhRayQueryError> {
        self.record_with_visibility(
            descriptor_set,
            node_count,
            triangle_count,
            ray_count,
            hit_buffer,
            vk::PipelineStageFlags::HOST,
            vk::AccessFlags::HOST_READ,
            recording,
        )
    }

    #[allow(clippy::too_many_arguments)]
    fn record_with_visibility<'recording, 'pool>(
        &'recording self,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        node_count: u32,
        triangle_count: u32,
        ray_count: u32,
        hit_buffer: &'recording VulkanBuffer<'device>,
        destination_stage: vk::PipelineStageFlags,
        destination_access: vk::AccessFlags,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), BvhRayQueryError> {
        if ray_count == 0 || (node_count == 0) != (triangle_count == 0) {
            return Err(BvhRayQueryError::InvalidQueryCounts);
        }
        let required_output_size = u64::from(ray_count) * 32;
        if !hit_buffer
            .usage()
            .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
            || hit_buffer.memory_location() != BufferMemoryLocation::Readback
            || hit_buffer.size() < required_output_size
        {
            return Err(BvhRayQueryError::InvalidOutputBuffer);
        }
        let mut counts = Vec::with_capacity(16);
        push_u32(&mut counts, &[node_count, triangle_count, ray_count, 0]);
        recording.bind_compute_pipeline(&self.pipeline)?;
        recording.bind_descriptor_sets(
            vk::PipelineBindPoint::COMPUTE,
            self.layout,
            0,
            &[descriptor_set],
            &[],
        )?;
        recording.push_constants(
            vk::PipelineBindPoint::COMPUTE,
            self.layout,
            vk::ShaderStageFlags::COMPUTE,
            0,
            &counts,
        )?;
        recording.dispatch(ray_count.div_ceil(64), 1, 1)?;
        recording.pipeline_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            destination_stage,
            vk::DependencyFlags::empty(),
            &[BufferBarrier {
                buffer: hit_buffer,
                source_access: vk::AccessFlags::SHADER_WRITE,
                destination_access,
                offset: 0,
                size: vk::WHOLE_SIZE,
            }],
            &[],
        )?;
        Ok(())
    }
}

fn push_f32(output: &mut Vec<u8>, values: &[f32]) {
    for value in values {
        output.extend_from_slice(&value.to_ne_bytes());
    }
}

fn push_u32(output: &mut Vec<u8>, values: &[u32]) {
    for value in values {
        output.extend_from_slice(&value.to_ne_bytes());
    }
}

fn read_f32(bytes: &[u8], offset: usize) -> f32 {
    f32::from_ne_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

fn read_u32(bytes: &[u8], offset: usize) -> u32 {
    u32::from_ne_bytes([
        bytes[offset],
        bytes[offset + 1],
        bytes[offset + 2],
        bytes[offset + 3],
    ])
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;

    #[test]
    fn ray_query_shader_compiles_with_five_storage_buffers_and_push_constants() {
        let shader = compile_bvh_ray_query_shader().expect("compile BVH ray-query shader");
        assert_eq!(shader.reflection().stage, ShaderStage::Compute);
        assert_eq!(shader.reflection().descriptors.len(), 5);
        for binding in 0..5 {
            assert!(
                shader.reflection().descriptors.iter().any(|descriptor| {
                    descriptor.set == 0
                        && descriptor.binding == binding
                        && descriptor.descriptor_type == vk::DescriptorType::STORAGE_BUFFER
                        && descriptor.stage.contains(vk::ShaderStageFlags::COMPUTE)
                }),
                "missing storage-buffer binding {binding}"
            );
        }
        assert_eq!(shader.reflection().push_constant_size, Some(16));
    }

    #[test]
    fn gpu_storage_abi_sizes_match_shader_std430_strides() {
        assert_eq!(std::mem::size_of::<GpuTriangle>(), 48);
        assert_eq!(std::mem::align_of::<GpuTriangle>(), 16);
        assert_eq!(std::mem::size_of::<GpuRay>(), 32);
        assert_eq!(std::mem::align_of::<GpuRay>(), 16);
        assert_eq!(std::mem::size_of::<GpuRayHit>(), 32);
        assert_eq!(std::mem::align_of::<GpuRayHit>(), 16);
    }

    #[test]
    fn storage_encoders_match_std430_array_strides() {
        let triangles = [
            z_ideal_renderer::Triangle {
                a: [0.0, 0.0, 0.0],
                b: [1.0, 0.0, 0.0],
                c: [0.0, 1.0, 0.0],
            },
            z_ideal_renderer::Triangle {
                a: [2.0, 0.0, 0.0],
                b: [3.0, 0.0, 0.0],
                c: [2.0, 1.0, 0.0],
            },
        ];
        let bvh = CpuBvh::build(&triangles).expect("build test BVH");
        let ray = Ray::new([0.2, 0.2, 1.0], [0.0, 0.0, -1.0], 0.0, 10.0).expect("create test ray");
        assert_eq!(encode_bvh_nodes(&bvh).len(), bvh.nodes().len() * 48);
        assert_eq!(encode_bvh_triangles(&bvh).len(), triangles.len() * 48);
        assert_eq!(
            encode_bvh_primitive_indices(&bvh).len(),
            triangles.len() * 4
        );
        assert_eq!(encode_query_rays(&[ray]).len(), 32);
        let encoded_ray = GpuRay::from(ray);
        assert_eq!(encoded_ray.origin_min, [0.2, 0.2, 1.0, 0.0]);
        assert_eq!(encoded_ray.direction_max, [0.0, 0.0, -1.0, 10.0]);
    }

    #[test]
    fn hit_decoder_preserves_primitive_and_barycentric_data() {
        let mut bytes = [0_u8; 32];
        bytes[0..4].copy_from_slice(&3.5_f32.to_ne_bytes());
        bytes[4..8].copy_from_slice(&0.25_f32.to_ne_bytes());
        bytes[8..12].copy_from_slice(&0.5_f32.to_ne_bytes());
        bytes[16..20].copy_from_slice(&7_u32.to_ne_bytes());
        bytes[20..24].copy_from_slice(&1_u32.to_ne_bytes());
        let hit = decode_ray_hit(&bytes)
            .expect("decode hit")
            .expect("hit present");
        assert_eq!(hit.primitive_index, 7);
        assert!((hit.distance - 3.5).abs() < 1e-6);
        assert!((hit.barycentric_u - 0.25).abs() < 1e-6);
        assert!((hit.barycentric_v - 0.5).abs() < 1e-6);
        assert_eq!(decode_ray_hit(&[0; 32]).expect("decode miss"), None);
        assert!(decode_ray_hit(&[0; 31]).is_err());
    }
}
