//! GPU BVH ray-query compute pass and explicit std430 storage-buffer ABI.
use ash::vk;
use thiserror::Error;
use z_ideal_renderer::{
    BufferBarrier, BufferMemoryLocation, CommandBufferRecording, CompiledShader, CpuBvh,
    DescriptorSetLeaseRef, Ray, RayHit, ShaderCompileConfig, ShaderStage, VulkanBuffer,
    VulkanComputePipeline, VulkanError, VulkanPipelineLayout, VulkanShaderModule, compile_glsl,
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
    /// Vulkan pipeline creation, command recording, or synchronization failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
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

    /// Records one query batch and makes the output hit buffer visible to host reads.
    ///
    /// The caller must upload all four input arrays, write all five storage-buffer
    /// descriptors, and record host-write to compute-read barriers before this call.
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
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[BufferBarrier {
                buffer: hit_buffer,
                source_access: vk::AccessFlags::SHADER_WRITE,
                destination_access: vk::AccessFlags::HOST_READ,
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
