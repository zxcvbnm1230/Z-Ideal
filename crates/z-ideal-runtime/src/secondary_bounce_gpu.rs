//! Vulkan compute pass for sampling metallic-roughness secondary rays.
use ash::vk;
use thiserror::Error;
use z_ideal_renderer::{
    BufferBarrier, CommandBufferRecording, CompiledShader, DescriptorSetLeaseRef, Ray,
    ShaderCompileConfig, ShaderStage, VulkanBuffer, VulkanComputePipeline, VulkanError,
    VulkanPipelineLayout, VulkanShaderModule, compile_glsl,
};

use crate::{PathBsdfError, PathMaterial, PathTraceDispatchPlan, PathTraceDispatchStage};

/// Compute shader that samples one secondary path ray for each primary hit.
pub const SECONDARY_BOUNCE_COMPUTE_SHADER: &str = include_str!("../shaders/secondary_bounce.comp");

/// Compiles and reflects the secondary-bounce sampling shader.
pub fn compile_secondary_bounce_shader() -> Result<CompiledShader, VulkanError> {
    let mut config = ShaderCompileConfig::new(ShaderStage::Compute);
    config.source_name = "z-ideal/secondary_bounce.comp".to_owned();
    compile_glsl(SECONDARY_BOUNCE_COMPUTE_SHADER, &config)
}

/// One std430-compatible input record containing the BSDF lobe selection and 2D sample.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct GpuPathRandomSample {
    /// X selects the diffuse/GGX lobe; YZ sample that lobe; W is reserved.
    pub values: [f32; 4],
}

impl GpuPathRandomSample {
    /// Constructs a validated sample from three half-open unit-interval values.
    pub fn new(values: [f32; 3]) -> Result<Self, SecondaryBounceError> {
        if !values
            .into_iter()
            .all(|value| value.is_finite() && (0.0..1.0).contains(&value))
        {
            return Err(SecondaryBounceError::InvalidSample);
        }
        Ok(Self {
            values: [values[0], values[1], values[2], 0.0],
        })
    }
}

/// Output record. The first 32 bytes have the same layout as the engine GPU ray.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct GpuSecondaryRay {
    /// Generated secondary ray (origin/minimum and direction/maximum).
    pub ray: crate::GpuRay,
    /// Monte Carlo throughput multiplier; W is reserved.
    pub throughput: [f32; 4],
    /// X is one for a valid continuation and zero for a null/miss result.
    pub metadata: [u32; 4],
}

/// Decoded continuation ray and its Monte Carlo throughput multiplier.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct SecondaryBounceResult {
    /// Secondary world-space ray.
    pub ray: Ray,
    /// Linear RGB path-throughput multiplier.
    pub throughput: [f32; 3],
}

/// Push constants for the secondary-bounce sampling pass (16 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct SecondaryBounceParameters {
    /// Number of primary ray/hit/sample/output records.
    pub ray_count: u32,
    /// Number of original triangle/material records.
    pub triangle_count: u32,
    /// Maximum distance for generated secondary rays.
    pub max_distance: f32,
    /// Reserved ABI field; must be zero.
    pub reserved: u32,
}

/// Errors in secondary-bounce GPU sampling and readback.
#[derive(Debug, Error)]
pub enum SecondaryBounceError {
    /// Counts must describe a non-empty ray batch and a non-empty triangle array.
    #[error("secondary-bounce ray and triangle counts must be non-zero")]
    InvalidCounts,
    /// Input random values must be finite and in [0, 1).
    #[error("secondary-bounce random samples must be finite and in [0, 1)")]
    InvalidSample,
    /// Material values must satisfy the path material contract.
    #[error("secondary-bounce material values are invalid")]
    InvalidMaterial,
    /// Output must be a sufficiently large host-readable storage buffer.
    #[error("secondary-bounce output must be a sufficiently large readback storage buffer")]
    InvalidOutputBuffer,
    /// Readback must contain exactly one complete 64-byte output record.
    #[error("secondary-bounce readback record is invalid")]
    InvalidReadback,
    /// The selected plan entry is not a compatible secondary-bounce dispatch.
    #[error("path-tracing plan entry is not a compatible secondary-bounce dispatch")]
    InvalidPlanDispatch,
    /// Vulkan pipeline creation, command recording, or synchronization failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
    /// A GPU-produced ray did not satisfy the engine ray contract.
    #[error("GPU-produced secondary ray is invalid")]
    InvalidRay,
    /// CPU BSDF reference rejected a material or sample.
    #[error(transparent)]
    Bsdf(#[from] PathBsdfError),
}

/// Encodes per-triangle materials into the 32-byte shader std430 representation.
pub fn encode_path_materials(materials: &[PathMaterial]) -> Result<Vec<u8>, SecondaryBounceError> {
    let mut bytes = Vec::with_capacity(materials.len() * 32);
    for material in materials {
        if !material.base_color.into_iter().all(f32::is_finite)
            || material.base_color.into_iter().any(|value| value < 0.0)
            || !material.emissive.into_iter().all(f32::is_finite)
            || material.emissive.into_iter().any(|value| value < 0.0)
            || !material.metallic.is_finite()
            || !(0.0..=1.0).contains(&material.metallic)
            || !material.roughness.is_finite()
            || !(0.0..=1.0).contains(&material.roughness)
        {
            return Err(SecondaryBounceError::InvalidMaterial);
        }
        for value in [
            material.base_color[0],
            material.base_color[1],
            material.base_color[2],
            material.metallic,
            material.emissive[0],
            material.emissive[1],
            material.emissive[2],
            material.roughness,
        ] {
            bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
    Ok(bytes)
}

/// Encodes the three supplied random values per ray as 16-byte std430 records.
pub fn encode_path_random_samples(samples: &[[f32; 3]]) -> Result<Vec<u8>, SecondaryBounceError> {
    let mut bytes = Vec::with_capacity(samples.len() * 16);
    for sample in samples {
        let record = GpuPathRandomSample::new(*sample)?;
        for value in record.values {
            bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
    Ok(bytes)
}

/// Decodes one 64-byte continuation record. Null samples return Ok(None).
pub fn decode_secondary_bounce(
    bytes: &[u8],
) -> Result<Option<SecondaryBounceResult>, SecondaryBounceError> {
    if bytes.len() != 64 {
        return Err(SecondaryBounceError::InvalidReadback);
    }
    let read_f32 = |offset: usize| {
        f32::from_ne_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ])
    };
    let read_u32 = |offset: usize| {
        u32::from_ne_bytes([
            bytes[offset],
            bytes[offset + 1],
            bytes[offset + 2],
            bytes[offset + 3],
        ])
    };
    let valid = read_u32(48);
    if valid == 0 {
        return Ok(None);
    }
    if valid != 1
        || read_u32(52) != 0
        || read_u32(56) != 0
        || read_u32(60) != 0
        || read_f32(44) != 0.0
    {
        return Err(SecondaryBounceError::InvalidReadback);
    }
    let ray = Ray::new(
        [read_f32(0), read_f32(4), read_f32(8)],
        [read_f32(16), read_f32(20), read_f32(24)],
        read_f32(12),
        read_f32(28),
    )
    .map_err(|_| SecondaryBounceError::InvalidRay)?;
    let throughput = [read_f32(32), read_f32(36), read_f32(40)];
    if !throughput
        .into_iter()
        .all(|value| value.is_finite() && value >= 0.0)
    {
        return Err(SecondaryBounceError::InvalidReadback);
    }
    Ok(Some(SecondaryBounceResult { ray, throughput }))
}

/// Reusable Vulkan compute pipeline for generating secondary BSDF rays.
pub struct VulkanSecondaryBounceRenderer<'pipeline, 'layouts, 'device> {
    layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
    pipeline: VulkanComputePipeline<'pipeline, 'layouts, 'device>,
}

impl<'pipeline, 'layouts, 'device> VulkanSecondaryBounceRenderer<'pipeline, 'layouts, 'device> {
    /// Creates the compute pipeline for seven storage-buffer bindings.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
        shader: &'pipeline VulkanShaderModule<'device>,
    ) -> Result<Self, SecondaryBounceError> {
        Ok(Self {
            layout,
            pipeline: VulkanComputePipeline::new(layout, shader)?,
        })
    }

    /// Records secondary-ray sampling only when the selected plan entry matches this batch.
    ///
    /// The plan identifies the input ray parity; descriptor bindings remain caller-owned.
    #[allow(clippy::too_many_arguments)]
    pub fn record_plan_dispatch<'recording, 'pool>(
        &'recording self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: SecondaryBounceParameters,
        output: &'recording VulkanBuffer<'device>,
        previous_vertices: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), SecondaryBounceError> {
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(SecondaryBounceError::InvalidPlanDispatch)?;
        if plan.path_count() != parameters.ray_count
            || dispatch.stage != PathTraceDispatchStage::SecondaryBounce
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer != dispatch.input_ray_buffer
        {
            return Err(SecondaryBounceError::InvalidPlanDispatch);
        }
        self.record(
            descriptor_set,
            parameters,
            output,
            previous_vertices,
            recording,
        )
    }

    /// Records a plan-selected bounce using a typed descriptor lease and persistent queue.
    ///
    /// The lease's input ray buffer, scene inputs, random samples, and output
    /// continuation buffer are checked against the supplied resources before
    /// any command is recorded.
    #[allow(clippy::too_many_arguments)]
    pub fn record_plan_dispatch_with_resources<'recording, 'pool>(
        &'recording self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        descriptor_lease: &'recording crate::SecondaryBounceDescriptorLease<
            '_,
            '_,
            '_,
            '_,
            'device,
        >,
        parameters: SecondaryBounceParameters,
        resources: &'recording crate::VulkanPathQueueResources<'device>,
        triangles: &'recording VulkanBuffer<'device>,
        hits: &'recording VulkanBuffer<'device>,
        materials: &'recording VulkanBuffer<'device>,
        samples: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), SecondaryBounceError> {
        if !descriptor_lease.matches_resources(resources, triangles, hits, materials, samples)
            || descriptor_lease.input_slot()
                != plan
                    .dispatches()
                    .get(dispatch_index)
                    .map_or(u8::MAX, |dispatch| dispatch.input_ray_buffer)
        {
            return Err(SecondaryBounceError::InvalidPlanDispatch);
        }
        self.record_plan_dispatch(
            plan,
            dispatch_index,
            descriptor_lease.as_ref(),
            parameters,
            resources.secondary_rays(),
            resources.previous_vertices(),
            recording,
        )
    }

    /// Records one secondary-ray sampling batch and a compute-write to host-read barrier.
    ///
    /// Bindings are triangles, primary rays, primary hits, per-triangle materials,
    /// per-ray random samples, and output continuation records. The caller owns all
    /// input uploads, descriptor writes, host-write/compute-read dependencies, and
    /// submission completion. Continuation records are 64 bytes and previous-vertex records are 32 bytes.
    pub fn record<'recording, 'pool>(
        &'recording self,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: SecondaryBounceParameters,
        output: &'recording VulkanBuffer<'device>,
        previous_vertices: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), SecondaryBounceError> {
        if parameters.ray_count == 0
            || parameters.triangle_count == 0
            || !parameters.max_distance.is_finite()
            || parameters.max_distance <= 0.0
            || parameters.reserved != 0
        {
            return Err(SecondaryBounceError::InvalidCounts);
        }
        let required_ray_size = u64::from(parameters.ray_count) * 64;
        let required_vertex_size = u64::from(parameters.ray_count) * 32;
        if !output
            .usage()
            .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
            || output.size() < required_ray_size
            || !previous_vertices
                .usage()
                .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
            || previous_vertices.size() < required_vertex_size
            || output.handle() == previous_vertices.handle()
        {
            return Err(SecondaryBounceError::InvalidOutputBuffer);
        }
        let mut push = Vec::with_capacity(16);
        push.extend_from_slice(&parameters.ray_count.to_ne_bytes());
        push.extend_from_slice(&parameters.triangle_count.to_ne_bytes());
        push.extend_from_slice(&parameters.max_distance.to_ne_bytes());
        push.extend_from_slice(&parameters.reserved.to_ne_bytes());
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
            &push,
        )?;
        recording.dispatch(parameters.ray_count.div_ceil(64), 1, 1)?;
        recording.pipeline_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[
                BufferBarrier {
                    buffer: output,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::HOST_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: previous_vertices,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::HOST_READ | vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
            ],
            &[],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;

    #[test]
    fn secondary_bounce_shader_compiles_with_seven_storage_buffers() {
        let shader = compile_secondary_bounce_shader().expect("compile secondary-bounce shader");
        assert_eq!(shader.reflection().stage, ShaderStage::Compute);
        assert_eq!(shader.reflection().descriptors.len(), 7);
        for binding in 0..7 {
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
    fn secondary_bounce_records_match_std430_layout() {
        assert_eq!(std::mem::size_of::<GpuPathRandomSample>(), 16);
        assert_eq!(std::mem::align_of::<GpuPathRandomSample>(), 16);
        assert_eq!(std::mem::size_of::<GpuSecondaryRay>(), 64);
        assert_eq!(std::mem::align_of::<GpuSecondaryRay>(), 16);
        assert_eq!(std::mem::offset_of!(GpuSecondaryRay, throughput), 32);
        assert_eq!(std::mem::offset_of!(GpuSecondaryRay, metadata), 48);
        assert_eq!(std::mem::size_of::<SecondaryBounceParameters>(), 16);
    }

    #[test]
    fn material_and_random_sample_encoders_validate_and_match_shader_stride() {
        let material = PathMaterial {
            base_color: [0.8, 0.4, 0.2],
            metallic: 0.25,
            roughness: 0.6,
            emissive: [0.1, 0.2, 0.3],
        };
        assert_eq!(
            encode_path_materials(&[material])
                .expect("encode material")
                .len(),
            32
        );
        assert_eq!(
            encode_path_random_samples(&[[0.25, 0.5, 0.75]])
                .expect("encode sample")
                .len(),
            16
        );
        assert!(matches!(
            encode_path_random_samples(&[[1.0, 0.5, 0.5]]),
            Err(SecondaryBounceError::InvalidSample)
        ));
        let invalid = PathMaterial {
            roughness: f32::NAN,
            ..material
        };
        assert!(matches!(
            encode_path_materials(&[invalid]),
            Err(SecondaryBounceError::InvalidMaterial)
        ));
    }

    #[test]
    fn secondary_bounce_decoder_rejects_malformed_data_and_decodes_valid_ray() {
        assert!(matches!(
            decode_secondary_bounce(&[0; 63]),
            Err(SecondaryBounceError::InvalidReadback)
        ));
        let mut bytes = [0_u8; 64];
        for (offset, value) in [
            (0, 1.0_f32),
            (4, 2.0),
            (8, 3.0),
            (12, 0.001),
            (16, 0.0),
            (20, 0.0),
            (24, 1.0),
            (28, 100.0),
            (32, 0.5),
            (36, 0.25),
            (40, 0.125),
        ] {
            bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
        }
        bytes[48..52].copy_from_slice(&1_u32.to_ne_bytes());
        let result = decode_secondary_bounce(&bytes)
            .expect("decode continuation")
            .expect("continuation present");
        assert_eq!(result.ray.origin(), [1.0, 2.0, 3.0]);
        assert_eq!(result.throughput, [0.5, 0.25, 0.125]);
        assert_eq!(
            decode_secondary_bounce(&[0; 64]).expect("decode null"),
            None
        );
    }
}
