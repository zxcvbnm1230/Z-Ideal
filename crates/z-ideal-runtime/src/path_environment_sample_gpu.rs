//! Vulkan compute pass for luminance-weighted lat-long environment sampling.
use crate::path_trace_execution::descriptor_matches_buffers;
use crate::{PathEnvironmentMap, PathTraceDispatchPlan, PathTraceDispatchStage};
use ash::vk;
use thiserror::Error;
use z_ideal_renderer::{
    BufferBarrier, CommandBufferRecording, CompiledShader, DescriptorSetLeaseRef,
    ShaderCompileConfig, ShaderStage, VulkanBuffer, VulkanComputePipeline, VulkanError,
    VulkanPipelineLayout, VulkanShaderModule, compile_glsl,
};

/// Compute shader that samples an environment direction, radiance, and solid-angle PDF.
pub const PATH_ENVIRONMENT_SAMPLE_COMPUTE_SHADER: &str =
    include_str!("../shaders/path_environment_sample.comp");
/// Compiles and reflects the environment importance-sampling shader.
pub fn compile_path_environment_sample_shader() -> Result<CompiledShader, VulkanError> {
    let mut config = ShaderCompileConfig::new(ShaderStage::Compute);
    config.source_name = "z-ideal/path_environment_sample.comp".to_owned();
    compile_glsl(PATH_ENVIRONMENT_SAMPLE_COMPUTE_SHADER, &config)
}

/// Push constants for one environment sampling dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PathEnvironmentSampleParameters {
    /// Number of output samples to generate.
    pub sample_count: u32,
    /// Equirectangular environment width in texels.
    pub environment_width: u32,
    /// Equirectangular environment height in texels.
    pub environment_height: u32,
    /// Reserved ABI field; must be zero.
    pub reserved: u32,
}

/// Environment CDF encoding or dispatch failed.
#[derive(Debug, Error)]
pub enum PathEnvironmentSampleError {
    #[error("environment CDF encoding allocation failed")]
    AllocationFailed,
    #[error("environment sample parameters are invalid")]
    InvalidParameters,
    #[error("environment sampling buffers have incompatible usage, size, or aliasing")]
    InvalidBuffer,
    /// Descriptor lease must retain exactly the buffers supplied to this stage.
    #[error("compute descriptor resources do not match the stage buffer arguments")]
    DescriptorResourceMismatch,
    #[error("path-tracing plan entry is not a compatible EnvironmentSample dispatch")]
    InvalidPlanDispatch,
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Encodes normalized cumulative weights as std430 vec2 high/low float pairs.
/// The split representation retains substantially more precision than a single f32.
pub fn encode_path_environment_sampling_cdf(
    environment: &PathEnvironmentMap,
) -> Result<Vec<u8>, PathEnvironmentSampleError> {
    let byte_count = environment
        .sampling_cdf()
        .len()
        .checked_mul(8)
        .ok_or(PathEnvironmentSampleError::AllocationFailed)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(byte_count)
        .map_err(|_| PathEnvironmentSampleError::AllocationFailed)?;
    let total = environment.total_sampling_weight();
    for &value in environment.sampling_cdf() {
        let normalized = (value / total) as f32;
        let residual = ((value / total) - f64::from(normalized)) as f32;
        bytes.extend_from_slice(&normalized.to_ne_bytes());
        bytes.extend_from_slice(&residual.to_ne_bytes());
    }
    Ok(bytes)
}

/// Encodes deterministic per-path random triplets as std430 vec4 records.
pub fn encode_path_environment_random_samples(
    samples: &[[f32; 3]],
) -> Result<Vec<u8>, PathEnvironmentSampleError> {
    let byte_count = samples
        .len()
        .checked_mul(16)
        .ok_or(PathEnvironmentSampleError::AllocationFailed)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(byte_count)
        .map_err(|_| PathEnvironmentSampleError::AllocationFailed)?;
    for sample in samples {
        for value in [sample[0], sample[1], sample[2], 0.0] {
            bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
    Ok(bytes)
}

/// Reusable Vulkan compute pipeline for environment importance sampling.
pub struct VulkanPathEnvironmentSampler<'pipeline, 'layouts, 'device> {
    layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
    pipeline: VulkanComputePipeline<'pipeline, 'layouts, 'device>,
}
impl<'pipeline, 'layouts, 'device> VulkanPathEnvironmentSampler<'pipeline, 'layouts, 'device> {
    /// Creates the compute pipeline for four storage-buffer bindings.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
        shader: &'pipeline VulkanShaderModule<'device>,
    ) -> Result<Self, PathEnvironmentSampleError> {
        Ok(Self {
            layout,
            pipeline: VulkanComputePipeline::new(layout, shader)?,
        })
    }
    /// Records this sampling stage from a validated path-tracing plan entry.
    ///
    /// The selected entry must match the sampling stage, preserve the current
    /// ray-buffer parity, and represent exactly `parameters.sample_count` paths.
    /// Buffer descriptors and resource ownership remain caller-managed.
    #[allow(clippy::too_many_arguments)]
    pub fn record_plan_dispatch<'recording, 'pool>(
        &'recording self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathEnvironmentSampleParameters,
        environment_pixels: &'recording VulkanBuffer<'device>,
        cdf: &'recording VulkanBuffer<'device>,
        random_samples: &'recording VulkanBuffer<'device>,
        output: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathEnvironmentSampleError> {
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(PathEnvironmentSampleError::InvalidPlanDispatch)?;
        if plan.path_count() != parameters.sample_count
            || dispatch.stage != PathTraceDispatchStage::EnvironmentSample
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer != dispatch.input_ray_buffer
        {
            return Err(PathEnvironmentSampleError::InvalidPlanDispatch);
        }
        self.record(
            descriptor_set,
            parameters,
            environment_pixels,
            cdf,
            random_samples,
            output,
            recording,
        )
    }

    /// Records sampling. Bindings are pixels, normalized high/low CDF, random vec4s, and output records.
    #[allow(clippy::too_many_arguments)]
    pub fn record<'recording, 'pool>(
        &'recording self,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathEnvironmentSampleParameters,
        environment_pixels: &'recording VulkanBuffer<'device>,
        cdf: &'recording VulkanBuffer<'device>,
        random_samples: &'recording VulkanBuffer<'device>,
        output: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathEnvironmentSampleError> {
        if !descriptor_matches_buffers(
            &descriptor_set,
            &[environment_pixels, cdf, random_samples, output],
        ) {
            return Err(PathEnvironmentSampleError::DescriptorResourceMismatch);
        }

        if parameters.sample_count == 0
            || parameters.environment_width == 0
            || parameters.environment_height == 0
            || parameters.environment_width > i32::MAX as u32
            || parameters.environment_height > i32::MAX as u32
            || parameters.reserved != 0
        {
            return Err(PathEnvironmentSampleError::InvalidParameters);
        }
        let pixels = u64::from(parameters.environment_width)
            .checked_mul(u64::from(parameters.environment_height))
            .ok_or(PathEnvironmentSampleError::InvalidParameters)?;
        if pixels > u64::from(u32::MAX) {
            return Err(PathEnvironmentSampleError::InvalidParameters);
        }
        let samples = u64::from(parameters.sample_count);
        let requirements = [
            (environment_pixels, pixels.checked_mul(16)),
            (cdf, pixels.checked_mul(8)),
            (random_samples, samples.checked_mul(16)),
            (output, samples.checked_mul(48)),
        ];
        if requirements.iter().any(|(buffer, size)| {
            size.is_none_or(|size| {
                !buffer
                    .usage()
                    .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
                    || buffer.size() < size
            })
        }) {
            return Err(PathEnvironmentSampleError::InvalidBuffer);
        }
        let handles = [
            environment_pixels.handle(),
            cdf.handle(),
            random_samples.handle(),
            output.handle(),
        ];
        for i in 0..handles.len() {
            if handles[i + 1..].contains(&handles[i]) {
                return Err(PathEnvironmentSampleError::InvalidBuffer);
            }
        }
        let mut push = Vec::with_capacity(16);
        for value in [
            parameters.sample_count,
            parameters.environment_width,
            parameters.environment_height,
            parameters.reserved,
        ] {
            push.extend_from_slice(&value.to_ne_bytes());
        }
        recording.pipeline_barrier(
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[
                BufferBarrier {
                    buffer: environment_pixels,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: cdf,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: random_samples,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: output,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
            ],
            &[],
        )?;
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
        recording.dispatch(parameters.sample_count.div_ceil(64), 1, 1)?;
        recording.pipeline_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[BufferBarrier {
                buffer: output,
                source_access: vk::AccessFlags::SHADER_WRITE,
                destination_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::HOST_READ,
                offset: 0,
                size: vk::WHOLE_SIZE,
            }],
            &[],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn cdf_encoding_preserves_normalized_high_low_values() {
        let map = PathEnvironmentMap::new(2, 1, vec![[1.0; 3], [3.0; 3]]).expect("map");
        let bytes = encode_path_environment_sampling_cdf(&map).expect("CDF");
        assert_eq!(bytes.len(), 16);
        let pairs: Vec<[f32; 2]> = bytes
            .as_chunks::<8>()
            .0
            .iter()
            .map(|v| {
                [
                    f32::from_ne_bytes(v[..4].try_into().expect("high")),
                    f32::from_ne_bytes(v[4..].try_into().expect("low")),
                ]
            })
            .collect();
        let decoded: Vec<f64> = pairs
            .iter()
            .map(|p| f64::from(p[0]) + f64::from(p[1]))
            .collect();
        assert!((decoded[0] - map.sampling_cdf()[0] / map.total_sampling_weight()).abs() < 1.0e-7);
        assert!((decoded[1] - 1.0).abs() < 1.0e-7);
    }
    #[test]
    fn black_environment_cdf_encodes_uniform_solid_angle_fallback() {
        let map = PathEnvironmentMap::new(8, 4, vec![[0.0; 3]; 32]).expect("black map");
        let bytes = encode_path_environment_sampling_cdf(&map).expect("CDF");
        let pairs = bytes.as_chunks::<8>().0;
        let decoded: Vec<f64> = pairs
            .iter()
            .map(|v| {
                f64::from(f32::from_ne_bytes(v[..4].try_into().expect("high")))
                    + f64::from(f32::from_ne_bytes(v[4..].try_into().expect("low")))
            })
            .collect();
        assert_eq!(decoded.len(), 32);
        assert!((decoded[31] - 1.0).abs() < 1.0e-7);
        assert!(decoded.windows(2).all(|pair| pair[1] >= pair[0]));
        assert!(decoded[0] > 0.0);
    }

    #[test]
    fn shader_has_four_storage_bindings_and_sixteen_byte_push_constants() {
        let shader = compile_path_environment_sample_shader().expect("compile shader");
        assert_eq!(shader.reflection().stage, ShaderStage::Compute);
        assert_eq!(shader.reflection().descriptors.len(), 4);
        for binding in 0..4 {
            assert!(shader.reflection().descriptors.iter().any(|d| d.set == 0
                && d.binding == binding
                && d.descriptor_type == vk::DescriptorType::STORAGE_BUFFER));
        }
        assert_eq!(shader.reflection().push_constant_size, Some(16));
        assert_eq!(std::mem::size_of::<PathEnvironmentSampleParameters>(), 16);
    }
}
