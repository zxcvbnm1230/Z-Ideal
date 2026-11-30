//! Vulkan compute pass that evaluates an HDR lat-long environment for missed paths.
use crate::path_trace_execution::descriptor_matches_buffers;
use ash::vk;
use thiserror::Error;
use z_ideal_renderer::{
    BufferBarrier, CommandBufferRecording, CompiledShader, DescriptorSetLeaseRef,
    ShaderCompileConfig, ShaderStage, VulkanBuffer, VulkanComputePipeline, VulkanError,
    VulkanPipelineLayout, VulkanShaderModule, compile_glsl,
};

use crate::{PathEnvironmentMap, PathTraceDispatchPlan, PathTraceDispatchStage};

/// Compute shader that adds environment radiance to missed ray records.
pub const PATH_ENVIRONMENT_MISS_COMPUTE_SHADER: &str =
    include_str!("../shaders/path_environment_miss.comp");

/// Compiles and reflects the environment-miss shader.
pub fn compile_path_environment_miss_shader() -> Result<CompiledShader, VulkanError> {
    let mut config = ShaderCompileConfig::new(ShaderStage::Compute);
    config.source_name = "z-ideal/path_environment_miss.comp".to_owned();
    compile_glsl(PATH_ENVIRONMENT_MISS_COMPUTE_SHADER, &config)
}

/// Push constants for one environment evaluation dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PathEnvironmentMissParameters {
    /// Number of fixed-index path slots.
    pub ray_count: u32,
    /// Equirectangular environment width in texels.
    pub environment_width: u32,
    /// Equirectangular environment height in texels.
    pub environment_height: u32,
    /// Reserved ABI field; must be zero.
    pub reserved: u32,
}

/// Errors returned by environment encoding and GPU evaluation.
#[derive(Debug, Error)]
pub enum PathEnvironmentMissError {
    /// Environment storage could not be allocated.
    #[error("environment pixel encoding allocation failed")]
    AllocationFailed,
    /// Dispatch dimensions or reserved fields are invalid.
    #[error("environment miss parameters are invalid")]
    InvalidParameters,
    /// Buffers do not meet the storage, capacity, or non-aliasing contract.
    #[error("environment miss buffers have incompatible usage, size, or aliasing")]
    InvalidBuffer,
    /// Descriptor lease must retain exactly the buffers supplied to this stage.
    #[error("compute descriptor resources do not match the stage buffer arguments")]
    DescriptorResourceMismatch,
    /// The selected plan entry is not a compatible environment-miss dispatch.
    #[error("path-tracing plan entry is not a compatible EnvironmentMiss dispatch")]
    InvalidPlanDispatch,
    /// Vulkan pipeline creation or command recording failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Encodes validated linear RGB environment pixels as 16-byte std430 vec4 records.
pub fn encode_path_environment_pixels(
    environment: &PathEnvironmentMap,
) -> Result<Vec<u8>, PathEnvironmentMissError> {
    let byte_count = environment
        .pixels()
        .len()
        .checked_mul(16)
        .ok_or(PathEnvironmentMissError::AllocationFailed)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(byte_count)
        .map_err(|_| PathEnvironmentMissError::AllocationFailed)?;
    for pixel in environment.pixels() {
        for value in [pixel[0], pixel[1], pixel[2], 0.0] {
            bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
    Ok(bytes)
}

/// Reusable Vulkan compute pipeline for evaluating environment radiance on misses.
pub struct VulkanPathEnvironmentMiss<'pipeline, 'layouts, 'device> {
    layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
    pipeline: VulkanComputePipeline<'pipeline, 'layouts, 'device>,
}

impl<'pipeline, 'layouts, 'device> VulkanPathEnvironmentMiss<'pipeline, 'layouts, 'device> {
    /// Creates the compute pipeline for four storage-buffer bindings.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
        shader: &'pipeline VulkanShaderModule<'device>,
    ) -> Result<Self, PathEnvironmentMissError> {
        Ok(Self {
            layout,
            pipeline: VulkanComputePipeline::new(layout, shader)?,
        })
    }

    /// Records this stage from a validated path-tracing plan entry.
    ///
    /// The selected entry must match `EnvironmentMiss`, preserve ray-buffer
    /// parity, and represent exactly `parameters.ray_count` paths. Descriptor
    /// bindings and physical resource selection remain caller-managed.
    #[allow(clippy::too_many_arguments)]
    pub fn record_plan_dispatch<'recording, 'pool>(
        &'recording self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathEnvironmentMissParameters,
        rays: &'recording VulkanBuffer<'device>,
        hits: &'recording VulkanBuffer<'device>,
        environment_pixels: &'recording VulkanBuffer<'device>,
        bounce_radiance: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathEnvironmentMissError> {
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(PathEnvironmentMissError::InvalidPlanDispatch)?;
        if plan.path_count() != parameters.ray_count
            || dispatch.stage != PathTraceDispatchStage::EnvironmentMiss
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer != dispatch.input_ray_buffer
        {
            return Err(PathEnvironmentMissError::InvalidPlanDispatch);
        }
        self.record(
            descriptor_set,
            parameters,
            rays,
            hits,
            environment_pixels,
            bounce_radiance,
            recording,
        )
    }

    #[allow(clippy::too_many_arguments)]
    /// Records environment evaluation for misses while preserving hit radiance.
    ///
    /// The explicit buffers mirror the four fixed descriptor bindings. Bindings are
    /// rays (32-byte records), hits (32-byte records), environment
    /// pixels (16-byte RGB records), and read/write bounce radiance (16-byte records).
    /// Inactive zero-direction slots are preserved. The environment map uses the
    /// same Y-up lat-long convention and bilinear wrap/clamp filtering as the CPU map.
    pub fn record<'recording, 'pool>(
        &'recording self,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathEnvironmentMissParameters,
        rays: &'recording VulkanBuffer<'device>,
        hits: &'recording VulkanBuffer<'device>,
        environment_pixels: &'recording VulkanBuffer<'device>,
        bounce_radiance: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathEnvironmentMissError> {
        if !descriptor_matches_buffers(
            &descriptor_set,
            &[rays, hits, environment_pixels, bounce_radiance],
        ) {
            return Err(PathEnvironmentMissError::DescriptorResourceMismatch);
        }

        if parameters.ray_count == 0
            || parameters.environment_width == 0
            || parameters.environment_height == 0
            || parameters.environment_width > i32::MAX as u32
            || parameters.environment_height > i32::MAX as u32
            || parameters.reserved != 0
        {
            return Err(PathEnvironmentMissError::InvalidParameters);
        }
        let pixel_count = u64::from(parameters.environment_width)
            .checked_mul(u64::from(parameters.environment_height))
            .ok_or(PathEnvironmentMissError::InvalidParameters)?;
        let count = u64::from(parameters.ray_count);
        let required = [
            (rays, count.checked_mul(32)),
            (hits, count.checked_mul(32)),
            (environment_pixels, pixel_count.checked_mul(16)),
            (bounce_radiance, count.checked_mul(16)),
        ];
        if required.iter().any(|(buffer, size)| {
            size.is_none_or(|size| {
                !buffer
                    .usage()
                    .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
                    || buffer.size() < size
            })
        }) {
            return Err(PathEnvironmentMissError::InvalidBuffer);
        }
        let handles = [
            rays.handle(),
            hits.handle(),
            environment_pixels.handle(),
            bounce_radiance.handle(),
        ];
        for index in 0..handles.len() {
            if handles[index + 1..].contains(&handles[index]) {
                return Err(PathEnvironmentMissError::InvalidBuffer);
            }
        }

        let mut push = Vec::with_capacity(16);
        for value in [
            parameters.ray_count,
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
                    buffer: rays,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: hits,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: environment_pixels,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: bounce_radiance,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE,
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
        recording.dispatch(parameters.ray_count.div_ceil(64), 1, 1)?;
        recording.pipeline_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[BufferBarrier {
                buffer: bounce_radiance,
                source_access: vk::AccessFlags::SHADER_WRITE,
                destination_access: vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::HOST_READ,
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
    fn environment_pixel_encoding_matches_vec4_std430_layout() {
        let environment = PathEnvironmentMap::new(2, 1, vec![[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]])
            .expect("valid environment");
        let bytes = encode_path_environment_pixels(&environment).expect("encode pixels");
        assert_eq!(bytes.len(), 32);
        let decoded: Vec<f32> = bytes
            .as_chunks::<4>()
            .0
            .iter()
            .map(|chunk| f32::from_ne_bytes(*chunk))
            .collect();
        assert_eq!(decoded, [1.0, 2.0, 3.0, 0.0, 4.0, 5.0, 6.0, 0.0]);
    }

    #[test]
    fn environment_miss_shader_has_four_storage_bindings_and_sixteen_byte_push_constants() {
        let shader =
            compile_path_environment_miss_shader().expect("compile environment miss shader");
        assert_eq!(shader.reflection().stage, ShaderStage::Compute);
        assert_eq!(shader.reflection().descriptors.len(), 4);
        for binding in 0..4 {
            assert!(shader.reflection().descriptors.iter().any(|descriptor| {
                descriptor.set == 0
                    && descriptor.binding == binding
                    && descriptor.descriptor_type == vk::DescriptorType::STORAGE_BUFFER
            }));
        }
        assert_eq!(shader.reflection().push_constant_size, Some(16));
        assert_eq!(std::mem::size_of::<PathEnvironmentMissParameters>(), 16);
    }
}
