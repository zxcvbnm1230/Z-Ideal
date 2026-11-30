//! Vulkan compute pass for bounded, progressive linear-radiance accumulation.
use crate::path_trace_execution::descriptor_matches_buffers;
use crate::{PathTraceDispatchPlan, PathTraceDispatchStage};
use ash::vk;
use thiserror::Error;
use z_ideal_renderer::{
    BufferBarrier, BufferMemoryLocation, CommandBufferRecording, CompiledShader,
    DescriptorSetLeaseRef, ShaderCompileConfig, ShaderStage, VulkanBuffer, VulkanComputePipeline,
    VulkanError, VulkanPipelineLayout, VulkanShaderModule, compile_glsl,
};

/// Compute shader that accumulates one linear HDR sample per pixel.
pub const PROGRESSIVE_RADIANCE_COMPUTE_SHADER: &str =
    include_str!("../shaders/progressive_radiance.comp");

/// Compiles and reflects the progressive-radiance accumulation shader.
pub fn compile_progressive_radiance_shader() -> Result<CompiledShader, VulkanError> {
    let mut config = ShaderCompileConfig::new(ShaderStage::Compute);
    config.source_name = "z-ideal/progressive_radiance.comp".to_owned();
    compile_glsl(PROGRESSIVE_RADIANCE_COMPUTE_SHADER, &config)
}

/// Persistent per-pixel accumulation state (32-byte std430 record).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct GpuRadianceAccumulation {
    /// Sum of linear RGB radiance samples; W is reserved and must be zero.
    pub radiance_sum: [f32; 4],
    /// X is sample count, Y is error flags, Z/W are reserved and must be zero.
    pub metadata: [u32; 4],
}

/// Push constants for the accumulation pass (16 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C)]
pub struct ProgressiveRadianceParameters {
    /// Number of pixels in the input, state, and output buffers.
    pub pixel_count: u32,
    /// One resets previous state before adding this dispatch's sample.
    pub reset_accumulation: u32,
    /// Reserved ABI fields; must be zero.
    pub reserved: [u32; 2],
}

/// Errors in progressive radiance encoding, dispatch, and readback.
#[derive(Debug, Error)]
pub enum ProgressiveRadianceError {
    /// A dispatch must contain at least one pixel and valid reset/reserved fields.
    #[error("progressive radiance dispatch parameters are invalid")]
    InvalidParameters,
    /// Input sample values must be finite and non-negative.
    #[error("radiance samples must contain finite non-negative RGB values")]
    InvalidSample,
    /// Input/output buffers must have the expected usage, memory and capacity.
    #[error("progressive radiance buffers have incompatible usage, memory, or size")]
    InvalidBuffer,
    /// Descriptor lease must retain exactly the buffers supplied to this stage.
    #[error("compute descriptor resources do not match the stage buffer arguments")]
    DescriptorResourceMismatch,
    /// Readback does not match the documented ABI or contains an invalid result.
    #[error("progressive radiance readback is malformed or reports an accumulation error")]
    InvalidReadback,
    /// The selected plan entry is not a compatible accumulation dispatch.
    #[error("path-tracing plan entry is not a compatible progressive-accumulation dispatch")]
    InvalidPlanDispatch,
    /// Vulkan pipeline creation, command recording, or synchronization failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Encodes RGB samples as 16-byte std430 vec4 records.
pub fn encode_radiance_samples(samples: &[[f32; 3]]) -> Result<Vec<u8>, ProgressiveRadianceError> {
    if samples.is_empty()
        || samples
            .iter()
            .flatten()
            .any(|value| !value.is_finite() || *value < 0.0)
    {
        return Err(ProgressiveRadianceError::InvalidSample);
    }
    let mut bytes = Vec::with_capacity(samples.len() * 16);
    for sample in samples {
        for value in [sample[0], sample[1], sample[2], 1.0] {
            bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
    Ok(bytes)
}

/// Decodes one 32-byte accumulation record and rejects shader-reported errors.
pub fn decode_radiance_accumulation(
    bytes: &[u8],
) -> Result<GpuRadianceAccumulation, ProgressiveRadianceError> {
    if bytes.len() != 32 {
        return Err(ProgressiveRadianceError::InvalidReadback);
    }
    let read_f32 = |offset: usize| {
        f32::from_ne_bytes(
            bytes[offset..offset + 4]
                .try_into()
                .expect("fixed record range"),
        )
    };
    let read_u32 = |offset: usize| {
        u32::from_ne_bytes(
            bytes[offset..offset + 4]
                .try_into()
                .expect("fixed record range"),
        )
    };
    let record = GpuRadianceAccumulation {
        radiance_sum: [read_f32(0), read_f32(4), read_f32(8), read_f32(12)],
        metadata: [read_u32(16), read_u32(20), read_u32(24), read_u32(28)],
    };
    if record.metadata[1..] != [0, 0, 0]
        || record.radiance_sum[3] != 0.0
        || !record.radiance_sum[..3]
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
        || (record.metadata[0] == 0 && record.radiance_sum[..3] != [0.0; 3])
    {
        return Err(ProgressiveRadianceError::InvalidReadback);
    }
    Ok(record)
}

/// Decodes one 16-byte resolved linear RGB record.
pub fn decode_resolved_radiance(bytes: &[u8]) -> Result<[f32; 3], ProgressiveRadianceError> {
    if bytes.len() != 16 {
        return Err(ProgressiveRadianceError::InvalidReadback);
    }
    let mut values = [0.0; 4];
    for (index, value) in values.iter_mut().enumerate() {
        let offset = index * 4;
        *value = f32::from_ne_bytes(
            bytes[offset..offset + 4]
                .try_into()
                .expect("fixed record range"),
        );
    }
    if values[3] != 1.0
        || !values[..3]
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
    {
        return Err(ProgressiveRadianceError::InvalidReadback);
    }
    Ok([values[0], values[1], values[2]])
}

/// Reusable Vulkan compute pipeline for progressive radiance accumulation.
pub struct VulkanProgressiveRadianceAccumulator<'pipeline, 'layouts, 'device> {
    layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
    pipeline: VulkanComputePipeline<'pipeline, 'layouts, 'device>,
}

impl<'pipeline, 'layouts, 'device>
    VulkanProgressiveRadianceAccumulator<'pipeline, 'layouts, 'device>
{
    /// Creates the pipeline for three storage-buffer bindings.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
        shader: &'pipeline VulkanShaderModule<'device>,
    ) -> Result<Self, ProgressiveRadianceError> {
        Ok(Self {
            layout,
            pipeline: VulkanComputePipeline::new(layout, shader)?,
        })
    }

    /// Records accumulation only when the selected plan entry is its terminal stage.
    ///
    /// The plan validates the fixed path/pixel count and unchanged ray parity.
    /// Descriptor bindings and the radiance buffer represented by that parity
    /// remain caller-owned and must match the plan.
    #[allow(clippy::too_many_arguments)]
    pub fn record_plan_dispatch<'recording, 'pool>(
        &'recording self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: ProgressiveRadianceParameters,
        samples: &'recording VulkanBuffer<'device>,
        accumulation: &'recording VulkanBuffer<'device>,
        resolved: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), ProgressiveRadianceError> {
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(ProgressiveRadianceError::InvalidPlanDispatch)?;
        if plan.path_count() != parameters.pixel_count
            || dispatch.stage != PathTraceDispatchStage::ProgressiveRadianceAccumulation
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer != dispatch.input_ray_buffer
        {
            return Err(ProgressiveRadianceError::InvalidPlanDispatch);
        }
        self.record(
            descriptor_set,
            parameters,
            samples,
            accumulation,
            resolved,
            recording,
        )
    }

    /// Records accumulation and compute-write to host-read dependencies.
    ///
    /// Bindings are per-pixel samples, persistent accumulation state, and resolved
    /// average radiance. The caller owns input uploads and descriptors. The
    /// accumulation buffer must be initialized to zero before its first use.
    /// Before reusing state across dispatches, the caller must insert a
    /// compute-write to compute-read/write dependency for that buffer.
    pub fn record<'recording, 'pool>(
        &'recording self,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: ProgressiveRadianceParameters,
        samples: &'recording VulkanBuffer<'device>,
        accumulation: &'recording VulkanBuffer<'device>,
        resolved: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), ProgressiveRadianceError> {
        if !descriptor_matches_buffers(&descriptor_set, &[samples, accumulation, resolved]) {
            return Err(ProgressiveRadianceError::DescriptorResourceMismatch);
        }

        if parameters.pixel_count == 0
            || parameters.reset_accumulation > 1
            || parameters.reserved != [0; 2]
        {
            return Err(ProgressiveRadianceError::InvalidParameters);
        }
        let pixels = u64::from(parameters.pixel_count);
        let valid_storage = |buffer: &VulkanBuffer<'device>| {
            buffer
                .usage()
                .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
        };
        if !valid_storage(accumulation)
            || !valid_storage(resolved)
            || accumulation.memory_location() != BufferMemoryLocation::Readback
            || resolved.memory_location() != BufferMemoryLocation::Readback
            || accumulation.size() < pixels * 32
            || resolved.size() < pixels * 16
        {
            return Err(ProgressiveRadianceError::InvalidBuffer);
        }
        let mut push = Vec::with_capacity(16);
        for value in [
            parameters.pixel_count,
            parameters.reset_accumulation,
            parameters.reserved[0],
            parameters.reserved[1],
        ] {
            push.extend_from_slice(&value.to_ne_bytes());
        }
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
        recording.dispatch(parameters.pixel_count.div_ceil(64), 1, 1)?;
        recording.pipeline_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[
                BufferBarrier {
                    buffer: accumulation,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::HOST_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: resolved,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::HOST_READ,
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

    #[test]
    fn accumulation_shader_compiles_with_three_storage_buffers() {
        let shader = compile_progressive_radiance_shader().expect("compile accumulation shader");
        assert_eq!(shader.reflection().stage, ShaderStage::Compute);
        assert_eq!(shader.reflection().descriptors.len(), 3);
        for binding in 0..3 {
            assert!(shader.reflection().descriptors.iter().any(|descriptor| {
                descriptor.set == 0
                    && descriptor.binding == binding
                    && descriptor.descriptor_type == vk::DescriptorType::STORAGE_BUFFER
                    && descriptor.stage.contains(vk::ShaderStageFlags::COMPUTE)
            }));
        }
        assert_eq!(shader.reflection().push_constant_size, Some(16));
    }

    #[test]
    fn accumulation_records_match_std430_and_push_constant_layouts() {
        assert_eq!(std::mem::size_of::<GpuRadianceAccumulation>(), 32);
        assert_eq!(std::mem::align_of::<GpuRadianceAccumulation>(), 16);
        assert_eq!(std::mem::offset_of!(GpuRadianceAccumulation, metadata), 16);
        assert_eq!(std::mem::size_of::<ProgressiveRadianceParameters>(), 16);
    }

    #[test]
    fn sample_encoder_rejects_empty_negative_and_non_finite_values() {
        assert!(matches!(
            encode_radiance_samples(&[]),
            Err(ProgressiveRadianceError::InvalidSample)
        ));
        assert!(matches!(
            encode_radiance_samples(&[[-1.0, 0.0, 0.0]]),
            Err(ProgressiveRadianceError::InvalidSample)
        ));
        assert!(matches!(
            encode_radiance_samples(&[[f32::INFINITY, 0.0, 0.0]]),
            Err(ProgressiveRadianceError::InvalidSample)
        ));
        assert_eq!(
            encode_radiance_samples(&[[1.0, 2.0, 3.0]])
                .expect("encode")
                .len(),
            16
        );
    }

    #[test]
    fn accumulation_and_resolved_decoders_validate_records() {
        assert!(matches!(
            decode_radiance_accumulation(&[0; 31]),
            Err(ProgressiveRadianceError::InvalidReadback)
        ));
        let mut state = [0_u8; 32];
        state[0..4].copy_from_slice(&2.0_f32.to_ne_bytes());
        state[4..8].copy_from_slice(&4.0_f32.to_ne_bytes());
        state[8..12].copy_from_slice(&6.0_f32.to_ne_bytes());
        state[16..20].copy_from_slice(&2_u32.to_ne_bytes());
        let decoded = decode_radiance_accumulation(&state).expect("decode state");
        assert_eq!(decoded.radiance_sum, [2.0, 4.0, 6.0, 0.0]);
        assert_eq!(decoded.metadata[0], 2);

        let mut resolved = [0_u8; 16];
        for (index, value) in [1.0_f32, 2.0, 3.0, 1.0].into_iter().enumerate() {
            resolved[index * 4..index * 4 + 4].copy_from_slice(&value.to_ne_bytes());
        }
        assert_eq!(
            decode_resolved_radiance(&resolved).expect("decode resolved"),
            [1.0, 2.0, 3.0]
        );
        resolved[12..16].copy_from_slice(&(-1.0_f32).to_ne_bytes());
        assert!(matches!(
            decode_resolved_radiance(&resolved),
            Err(ProgressiveRadianceError::InvalidReadback)
        ));

        state[20..24].copy_from_slice(&1_u32.to_ne_bytes());
        assert!(matches!(
            decode_radiance_accumulation(&state),
            Err(ProgressiveRadianceError::InvalidReadback)
        ));
    }
}
