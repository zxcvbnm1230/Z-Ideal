//! Complementary balance-heuristic weighting for BSDF-sampled environment misses.
use crate::path_trace_execution::descriptor_matches_buffers;
use crate::{PathTraceDispatchPlan, PathTraceDispatchStage};
use ash::vk;
use thiserror::Error;
use z_ideal_renderer::{
    BufferBarrier, CommandBufferRecording, CompiledShader, DescriptorSetLeaseRef,
    ShaderCompileConfig, ShaderStage, VulkanBuffer, VulkanComputePipeline, VulkanError,
    VulkanPipelineLayout, VulkanShaderModule, compile_glsl,
};

/// Compute shader applying the BSDF-proposal balance weight to environment misses.
pub const PATH_ENVIRONMENT_MISS_MIS_COMPUTE_SHADER: &str =
    include_str!("../shaders/path_environment_miss_mis.comp");
/// Compiles and reflects the complementary environment-miss MIS shader.
pub fn compile_path_environment_miss_mis_shader() -> Result<CompiledShader, VulkanError> {
    let mut config = ShaderCompileConfig::new(ShaderStage::Compute);
    config.source_name = "z-ideal/path_environment_miss_mis.comp".to_owned();
    compile_glsl(PATH_ENVIRONMENT_MISS_MIS_COMPUTE_SHADER, &config)
}

/// Returns the balance-heuristic weight for a BSDF-sampled environment escape.
pub fn path_environment_miss_mis_weight(
    bsdf_pdf: f32,
    environment_pdf: f32,
) -> Result<f32, PathEnvironmentMissMisError> {
    if !bsdf_pdf.is_finite()
        || bsdf_pdf < 0.0
        || !environment_pdf.is_finite()
        || environment_pdf < 0.0
    {
        return Err(PathEnvironmentMissMisError::InvalidPdf);
    }
    let denominator = bsdf_pdf + environment_pdf;
    if !denominator.is_finite() {
        return Err(PathEnvironmentMissMisError::InvalidPdf);
    }
    if denominator <= 0.0 {
        return Ok(0.0);
    }
    Ok(bsdf_pdf / denominator)
}

/// Errors from encoding, parameters, buffers, or Vulkan recording.
#[derive(Debug, Error)]
pub enum PathEnvironmentMissMisError {
    #[error("environment miss MIS PDF values are invalid")]
    InvalidPdf,
    #[error("environment miss MIS encoding allocation failed")]
    AllocationFailed,
    #[error("environment miss MIS dispatch parameters are invalid")]
    InvalidParameters,
    #[error("environment miss MIS buffers have incompatible usage, size, or aliasing")]
    InvalidBuffer,
    /// Descriptor lease must retain exactly the buffers supplied to this stage.
    #[error("compute descriptor resources do not match the stage buffer arguments")]
    DescriptorResourceMismatch,
    #[error("path-tracing plan entry is not a compatible EnvironmentMissMis dispatch")]
    InvalidPlanDispatch,
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}
/// Four-u32 push constants for one miss-MIS dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PathEnvironmentMissMisParameters {
    /// Number of active path records.
    pub ray_count: u32,
    /// Width of the uploaded lat-long environment CDF.
    pub environment_width: u32,
    /// Height of the uploaded lat-long environment CDF.
    pub environment_height: u32,
    /// Reserved ABI field; must be zero.
    pub reserved: u32,
}
/// Vulkan compute pipeline for complementary environment miss MIS weighting.
pub struct VulkanPathEnvironmentMissMis<'pipeline, 'layouts, 'device> {
    layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
    pipeline: VulkanComputePipeline<'pipeline, 'layouts, 'device>,
}
impl<'pipeline, 'layouts, 'device> VulkanPathEnvironmentMissMis<'pipeline, 'layouts, 'device> {
    /// Creates the five-storage-buffer compute pipeline.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
        shader: &'pipeline VulkanShaderModule<'device>,
    ) -> Result<Self, PathEnvironmentMissMisError> {
        Ok(Self {
            layout,
            pipeline: VulkanComputePipeline::new(layout, shader)?,
        })
    }
    /// Records this MIS stage from a validated path-tracing plan entry.
    ///
    /// The selected entry must match `EnvironmentMissMis`, preserve ray-buffer parity,
    /// and represent exactly `parameters.ray_count` paths. Descriptors and
    /// resource selection remain caller-managed.
    #[allow(clippy::too_many_arguments)]
    pub fn record_plan_dispatch<'recording, 'pool>(
        &'recording self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathEnvironmentMissMisParameters,
        rays: &'recording VulkanBuffer<'device>,
        hits: &'recording VulkanBuffer<'device>,
        previous_vertices: &'recording VulkanBuffer<'device>,
        bounce_radiance: &'recording VulkanBuffer<'device>,
        environment_cdf: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathEnvironmentMissMisError> {
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(PathEnvironmentMissMisError::InvalidPlanDispatch)?;
        if plan.path_count() != parameters.ray_count
            || dispatch.stage != PathTraceDispatchStage::EnvironmentMissMis
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer != dispatch.input_ray_buffer
        {
            return Err(PathEnvironmentMissMisError::InvalidPlanDispatch);
        }
        self.record(
            descriptor_set,
            parameters,
            rays,
            hits,
            previous_vertices,
            bounce_radiance,
            environment_cdf,
            recording,
        )
    }

    /// Applies `p_bsdf / (p_bsdf + p_env)` to radiance for active miss records only.
    ///
    /// The explicit buffers mirror the five fixed storage-buffer descriptor bindings.
    #[allow(clippy::too_many_arguments)]
    pub fn record<'recording, 'pool>(
        &'recording self,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathEnvironmentMissMisParameters,
        rays: &'recording VulkanBuffer<'device>,
        hits: &'recording VulkanBuffer<'device>,
        previous_vertices: &'recording VulkanBuffer<'device>,
        bounce_radiance: &'recording VulkanBuffer<'device>,
        environment_cdf: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathEnvironmentMissMisError> {
        if !descriptor_matches_buffers(
            &descriptor_set,
            &[
                rays,
                hits,
                previous_vertices,
                bounce_radiance,
                environment_cdf,
            ],
        ) {
            return Err(PathEnvironmentMissMisError::DescriptorResourceMismatch);
        }

        if parameters.ray_count == 0
            || parameters.reserved != 0
            || parameters.environment_width == 0
            || parameters.environment_height == 0
        {
            return Err(PathEnvironmentMissMisError::InvalidParameters);
        }
        let count = u64::from(parameters.ray_count);
        let required = [
            (rays, count.checked_mul(32)),
            (hits, count.checked_mul(32)),
            (previous_vertices, count.checked_mul(32)),
            (bounce_radiance, count.checked_mul(16)),
            (
                environment_cdf,
                u64::from(parameters.environment_width)
                    .checked_mul(u64::from(parameters.environment_height))
                    .and_then(|n| n.checked_mul(8)),
            ),
        ];
        if required.iter().any(|(b, n)| {
            n.is_none_or(|n| {
                !b.usage().contains(vk::BufferUsageFlags::STORAGE_BUFFER) || b.size() < n
            })
        }) {
            return Err(PathEnvironmentMissMisError::InvalidBuffer);
        }
        let handles = [
            rays.handle(),
            hits.handle(),
            previous_vertices.handle(),
            bounce_radiance.handle(),
            environment_cdf.handle(),
        ];
        for i in 0..handles.len() {
            if handles[i + 1..].contains(&handles[i]) {
                return Err(PathEnvironmentMissMisError::InvalidBuffer);
            }
        }
        let mut push = Vec::with_capacity(16);
        for v in [
            parameters.ray_count,
            parameters.environment_width,
            parameters.environment_height,
            parameters.reserved,
        ] {
            push.extend_from_slice(&v.to_ne_bytes());
        }
        recording.pipeline_barrier(
            vk::PipelineStageFlags::HOST
                | vk::PipelineStageFlags::TRANSFER
                | vk::PipelineStageFlags::COMPUTE_SHADER,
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
                    buffer: previous_vertices,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: environment_cdf,
                    source_access: vk::AccessFlags::HOST_WRITE
                        | vk::AccessFlags::TRANSFER_WRITE
                        | vk::AccessFlags::SHADER_WRITE,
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
    fn balance_weight_matches_complementary_heuristic() {
        assert!((path_environment_miss_mis_weight(0.3, 0.2).expect("weight") - 0.6).abs() < 1e-6);
        assert_eq!(
            path_environment_miss_mis_weight(0.0, 0.2).expect("zero BSDF PDF"),
            0.0
        );
        assert_eq!(
            path_environment_miss_mis_weight(0.2, 0.0).expect("zero environment PDF"),
            1.0
        );
        assert_eq!(
            path_environment_miss_mis_weight(0.0, 0.0).expect("zero proposal PDFs"),
            0.0
        );
    }
    #[test]
    fn rejects_invalid_proposal_pdfs() {
        for (b, e) in [
            (-1.0, 0.2),
            (f32::NAN, 0.2),
            (0.2, -0.1),
            (0.2, f32::INFINITY),
            (f32::MAX, f32::MAX),
        ] {
            assert!(path_environment_miss_mis_weight(b, e).is_err());
        }
    }
    #[test]
    fn shader_reflects_five_storage_bindings_and_push_constants() {
        let shader = compile_path_environment_miss_mis_shader().expect("compile");
        assert_eq!(shader.reflection().descriptors.len(), 5);
        for binding in 0..5 {
            assert!(shader.reflection().descriptors.iter().any(|d| d.set == 0
                && d.binding == binding
                && d.descriptor_type == vk::DescriptorType::STORAGE_BUFFER));
        }
        assert_eq!(shader.reflection().push_constant_size, Some(16));
        assert_eq!(std::mem::size_of::<PathEnvironmentMissMisParameters>(), 16);
    }
}
