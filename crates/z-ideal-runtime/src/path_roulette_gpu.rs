//! Vulkan compute pass for unbiased Russian-roulette path termination.
use crate::path_trace_execution::descriptor_matches_buffers;
use crate::{PathTraceDispatchPlan, PathTraceDispatchStage};
use ash::vk;
use thiserror::Error;
use z_ideal_renderer::{
    BufferBarrier, CommandBufferRecording, CompiledShader, DescriptorSetLeaseRef,
    ShaderCompileConfig, ShaderStage, VulkanBuffer, VulkanComputePipeline, VulkanError,
    VulkanPipelineLayout, VulkanShaderModule, compile_glsl,
};

/// Compute shader applying Russian roulette to active path records.
pub const PATH_ROULETTE_COMPUTE_SHADER: &str = include_str!("../shaders/path_roulette.comp");

/// Compiles and reflects the path roulette shader.
pub fn compile_path_roulette_shader() -> Result<CompiledShader, VulkanError> {
    let mut config = ShaderCompileConfig::new(ShaderStage::Compute);
    config.source_name = "z-ideal/path_roulette.comp".to_owned();
    compile_glsl(PATH_ROULETTE_COMPUTE_SHADER, &config)
}

/// Push constants for one fixed-index roulette dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PathRouletteParameters {
    /// Number of path slots.
    pub ray_count: u32,
    /// Reserved ABI fields; must be zero.
    pub reserved: [u32; 3],
}

/// Errors returned by CPU and GPU roulette evaluation.
#[derive(Debug, Error)]
pub enum PathRouletteError {
    /// Roulette samples must be finite and in [0, 1).
    #[error("Russian-roulette sample must be finite and in [0, 1)")]
    InvalidSample,
    /// Throughput must be finite, non-negative, and non-zero.
    #[error("Russian-roulette throughput must be finite, non-negative, and non-zero")]
    InvalidThroughput,
    /// GPU dispatch requires a non-empty queue and zero reserved fields.
    #[error("path roulette parameters are invalid")]
    InvalidParameters,
    /// Every input and output must be a storage buffer with the documented capacity.
    #[error("path roulette buffers have incompatible usage or size")]
    InvalidBuffer,
    /// The selected plan entry is not a compatible roulette dispatch.
    #[error("path-tracing plan entry is not a compatible Russian-roulette dispatch")]
    InvalidPlanDispatch,
    /// Descriptor lease does not retain exactly the seven buffers used by the shader.
    #[error("Russian-roulette descriptor resources do not match the stage buffer arguments")]
    DescriptorResourceMismatch,
    /// Typed descriptor lease does not match the selected queue slots/resources.
    #[error("Russian-roulette descriptor lease does not match the selected path queue parity")]
    DescriptorParityMismatch,
    /// Vulkan pipeline creation or command recording failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Applies the CPU reference roulette rule used by the path integrator.
/// The survival probability is max(throughput) clamped to [0.05, 0.95].
/// A surviving path is divided by that probability; a terminated path returns None.
pub fn evaluate_path_russian_roulette(
    throughput: [f32; 3],
    sample: f32,
) -> Result<Option<[f32; 3]>, PathRouletteError> {
    if !sample.is_finite() || !(0.0..1.0).contains(&sample) {
        return Err(PathRouletteError::InvalidSample);
    }
    if !throughput
        .into_iter()
        .all(|value| value.is_finite() && value >= 0.0)
        || throughput == [0.0; 3]
    {
        return Err(PathRouletteError::InvalidThroughput);
    }
    let survival_probability = throughput
        .into_iter()
        .fold(0.0_f32, f32::max)
        .clamp(0.05, 0.95);
    if sample >= survival_probability {
        Ok(None)
    } else {
        let result = throughput.map(|value| value / survival_probability);
        if result.into_iter().all(f32::is_finite) {
            Ok(Some(result))
        } else {
            Err(PathRouletteError::InvalidThroughput)
        }
    }
}

/// Reusable Vulkan compute pipeline for applying roulette to a path queue.
pub struct VulkanPathRoulette<'pipeline, 'layouts, 'device> {
    layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
    pipeline: VulkanComputePipeline<'pipeline, 'layouts, 'device>,
}

impl<'pipeline, 'layouts, 'device> VulkanPathRoulette<'pipeline, 'layouts, 'device> {
    /// Creates the compute pipeline for seven storage-buffer bindings.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
        shader: &'pipeline VulkanShaderModule<'device>,
    ) -> Result<Self, PathRouletteError> {
        Ok(Self {
            layout,
            pipeline: VulkanComputePipeline::new(layout, shader)?,
        })
    }

    /// Records roulette only when the selected plan entry matches its parity transition.
    ///
    /// The plan validates logical input/output slots; ray, throughput, and radiance
    /// descriptors must all use those same parity slots. Descriptor bindings remain caller-owned
    /// and must reference the corresponding queue buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn record_plan_dispatch<'recording, 'pool>(
        &'recording self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathRouletteParameters,
        input_rays: &'recording VulkanBuffer<'device>,
        input_throughput: &'recording VulkanBuffer<'device>,
        random_samples: &'recording VulkanBuffer<'device>,
        input_radiance: &'recording VulkanBuffer<'device>,
        output_rays: &'recording VulkanBuffer<'device>,
        output_throughput: &'recording VulkanBuffer<'device>,
        output_radiance: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathRouletteError> {
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(PathRouletteError::InvalidPlanDispatch)?;
        if plan.path_count() != parameters.ray_count
            || dispatch.stage != PathTraceDispatchStage::RussianRoulette
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer > 1
            || dispatch.output_ray_buffer == dispatch.input_ray_buffer
        {
            return Err(PathRouletteError::InvalidPlanDispatch);
        }
        self.record(
            descriptor_set,
            parameters,
            input_rays,
            input_throughput,
            random_samples,
            input_radiance,
            output_rays,
            output_throughput,
            output_radiance,
            recording,
        )
    }

    /// Records a plan-selected roulette dispatch using a typed, parity-aware descriptor lease.
    ///
    /// The lease must have been produced from the same persistent queue resources and
    /// random-sample buffer passed here. Buffer identities and both parity slots are
    /// checked before any commands are recorded.
    #[allow(clippy::too_many_arguments)]
    pub fn record_plan_dispatch_with_resources<'recording, 'pool>(
        &'recording self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        descriptor_lease: &'recording crate::PathRouletteDescriptorLease<'_, '_, '_, '_, 'device>,
        parameters: PathRouletteParameters,
        resources: &'recording crate::VulkanPathQueueResources<'device>,
        random_samples: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathRouletteError> {
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(PathRouletteError::InvalidPlanDispatch)?;
        if plan.path_count() != resources.path_count()
            || parameters.ray_count != resources.path_count()
            || dispatch.stage != PathTraceDispatchStage::RussianRoulette
            || descriptor_lease.input_slot() != dispatch.input_ray_buffer
            || descriptor_lease.output_slot() != dispatch.output_ray_buffer
            || !descriptor_lease.matches_resources(resources, random_samples)
        {
            return Err(PathRouletteError::DescriptorParityMismatch);
        }
        let input = resources
            .slot(dispatch.input_ray_buffer)
            .ok_or(PathRouletteError::InvalidPlanDispatch)?;
        let output = resources
            .slot(dispatch.output_ray_buffer)
            .ok_or(PathRouletteError::InvalidPlanDispatch)?;
        self.record(
            descriptor_lease.as_ref(),
            parameters,
            input.rays(),
            input.throughput(),
            random_samples,
            input.radiance(),
            output.rays(),
            output.throughput(),
            output.radiance(),
            recording,
        )
    }

    /// Records roulette, copies accumulated radiance across parity slots, and publishes outputs.
    #[allow(clippy::too_many_arguments)]
    pub fn record<'recording, 'pool>(
        &'recording self,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathRouletteParameters,
        input_rays: &'recording VulkanBuffer<'device>,
        input_throughput: &'recording VulkanBuffer<'device>,
        random_samples: &'recording VulkanBuffer<'device>,
        input_radiance: &'recording VulkanBuffer<'device>,
        output_rays: &'recording VulkanBuffer<'device>,
        output_throughput: &'recording VulkanBuffer<'device>,
        output_radiance: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathRouletteError> {
        if !descriptor_matches_buffers(
            &descriptor_set,
            &[
                input_rays,
                input_throughput,
                random_samples,
                input_radiance,
                output_rays,
                output_throughput,
                output_radiance,
            ],
        ) {
            return Err(PathRouletteError::DescriptorResourceMismatch);
        }
        if parameters.ray_count == 0 || parameters.reserved != [0; 3] {
            return Err(PathRouletteError::InvalidParameters);
        }
        let count = u64::from(parameters.ray_count);
        let required = [
            (input_rays, 32),
            (input_throughput, 16),
            (random_samples, 16),
            (input_radiance, 16),
            (output_rays, 32),
            (output_throughput, 16),
            (output_radiance, 16),
        ];
        if required.iter().any(|(buffer, stride)| {
            !buffer
                .usage()
                .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
                || buffer.size() < count * *stride
        }) {
            return Err(PathRouletteError::InvalidBuffer);
        }
        let handles = [
            input_rays.handle(),
            input_throughput.handle(),
            random_samples.handle(),
            input_radiance.handle(),
            output_rays.handle(),
            output_throughput.handle(),
            output_radiance.handle(),
        ];
        for index in 0..handles.len() {
            if handles[index + 1..].contains(&handles[index]) {
                return Err(PathRouletteError::InvalidBuffer);
            }
        }
        let mut push = Vec::with_capacity(16);
        for value in [
            parameters.ray_count,
            parameters.reserved[0],
            parameters.reserved[1],
            parameters.reserved[2],
        ] {
            push.extend_from_slice(&value.to_ne_bytes());
        }
        recording.pipeline_barrier(
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[
                BufferBarrier {
                    buffer: input_rays,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: input_throughput,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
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
                    buffer: input_radiance,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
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
            &[
                BufferBarrier {
                    buffer: output_rays,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::HOST_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: output_throughput,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::HOST_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: output_radiance,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::HOST_READ,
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
    fn roulette_survives_and_reweights_using_maximum_channel() {
        assert_eq!(
            evaluate_path_russian_roulette([0.2, 0.4, 0.1], 0.2).unwrap(),
            Some([0.5, 1.0, 0.25])
        );
    }

    #[test]
    fn roulette_terminates_at_or_above_survival_probability() {
        assert_eq!(
            evaluate_path_russian_roulette([0.2, 0.4, 0.1], 0.4).unwrap(),
            None
        );
    }

    #[test]
    fn roulette_clamps_survival_probability_to_supported_bounds() {
        let low_throughput = evaluate_path_russian_roulette([0.001, 0.002, 0.003], 0.049)
            .unwrap()
            .expect("low-throughput path survives lower clamp");
        for (actual, expected) in low_throughput.into_iter().zip([0.02, 0.04, 0.06]) {
            assert!((actual - expected).abs() < 1.0e-7);
        }
        assert_eq!(
            evaluate_path_russian_roulette([3.0, 2.0, 1.0], 0.94).unwrap(),
            Some([3.0 / 0.95, 2.0 / 0.95, 1.0 / 0.95])
        );
        assert_eq!(
            evaluate_path_russian_roulette([3.0, 2.0, 1.0], 0.95).unwrap(),
            None
        );
    }

    #[test]
    fn roulette_rejects_invalid_samples_and_throughput() {
        for sample in [f32::NAN, f32::INFINITY, -0.1, 1.0] {
            assert!(matches!(
                evaluate_path_russian_roulette([1.0; 3], sample),
                Err(PathRouletteError::InvalidSample)
            ));
        }
        for throughput in [
            [0.0; 3],
            [-1.0, 1.0, 1.0],
            [f32::NAN, 1.0, 1.0],
            [f32::INFINITY, 1.0, 1.0],
        ] {
            assert!(matches!(
                evaluate_path_russian_roulette(throughput, 0.5),
                Err(PathRouletteError::InvalidThroughput)
            ));
        }
    }

    #[test]
    fn roulette_shader_has_seven_storage_bindings_and_sixteen_byte_push_constants() {
        let shader = compile_path_roulette_shader().expect("compile path roulette shader");
        assert_eq!(shader.reflection().stage, ShaderStage::Compute);
        assert_eq!(shader.reflection().descriptors.len(), 7);
        for binding in 0..7 {
            assert!(
                shader
                    .reflection()
                    .descriptors
                    .iter()
                    .any(|descriptor| descriptor.set == 0
                        && descriptor.binding == binding
                        && descriptor.descriptor_type == vk::DescriptorType::STORAGE_BUFFER)
            );
        }
        assert_eq!(shader.reflection().push_constant_size, Some(16));
        assert_eq!(std::mem::size_of::<PathRouletteParameters>(), 16);
    }
}
