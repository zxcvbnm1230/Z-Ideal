//! Vulkan compute stage that advances a fixed-index path queue by one bounce.
use crate::path_trace_execution::descriptor_matches_buffers;
use crate::{PathTraceDispatchPlan, PathTraceDispatchStage};
use ash::vk;
use ash::vk::Handle;
use thiserror::Error;
use z_ideal_renderer::{
    BufferBarrier, CommandBufferRecording, CompiledShader, DescriptorSetLeaseRef,
    ShaderCompileConfig, ShaderStage, VulkanBuffer, VulkanComputePipeline, VulkanError,
    VulkanPipelineLayout, VulkanShaderModule, compile_glsl,
};

/// Compute shader that applies one bounce's radiance and continuation throughput.
pub const PATH_QUEUE_STEP_COMPUTE_SHADER: &str = include_str!("../shaders/path_queue_step.comp");

/// Compiles and reflects the path-queue step shader.
pub fn compile_path_queue_step_shader() -> Result<CompiledShader, VulkanError> {
    let mut config = ShaderCompileConfig::new(ShaderStage::Compute);
    config.source_name = "z-ideal/path_queue_step.comp".to_owned();
    compile_glsl(PATH_QUEUE_STEP_COMPUTE_SHADER, &config)
}

/// Push constants for one fixed-size path-queue dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PathQueueStepParameters {
    /// Number of path slots; slots are not compacted between bounces.
    pub ray_count: u32,
    /// Reserved ABI fields; must be zero.
    pub reserved: [u32; 3],
}

impl PathQueueStepParameters {
    /// Derives parameters only for a queue-advance dispatch in the supplied plan.
    #[must_use]
    pub fn for_plan_dispatch(plan: &PathTraceDispatchPlan, dispatch_index: usize) -> Option<Self> {
        let dispatch = plan.dispatches().get(dispatch_index)?;
        (dispatch.stage == PathTraceDispatchStage::PathQueueAdvance).then_some(Self {
            ray_count: plan.path_count(),
            reserved: [0; 3],
        })
    }
}

/// Errors returned by the path-queue compute stage.
#[derive(Debug, Error)]
pub enum PathQueueStepError {
    /// The queue must be non-empty and reserved fields must be zero.
    #[error("path queue step parameters are invalid")]
    InvalidParameters,
    /// The descriptor lease was written for a different ping-pong slot.
    #[error("path queue descriptor lease parity does not match the requested slot")]
    DescriptorParityMismatch,
    /// The selected plan entry is not a compatible queue-advance dispatch.
    #[error("path-tracing plan entry is not a compatible queue-advance dispatch")]
    InvalidPlanDispatch,
    /// Every input and output must be a storage buffer with the documented capacity.
    #[error("path queue step buffers have incompatible usage or size")]
    InvalidBuffer,
    /// Descriptor lease must retain exactly the seven buffers used by the shader.
    #[error("path queue step descriptor resources do not match the stage buffer arguments")]
    DescriptorResourceMismatch,
    /// Vulkan pipeline creation or command recording failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

fn buffer_handles_are_distinct(handles: [u64; 7]) -> bool {
    for index in 0..handles.len() {
        if handles[index + 1..].contains(&handles[index]) {
            return false;
        }
    }
    true
}

/// Advances per-path throughput and accumulated linear radiance by one bounce.
///
/// Descriptor bindings are: secondary-ray records (64 bytes), current throughput
/// (16), this-bounce radiance (16), accumulated radiance (16), next rays (32),
/// next throughput (16), and next accumulated radiance (16). All arrays retain
/// the same path index; inactive paths write zero rays and zero throughput.
/// Invalid numeric input writes an alpha=-1 sentinel to both output vec4 arrays
/// so a later readback/validation stage can report the failure.
pub struct VulkanPathQueueStep<'pipeline, 'layouts, 'device> {
    layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
    pipeline: VulkanComputePipeline<'pipeline, 'layouts, 'device>,
}

impl<'pipeline, 'layouts, 'device> VulkanPathQueueStep<'pipeline, 'layouts, 'device> {
    /// Creates a compute pipeline for the seven-storage-buffer contract.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
        shader: &'pipeline VulkanShaderModule<'device>,
    ) -> Result<Self, PathQueueStepError> {
        Ok(Self {
            layout,
            pipeline: VulkanComputePipeline::new(layout, shader)?,
        })
    }

    /// Records the queue-advance entry selected from a path-tracing dispatch plan.
    ///
    /// This checks the plan's path count, stage, ping-pong transition, and descriptor
    /// lease parity before delegating to the ordinary queue-step recorder. The plan
    /// remains an ordering description; callers still record the other stages.
    pub fn record_plan_dispatch<'recording, 'pool>(
        &'recording self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        descriptor_lease: &'recording crate::PathQueueStepDescriptorLease<'_, '_, '_, '_, 'device>,
        resources: &'recording crate::VulkanPathQueueResources<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathQueueStepError> {
        if plan.path_count() != resources.path_count() {
            return Err(PathQueueStepError::InvalidPlanDispatch);
        }
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(PathQueueStepError::InvalidPlanDispatch)?;
        if dispatch.stage != PathTraceDispatchStage::PathQueueAdvance
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer != 1 - dispatch.input_ray_buffer
        {
            return Err(PathQueueStepError::InvalidPlanDispatch);
        }
        self.record_for_parity(
            descriptor_lease,
            resources,
            dispatch.input_ray_buffer,
            recording,
        )
    }

    /// Records a queue advance using the persistent resource bundle and selected ping-pong slot.
    ///
    /// `descriptor_lease` must be produced by
    /// [`VulkanPathQueueStepDescriptorSet::write_for_parity`]. Its parity tag is
    /// checked against `current_slot` before any command is recorded. The path count must match the resource bundle exactly,
    /// ensuring every fixed-index record participates in the dispatch.
    pub fn record_for_parity<'recording, 'pool>(
        &'recording self,
        descriptor_lease: &'recording crate::PathQueueStepDescriptorLease<'_, '_, '_, '_, 'device>,
        resources: &'recording crate::VulkanPathQueueResources<'device>,
        current_slot: u8,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathQueueStepError> {
        if current_slot > 1 || resources.path_count() == 0 {
            return Err(PathQueueStepError::InvalidParameters);
        }
        if descriptor_lease.current_slot() != current_slot {
            return Err(PathQueueStepError::DescriptorParityMismatch);
        }
        let next_slot = 1 - current_slot;
        self.record(
            descriptor_lease.as_ref(),
            PathQueueStepParameters {
                ray_count: resources.path_count(),
                reserved: [0; 3],
            },
            resources.secondary_rays(),
            resources
                .throughput_buffer(current_slot)
                .ok_or(PathQueueStepError::InvalidParameters)?,
            resources.bounce_radiance(),
            resources
                .radiance_buffer(current_slot)
                .ok_or(PathQueueStepError::InvalidParameters)?,
            resources
                .ray_buffer(next_slot)
                .ok_or(PathQueueStepError::InvalidParameters)?,
            resources
                .throughput_buffer(next_slot)
                .ok_or(PathQueueStepError::InvalidParameters)?,
            resources
                .radiance_buffer(next_slot)
                .ok_or(PathQueueStepError::InvalidParameters)?,
            recording,
        )
    }

    /// Records one path-queue step and makes outputs visible to later compute work.
    #[allow(clippy::too_many_arguments)]
    pub fn record<'recording, 'pool>(
        &'recording self,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathQueueStepParameters,
        secondary_rays: &'recording VulkanBuffer<'device>,
        current_throughput: &'recording VulkanBuffer<'device>,
        bounce_radiance: &'recording VulkanBuffer<'device>,
        current_radiance: &'recording VulkanBuffer<'device>,
        next_rays: &'recording VulkanBuffer<'device>,
        next_throughput: &'recording VulkanBuffer<'device>,
        next_radiance: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathQueueStepError> {
        if !descriptor_matches_buffers(
            &descriptor_set,
            &[
                secondary_rays,
                current_throughput,
                bounce_radiance,
                current_radiance,
                next_rays,
                next_throughput,
                next_radiance,
            ],
        ) {
            return Err(PathQueueStepError::DescriptorResourceMismatch);
        }
        if parameters.ray_count == 0 || parameters.reserved != [0; 3] {
            return Err(PathQueueStepError::InvalidParameters);
        }
        let count = u64::from(parameters.ray_count);
        let required = [
            (secondary_rays, 64),
            (current_throughput, 16),
            (bounce_radiance, 16),
            (current_radiance, 16),
            (next_rays, 32),
            (next_throughput, 16),
            (next_radiance, 16),
        ];
        if required.iter().any(|(buffer, stride)| {
            !buffer
                .usage()
                .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
                || buffer.size() < count * *stride
        }) {
            return Err(PathQueueStepError::InvalidBuffer);
        }
        // The shader reads the four current-state arrays while writing three
        // next-state arrays. Aliasing any of these buffers would create a
        // shader read/write race or overwrite a value before its invocation
        // has consumed it. Keep every binding distinct until the dispatch ends.
        let handles = [
            secondary_rays.handle().as_raw(),
            current_throughput.handle().as_raw(),
            bounce_radiance.handle().as_raw(),
            current_radiance.handle().as_raw(),
            next_rays.handle().as_raw(),
            next_throughput.handle().as_raw(),
            next_radiance.handle().as_raw(),
        ];
        if !buffer_handles_are_distinct(handles) {
            return Err(PathQueueStepError::InvalidBuffer);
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
                    buffer: secondary_rays,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: current_throughput,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: bounce_radiance,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: current_radiance,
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
                    buffer: next_rays,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::HOST_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: next_throughput,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::HOST_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: next_radiance,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE
                        | vk::AccessFlags::HOST_READ,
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
    fn path_queue_step_shader_has_seven_storage_bindings_and_sixteen_byte_push_constants() {
        let shader = compile_path_queue_step_shader().expect("compile path queue step shader");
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
        assert_eq!(std::mem::size_of::<PathQueueStepParameters>(), 16);
    }

    #[test]
    fn path_queue_step_rejects_aliased_bindings() {
        assert!(buffer_handles_are_distinct([1, 2, 3, 4, 5, 6, 7]));
        assert!(!buffer_handles_are_distinct([1, 2, 3, 4, 5, 6, 1]));
        assert!(!buffer_handles_are_distinct([1, 2, 3, 4, 5, 5, 7]));
        assert!(!buffer_handles_are_distinct([1, 2, 3, 3, 5, 6, 7]));
    }

    #[test]
    fn plan_dispatch_parameters_are_available_only_for_queue_advance() {
        let plan = PathTraceDispatchPlan::new(
            17,
            crate::PathTraceConfig::new(2, None).expect("valid path config"),
        )
        .expect("valid path plan");
        let mut queue_step_count = 0;
        for (index, dispatch) in plan.dispatches().iter().enumerate() {
            let parameters = PathQueueStepParameters::for_plan_dispatch(&plan, index);
            if dispatch.stage == PathTraceDispatchStage::PathQueueAdvance {
                queue_step_count += 1;
                assert_eq!(
                    parameters,
                    Some(PathQueueStepParameters {
                        ray_count: 17,
                        reserved: [0; 3],
                    })
                );
            } else {
                assert_eq!(parameters, None);
            }
        }
        assert_eq!(queue_step_count, 2);
        assert_eq!(
            PathQueueStepParameters::for_plan_dispatch(&plan, usize::MAX),
            None
        );
        assert_eq!(std::mem::size_of::<PathQueueStepParameters>(), 16);
    }
}
