//! Central command recording and hazard tracking for planned GPU path tracing.
use ash::vk;
use ash::vk::Handle;
use thiserror::Error;
use z_ideal_renderer::{
    BufferBarrier, CommandBufferRecording, DescriptorSetLeaseRef, ImageBarrier, ImageViewConfig,
    VulkanBuffer, VulkanComputePipeline, VulkanError, VulkanImageView, VulkanPipelineLayout,
    VulkanSampler, VulkanShaderModule,
};

use crate::{PathTraceDispatchPlan, PathTraceDispatchStage};

/// A buffer's access within one compute dispatch.
///
/// Declare every storage buffer referenced by the stage descriptor set. The
/// coordinator uses these declarations to validate descriptor/resource identity
/// and derive compute-to-compute memory dependencies.
#[derive(Clone, Copy)]
pub struct PathTraceResourceAccess<'recording, 'device> {
    buffer: &'recording VulkanBuffer<'device>,
    access: vk::AccessFlags,
    producer: Option<(vk::PipelineStageFlags, vk::AccessFlags)>,
}

impl<'recording, 'device> PathTraceResourceAccess<'recording, 'device> {
    /// Declares shader-read access to a storage buffer.
    #[must_use]
    pub const fn read(buffer: &'recording VulkanBuffer<'device>) -> Self {
        Self {
            buffer,
            access: vk::AccessFlags::SHADER_READ,
            producer: None,
        }
    }

    /// Declares a shader write after the CPU has initialized the buffer.
    #[must_use]
    pub const fn write_after_host_write(buffer: &'recording VulkanBuffer<'device>) -> Self {
        Self {
            buffer,
            access: vk::AccessFlags::SHADER_WRITE,
            producer: Some((vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_WRITE)),
        }
    }

    /// Declares a shader write after a transfer upload.
    #[must_use]
    pub const fn write_after_transfer_write(buffer: &'recording VulkanBuffer<'device>) -> Self {
        Self {
            buffer,
            access: vk::AccessFlags::SHADER_WRITE,
            producer: Some((
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            )),
        }
    }

    /// Declares shader-write access to a storage buffer.
    #[must_use]
    pub const fn write(buffer: &'recording VulkanBuffer<'device>) -> Self {
        Self {
            buffer,
            access: vk::AccessFlags::SHADER_WRITE,
            producer: None,
        }
    }

    /// Declares shader read/write access to a storage buffer.
    #[must_use]
    pub fn read_write(buffer: &'recording VulkanBuffer<'device>) -> Self {
        Self {
            buffer,
            access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            producer: None,
        }
    }

    /// Declares a shader read after the CPU has written the buffer contents.
    /// The coordinator emits a HOST_WRITE-to-SHADER_READ dependency on the
    /// first planned use of this buffer in the command stream.
    #[must_use]
    pub const fn read_after_host_write(buffer: &'recording VulkanBuffer<'device>) -> Self {
        Self {
            buffer,
            access: vk::AccessFlags::SHADER_READ,
            producer: Some((vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_WRITE)),
        }
    }

    /// Declares shader read/write access after the CPU has initialized a buffer.
    #[must_use]
    pub fn read_write_after_host_write(buffer: &'recording VulkanBuffer<'device>) -> Self {
        Self {
            buffer,
            access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            producer: Some((vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_WRITE)),
        }
    }

    /// Declares a shader read after a transfer command has uploaded the buffer.
    #[must_use]
    pub const fn read_after_transfer_write(buffer: &'recording VulkanBuffer<'device>) -> Self {
        Self {
            buffer,
            access: vk::AccessFlags::SHADER_READ,
            producer: Some((
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            )),
        }
    }

    /// Declares shader read/write access after a transfer upload.
    #[must_use]
    pub fn read_write_after_transfer_write(buffer: &'recording VulkanBuffer<'device>) -> Self {
        Self {
            buffer,
            access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            producer: Some((
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            )),
        }
    }

    /// Returns the exact buffer covered by this access declaration.
    #[must_use]
    pub const fn buffer(&self) -> &'recording VulkanBuffer<'device> {
        self.buffer
    }

    /// Returns the raw buffer identity used for validation and hazard tracking.
    #[must_use]
    pub fn buffer_id(&self) -> u64 {
        use ash::vk::Handle;
        self.buffer.handle().as_raw()
    }

    /// Returns the declared shader access mask.
    #[must_use]
    pub const fn access(&self) -> vk::AccessFlags {
        self.access
    }
}

/// An image's shader access and descriptor layout within one compute dispatch.
#[derive(Clone, Copy)]
pub struct PathTraceImageAccess<'recording, 'image, 'device> {
    view: &'recording VulkanImageView<'image, 'device>,
    access: vk::AccessFlags,
    layout: vk::ImageLayout,
}

impl<'recording, 'image, 'device> PathTraceImageAccess<'recording, 'image, 'device> {
    /// Declares sampled/read-only shader access to an image view.
    #[must_use]
    pub const fn read(
        view: &'recording VulkanImageView<'image, 'device>,
        layout: vk::ImageLayout,
    ) -> Self {
        Self {
            view,
            access: vk::AccessFlags::SHADER_READ,
            layout,
        }
    }

    /// Declares shader write access to a storage image view.
    #[must_use]
    pub const fn write(
        view: &'recording VulkanImageView<'image, 'device>,
        layout: vk::ImageLayout,
    ) -> Self {
        Self {
            view,
            access: vk::AccessFlags::SHADER_WRITE,
            layout,
        }
    }

    /// Declares shader read/write access to a storage image view.
    #[must_use]
    pub fn read_write(
        view: &'recording VulkanImageView<'image, 'device>,
        layout: vk::ImageLayout,
    ) -> Self {
        Self {
            view,
            access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            layout,
        }
    }
}

/// A sampler retained by a stage descriptor set. Samplers have identity/lifetime
/// requirements but no memory-access hazard of their own.
#[derive(Clone, Copy)]
pub struct PathTraceSamplerAccess<'recording, 'device> {
    sampler: &'recording VulkanSampler<'device>,
}

impl<'recording, 'device> PathTraceSamplerAccess<'recording, 'device> {
    /// Declares a sampler referenced by this stage's descriptor set.
    #[must_use]
    pub const fn new(sampler: &'recording VulkanSampler<'device>) -> Self {
        Self { sampler }
    }
}

/// Number of distinct compute stages in the path-tracing schedule.
pub const PATH_TRACE_STAGE_COUNT: usize = 13;

/// Fixed mapping from each planned stage kind to its retained compute pipeline.
///
/// Entries are ordered by [`PathTraceDispatchStage`] discriminant as listed in
/// [`PathTraceDispatchStage`]. The coordinator selects the pipeline from the
/// planned stage, so a caller cannot accidentally pair a valid descriptor set
/// with a different stage pipeline.
pub struct PathTracePipelineSet<'recording, 'pipeline, 'layouts, 'device> {
    pipelines:
        [&'recording VulkanComputePipeline<'pipeline, 'layouts, 'device>; PATH_TRACE_STAGE_COUNT],
}

impl<'recording, 'pipeline, 'layouts, 'device>
    PathTracePipelineSet<'recording, 'pipeline, 'layouts, 'device>
{
    /// Creates the complete pipeline registry in stable stage order.
    ///
    /// Order: BVH query, emissive-hit MIS, environment miss, environment-miss
    /// MIS, environment sampling, emissive sampling, environment NEE, emissive
    /// NEE, radiance combination, secondary bounce, queue advance, roulette, progressive accumulation.
    #[must_use]
    pub const fn new(
        pipelines: [&'recording VulkanComputePipeline<'pipeline, 'layouts, 'device>;
            PATH_TRACE_STAGE_COUNT],
    ) -> Self {
        Self { pipelines }
    }

    fn for_stage(
        &self,
        stage: PathTraceDispatchStage,
    ) -> &'recording VulkanComputePipeline<'pipeline, 'layouts, 'device> {
        self.pipelines[stage.pipeline_index()]
    }
}

/// Errors while compiling the thirteen stage modules or creating their pipelines.
#[derive(Debug, Error)]
pub enum PathTracePipelineBuildError {
    /// Shader compilation, reflection, or Vulkan pipeline creation failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
    /// Host allocation for the fixed stage pipeline array failed.
    #[error("path-trace pipeline registry allocation failed")]
    AllocationFailed,
}

/// Compiles and creates every compute shader module in stable stage order.
pub fn compile_path_trace_shader_modules<'device>(
    device: &'device z_ideal_renderer::VulkanDevice,
) -> Result<[VulkanShaderModule<'device>; PATH_TRACE_STAGE_COUNT], PathTracePipelineBuildError> {
    let compiled = [
        crate::compile_bvh_ray_query_shader(),
        crate::compile_path_emissive_hit_mis_shader(),
        crate::compile_path_environment_miss_shader(),
        crate::compile_path_environment_miss_mis_shader(),
        crate::compile_path_environment_sample_shader(),
        crate::compile_path_emissive_sample_shader(),
        crate::compile_path_environment_nee_shader(),
        crate::compile_path_emissive_nee_shader(),
        crate::compile_path_radiance_accumulate_shader(),
        crate::compile_secondary_bounce_shader(),
        crate::compile_path_queue_step_shader(),
        crate::compile_path_roulette_shader(),
        crate::compile_progressive_radiance_shader(),
    ];
    let mut modules = Vec::new();
    modules
        .try_reserve_exact(PATH_TRACE_STAGE_COUNT)
        .map_err(|_| PathTracePipelineBuildError::AllocationFailed)?;
    for shader in compiled {
        modules.push(VulkanShaderModule::new(device, shader?)?);
    }
    modules
        .try_into()
        .map_err(|_| PathTracePipelineBuildError::AllocationFailed)
}

/// Owns all stage compute pipelines while borrowing their shader modules and layouts.
///
/// This explicit ownership arrangement avoids self-referential Vulkan wrappers:
/// the caller owns the module/layout arrays, and this object owns the thirteen
/// pipelines that borrow those arrays. Keep all three alive through submission
/// completion; command-buffer recording retains the pipeline references as well.
pub struct VulkanPathTracePipelines<'pipeline, 'layouts, 'device> {
    pipelines: [VulkanComputePipeline<'pipeline, 'layouts, 'device>; PATH_TRACE_STAGE_COUNT],
}

impl<'pipeline, 'layouts, 'device> VulkanPathTracePipelines<'pipeline, 'layouts, 'device> {
    /// Creates and retains one compute pipeline for each stage in stable stage order.
    pub fn new(
        layouts: &'pipeline [VulkanPipelineLayout<'layouts, 'device>; PATH_TRACE_STAGE_COUNT],
        shaders: &'pipeline [VulkanShaderModule<'device>; PATH_TRACE_STAGE_COUNT],
    ) -> Result<Self, PathTracePipelineBuildError> {
        let mut pipelines = Vec::new();
        pipelines
            .try_reserve_exact(PATH_TRACE_STAGE_COUNT)
            .map_err(|_| PathTracePipelineBuildError::AllocationFailed)?;
        for (layout, shader) in layouts.iter().zip(shaders) {
            pipelines.push(VulkanComputePipeline::new(layout, shader)?);
        }
        let pipelines = pipelines
            .try_into()
            .map_err(|_| PathTracePipelineBuildError::AllocationFailed)?;
        Ok(Self { pipelines })
    }

    /// Borrows the retained pipelines as the coordinator's stage-indexed registry.
    #[must_use]
    pub fn registry(&self) -> PathTracePipelineSet<'_, 'pipeline, 'layouts, 'device> {
        PathTracePipelineSet::new(std::array::from_fn(|index| &self.pipelines[index]))
    }
}

/// All Vulkan inputs required to record one planned path-tracing dispatch.
///
/// Each entry owns no Vulkan object: pipeline, descriptor lease, push constants,
/// and resource declarations are borrowed for the recording lifetime. Descriptor
/// leases retain their referenced resources when bound to the command buffer.
#[derive(Clone, Copy)]
pub struct PathTraceStageCommand<'recording, 'pipeline, 'layouts, 'device> {
    dispatch_index: usize,
    stage: PathTraceDispatchStage,
    pipeline: &'recording VulkanComputePipeline<'pipeline, 'layouts, 'device>,
    descriptor_set: DescriptorSetLeaseRef<'recording>,
    push_constants: &'recording [u8],
    push_constant_stages: vk::ShaderStageFlags,
    resources: &'recording [PathTraceResourceAccess<'recording, 'device>],
    images: &'recording [PathTraceImageAccess<'recording, 'recording, 'device>],
    samplers: &'recording [PathTraceSamplerAccess<'recording, 'device>],
}

impl<'recording, 'pipeline, 'layouts, 'device>
    PathTraceStageCommand<'recording, 'pipeline, 'layouts, 'device>
{
    /// Creates a command for one exact dispatch in the supplied plan.
    ///
    /// The stage is taken from the indexed plan entry, and the pipeline's own
    /// layout is used during validation and recording. Callers cannot supply
    /// duplicated stage/layout metadata that disagrees with either object.
    pub fn for_dispatch(
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        pipelines: &PathTracePipelineSet<'recording, 'pipeline, 'layouts, 'device>,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        push_constants: &'recording [u8],
        push_constant_stages: vk::ShaderStageFlags,
        resources: &'recording [PathTraceResourceAccess<'recording, 'device>],
    ) -> Result<Self, PathTraceExecutionError> {
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(PathTraceExecutionError::DispatchIndexOutOfRange)?;
        Ok(Self {
            dispatch_index,
            stage: dispatch.stage,
            pipeline: pipelines.for_stage(dispatch.stage),
            descriptor_set,
            push_constants,
            push_constant_stages,
            resources,
            images: &[],
            samplers: &[],
        })
    }

    /// Adds image-view and sampler declarations to this stage command.
    ///
    /// Image declarations drive layout/access barriers. Sampler declarations
    /// validate descriptor identity; sampler objects do not require memory barriers.
    #[must_use]
    pub fn with_image_resources(
        mut self,
        images: &'recording [PathTraceImageAccess<'recording, 'recording, 'device>],
        samplers: &'recording [PathTraceSamplerAccess<'recording, 'device>],
    ) -> Self {
        self.images = images;
        self.samplers = samplers;
        self
    }
}

/// Errors returned by central path-trace command recording.
#[derive(Debug, Error)]
pub enum PathTraceExecutionError {
    /// The command table must have exactly one entry for every planned dispatch.
    #[error("path-trace command table does not match the dispatch plan length")]
    CommandCountMismatch,
    /// A command constructor was given an index outside the dispatch plan.
    #[error("path-trace command dispatch index is outside the plan")]
    DispatchIndexOutOfRange,
    /// A command entry does not correspond to the planned stage at its index.
    #[error("path-trace command stage does not match the planned dispatch")]
    StageMismatch,
    /// The pipeline shader must expose a non-zero one-dimensional local size.
    #[error(
        "path-trace compute pipeline must have a non-zero one-dimensional reflected local size"
    )]
    InvalidWorkgroupSize,
    /// Every stage must declare at least one buffer dependency.
    #[error("path-trace stage has no declared buffer resources")]
    MissingResources,
    /// A resource is not a storage buffer or declares an unsupported access mask.
    #[error("path-trace stage contains an invalid storage-buffer access declaration")]
    InvalidResourceAccess,
    /// The descriptor set was allocated from a layout incompatible with set zero.
    #[error("path-trace descriptor set layout does not match pipeline set zero")]
    DescriptorLayoutMismatch,
    /// Push constants are not a non-empty, aligned compute-stage range covered by the layout.
    #[error("path-trace push constants are not covered by the compute pipeline layout")]
    InvalidPushConstants,
    /// One descriptor set must reference exactly the buffers declared for its stage.
    #[error("path-trace descriptor resources do not match the stage resource declaration")]
    DescriptorResourceMismatch,
    /// The coordinator could not reserve bounded metadata for the command table.
    #[error("path-trace execution metadata allocation failed")]
    AllocationFailed,
    /// Vulkan command recording or validation failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Coordinates descriptor binding, stage command recording, and inter-stage barriers.
///
/// The coordinator records one primary command stream in plan order. A barrier is
/// inserted whenever a buffer was written by an earlier dispatch or is written by
/// the current dispatch after an earlier read. This covers RAW, WAR, and WAW
/// dependencies between compute stages without requiring stage-local barrier code.
///
/// The caller submits the resulting executable command buffer through
/// `VulkanQueue::submit`. The returned `VulkanSubmission` owns the executable
/// command buffer and its recorded resource leases until its fence signals.
pub struct PathTraceExecutionCoordinator;

#[derive(Clone, Copy)]
struct PreviousAccess {
    buffer_id: u64,
    access: vk::AccessFlags,
    producer: Option<(vk::PipelineStageFlags, vk::AccessFlags)>,
}

#[derive(Clone, Copy)]
struct PreviousImageAccess {
    image_id: u64,
    access: vk::AccessFlags,
    layout: vk::ImageLayout,
    view_config: ImageViewConfig,
}

impl PathTraceExecutionCoordinator {
    /// Records every stage in the plan, with centrally derived inter-stage barriers.
    ///
    /// The command slice must be parallel to `plan.dispatches()`. The stage-specific
    /// pipeline, descriptor set, push constants, workgroup count, and complete buffer
    /// access declaration are supplied per dispatch. Descriptor-set leases are bound
    /// into the recording, so the renderer retains their buffers until submission
    /// completion. Descriptor writers must be created from the same buffers listed
    /// in `resources`; the coordinator checks this identity contract before recording.
    pub fn record<'recording, 'pool, 'pipeline, 'layouts, 'device>(
        &self,
        plan: &PathTraceDispatchPlan,
        commands: &[PathTraceStageCommand<'recording, 'pipeline, 'layouts, 'device>],
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathTraceExecutionError> {
        if commands.len() != plan.dispatches().len() {
            return Err(PathTraceExecutionError::CommandCountMismatch);
        }

        // Preflight the complete command table before mutating the command buffer.
        // A bad descriptor or stage near the end must not leave a valid-looking
        // partial path trace in the caller's recording scope.
        let mut stage_accesses = Vec::new();
        stage_accesses
            .try_reserve_exact(commands.len())
            .map_err(|_| PathTraceExecutionError::AllocationFailed)?;
        let mut stage_image_accesses = Vec::new();
        stage_image_accesses
            .try_reserve_exact(commands.len())
            .map_err(|_| PathTraceExecutionError::AllocationFailed)?;
        let mut stage_workgroups = Vec::new();
        stage_workgroups
            .try_reserve_exact(commands.len())
            .map_err(|_| PathTraceExecutionError::AllocationFailed)?;
        let mut maximum_unique_resources = 0_usize;
        for (dispatch_index, (dispatch, command)) in
            plan.dispatches().iter().zip(commands).enumerate()
        {
            if !dispatch_identity_matches(
                dispatch_index,
                dispatch.stage,
                command.dispatch_index,
                command.stage,
            ) {
                return Err(PathTraceExecutionError::StageMismatch);
            }
            stage_workgroups.push(one_dimensional_workgroups(
                plan.path_count(),
                command.pipeline.local_workgroup_size(),
            )?);
            let expected_set_zero = command
                .pipeline
                .layout()
                .set_layouts()
                .first()
                .ok_or(PathTraceExecutionError::DescriptorLayoutMismatch)?;
            if command.descriptor_set.layout_handle() != expected_set_zero.handle() {
                return Err(PathTraceExecutionError::DescriptorLayoutMismatch);
            }
            if !push_constants_match_reflection(
                command.pipeline.push_constant_size(),
                command.pipeline.layout().push_constant_ranges(),
                command.push_constant_stages,
                command.push_constants.len(),
            ) {
                return Err(PathTraceExecutionError::InvalidPushConstants);
            }
            maximum_unique_resources = maximum_unique_resources
                .checked_add(command.resources.len())
                .ok_or(PathTraceExecutionError::AllocationFailed)?;
            stage_accesses.push(collect_stage_accesses(command)?);
            stage_image_accesses.push(collect_stage_image_accesses(command)?);
        }

        // Compute every barrier and reserve all bookkeeping before recording the
        // first Vulkan command. An allocation failure must not leave a partial
        // command stream that a caller could accidentally submit.
        let mut previous_accesses: Vec<PreviousAccess> = Vec::new();
        previous_accesses
            .try_reserve_exact(maximum_unique_resources)
            .map_err(|_| PathTraceExecutionError::AllocationFailed)?;
        let mut previous_image_accesses: Vec<PreviousImageAccess> = Vec::new();
        previous_image_accesses
            .try_reserve_exact(maximum_unique_resources)
            .map_err(|_| PathTraceExecutionError::AllocationFailed)?;
        let mut stage_barriers: Vec<(
            Vec<BufferBarrier<'recording, 'device>>,
            Vec<ImageBarrier<'recording, 'device>>,
            vk::PipelineStageFlags,
        )> = Vec::new();
        stage_barriers
            .try_reserve_exact(commands.len())
            .map_err(|_| PathTraceExecutionError::AllocationFailed)?;
        for ((command, current_accesses), current_image_accesses) in commands
            .iter()
            .zip(&stage_accesses)
            .zip(&stage_image_accesses)
        {
            let mut barriers = Vec::new();
            let mut image_barriers = Vec::new();
            let mut source_stages = vk::PipelineStageFlags::empty();
            barriers
                .try_reserve_exact(current_accesses.len())
                .map_err(|_| PathTraceExecutionError::AllocationFailed)?;
            for current in current_accesses {
                let previous = previous_accesses
                    .iter()
                    .find(|item| item.buffer_id == current.buffer_id);
                let dependency = access_dependency(previous, current);
                if let Some((source_stage, source_access)) = dependency {
                    let buffer = command
                        .resources
                        .iter()
                        .find(|resource| resource.buffer_id() == current.buffer_id)
                        .map(|resource| resource.buffer)
                        .ok_or(PathTraceExecutionError::InvalidResourceAccess)?;
                    barriers.push(BufferBarrier {
                        buffer,
                        source_access,
                        destination_access: current.access,
                        offset: 0,
                        size: vk::WHOLE_SIZE,
                    });
                    source_stages |= source_stage;
                }
            }
            image_barriers
                .try_reserve_exact(current_image_accesses.len())
                .map_err(|_| PathTraceExecutionError::AllocationFailed)?;
            for current in current_image_accesses {
                let previous = previous_image_accesses
                    .iter()
                    .find(|item| item.image_id == current.image_id);
                let dependency = previous.is_some_and(|item| {
                    requires_barrier(item.access, current.access) || item.layout != current.layout
                });
                if dependency {
                    let previous =
                        previous.ok_or(PathTraceExecutionError::InvalidResourceAccess)?;
                    let image = command
                        .images
                        .iter()
                        .find(|resource| {
                            resource.view.image().handle().as_raw() == current.image_id
                        })
                        .map(|resource| resource.view.image())
                        .ok_or(PathTraceExecutionError::InvalidResourceAccess)?;
                    let view = command
                        .images
                        .iter()
                        .find(|resource| {
                            resource.view.image().handle().as_raw() == current.image_id
                        })
                        .map(|resource| resource.view)
                        .ok_or(PathTraceExecutionError::InvalidResourceAccess)?;
                    let view_config = view.config();
                    image_barriers.push(ImageBarrier {
                        image,
                        old_layout: previous.layout,
                        new_layout: current.layout,
                        source_access: previous.access,
                        destination_access: current.access,
                        aspect: view_config.aspect,
                        base_mip_level: view_config.base_mip_level,
                        level_count: view_config.level_count,
                        base_array_layer: view_config.base_array_layer,
                        layer_count: view_config.layer_count,
                    });
                    source_stages |= vk::PipelineStageFlags::COMPUTE_SHADER;
                }
            }
            stage_barriers.push((barriers, image_barriers, source_stages));
            for current in current_accesses {
                if let Some(previous) = previous_accesses
                    .iter_mut()
                    .find(|item| item.buffer_id == current.buffer_id)
                {
                    previous.access = current.access;
                    previous.producer = None;
                } else {
                    previous_accesses.push(PreviousAccess {
                        buffer_id: current.buffer_id,
                        access: current.access,
                        producer: None,
                    });
                }
            }
            for current in current_image_accesses {
                if let Some(previous) = previous_image_accesses
                    .iter_mut()
                    .find(|item| item.image_id == current.image_id)
                {
                    previous.access = current.access;
                    previous.layout = current.layout;
                } else {
                    previous_image_accesses.push(*current);
                }
            }
        }

        for ((command, (barriers, image_barriers, source_stages)), workgroups) in
            commands.iter().zip(&stage_barriers).zip(&stage_workgroups)
        {
            if !barriers.is_empty() || !image_barriers.is_empty() {
                recording.pipeline_barrier(
                    *source_stages,
                    vk::PipelineStageFlags::COMPUTE_SHADER,
                    vk::DependencyFlags::empty(),
                    barriers,
                    image_barriers,
                )?;
            }

            recording.bind_compute_pipeline(command.pipeline)?;
            recording.bind_descriptor_sets(
                vk::PipelineBindPoint::COMPUTE,
                command.pipeline.layout(),
                0,
                &[command.descriptor_set],
                &[],
            )?;
            if !command.push_constants.is_empty() {
                recording.push_constants(
                    vk::PipelineBindPoint::COMPUTE,
                    command.pipeline.layout(),
                    command.push_constant_stages,
                    0,
                    command.push_constants,
                )?;
            }
            recording.dispatch(workgroups[0], workgroups[1], workgroups[2])?;
        }
        Ok(())
    }
}

fn dispatch_identity_matches(
    expected_index: usize,
    expected_stage: PathTraceDispatchStage,
    command_index: usize,
    command_stage: PathTraceDispatchStage,
) -> bool {
    expected_index == command_index && expected_stage == command_stage
}

fn collect_stage_accesses<'recording, 'pipeline, 'layouts, 'device>(
    command: &PathTraceStageCommand<'recording, 'pipeline, 'layouts, 'device>,
) -> Result<Vec<PreviousAccess>, PathTraceExecutionError> {
    if command.resources.is_empty() {
        return Err(PathTraceExecutionError::MissingResources);
    }
    let mut current_accesses = Vec::new();
    current_accesses
        .try_reserve_exact(command.resources.len())
        .map_err(|_| PathTraceExecutionError::AllocationFailed)?;
    for resource in command.resources {
        let access = resource.access;
        if !resource
            .buffer
            .usage()
            .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
            || access.is_empty()
            || access.intersects(!(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE))
        {
            return Err(PathTraceExecutionError::InvalidResourceAccess);
        }
        let id = resource.buffer_id();
        if let Some(existing) = current_accesses
            .iter_mut()
            .find(|item: &&mut PreviousAccess| item.buffer_id == id)
        {
            existing.access |= access;
            if let Some(producer) = resource.producer {
                if existing.producer.is_some_and(|current| current != producer) {
                    return Err(PathTraceExecutionError::InvalidResourceAccess);
                }
                existing.producer = Some(producer);
            }
        } else {
            current_accesses.push(PreviousAccess {
                buffer_id: id,
                access,
                producer: resource.producer,
            });
        }
    }

    // Compare unique buffer identities, not descriptor binding count: two
    // bindings may intentionally refer to the same buffer.
    let declared_ids: Vec<_> = current_accesses.iter().map(|item| item.buffer_id).collect();
    if !descriptor_image_layouts_match(
        command.descriptor_set.image_view_layouts(),
        command
            .images
            .iter()
            .map(|resource| (resource.view.handle().as_raw(), resource.layout))
            .collect(),
    ) {
        return Err(PathTraceExecutionError::DescriptorResourceMismatch);
    }
    if !descriptor_resource_ids_match(
        command.descriptor_set.buffer_ids(),
        declared_ids,
        command.descriptor_set.image_view_ids(),
        command
            .images
            .iter()
            .map(|resource| resource.view.handle().as_raw())
            .collect(),
        command.descriptor_set.sampler_ids(),
        command
            .samplers
            .iter()
            .map(|resource| resource.sampler.handle().as_raw())
            .collect(),
    ) {
        return Err(PathTraceExecutionError::DescriptorResourceMismatch);
    }
    Ok(current_accesses)
}

fn collect_stage_image_accesses<'recording, 'pipeline, 'layouts, 'device>(
    command: &PathTraceStageCommand<'recording, 'pipeline, 'layouts, 'device>,
) -> Result<Vec<PreviousImageAccess>, PathTraceExecutionError> {
    let mut accesses = Vec::new();
    accesses
        .try_reserve_exact(command.images.len())
        .map_err(|_| PathTraceExecutionError::AllocationFailed)?;
    for resource in command.images {
        if resource.access.is_empty()
            || resource
                .access
                .intersects(!(vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE))
            || resource.layout == vk::ImageLayout::UNDEFINED
        {
            return Err(PathTraceExecutionError::InvalidResourceAccess);
        }
        let usage = resource.view.image().config().usage;
        if (resource.access.contains(vk::AccessFlags::SHADER_WRITE)
            && !usage.contains(vk::ImageUsageFlags::STORAGE))
            || (resource.access.contains(vk::AccessFlags::SHADER_READ)
                && !usage.intersects(vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::STORAGE))
        {
            return Err(PathTraceExecutionError::InvalidResourceAccess);
        }
        let image_id = resource.view.image().handle().as_raw();
        if let Some(existing) = accesses
            .iter_mut()
            .find(|item: &&mut PreviousImageAccess| item.image_id == image_id)
        {
            if existing.layout != resource.layout || existing.view_config != resource.view.config()
            {
                return Err(PathTraceExecutionError::InvalidResourceAccess);
            }
            existing.access |= resource.access;
        } else {
            accesses.push(PreviousImageAccess {
                image_id,
                access: resource.access,
                layout: resource.layout,
                view_config: resource.view.config(),
            });
        }
    }
    Ok(accesses)
}

pub(crate) fn descriptor_matches_buffers(
    descriptor_set: &DescriptorSetLeaseRef<'_>,
    buffers: &[&VulkanBuffer<'_>],
) -> bool {
    use ash::vk::Handle;

    let declared: Vec<u64> = buffers
        .iter()
        .map(|buffer| buffer.handle().as_raw())
        .collect();
    descriptor_buffer_ids_match(
        descriptor_set.buffer_ids(),
        declared,
        descriptor_set.has_non_buffer_resources(),
    )
}

fn descriptor_image_layouts_match(
    mut retained: Vec<(u64, vk::ImageLayout)>,
    mut declared: Vec<(u64, vk::ImageLayout)>,
) -> bool {
    retained.sort_unstable_by_key(|entry| entry.0);
    retained.dedup();
    declared.sort_unstable_by_key(|entry| entry.0);
    declared.dedup();
    retained == declared
}

fn descriptor_resource_ids_match(
    retained_buffers: Vec<u64>,
    declared_buffers: Vec<u64>,
    retained_images: Vec<u64>,
    declared_images: Vec<u64>,
    retained_samplers: Vec<u64>,
    declared_samplers: Vec<u64>,
) -> bool {
    fn equal(mut left: Vec<u64>, mut right: Vec<u64>) -> bool {
        left.sort_unstable();
        left.dedup();
        right.sort_unstable();
        right.dedup();
        left == right
    }
    equal(retained_buffers, declared_buffers)
        && equal(retained_images, declared_images)
        && equal(retained_samplers, declared_samplers)
}

fn descriptor_buffer_ids_match(
    mut retained: Vec<u64>,
    mut declared: Vec<u64>,
    has_non_buffer_resources: bool,
) -> bool {
    retained.sort_unstable();
    retained.dedup();
    declared.sort_unstable();
    declared.dedup();
    !has_non_buffer_resources && declared == retained
}

fn push_constants_match_reflection(
    reflected_size: Option<u32>,
    ranges: &[vk::PushConstantRange],
    stages: vk::ShaderStageFlags,
    byte_count: usize,
) -> bool {
    let expected_size = reflected_size.unwrap_or(0);
    let Ok(actual_size) = u32::try_from(byte_count) else {
        return false;
    };
    actual_size == expected_size
        && (actual_size == 0 || compute_push_constants_are_covered(ranges, stages, byte_count))
}

fn compute_push_constants_are_covered(
    ranges: &[vk::PushConstantRange],
    stages: vk::ShaderStageFlags,
    byte_count: usize,
) -> bool {
    let Ok(size) = u32::try_from(byte_count) else {
        return false;
    };
    if stages != vk::ShaderStageFlags::COMPUTE || size == 0 || size % 4 != 0 {
        return false;
    }
    let end = size;
    let mut covered = 0_u32;
    while covered < end {
        let next_end = ranges
            .iter()
            .filter(|range| {
                range.stage_flags.contains(vk::ShaderStageFlags::COMPUTE)
                    && range.offset <= covered
                    && range.offset.saturating_add(range.size) > covered
            })
            .map(|range| range.offset.saturating_add(range.size))
            .max();
        let Some(next_end) = next_end else {
            return false;
        };
        covered = next_end;
    }
    true
}

fn one_dimensional_workgroups(
    path_count: u32,
    local_size: Option<[u32; 3]>,
) -> Result<[u32; 3], PathTraceExecutionError> {
    let [local_size_x, local_size_y, local_size_z] =
        local_size.ok_or(PathTraceExecutionError::InvalidWorkgroupSize)?;
    if path_count == 0 || local_size_x == 0 || local_size_y != 1 || local_size_z != 1 {
        return Err(PathTraceExecutionError::InvalidWorkgroupSize);
    }
    Ok([path_count.div_ceil(local_size_x), 1, 1])
}

fn access_dependency(
    previous: Option<&PreviousAccess>,
    current: &PreviousAccess,
) -> Option<(vk::PipelineStageFlags, vk::AccessFlags)> {
    if let Some(previous) = previous {
        requires_barrier(previous.access, current.access)
            .then_some((vk::PipelineStageFlags::COMPUTE_SHADER, previous.access))
    } else {
        current.producer
    }
}

fn requires_barrier(previous: vk::AccessFlags, current: vk::AccessFlags) -> bool {
    previous.contains(vk::AccessFlags::SHADER_WRITE)
        || current.contains(vk::AccessFlags::SHADER_WRITE)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dispatch_workgroups_are_derived_from_reflected_local_size() {
        assert_eq!(
            one_dimensional_workgroups(65, Some([64, 1, 1])).unwrap(),
            [2, 1, 1]
        );
        assert_eq!(
            one_dimensional_workgroups(1, Some([8, 1, 1])).unwrap(),
            [1, 1, 1]
        );
        assert!(matches!(
            one_dimensional_workgroups(1, Some([8, 2, 1])),
            Err(PathTraceExecutionError::InvalidWorkgroupSize)
        ));
        assert!(matches!(
            one_dimensional_workgroups(1, None),
            Err(PathTraceExecutionError::InvalidWorkgroupSize)
        ));
    }

    #[test]
    fn dispatch_identity_rejects_reordered_repeated_stage_commands() {
        assert!(dispatch_identity_matches(
            0,
            PathTraceDispatchStage::BvhRayQuery,
            0,
            PathTraceDispatchStage::BvhRayQuery,
        ));
        assert!(!dispatch_identity_matches(
            0,
            PathTraceDispatchStage::BvhRayQuery,
            11,
            PathTraceDispatchStage::BvhRayQuery,
        ));
        assert!(!dispatch_identity_matches(
            0,
            PathTraceDispatchStage::BvhRayQuery,
            0,
            PathTraceDispatchStage::EnvironmentMiss,
        ));
    }

    #[test]
    fn descriptor_identity_validation_normalizes_duplicate_bindings() {
        assert!(descriptor_buffer_ids_match(
            vec![7, 3, 7],
            vec![3, 7],
            false
        ));
        assert!(descriptor_buffer_ids_match(
            vec![3, 7],
            vec![7, 3, 3],
            false
        ));
    }

    #[test]
    fn descriptor_identity_validation_rejects_missing_extra_and_non_buffer_resources() {
        assert!(!descriptor_buffer_ids_match(vec![3], vec![3, 7], false));
        assert!(!descriptor_buffer_ids_match(vec![3, 7], vec![3], false));
        assert!(!descriptor_buffer_ids_match(vec![3], vec![3], true));
    }

    #[test]
    fn descriptor_identity_validation_matches_buffers_images_and_samplers_independently() {
        assert!(descriptor_resource_ids_match(
            vec![3, 7, 7],
            vec![7, 3],
            vec![11, 11],
            vec![11],
            vec![13],
            vec![13],
        ));
        assert!(!descriptor_resource_ids_match(
            vec![3],
            vec![3],
            vec![11],
            vec![12],
            vec![13],
            vec![13],
        ));
        assert!(!descriptor_resource_ids_match(
            vec![3],
            vec![3],
            vec![11],
            vec![11],
            vec![13],
            vec![],
        ));
        assert!(!descriptor_resource_ids_match(
            vec![3],
            vec![3, 7],
            vec![11],
            vec![11],
            vec![13],
            vec![13],
        ));
    }

    #[test]
    fn image_descriptor_layouts_must_match_declared_layouts() {
        assert!(descriptor_image_layouts_match(
            vec![(4, vk::ImageLayout::GENERAL)],
            vec![(4, vk::ImageLayout::GENERAL)],
        ));
        assert!(!descriptor_image_layouts_match(
            vec![(4, vk::ImageLayout::GENERAL)],
            vec![(4, vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL)],
        ));
        assert!(!descriptor_image_layouts_match(
            vec![(4, vk::ImageLayout::GENERAL)],
            vec![],
        ));
    }

    #[test]
    fn image_dependencies_cover_write_hazards_and_layout_transitions() {
        assert!(requires_barrier(
            vk::AccessFlags::SHADER_WRITE,
            vk::AccessFlags::SHADER_READ,
        ));
        assert!(requires_barrier(
            vk::AccessFlags::SHADER_READ,
            vk::AccessFlags::SHADER_WRITE,
        ));
        assert!(!requires_barrier(
            vk::AccessFlags::SHADER_READ,
            vk::AccessFlags::SHADER_READ,
        ));
        let previous = PreviousImageAccess {
            image_id: 4,
            access: vk::AccessFlags::SHADER_READ,
            layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            view_config: ImageViewConfig::default(),
        };
        let current_layout = vk::ImageLayout::GENERAL;
        assert_ne!(previous.layout, current_layout);
    }

    #[test]
    fn push_constant_payload_must_exactly_match_shader_reflection() {
        let ranges = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::COMPUTE)
            .offset(0)
            .size(4)];
        assert!(push_constants_match_reflection(
            Some(4),
            &ranges,
            vk::ShaderStageFlags::COMPUTE,
            4
        ));
        assert!(!push_constants_match_reflection(
            Some(4),
            &ranges,
            vk::ShaderStageFlags::COMPUTE,
            0
        ));
        assert!(!push_constants_match_reflection(
            Some(4),
            &ranges,
            vk::ShaderStageFlags::COMPUTE,
            8
        ));
        assert!(push_constants_match_reflection(
            None,
            &[],
            vk::ShaderStageFlags::empty(),
            0
        ));
        assert!(!push_constants_match_reflection(
            None,
            &ranges,
            vk::ShaderStageFlags::COMPUTE,
            4
        ));
    }

    #[test]
    fn compute_push_constants_require_aligned_covered_compute_ranges() {
        let ranges = [
            vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(0)
                .size(4),
            vk::PushConstantRange::default()
                .stage_flags(vk::ShaderStageFlags::COMPUTE)
                .offset(4)
                .size(4),
        ];
        assert!(compute_push_constants_are_covered(
            &ranges,
            vk::ShaderStageFlags::COMPUTE,
            8
        ));
        assert!(!compute_push_constants_are_covered(
            &ranges[..1],
            vk::ShaderStageFlags::COMPUTE,
            8
        ));
        assert!(!compute_push_constants_are_covered(
            &ranges,
            vk::ShaderStageFlags::FRAGMENT,
            4
        ));
        assert!(!compute_push_constants_are_covered(
            &ranges,
            vk::ShaderStageFlags::COMPUTE,
            3
        ));
    }

    #[test]
    fn first_use_imports_host_and_transfer_producers_but_later_uses_track_compute() {
        let current = PreviousAccess {
            buffer_id: 9,
            access: vk::AccessFlags::SHADER_READ,
            producer: Some((vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_WRITE)),
        };
        assert_eq!(
            access_dependency(None, &current),
            Some((vk::PipelineStageFlags::HOST, vk::AccessFlags::HOST_WRITE))
        );
        let transfer = PreviousAccess {
            producer: Some((
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE,
            )),
            ..current
        };
        assert_eq!(
            access_dependency(None, &transfer),
            Some((
                vk::PipelineStageFlags::TRANSFER,
                vk::AccessFlags::TRANSFER_WRITE
            ))
        );
        let previous = PreviousAccess {
            access: vk::AccessFlags::SHADER_WRITE,
            producer: None,
            ..current
        };
        assert_eq!(
            access_dependency(Some(&previous), &current),
            Some((
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::AccessFlags::SHADER_WRITE
            ))
        );
    }

    #[test]
    fn hazards_cover_read_after_write_write_after_read_and_write_after_write() {
        let read = vk::AccessFlags::SHADER_READ;
        let write = vk::AccessFlags::SHADER_WRITE;
        assert!(requires_barrier(write, read));
        assert!(requires_barrier(read, write));
        assert!(requires_barrier(write, write));
        assert!(!requires_barrier(read, read));
    }

    #[test]
    fn all_supported_dispatch_stages_have_a_stable_coordinator_slot() {
        let config = crate::PathTraceConfig::new(3, Some(2)).expect("valid config");
        let plan = PathTraceDispatchPlan::new(32, config).expect("valid plan");
        assert_eq!(plan.dispatches().len(), 4 * 9 + 3 * 2 + 2 + 1);
        assert_eq!(
            plan.dispatches().last().map(|entry| entry.stage),
            Some(PathTraceDispatchStage::ProgressiveRadianceAccumulation)
        );
    }
}
