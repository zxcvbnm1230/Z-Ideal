//! Reflected descriptor layouts for every compute stage in the path-tracing plan.
use ash::vk;
use thiserror::Error;
use z_ideal_renderer::{
    BufferDescriptorWrite, CompiledShader, DescriptorLayoutReflectionError, DescriptorPoolConfig,
    DescriptorPoolConfigError, DescriptorResourceLease, DescriptorSetLayoutConfig, VulkanBuffer,
    VulkanDescriptorPool, VulkanDescriptorSet, VulkanDescriptorSetLayout, VulkanError,
    VulkanPipelineLayout, VulkanShaderModule,
};

use crate::{
    PathTraceDispatchPlan, PathTraceDispatchStage, PathTraceResourceAccess,
    VulkanPathQueueResources, compile_bvh_ray_query_shader, compile_path_emissive_hit_mis_shader,
    compile_path_emissive_nee_shader, compile_path_emissive_sample_shader,
    compile_path_environment_miss_mis_shader, compile_path_environment_miss_shader,
    compile_path_environment_nee_shader, compile_path_environment_sample_shader,
    compile_path_queue_step_shader, compile_path_radiance_accumulate_shader,
    compile_path_roulette_shader, compile_progressive_radiance_shader,
    compile_secondary_bounce_shader,
};

/// Errors while compiling and assembling the path-tracing descriptor interfaces.
#[derive(Debug, Error)]
pub enum PathTraceDescriptorLayoutError {
    /// A stage shader failed compilation or SPIR-V reflection.
    #[error(transparent)]
    Shader(#[from] VulkanError),
    /// A shader exposed an incompatible duplicate descriptor binding.
    #[error(transparent)]
    Reflection(#[from] DescriptorLayoutReflectionError),
    /// Host allocation for the fixed descriptor-layout array failed.
    #[error("path-trace descriptor-layout allocation failed")]
    AllocationFailed,
}

/// Semantic identity of a storage buffer in the path-tracing shader ABI.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub enum PathTraceBindingRole {
    BvhNodes,
    Triangles,
    PrimitiveIndices,
    Rays,
    Hits,
    Materials,
    PreviousVertices,
    EmissiveRadiance,
    EnvironmentPixels,
    BounceRadiance,
    EnvironmentCdf,
    /// Environment-proposal random inputs for one planned bounce.
    EnvironmentRandomSamples,
    /// Emissive-proposal random inputs for one planned bounce.
    EmissiveRandomSamples,
    /// BSDF-continuation random inputs for one planned bounce.
    BsdfRandomSamples,
    /// Russian-roulette random inputs for one planned bounce.
    RouletteRandomSamples,
    EnvironmentSamples,
    EmitterIndices,
    EmitterSamples,
    EnvironmentContributions,
    EmissiveContributions,
    /// Completed per-path radiance values consumed by progressive accumulation.
    RadianceSamples,
    SecondaryRays,
    CurrentThroughput,
    CurrentRadiance,
    NextRays,
    NextThroughput,
    NextRadiance,
    InputRays,
    InputThroughput,
    OutputRays,
    OutputThroughput,
    InputRadiance,
    OutputRadiance,
    Accumulations,
    Resolved,
}

/// Shader access required by one semantic descriptor binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathTraceBindingAccess {
    Read,
    Write,
    ReadWrite,
}

/// Semantic resource requirement at a set-zero descriptor binding.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathTraceStageBinding {
    pub binding: u32,
    pub role: PathTraceBindingRole,
    pub access: PathTraceBindingAccess,
}

macro_rules! stage_bindings {
    ($($binding:literal => $role:ident : $access:ident),+ $(,)?) => {
        &[$(PathTraceStageBinding { binding: $binding,
            role: PathTraceBindingRole::$role,
            access: PathTraceBindingAccess::$access }),+]
    };
}

/// Returns semantic roles and shader access qualifiers for every binding in a stage.
/// The mapping follows the named GLSL storage blocks; reflection supplies descriptor types/counts.
#[must_use]
pub fn path_trace_stage_bindings(
    stage: PathTraceDispatchStage,
) -> &'static [PathTraceStageBinding] {
    match stage {
        PathTraceDispatchStage::BvhRayQuery => stage_bindings!(
            0=>BvhNodes:Read, 1=>Triangles:Read, 2=>PrimitiveIndices:Read, 3=>Rays:Read, 4=>Hits:Write),
        PathTraceDispatchStage::EmissiveHitMis => stage_bindings!(
            0=>Triangles:Read, 1=>Rays:Read, 2=>Hits:Read, 3=>Materials:Read,
            4=>PreviousVertices:Read, 5=>EmissiveRadiance:ReadWrite),
        PathTraceDispatchStage::EnvironmentMiss => stage_bindings!(
            0=>Rays:Read, 1=>Hits:Read, 2=>EnvironmentPixels:Read, 3=>BounceRadiance:ReadWrite),
        PathTraceDispatchStage::EnvironmentMissMis => stage_bindings!(
            0=>Rays:Read, 1=>Hits:Read, 2=>PreviousVertices:Read,
            3=>BounceRadiance:ReadWrite, 4=>EnvironmentCdf:Read),
        PathTraceDispatchStage::EnvironmentSample => stage_bindings!(
            0=>EnvironmentPixels:Read, 1=>EnvironmentCdf:Read, 2=>EnvironmentRandomSamples:Read, 3=>EnvironmentSamples:Write),
        PathTraceDispatchStage::EmissiveSample => stage_bindings!(
            0=>Triangles:Read, 1=>Materials:Read, 2=>EmissiveRandomSamples:Read,
            3=>EmitterIndices:Read, 4=>EmitterSamples:Write),
        PathTraceDispatchStage::EnvironmentNee => stage_bindings!(
            0=>Triangles:Read, 1=>Rays:Read, 2=>Hits:Read, 3=>Materials:Read,
            4=>BvhNodes:Read, 5=>PrimitiveIndices:Read, 6=>EnvironmentSamples:Read, 7=>EnvironmentContributions:Write),
        PathTraceDispatchStage::EmissiveNee => stage_bindings!(
            0=>Triangles:Read, 1=>Rays:Read, 2=>Hits:Read, 3=>Materials:Read,
            4=>BvhNodes:Read, 5=>PrimitiveIndices:Read, 6=>EmitterSamples:Read, 7=>EmissiveContributions:Write),
        PathTraceDispatchStage::PathRadianceAccumulate => stage_bindings!(
            0=>BounceRadiance:Read, 1=>EmissiveRadiance:Read,
            2=>EnvironmentContributions:Read, 3=>EmissiveContributions:Read,
            4=>CurrentThroughput:Read, 5=>CurrentRadiance:ReadWrite),
        PathTraceDispatchStage::SecondaryBounce => stage_bindings!(
            0=>Triangles:Read, 1=>Rays:Read, 2=>Hits:Read, 3=>Materials:Read,
            4=>BsdfRandomSamples:Read, 5=>SecondaryRays:Write, 6=>PreviousVertices:Write),
        PathTraceDispatchStage::PathQueueAdvance => stage_bindings!(
            0=>SecondaryRays:Read, 1=>CurrentThroughput:Read, 2=>BounceRadiance:Read,
            3=>CurrentRadiance:Read, 4=>NextRays:Write, 5=>NextThroughput:Write, 6=>NextRadiance:Write),
        PathTraceDispatchStage::RussianRoulette => stage_bindings!(
            0=>InputRays:Read, 1=>InputThroughput:Read, 2=>RouletteRandomSamples:Read,
            3=>OutputRays:Write, 4=>OutputThroughput:Write, 5=>InputRadiance:Read, 6=>OutputRadiance:Write),
        PathTraceDispatchStage::ProgressiveRadianceAccumulation => stage_bindings!(
            0=>RadianceSamples:Read, 1=>Accumulations:ReadWrite, 2=>Resolved:Write),
    }
}

/// Caller-provided semantic resource for one stage.
#[derive(Clone, Copy)]
pub struct PathTraceBufferBinding<'resource, 'device> {
    pub role: PathTraceBindingRole,
    pub buffer: &'resource VulkanBuffer<'device>,
    pub producer: PathTraceResourceProducer,
}

/// Producer that initialized a stage buffer before its first GPU use.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PathTraceResourceProducer {
    /// No external producer dependency is declared.
    #[default]
    None,
    /// The buffer was most recently written by the host.
    HostWrite,
    /// The buffer was most recently written by a transfer command.
    TransferWrite,
}

impl<'resource, 'device> PathTraceBufferBinding<'resource, 'device> {
    /// Declares a semantic resource without an external first-use producer.
    #[must_use]
    pub const fn new(role: PathTraceBindingRole, buffer: &'resource VulkanBuffer<'device>) -> Self {
        Self {
            role,
            buffer,
            producer: PathTraceResourceProducer::None,
        }
    }

    /// Declares a semantic resource whose initial contents came from the host.
    #[must_use]
    pub const fn after_host_write(
        role: PathTraceBindingRole,
        buffer: &'resource VulkanBuffer<'device>,
    ) -> Self {
        Self {
            role,
            buffer,
            producer: PathTraceResourceProducer::HostWrite,
        }
    }

    /// Declares a semantic resource whose initial contents came from a transfer upload.
    #[must_use]
    pub const fn after_transfer_write(
        role: PathTraceBindingRole,
        buffer: &'resource VulkanBuffer<'device>,
    ) -> Self {
        Self {
            role,
            buffer,
            producer: PathTraceResourceProducer::TransferWrite,
        }
    }
}

/// Errors while resolving semantic resources for a stage.
#[derive(Debug, Error)]
pub enum PathTraceStageResourcesError {
    #[error("path-tracing stage resource roles do not exactly match its shader ABI")]
    RoleMismatch,
    #[error("path-tracing semantic schema does not match the reflected descriptor layout")]
    SchemaMismatch,
    #[error("path-tracing plan dispatch does not match the stage or persistent queue")]
    InvalidPlanDispatch,
    #[error("scene resource duplicates a queue-owned semantic role")]
    QueueRoleConflict,
    #[error("scene resource map contains a duplicate semantic role")]
    DuplicateSceneRole,
    #[error("scene resource map contains a role owned by the persistent path queue")]
    QueueOwnedSceneRole,
    #[error("scene resource map is missing a resource required by a planned stage")]
    MissingSceneRole,
    #[error("scene resource map allocation failed")]
    AllocationFailed,
}

/// Caller-owned, stage-independent scene and sampling buffers.
///
/// The map is built once for a render invocation. Each planned stage selects only
/// the semantic roles in its reflected ABI; ping-pong rays, throughput, radiance,
/// and the other persistent queue buffers are supplied by
/// [`VulkanPathQueueResources`] instead. This prevents callers from repeatedly
/// rebuilding subtly different per-stage slices or accidentally overriding queue
/// parity with an unrelated buffer.
pub struct PathTraceSceneBindings<'resource, 'device> {
    resources: Vec<PathTraceBufferBinding<'resource, 'device>>,
}

impl<'resource, 'device> PathTraceSceneBindings<'resource, 'device> {
    /// Validates and retains a unique map of all non-queue path-tracing resources.
    pub fn new(
        resources: &[PathTraceBufferBinding<'resource, 'device>],
    ) -> Result<Self, PathTraceStageResourcesError> {
        let mut retained = Vec::new();
        retained
            .try_reserve_exact(resources.len())
            .map_err(|_| PathTraceStageResourcesError::AllocationFailed)?;
        for (index, resource) in resources.iter().enumerate() {
            if is_queue_owned_role(resource.role) {
                return Err(PathTraceStageResourcesError::QueueOwnedSceneRole);
            }
            if resources[..index]
                .iter()
                .any(|previous| previous.role == resource.role)
            {
                return Err(PathTraceStageResourcesError::DuplicateSceneRole);
            }
            retained.push(*resource);
        }
        Ok(Self {
            resources: retained,
        })
    }

    /// Returns the number of distinct caller-owned scene/sampling resources.
    #[must_use]
    pub fn len(&self) -> usize {
        self.resources.len()
    }

    /// Whether the scene resource map is empty.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.resources.is_empty()
    }
}

fn is_queue_owned_role(role: PathTraceBindingRole) -> bool {
    matches!(
        role,
        PathTraceBindingRole::EnvironmentRandomSamples
            | PathTraceBindingRole::EmissiveRandomSamples
            | PathTraceBindingRole::BsdfRandomSamples
            | PathTraceBindingRole::RouletteRandomSamples
            | PathTraceBindingRole::Rays
            | PathTraceBindingRole::PreviousVertices
            | PathTraceBindingRole::BounceRadiance
            | PathTraceBindingRole::RadianceSamples
            | PathTraceBindingRole::SecondaryRays
            | PathTraceBindingRole::CurrentThroughput
            | PathTraceBindingRole::CurrentRadiance
            | PathTraceBindingRole::NextRays
            | PathTraceBindingRole::NextThroughput
            | PathTraceBindingRole::NextRadiance
            | PathTraceBindingRole::InputRays
            | PathTraceBindingRole::InputThroughput
            | PathTraceBindingRole::InputRadiance
            | PathTraceBindingRole::OutputRays
            | PathTraceBindingRole::OutputThroughput
            | PathTraceBindingRole::OutputRadiance
    )
}

/// Validated, binding-ordered resources and hazard declarations for one stage.
pub struct PathTraceStageResources<'resource, 'device> {
    stage: PathTraceDispatchStage,
    accesses: Vec<crate::PathTraceResourceAccess<'resource, 'device>>,
}

impl<'resource, 'device> PathTraceStageResources<'resource, 'device> {
    /// Resolves one planned dispatch from a shared scene map and persistent queues.
    ///
    /// Every non-queue role required by the stage must appear exactly once in
    /// `scene`. Queue-owned roles are selected from the dispatch's input/output
    /// parity and cannot be overridden by the scene map. Extra scene roles are
    /// allowed because they may be consumed by other stages in the same plan.
    pub fn from_plan_dispatch_with_scene(
        stage: PathTraceDispatchStage,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        layouts: &PathTraceDescriptorLayoutSet,
        queues: &'resource VulkanPathQueueResources<'device>,
        scene: &PathTraceSceneBindings<'resource, 'device>,
    ) -> Result<Self, PathTraceStageResourcesError> {
        let schema = path_trace_stage_bindings(stage);
        let mut stage_resources = Vec::new();
        stage_resources
            .try_reserve_exact(schema.len())
            .map_err(|_| PathTraceStageResourcesError::AllocationFailed)?;
        for requirement in schema {
            if is_queue_owned_role(requirement.role) {
                continue;
            }
            let resource = scene
                .resources
                .iter()
                .find(|resource| resource.role == requirement.role)
                .ok_or(PathTraceStageResourcesError::MissingSceneRole)?;
            stage_resources.push(*resource);
        }
        Self::from_plan_dispatch(
            stage,
            plan,
            dispatch_index,
            layouts,
            queues,
            &stage_resources,
        )
    }

    /// Resolves scene resources and automatically sources ping-pong resources from the plan.
    ///
    /// The plan entry selects the active input/output queue slots. Queue-owned
    /// roles are inserted here; the caller supplies only scene, sampling, and
    /// accumulation resources in scene_resources.
    pub fn from_plan_dispatch(
        stage: PathTraceDispatchStage,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        layouts: &PathTraceDescriptorLayoutSet,
        queues: &'resource VulkanPathQueueResources<'device>,
        scene_resources: &[PathTraceBufferBinding<'resource, 'device>],
    ) -> Result<Self, PathTraceStageResourcesError> {
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(PathTraceStageResourcesError::InvalidPlanDispatch)?;
        if dispatch.stage != stage
            || plan.path_count() != queues.path_count()
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer > 1
        {
            return Err(PathTraceStageResourcesError::InvalidPlanDispatch);
        }
        let mut resources =
            Vec::with_capacity(scene_resources.len() + path_trace_stage_bindings(stage).len());
        resources.extend_from_slice(scene_resources);
        let mut push = |role, buffer| {
            if resources.iter().any(|item| item.role == role) {
                return Err(PathTraceStageResourcesError::QueueRoleConflict);
            }
            resources.push(PathTraceBufferBinding::new(role, buffer));
            Ok(())
        };
        let input = queues
            .slot(dispatch.input_ray_buffer)
            .ok_or(PathTraceStageResourcesError::InvalidPlanDispatch)?;
        match stage {
            PathTraceDispatchStage::EnvironmentSample => push(
                PathTraceBindingRole::EnvironmentRandomSamples,
                queues
                    .environment_samples_for_bounce(dispatch.bounce_index)
                    .ok_or(PathTraceStageResourcesError::InvalidPlanDispatch)?,
            )?,
            PathTraceDispatchStage::EmissiveSample => push(
                PathTraceBindingRole::EmissiveRandomSamples,
                queues
                    .emissive_samples_for_bounce(dispatch.bounce_index)
                    .ok_or(PathTraceStageResourcesError::InvalidPlanDispatch)?,
            )?,
            PathTraceDispatchStage::SecondaryBounce => push(
                PathTraceBindingRole::BsdfRandomSamples,
                queues
                    .bsdf_samples_for_bounce(dispatch.bounce_index)
                    .ok_or(PathTraceStageResourcesError::InvalidPlanDispatch)?,
            )?,
            PathTraceDispatchStage::RussianRoulette => push(
                PathTraceBindingRole::RouletteRandomSamples,
                queues
                    .roulette_samples_for_bounce(dispatch.bounce_index)
                    .ok_or(PathTraceStageResourcesError::InvalidPlanDispatch)?,
            )?,
            _ => {}
        }
        match stage {
            PathTraceDispatchStage::BvhRayQuery
            | PathTraceDispatchStage::EmissiveHitMis
            | PathTraceDispatchStage::EnvironmentMiss
            | PathTraceDispatchStage::EnvironmentMissMis
            | PathTraceDispatchStage::EnvironmentNee
            | PathTraceDispatchStage::EmissiveNee
            | PathTraceDispatchStage::SecondaryBounce => {
                push(PathTraceBindingRole::Rays, input.rays())?
            }
            _ => {}
        }
        match stage {
            PathTraceDispatchStage::EnvironmentMiss
            | PathTraceDispatchStage::EnvironmentMissMis
            | PathTraceDispatchStage::PathQueueAdvance
            | PathTraceDispatchStage::PathRadianceAccumulate => push(
                PathTraceBindingRole::BounceRadiance,
                queues.bounce_radiance(),
            )?,
            _ => {}
        }
        match stage {
            PathTraceDispatchStage::EmissiveHitMis | PathTraceDispatchStage::EnvironmentMissMis => {
                push(
                    PathTraceBindingRole::PreviousVertices,
                    queues.previous_vertices(),
                )?;
            }
            PathTraceDispatchStage::PathRadianceAccumulate => {
                push(PathTraceBindingRole::CurrentThroughput, input.throughput())?;
                push(PathTraceBindingRole::CurrentRadiance, input.radiance())?;
            }
            PathTraceDispatchStage::SecondaryBounce => {
                push(PathTraceBindingRole::SecondaryRays, queues.secondary_rays())?;
                push(
                    PathTraceBindingRole::PreviousVertices,
                    queues.previous_vertices(),
                )?
            }
            PathTraceDispatchStage::PathQueueAdvance => {
                let output = queues
                    .slot(dispatch.output_ray_buffer)
                    .ok_or(PathTraceStageResourcesError::InvalidPlanDispatch)?;
                push(PathTraceBindingRole::SecondaryRays, queues.secondary_rays())?;
                push(PathTraceBindingRole::CurrentThroughput, input.throughput())?;
                push(PathTraceBindingRole::CurrentRadiance, input.radiance())?;
                push(PathTraceBindingRole::NextRays, output.rays())?;
                push(PathTraceBindingRole::NextThroughput, output.throughput())?;
                push(PathTraceBindingRole::NextRadiance, output.radiance())?;
            }
            PathTraceDispatchStage::RussianRoulette => {
                let output = queues
                    .slot(dispatch.output_ray_buffer)
                    .ok_or(PathTraceStageResourcesError::InvalidPlanDispatch)?;
                if dispatch.input_ray_buffer == dispatch.output_ray_buffer {
                    return Err(PathTraceStageResourcesError::InvalidPlanDispatch);
                }
                push(PathTraceBindingRole::InputRays, input.rays())?;
                push(PathTraceBindingRole::InputThroughput, input.throughput())?;
                push(PathTraceBindingRole::InputRadiance, input.radiance())?;
                push(PathTraceBindingRole::OutputRays, output.rays())?;
                push(PathTraceBindingRole::OutputThroughput, output.throughput())?;
                push(PathTraceBindingRole::OutputRadiance, output.radiance())?;
            }
            PathTraceDispatchStage::ProgressiveRadianceAccumulation => {
                if dispatch.output_ray_buffer != dispatch.input_ray_buffer {
                    return Err(PathTraceStageResourcesError::InvalidPlanDispatch);
                }
                push(PathTraceBindingRole::RadianceSamples, input.radiance())?;
            }
            _ => {}
        }
        Self::new(stage, layouts, &resources)
    }

    /// Resolves each required semantic role to exactly one caller-owned buffer.
    pub fn new(
        stage: PathTraceDispatchStage,
        layouts: &PathTraceDescriptorLayoutSet,
        resources: &[PathTraceBufferBinding<'resource, 'device>],
    ) -> Result<Self, PathTraceStageResourcesError> {
        let schema = path_trace_stage_bindings(stage);
        let reflected = &layouts.layout(stage).bindings;
        if reflected.len() != schema.len()
            || schema
                .iter()
                .enumerate()
                .any(|(i, item)| reflected[i].binding != item.binding)
        {
            return Err(PathTraceStageResourcesError::SchemaMismatch);
        }
        if resources.len() != schema.len()
            || resources.iter().enumerate().any(|(i, item)| {
                resources[..i].iter().any(|prior| prior.role == item.role)
                    || !schema.iter().any(|required| required.role == item.role)
            })
        {
            return Err(PathTraceStageResourcesError::RoleMismatch);
        }
        let mut accesses = Vec::with_capacity(schema.len());
        for requirement in schema {
            let resource = resources
                .iter()
                .find(|item| item.role == requirement.role)
                .ok_or(PathTraceStageResourcesError::RoleMismatch)?;
            let access = match (requirement.access, resource.producer) {
                (PathTraceBindingAccess::Read, PathTraceResourceProducer::None) => {
                    crate::PathTraceResourceAccess::read(resource.buffer)
                }
                (PathTraceBindingAccess::Write, PathTraceResourceProducer::None) => {
                    crate::PathTraceResourceAccess::write(resource.buffer)
                }
                (PathTraceBindingAccess::ReadWrite, PathTraceResourceProducer::None) => {
                    crate::PathTraceResourceAccess::read_write(resource.buffer)
                }
                (PathTraceBindingAccess::Read, PathTraceResourceProducer::HostWrite) => {
                    crate::PathTraceResourceAccess::read_after_host_write(resource.buffer)
                }
                (PathTraceBindingAccess::Write, PathTraceResourceProducer::HostWrite) => {
                    crate::PathTraceResourceAccess::write_after_host_write(resource.buffer)
                }
                (PathTraceBindingAccess::ReadWrite, PathTraceResourceProducer::HostWrite) => {
                    crate::PathTraceResourceAccess::read_write_after_host_write(resource.buffer)
                }
                (PathTraceBindingAccess::Read, PathTraceResourceProducer::TransferWrite) => {
                    crate::PathTraceResourceAccess::read_after_transfer_write(resource.buffer)
                }
                (PathTraceBindingAccess::Write, PathTraceResourceProducer::TransferWrite) => {
                    crate::PathTraceResourceAccess::write_after_transfer_write(resource.buffer)
                }
                (PathTraceBindingAccess::ReadWrite, PathTraceResourceProducer::TransferWrite) => {
                    crate::PathTraceResourceAccess::read_write_after_transfer_write(resource.buffer)
                }
            };
            accesses.push(access);
        }
        Ok(Self { stage, accesses })
    }

    #[must_use]
    pub const fn stage(&self) -> PathTraceDispatchStage {
        self.stage
    }

    /// Returns access declarations in descriptor binding order.
    #[must_use]
    pub fn accesses(&self) -> &[crate::PathTraceResourceAccess<'resource, 'device>] {
        &self.accesses
    }
}

/// Errors while allocating or writing one stage's storage-buffer descriptors.
#[derive(Debug, Error)]
pub enum PathTraceStageDescriptorError {
    /// The supplied Vulkan layout does not match the selected reflected stage ABI.
    #[error("Vulkan descriptor-set layout does not match the selected path-trace stage")]
    LayoutMismatch,
    /// The stage ABI contains a descriptor type or array shape unsupported by this writer.
    #[error("path-trace stage descriptor ABI is not a scalar storage-buffer layout")]
    UnsupportedDescriptorAbi,
    /// The number of buffers does not match the reflected binding count.
    #[error("path-trace stage requires exactly one buffer for every reflected binding")]
    BufferCountMismatch,
    /// Descriptor allocation or update failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Owns one descriptor set whose ABI is tied to a specific planned path stage.
///
/// Buffer arguments to write_buffers follow ascending reflected binding number.
/// This removes hand-written descriptor write arrays while keeping the semantic
/// resource-to-binding mapping explicit at the call site.
pub struct VulkanPathTraceStageDescriptorSet<'pool, 'layout, 'device> {
    stage: PathTraceDispatchStage,
    set: VulkanDescriptorSet<'pool, 'layout, 'device>,
}

impl<'pool, 'layout, 'device> VulkanPathTraceStageDescriptorSet<'pool, 'layout, 'device> {
    /// Allocates a descriptor set after matching its Vulkan layout to the compiled stage ABI.
    pub fn new(
        stage: PathTraceDispatchStage,
        layouts: &PathTraceDescriptorLayoutSet,
        pool: &'pool VulkanDescriptorPool<'device>,
        layout: &'layout VulkanDescriptorSetLayout<'device>,
    ) -> Result<Self, PathTraceStageDescriptorError> {
        let expected = layouts.layout(stage);
        if layout.config() != expected {
            return Err(PathTraceStageDescriptorError::LayoutMismatch);
        }
        validate_storage_buffer_stage_layout(expected)?;
        Ok(Self {
            stage,
            set: pool.allocate_set(layout)?,
        })
    }

    /// Returns the stage this set is permanently associated with.
    #[must_use]
    pub const fn stage(&self) -> PathTraceDispatchStage {
        self.stage
    }

    /// Writes descriptors from a validated semantic resource map for this stage.
    pub fn write_stage_resources<'set, 'resource: 'set>(
        &'set mut self,
        layouts: &PathTraceDescriptorLayoutSet,
        resources: &'resource PathTraceStageResources<'resource, 'device>,
    ) -> Result<
        DescriptorResourceLease<'set, 'resource, 'resource, 'pool, 'layout, 'device>,
        PathTraceStageDescriptorError,
    > {
        if resources.stage() != self.stage {
            return Err(PathTraceStageDescriptorError::LayoutMismatch);
        }
        self.write_resources(layouts, resources.accesses())
    }

    /// Writes descriptors directly from the same ordered access declarations used by the coordinator.
    ///
    /// This keeps descriptor identity and hazard declarations coupled: each access
    /// entry supplies both the buffer bound at that reflected binding and its declared
    /// shader access. The caller passes this exact access slice to the execution command.
    pub fn write_resources<'set, 'resource: 'set>(
        &'set mut self,
        layouts: &PathTraceDescriptorLayoutSet,
        resources: &'resource [PathTraceResourceAccess<'resource, 'device>],
    ) -> Result<
        DescriptorResourceLease<'set, 'resource, 'resource, 'pool, 'layout, 'device>,
        PathTraceStageDescriptorError,
    > {
        let buffers: Vec<_> = resources
            .iter()
            .map(PathTraceResourceAccess::buffer)
            .collect();
        self.write_buffers(layouts, &buffers)
    }

    /// Rewrites every scalar storage-buffer binding and returns a resource-retaining lease.
    ///
    /// Input order is ascending binding order in the reflected stage layout. The
    /// renderer validates usage, range, device identity, and complete coverage;
    /// the lease retains every buffer until the consuming submission completes.
    pub fn write_buffers<'set, 'resource: 'set>(
        &'set mut self,
        layouts: &PathTraceDescriptorLayoutSet,
        buffers: &[&'resource VulkanBuffer<'device>],
    ) -> Result<
        DescriptorResourceLease<'set, 'resource, 'resource, 'pool, 'layout, 'device>,
        PathTraceStageDescriptorError,
    > {
        let expected = layouts.layout(self.stage);
        validate_storage_buffer_stage_layout(expected)?;
        if buffers.len() != expected.bindings.len() {
            return Err(PathTraceStageDescriptorError::BufferCountMismatch);
        }
        let writes: Vec<_> = expected
            .bindings
            .iter()
            .zip(buffers)
            .map(|(binding, buffer)| BufferDescriptorWrite {
                binding: binding.binding,
                array_element: 0,
                buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            })
            .collect();
        Ok(self.set.write_buffer_descriptors(&writes)?)
    }
}

/// Errors while constructing the plan-sized descriptor-pool and set arena.
#[derive(Debug, Error)]
pub enum PathTraceDescriptorPoolsError {
    /// A stage's exact pool capacity could not be derived.
    #[error(transparent)]
    PoolConfig(#[from] DescriptorPoolConfigError),
    /// Vulkan pool or descriptor-set allocation failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
    /// A stage descriptor set failed ABI validation.
    #[error(transparent)]
    StageDescriptor(#[from] PathTraceStageDescriptorError),
    /// Host allocation for plan-ordered descriptor sets failed.
    #[error("path-trace descriptor-set arena allocation failed")]
    AllocationFailed,
    /// A planned dispatch did not have a corresponding non-empty stage pool.
    #[error("path-trace descriptor pool is missing for a planned stage")]
    MissingStagePool,
}

/// Owns one descriptor pool per stage, sized for every occurrence in a plan.
///
/// The pool set is retained for the full render invocation. Descriptor sets
/// allocated from it are returned in dispatch-plan order and borrow both this
/// pool set and the caller's Vulkan descriptor-layout array. Descriptor resource
/// leases must still be bound into the command recording so their buffers remain
/// alive until the submission fence completes.
pub struct VulkanPathTraceDescriptorPools<'device> {
    pools: [Option<VulkanDescriptorPool<'device>>; crate::PATH_TRACE_STAGE_COUNT],
}

impl<'device> VulkanPathTraceDescriptorPools<'device> {
    /// Creates exact-capacity pools for all stages used by `plan`.
    pub fn new(
        device: &'device z_ideal_renderer::VulkanDevice,
        layouts: &PathTraceDescriptorLayoutSet,
        plan: &PathTraceDispatchPlan,
    ) -> Result<Self, PathTraceDescriptorPoolsError> {
        let mut pools = Vec::new();
        pools
            .try_reserve_exact(crate::PATH_TRACE_STAGE_COUNT)
            .map_err(|_| PathTraceDescriptorPoolsError::AllocationFailed)?;
        for stage in PathTraceDispatchStage::ALL {
            let pool = match layouts.pool_config_for_plan(stage, plan)? {
                Some(config) => Some(VulkanDescriptorPool::new(device, config)?),
                None => None,
            };
            pools.push(pool);
        }
        let pools = pools
            .try_into()
            .map_err(|_| PathTraceDescriptorPoolsError::AllocationFailed)?;
        Ok(Self { pools })
    }

    /// Returns the pool for a stage, or None when the plan has no such dispatch.
    #[must_use]
    pub fn pool(&self, stage: PathTraceDispatchStage) -> Option<&VulkanDescriptorPool<'device>> {
        self.pools[stage.pipeline_index()].as_ref()
    }

    /// Allocates one stage descriptor set for every planned dispatch, in plan order.
    pub fn allocate_plan_sets<'pool, 'layout>(
        &'pool self,
        layouts: &PathTraceDescriptorLayoutSet,
        vulkan_layouts: &'layout [VulkanDescriptorSetLayout<'device>;
                     crate::PATH_TRACE_STAGE_COUNT],
        plan: &PathTraceDispatchPlan,
    ) -> Result<
        Vec<VulkanPathTraceStageDescriptorSet<'pool, 'layout, 'device>>,
        PathTraceDescriptorPoolsError,
    > {
        let mut sets = Vec::new();
        sets.try_reserve_exact(plan.dispatches().len())
            .map_err(|_| PathTraceDescriptorPoolsError::AllocationFailed)?;
        for dispatch in plan.dispatches() {
            let pool = self
                .pool(dispatch.stage)
                .ok_or(PathTraceDescriptorPoolsError::MissingStagePool)?;
            let layout = &vulkan_layouts[dispatch.stage.pipeline_index()];
            sets.push(VulkanPathTraceStageDescriptorSet::new(
                dispatch.stage,
                layouts,
                pool,
                layout,
            )?);
        }
        Ok(sets)
    }
}

fn validate_storage_buffer_stage_layout(
    layout: &DescriptorSetLayoutConfig,
) -> Result<(), PathTraceStageDescriptorError> {
    if layout.bindings.is_empty()
        || layout.bindings.iter().any(|binding| {
            binding.descriptor_type != vk::DescriptorType::STORAGE_BUFFER
                || binding.descriptor_count != 1
                || !binding.stage_flags.contains(vk::ShaderStageFlags::COMPUTE)
        })
    {
        return Err(PathTraceStageDescriptorError::UnsupportedDescriptorAbi);
    }
    Ok(())
}

/// All set-zero descriptor layouts in stable path-stage order.
///
/// These are generated from the exact compiled stage shaders. They describe
/// descriptor interfaces only; scene resources, descriptor writes, and access
/// declarations are still supplied by the executor.
#[derive(Debug, Clone)]
pub struct PathTraceDescriptorLayoutSet {
    layouts: [DescriptorSetLayoutConfig; crate::PATH_TRACE_STAGE_COUNT],
}

impl PathTraceDescriptorLayoutSet {
    /// Compiles every actual path stage shader and derives its set-zero layout.
    pub fn compile() -> Result<Self, PathTraceDescriptorLayoutError> {
        let shaders: [Result<CompiledShader, VulkanError>; crate::PATH_TRACE_STAGE_COUNT] = [
            compile_bvh_ray_query_shader(),
            compile_path_emissive_hit_mis_shader(),
            compile_path_environment_miss_shader(),
            compile_path_environment_miss_mis_shader(),
            compile_path_environment_sample_shader(),
            compile_path_emissive_sample_shader(),
            compile_path_environment_nee_shader(),
            compile_path_emissive_nee_shader(),
            compile_path_radiance_accumulate_shader(),
            compile_secondary_bounce_shader(),
            compile_path_queue_step_shader(),
            compile_path_roulette_shader(),
            compile_progressive_radiance_shader(),
        ];

        let mut layouts: [DescriptorSetLayoutConfig; crate::PATH_TRACE_STAGE_COUNT] =
            std::array::from_fn(|_| DescriptorSetLayoutConfig {
                bindings: Vec::new(),
            });
        for (index, shader) in shaders.into_iter().enumerate() {
            let shader = shader?;
            layouts[index] =
                DescriptorSetLayoutConfig::from_shader_reflections([shader.reflection()], 0)?;
        }
        Ok(Self { layouts })
    }

    /// Creates the thirteen Vulkan descriptor-set layouts in stable stage order.
    pub fn create_vulkan_layouts<'device>(
        &self,
        device: &'device z_ideal_renderer::VulkanDevice,
    ) -> Result<
        [VulkanDescriptorSetLayout<'device>; crate::PATH_TRACE_STAGE_COUNT],
        PathTraceDescriptorLayoutError,
    > {
        let mut layouts = Vec::new();
        layouts
            .try_reserve_exact(crate::PATH_TRACE_STAGE_COUNT)
            .map_err(|_| PathTraceDescriptorLayoutError::AllocationFailed)?;
        for config in &self.layouts {
            layouts.push(VulkanDescriptorSetLayout::new(device, config.clone())?);
        }
        layouts
            .try_into()
            .map_err(|_| PathTraceDescriptorLayoutError::AllocationFailed)
    }

    /// Creates one pipeline layout per stage, including each shader's reflected push-constant range.
    ///
    /// The returned layouts borrow `vulkan_layouts`; keep that array alive until
    /// every pipeline created from these layouts has been destroyed.
    pub fn create_pipeline_layouts<'layout>(
        &self,
        device: &'layout z_ideal_renderer::VulkanDevice,
        vulkan_layouts: &'layout [VulkanDescriptorSetLayout<'layout>;
                     crate::PATH_TRACE_STAGE_COUNT],
        shaders: &[VulkanShaderModule<'layout>; crate::PATH_TRACE_STAGE_COUNT],
    ) -> Result<
        [VulkanPipelineLayout<'layout, 'layout>; crate::PATH_TRACE_STAGE_COUNT],
        PathTraceDescriptorLayoutError,
    > {
        let mut pipeline_layouts = Vec::new();
        pipeline_layouts
            .try_reserve_exact(crate::PATH_TRACE_STAGE_COUNT)
            .map_err(|_| PathTraceDescriptorLayoutError::AllocationFailed)?;
        for (descriptor_layout, shader) in vulkan_layouts.iter().zip(shaders) {
            let push_ranges = shader
                .reflection()
                .push_constant_size
                .map(|size| {
                    vec![
                        vk::PushConstantRange::default()
                            .offset(0)
                            .size(size)
                            .stage_flags(vk::ShaderStageFlags::COMPUTE),
                    ]
                })
                .unwrap_or_default();
            pipeline_layouts.push(VulkanPipelineLayout::new(
                device,
                &[descriptor_layout],
                &push_ranges,
            )?);
        }
        pipeline_layouts
            .try_into()
            .map_err(|_| PathTraceDescriptorLayoutError::AllocationFailed)
    }

    /// Returns the set-zero descriptor layout for one planned stage.
    #[must_use]
    pub fn layout(&self, stage: PathTraceDispatchStage) -> &DescriptorSetLayoutConfig {
        &self.layouts[stage.pipeline_index()]
    }

    /// Returns the layouts in the same stable order as the 13 stage pipelines.
    #[must_use]
    pub fn layouts(&self) -> &[DescriptorSetLayoutConfig; crate::PATH_TRACE_STAGE_COUNT] {
        &self.layouts
    }

    /// Derives exact descriptor-pool capacity for every occurrence of a stage in a plan.
    ///
    /// Returns None when the plan contains no dispatch for this stage (for
    /// example, Russian roulette when the feature is disabled).
    pub fn pool_config_for_plan(
        &self,
        stage: PathTraceDispatchStage,
        plan: &PathTraceDispatchPlan,
    ) -> Result<Option<DescriptorPoolConfig>, DescriptorPoolConfigError> {
        let count = plan.stage_dispatch_count(stage);
        if count == 0 {
            return Ok(None);
        }
        let max_sets =
            u32::try_from(count).map_err(|_| DescriptorPoolConfigError::CapacityOverflow)?;
        Ok(Some(self.pool_config(stage, max_sets)?))
    }

    /// Derives pool capacity for multiple copies of the selected stage layout.
    pub fn pool_config(
        &self,
        stage: PathTraceDispatchStage,
        max_sets: u32,
    ) -> Result<DescriptorPoolConfig, DescriptorPoolConfigError> {
        DescriptorPoolConfig::for_layout(self.layout(stage), max_sets)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;

    #[test]
    fn stage_layout_validation_accepts_only_scalar_compute_storage_buffers() {
        let valid = DescriptorSetLayoutConfig {
            bindings: vec![z_ideal_renderer::DescriptorBinding {
                binding: 0,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::COMPUTE,
            }],
        };
        assert!(validate_storage_buffer_stage_layout(&valid).is_ok());
        let image = DescriptorSetLayoutConfig {
            bindings: vec![z_ideal_renderer::DescriptorBinding {
                binding: 0,
                descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::COMPUTE,
            }],
        };
        assert!(matches!(
            validate_storage_buffer_stage_layout(&image),
            Err(PathTraceStageDescriptorError::UnsupportedDescriptorAbi)
        ));
        let array = DescriptorSetLayoutConfig {
            bindings: vec![z_ideal_renderer::DescriptorBinding {
                binding: 0,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 2,
                stage_flags: vk::ShaderStageFlags::COMPUTE,
            }],
        };
        assert!(matches!(
            validate_storage_buffer_stage_layout(&array),
            Err(PathTraceStageDescriptorError::UnsupportedDescriptorAbi)
        ));
    }

    #[test]
    fn semantic_stage_schemas_match_every_reflected_binding() {
        let layouts = PathTraceDescriptorLayoutSet::compile().expect("compile stage layouts");
        let stages = [
            PathTraceDispatchStage::BvhRayQuery,
            PathTraceDispatchStage::EmissiveHitMis,
            PathTraceDispatchStage::EnvironmentMiss,
            PathTraceDispatchStage::EnvironmentMissMis,
            PathTraceDispatchStage::EnvironmentSample,
            PathTraceDispatchStage::EmissiveSample,
            PathTraceDispatchStage::EnvironmentNee,
            PathTraceDispatchStage::EmissiveNee,
            PathTraceDispatchStage::PathRadianceAccumulate,
            PathTraceDispatchStage::SecondaryBounce,
            PathTraceDispatchStage::PathQueueAdvance,
            PathTraceDispatchStage::RussianRoulette,
            PathTraceDispatchStage::ProgressiveRadianceAccumulation,
        ];
        assert_eq!(
            path_trace_stage_bindings(PathTraceDispatchStage::SecondaryBounce)[4].role,
            PathTraceBindingRole::BsdfRandomSamples,
            "secondary-bounce input is the bounce-local BSDF random stream",
        );
        assert_eq!(
            path_trace_stage_bindings(PathTraceDispatchStage::ProgressiveRadianceAccumulation)[0]
                .role,
            PathTraceBindingRole::RadianceSamples,
            "progressive accumulation consumes completed radiance samples",
        );
        for stage in stages {
            let schema = path_trace_stage_bindings(stage);
            assert_eq!(
                schema.len(),
                layouts.layout(stage).bindings.len(),
                "{stage:?}"
            );
            for (index, binding) in schema.iter().enumerate() {
                assert_eq!(binding.binding, index as u32, "{stage:?}");
                assert_eq!(
                    layouts.layout(stage).bindings[index].binding,
                    binding.binding
                );
            }
            for (index, binding) in schema.iter().enumerate() {
                assert!(
                    !schema[..index]
                        .iter()
                        .any(|prior| prior.role == binding.role),
                    "duplicate semantic role in {stage:?}"
                );
            }
        }
    }

    #[test]
    fn compiles_and_assembles_all_stage_descriptor_layouts_and_pools() {
        let layouts = PathTraceDescriptorLayoutSet::compile()
            .expect("compile actual stage shaders and derive layouts");
        let stages = [
            PathTraceDispatchStage::BvhRayQuery,
            PathTraceDispatchStage::EmissiveHitMis,
            PathTraceDispatchStage::EnvironmentMiss,
            PathTraceDispatchStage::EnvironmentMissMis,
            PathTraceDispatchStage::EnvironmentSample,
            PathTraceDispatchStage::EmissiveSample,
            PathTraceDispatchStage::EnvironmentNee,
            PathTraceDispatchStage::EmissiveNee,
            PathTraceDispatchStage::PathRadianceAccumulate,
            PathTraceDispatchStage::SecondaryBounce,
            PathTraceDispatchStage::PathQueueAdvance,
            PathTraceDispatchStage::RussianRoulette,
            PathTraceDispatchStage::ProgressiveRadianceAccumulation,
        ];
        assert_eq!(layouts.layouts().len(), stages.len());
        let plan = PathTraceDispatchPlan::new(
            16,
            crate::PathTraceConfig::new(3, Some(2)).expect("valid plan config"),
        )
        .expect("build multi-bounce plan");
        for stage in stages {
            let expected_sets = plan.stage_dispatch_count(stage);
            let pool = layouts
                .pool_config_for_plan(stage, &plan)
                .expect("derive plan pool capacity");
            assert_eq!(pool.is_some(), expected_sets != 0);
            if let Some(pool) = pool {
                assert_eq!(
                    pool.max_sets,
                    u32::try_from(expected_sets).expect("set count fits")
                );
            }
        }
        let no_roulette = PathTraceDispatchPlan::new(
            16,
            crate::PathTraceConfig::new(1, None).expect("valid plan config"),
        )
        .expect("build plan without roulette");
        assert!(
            layouts
                .pool_config_for_plan(PathTraceDispatchStage::RussianRoulette, &no_roulette)
                .expect("derive absent roulette pool")
                .is_none()
        );
        for stage in stages {
            let layout = layouts.layout(stage);
            assert!(
                !layout.bindings.is_empty(),
                "{stage:?} has no set-zero bindings"
            );
            for binding in &layout.bindings {
                assert_eq!(binding.descriptor_type, vk::DescriptorType::STORAGE_BUFFER);
                assert_eq!(binding.descriptor_count, 1);
                assert_eq!(binding.stage_flags, vk::ShaderStageFlags::COMPUTE);
            }
            let pool = layouts
                .pool_config(stage, 3)
                .expect("derive stage pool capacity");
            assert_eq!(pool.max_sets, 3);
            let descriptor_count: u32 = layout
                .bindings
                .iter()
                .map(|binding| binding.descriptor_count)
                .sum();
            assert_eq!(pool.pool_sizes.len(), 1);
            assert_eq!(
                pool.pool_sizes[0].descriptor_type,
                vk::DescriptorType::STORAGE_BUFFER
            );
            assert_eq!(pool.pool_sizes[0].descriptor_count, descriptor_count * 3);
        }
    }
}
