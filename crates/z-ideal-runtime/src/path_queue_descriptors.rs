//! Descriptor layout and resource binding helpers for the persistent path queue.
use ash::vk;
use thiserror::Error;
use z_ideal_renderer::{
    BufferDescriptorWrite, DescriptorBinding, DescriptorPoolConfig, DescriptorPoolSize,
    DescriptorResourceLease, DescriptorSetLayoutConfig, DescriptorSetLeaseRef,
    VulkanDescriptorPool, VulkanDescriptorSet, VulkanDescriptorSetLayout, VulkanError,
};

use crate::{PathTraceDispatchPlan, PathTraceDispatchStage, VulkanPathQueueResources};

/// Errors returned while preparing path-queue-step descriptors.
#[derive(Debug, Error)]
pub enum PathQueueDescriptorError {
    /// The requested current parity must be either zero or one.
    #[error("path queue descriptor parity must be zero or one")]
    InvalidParity,
    /// The supplied set must exactly match the seven-binding path-queue-step ABI.
    #[error("descriptor set layout does not match the path queue step ABI")]
    IncompatibleLayout,
    /// The selected plan entry is not a compatible queue-advance dispatch.
    #[error("path-tracing plan entry is not a compatible queue-advance dispatch")]
    InvalidPlanDispatch,
    /// Descriptor allocation or update failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Returns the exact seven-storage-buffer descriptor layout used by the queue-step shader.
#[must_use]
pub fn path_queue_step_descriptor_layout() -> DescriptorSetLayoutConfig {
    DescriptorSetLayoutConfig {
        bindings: (0..7)
            .map(|binding| DescriptorBinding {
                binding,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::COMPUTE,
            })
            .collect(),
    }
}

/// Returns a pool configuration sufficient for one path-queue-step descriptor set.
#[must_use]
pub fn path_queue_step_descriptor_pool() -> DescriptorPoolConfig {
    DescriptorPoolConfig {
        max_sets: 1,
        pool_sizes: vec![DescriptorPoolSize {
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 7,
        }],
    }
}

/// A queue-step descriptor lease tagged with the ping-pong parity it binds.
///
/// The wrapper prevents callers from accidentally pairing a descriptor set
/// written for one slot with a dispatch that claims the other slot. Its inner
/// renderer lease continues to retain all seven buffers and prevent updates.
pub struct PathQueueStepDescriptorLease<'set, 'resource, 'pool, 'layout, 'device> {
    lease: DescriptorResourceLease<'set, 'resource, 'resource, 'pool, 'layout, 'device>,
    current_slot: u8,
}

impl PathQueueStepDescriptorLease<'_, '_, '_, '_, '_> {
    /// Returns the ping-pong slot bound as the queue-step input.
    #[must_use]
    pub const fn current_slot(&self) -> u8 {
        self.current_slot
    }

    /// Borrows the underlying descriptor set for command recording.
    #[must_use]
    pub fn as_ref(&self) -> DescriptorSetLeaseRef<'_> {
        self.lease.as_ref()
    }

    /// Returns the number of retained storage buffers.
    #[must_use]
    pub fn retained_buffer_count(&self) -> usize {
        self.lease.retained_buffer_count()
    }

    /// Returns the number of retained image views (zero for this buffer-only ABI).
    #[must_use]
    pub fn retained_image_view_count(&self) -> usize {
        self.lease.retained_image_view_count()
    }

    /// Returns the number of retained samplers (zero for this buffer-only ABI).
    #[must_use]
    pub fn retained_sampler_count(&self) -> usize {
        self.lease.retained_sampler_count()
    }
}

/// Owns one queue-step descriptor set while borrowing its externally owned pool and layout.
///
/// The explicit pool/layout borrows keep Vulkan's allocation lifetime rules visible and
/// avoid a self-referential owner. Drop this set before either borrowed object.
pub struct VulkanPathQueueStepDescriptorSet<'pool, 'layout, 'device> {
    set: VulkanDescriptorSet<'pool, 'layout, 'device>,
}

impl<'pool, 'layout, 'device> VulkanPathQueueStepDescriptorSet<'pool, 'layout, 'device> {
    /// Allocates a queue-step set from a pool and validates the exact shader ABI.
    pub fn new(
        pool: &'pool VulkanDescriptorPool<'device>,
        layout: &'layout VulkanDescriptorSetLayout<'device>,
    ) -> Result<Self, PathQueueDescriptorError> {
        if layout.config().bindings.as_slice()
            != path_queue_step_descriptor_layout().bindings.as_slice()
        {
            return Err(PathQueueDescriptorError::IncompatibleLayout);
        }
        Ok(Self {
            set: pool.allocate_set(layout)?,
        })
    }

    /// Binds resources for one queue-advance entry in a validated path-tracing plan.
    ///
    /// The plan's path count must match the persistent resource bundle. The selected
    /// entry must be `PathQueueAdvance` and describe a valid ping-pong transition.
    pub fn write_for_plan_dispatch<'set, 'resource: 'set>(
        &'set mut self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        resources: &'resource VulkanPathQueueResources<'device>,
    ) -> Result<
        PathQueueStepDescriptorLease<'set, 'resource, 'pool, 'layout, 'device>,
        PathQueueDescriptorError,
    > {
        if plan.path_count() != resources.path_count() {
            return Err(PathQueueDescriptorError::InvalidPlanDispatch);
        }
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(PathQueueDescriptorError::InvalidPlanDispatch)?;
        if dispatch.stage != PathTraceDispatchStage::PathQueueAdvance
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer != 1 - dispatch.input_ray_buffer
        {
            return Err(PathQueueDescriptorError::InvalidPlanDispatch);
        }
        self.write_for_parity(resources, dispatch.input_ray_buffer)
    }

    /// Rewrites the set for the selected current ping-pong slot and retains all seven buffers.
    pub fn write_for_parity<'set, 'resource: 'set>(
        &'set mut self,
        resources: &'resource VulkanPathQueueResources<'device>,
        current_slot: u8,
    ) -> Result<
        PathQueueStepDescriptorLease<'set, 'resource, 'pool, 'layout, 'device>,
        PathQueueDescriptorError,
    > {
        let lease = write_path_queue_step_descriptors(&mut self.set, resources, current_slot)?;
        Ok(PathQueueStepDescriptorLease {
            lease,
            current_slot,
        })
    }
}

/// Writes all seven queue-step descriptors for one ping-pong parity selection.
///
/// Bindings follow the shader ABI: secondary rays, current throughput,
/// current-bounce radiance, current accumulated radiance, next rays, next
/// throughput, and next accumulated radiance. The returned lease retains every
/// buffer and prevents descriptor mutation until dropped. Keep it alive through
/// command submission; the renderer submission path extends that lease through
/// fence completion. This function does not insert memory barriers.
///
/// The caller creates the descriptor layout/pool/set from
/// [`path_queue_step_descriptor_layout`] and [`path_queue_step_descriptor_pool`].
pub fn write_path_queue_step_descriptors<'set, 'resource: 'set, 'pool, 'layout, 'device>(
    descriptor_set: &'set mut VulkanDescriptorSet<'pool, 'layout, 'device>,
    resources: &'resource VulkanPathQueueResources<'device>,
    current_slot: u8,
) -> Result<
    DescriptorResourceLease<'set, 'resource, 'resource, 'pool, 'layout, 'device>,
    PathQueueDescriptorError,
> {
    if current_slot > 1 {
        return Err(PathQueueDescriptorError::InvalidParity);
    }
    let bindings = &descriptor_set.layout().config().bindings;
    let expected = path_queue_step_descriptor_layout();
    if bindings.as_slice() != expected.bindings.as_slice() {
        return Err(PathQueueDescriptorError::IncompatibleLayout);
    }
    let current = resources
        .slot(current_slot)
        .ok_or(PathQueueDescriptorError::InvalidParity)?;
    let next = resources
        .slot(1 - current_slot)
        .ok_or(PathQueueDescriptorError::InvalidParity)?;
    let buffers = [
        resources.secondary_rays(),
        current.throughput(),
        resources.bounce_radiance(),
        current.radiance(),
        next.rays(),
        next.throughput(),
        next.radiance(),
    ];
    let writes: Vec<_> = buffers
        .iter()
        .enumerate()
        .map(|(binding, buffer)| BufferDescriptorWrite {
            binding: binding as u32,
            array_element: 0,
            buffer,
            offset: 0,
            range: vk::WHOLE_SIZE,
        })
        .collect();
    Ok(descriptor_set.write_buffer_descriptors(&writes)?)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layout_matches_all_seven_storage_bindings() {
        let layout = path_queue_step_descriptor_layout();
        assert_eq!(layout.bindings.len(), 7);
        for (index, binding) in layout.bindings.iter().enumerate() {
            assert_eq!(binding.binding, index as u32);
            assert_eq!(binding.descriptor_type, vk::DescriptorType::STORAGE_BUFFER);
            assert_eq!(binding.descriptor_count, 1);
            assert_eq!(binding.stage_flags, vk::ShaderStageFlags::COMPUTE);
        }
    }

    #[test]
    fn pool_has_capacity_for_exactly_one_complete_set() {
        let pool = path_queue_step_descriptor_pool();
        assert_eq!(pool.max_sets, 1);
        assert_eq!(pool.pool_sizes.len(), 1);
        assert_eq!(
            pool.pool_sizes[0].descriptor_type,
            vk::DescriptorType::STORAGE_BUFFER
        );
        assert_eq!(pool.pool_sizes[0].descriptor_count, 7);
    }
}
