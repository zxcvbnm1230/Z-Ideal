//! Plan-bound descriptor ownership for secondary-bounce generation.
use crate::{PathTraceDispatchPlan, PathTraceDispatchStage, VulkanPathQueueResources};
use ash::vk;
use ash::vk::Handle;
use thiserror::Error;
use z_ideal_renderer::{
    BufferDescriptorWrite, DescriptorBinding, DescriptorPoolConfig, DescriptorPoolSize,
    DescriptorResourceLease, DescriptorSetLayoutConfig, DescriptorSetLeaseRef, VulkanBuffer,
    VulkanDescriptorPool, VulkanDescriptorSet, VulkanDescriptorSetLayout, VulkanError,
};

/// Errors returned while preparing secondary-bounce descriptors.
#[derive(Debug, Error)]
pub enum SecondaryBounceDescriptorError {
    /// The supplied layout differs from the seven-binding shader ABI.
    #[error("descriptor set layout does not match the secondary-bounce shader ABI")]
    IncompatibleLayout,
    /// The selected plan entry, path count, or parity is invalid.
    #[error("path-tracing plan entry is not a compatible secondary-bounce dispatch")]
    InvalidPlanDispatch,
    /// A supplied resource does not match the descriptor lease's resource identities.
    #[error("secondary-bounce descriptor lease does not match the selected queue resources")]
    ResourceMismatch,
    /// Vulkan descriptor allocation or update failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Exact seven-storage-buffer layout used by `secondary_bounce.comp`.
#[must_use]
pub fn secondary_bounce_descriptor_layout() -> DescriptorSetLayoutConfig {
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

/// Pool configuration sufficient for one secondary-bounce descriptor set.
#[must_use]
pub fn secondary_bounce_descriptor_pool() -> DescriptorPoolConfig {
    DescriptorPoolConfig {
        max_sets: 1,
        pool_sizes: vec![DescriptorPoolSize {
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 7,
        }],
    }
}

/// Lease retaining all seven secondary-bounce buffers and the selected ray parity.
pub struct SecondaryBounceDescriptorLease<'set, 'resource, 'pool, 'layout, 'device> {
    lease: DescriptorResourceLease<'set, 'resource, 'resource, 'pool, 'layout, 'device>,
    input_slot: u8,
    handles: [u64; 7],
}

impl SecondaryBounceDescriptorLease<'_, '_, '_, '_, '_> {
    /// Active ray/throughput/radiance parity read by this stage.
    #[must_use]
    pub const fn input_slot(&self) -> u8 {
        self.input_slot
    }
    /// Descriptor-set reference for command recording.
    #[must_use]
    pub fn as_ref(&self) -> DescriptorSetLeaseRef<'_> {
        self.lease.as_ref()
    }
    /// Number of retained descriptor resources.
    #[must_use]
    pub fn retained_buffer_count(&self) -> usize {
        self.lease.retained_buffer_count()
    }
    pub(crate) fn matches_resources(
        &self,
        resources: &VulkanPathQueueResources<'_>,
        triangles: &VulkanBuffer<'_>,
        hits: &VulkanBuffer<'_>,
        materials: &VulkanBuffer<'_>,
        samples: &VulkanBuffer<'_>,
    ) -> bool {
        let Some(slot) = resources.slot(self.input_slot) else {
            return false;
        };
        let handles = [
            triangles.handle().as_raw(),
            slot.rays().handle().as_raw(),
            hits.handle().as_raw(),
            materials.handle().as_raw(),
            samples.handle().as_raw(),
            resources.secondary_rays().handle().as_raw(),
            resources.previous_vertices().handle().as_raw(),
        ];
        handles == self.handles
    }
}

/// Owns one secondary-bounce descriptor set while borrowing its pool and layout.
pub struct VulkanSecondaryBounceDescriptorSet<'pool, 'layout, 'device> {
    set: VulkanDescriptorSet<'pool, 'layout, 'device>,
}

impl<'pool, 'layout, 'device> VulkanSecondaryBounceDescriptorSet<'pool, 'layout, 'device> {
    /// Allocates a set after validating the exact shader binding layout.
    pub fn new(
        pool: &'pool VulkanDescriptorPool<'device>,
        layout: &'layout VulkanDescriptorSetLayout<'device>,
    ) -> Result<Self, SecondaryBounceDescriptorError> {
        if layout.config().bindings.as_slice()
            != secondary_bounce_descriptor_layout().bindings.as_slice()
        {
            return Err(SecondaryBounceDescriptorError::IncompatibleLayout);
        }
        Ok(Self {
            set: pool.allocate_set(layout)?,
        })
    }
    /// Writes the plan-selected active ray slot and caller-owned scene/sample buffers.
    #[allow(clippy::too_many_arguments)]
    pub fn write_for_plan_dispatch<'set, 'resource: 'set>(
        &'set mut self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        resources: &'resource VulkanPathQueueResources<'device>,
        triangles: &'resource VulkanBuffer<'device>,
        hits: &'resource VulkanBuffer<'device>,
        materials: &'resource VulkanBuffer<'device>,
        samples: &'resource VulkanBuffer<'device>,
    ) -> Result<
        SecondaryBounceDescriptorLease<'set, 'resource, 'pool, 'layout, 'device>,
        SecondaryBounceDescriptorError,
    > {
        if plan.path_count() != resources.path_count() {
            return Err(SecondaryBounceDescriptorError::InvalidPlanDispatch);
        }
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(SecondaryBounceDescriptorError::InvalidPlanDispatch)?;
        if dispatch.stage != PathTraceDispatchStage::SecondaryBounce
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer != dispatch.input_ray_buffer
        {
            return Err(SecondaryBounceDescriptorError::InvalidPlanDispatch);
        }
        let slot = resources
            .slot(dispatch.input_ray_buffer)
            .ok_or(SecondaryBounceDescriptorError::InvalidPlanDispatch)?;
        let buffers = [
            triangles,
            slot.rays(),
            hits,
            materials,
            samples,
            resources.secondary_rays(),
            resources.previous_vertices(),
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
        let lease = self.set.write_buffer_descriptors(&writes)?;
        Ok(SecondaryBounceDescriptorLease {
            lease,
            input_slot: dispatch.input_ray_buffer,
            handles: [
                triangles.handle().as_raw(),
                slot.rays().handle().as_raw(),
                hits.handle().as_raw(),
                materials.handle().as_raw(),
                samples.handle().as_raw(),
                resources.secondary_rays().handle().as_raw(),
                resources.previous_vertices().handle().as_raw(),
            ],
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn secondary_bounce_descriptor_layout_matches_shader_abi() {
        let layout = secondary_bounce_descriptor_layout();
        assert_eq!(layout.bindings.len(), 7);
        for (index, binding) in layout.bindings.iter().enumerate() {
            assert_eq!(binding.binding, index as u32);
            assert_eq!(binding.descriptor_type, vk::DescriptorType::STORAGE_BUFFER);
            assert_eq!(binding.descriptor_count, 1);
            assert_eq!(binding.stage_flags, vk::ShaderStageFlags::COMPUTE);
        }
        let pool = secondary_bounce_descriptor_pool();
        assert_eq!(pool.max_sets, 1);
        assert_eq!(pool.pool_sizes.len(), 1);
        assert_eq!(pool.pool_sizes[0].descriptor_count, 7);
    }
}
