//! Parity-aware descriptor ownership for the Russian-roulette compute stage.
use crate::{PathTraceDispatchPlan, PathTraceDispatchStage, VulkanPathQueueResources};
use ash::vk;
use ash::vk::Handle;
use thiserror::Error;
use z_ideal_renderer::{
    BufferDescriptorWrite, DescriptorBinding, DescriptorPoolConfig, DescriptorPoolSize,
    DescriptorResourceLease, DescriptorSetLayoutConfig, DescriptorSetLeaseRef, VulkanBuffer,
    VulkanDescriptorPool, VulkanDescriptorSet, VulkanDescriptorSetLayout, VulkanError,
};

/// Errors returned while preparing Russian-roulette descriptors.
#[derive(Debug, Error)]
pub enum PathRouletteDescriptorError {
    #[error("descriptor set layout does not match the Russian-roulette shader ABI")]
    IncompatibleLayout,
    #[error("path-tracing plan entry is not a compatible Russian-roulette dispatch")]
    InvalidPlanDispatch,
    #[error("Russian-roulette queue parity must be zero or one, with distinct slots")]
    InvalidParity,
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Exact seven-storage-buffer layout used by `path_roulette.comp`.
#[must_use]
pub fn path_roulette_descriptor_layout() -> DescriptorSetLayoutConfig {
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

/// Pool configuration sufficient for one Russian-roulette descriptor set.
#[must_use]
pub fn path_roulette_descriptor_pool() -> DescriptorPoolConfig {
    DescriptorPoolConfig {
        max_sets: 1,
        pool_sizes: vec![DescriptorPoolSize {
            descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
            descriptor_count: 7,
        }],
    }
}

/// Lease retaining roulette buffers and tagging their logical parity.
pub struct PathRouletteDescriptorLease<'set, 'resource, 'pool, 'layout, 'device> {
    lease: DescriptorResourceLease<'set, 'resource, 'resource, 'pool, 'layout, 'device>,
    input_slot: u8,
    output_slot: u8,
    resource_handles: [u64; 6],
    random_handle: u64,
}

impl PathRouletteDescriptorLease<'_, '_, '_, '_, '_> {
    /// Queue parity consumed by roulette.
    #[must_use]
    pub const fn input_slot(&self) -> u8 {
        self.input_slot
    }
    /// Queue parity written by roulette.
    #[must_use]
    pub const fn output_slot(&self) -> u8 {
        self.output_slot
    }
    /// Descriptor set reference for command recording.
    #[must_use]
    pub fn as_ref(&self) -> DescriptorSetLeaseRef<'_> {
        self.lease.as_ref()
    }
    /// Number of buffers retained by this lease.
    #[must_use]
    pub fn retained_buffer_count(&self) -> usize {
        self.lease.retained_buffer_count()
    }
    pub(crate) fn matches_resources(
        &self,
        resources: &VulkanPathQueueResources<'_>,
        random: &VulkanBuffer<'_>,
    ) -> bool {
        let Some(input) = resources.slot(self.input_slot) else {
            return false;
        };
        let Some(output) = resources.slot(self.output_slot) else {
            return false;
        };
        let handles = [
            input.rays().handle().as_raw(),
            input.throughput().handle().as_raw(),
            input.radiance().handle().as_raw(),
            output.rays().handle().as_raw(),
            output.throughput().handle().as_raw(),
            output.radiance().handle().as_raw(),
        ];
        handles == self.resource_handles && random.handle().as_raw() == self.random_handle
    }
}

/// Owns one roulette descriptor set while borrowing its pool and layout.
pub struct VulkanPathRouletteDescriptorSet<'pool, 'layout, 'device> {
    set: VulkanDescriptorSet<'pool, 'layout, 'device>,
}

impl<'pool, 'layout, 'device> VulkanPathRouletteDescriptorSet<'pool, 'layout, 'device> {
    /// Allocates a set after validating the exact shader binding layout.
    pub fn new(
        pool: &'pool VulkanDescriptorPool<'device>,
        layout: &'layout VulkanDescriptorSetLayout<'device>,
    ) -> Result<Self, PathRouletteDescriptorError> {
        if layout.config().bindings.as_slice()
            != path_roulette_descriptor_layout().bindings.as_slice()
        {
            return Err(PathRouletteDescriptorError::IncompatibleLayout);
        }
        Ok(Self {
            set: pool.allocate_set(layout)?,
        })
    }
    /// Writes descriptors for a roulette dispatch selected from the plan.
    pub fn write_for_plan_dispatch<'set, 'resource: 'set>(
        &'set mut self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        resources: &'resource VulkanPathQueueResources<'device>,
        random: &'resource VulkanBuffer<'device>,
    ) -> Result<
        PathRouletteDescriptorLease<'set, 'resource, 'pool, 'layout, 'device>,
        PathRouletteDescriptorError,
    > {
        if plan.path_count() != resources.path_count() {
            return Err(PathRouletteDescriptorError::InvalidPlanDispatch);
        }
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(PathRouletteDescriptorError::InvalidPlanDispatch)?;
        if dispatch.stage != PathTraceDispatchStage::RussianRoulette
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer > 1
            || dispatch.input_ray_buffer == dispatch.output_ray_buffer
        {
            return Err(PathRouletteDescriptorError::InvalidPlanDispatch);
        }
        self.write_for_parity(
            resources,
            random,
            dispatch.input_ray_buffer,
            dispatch.output_ray_buffer,
        )
    }
    /// Writes descriptors for one explicit, distinct input/output queue-slot pair.
    pub fn write_for_parity<'set, 'resource: 'set>(
        &'set mut self,
        resources: &'resource VulkanPathQueueResources<'device>,
        random: &'resource VulkanBuffer<'device>,
        input_slot: u8,
        output_slot: u8,
    ) -> Result<
        PathRouletteDescriptorLease<'set, 'resource, 'pool, 'layout, 'device>,
        PathRouletteDescriptorError,
    > {
        if input_slot > 1 || output_slot > 1 || input_slot == output_slot {
            return Err(PathRouletteDescriptorError::InvalidParity);
        }
        if self.set.layout().config().bindings.as_slice()
            != path_roulette_descriptor_layout().bindings.as_slice()
        {
            return Err(PathRouletteDescriptorError::IncompatibleLayout);
        }
        let input = resources
            .slot(input_slot)
            .ok_or(PathRouletteDescriptorError::InvalidParity)?;
        let output = resources
            .slot(output_slot)
            .ok_or(PathRouletteDescriptorError::InvalidParity)?;
        let buffers = [
            input.rays(),
            input.throughput(),
            random,
            input.radiance(),
            output.rays(),
            output.throughput(),
            output.radiance(),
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
        Ok(PathRouletteDescriptorLease {
            lease,
            input_slot,
            output_slot,
            resource_handles: [
                input.rays().handle().as_raw(),
                input.throughput().handle().as_raw(),
                input.radiance().handle().as_raw(),
                output.rays().handle().as_raw(),
                output.throughput().handle().as_raw(),
                output.radiance().handle().as_raw(),
            ],
            random_handle: random.handle().as_raw(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn roulette_descriptor_layout_matches_seven_storage_buffer_shader_abi() {
        let layout = path_roulette_descriptor_layout();
        assert_eq!(layout.bindings.len(), 7);
        for (index, binding) in layout.bindings.iter().enumerate() {
            assert_eq!(binding.binding, index as u32);
            assert_eq!(binding.descriptor_type, vk::DescriptorType::STORAGE_BUFFER);
            assert_eq!(binding.descriptor_count, 1);
            assert_eq!(binding.stage_flags, vk::ShaderStageFlags::COMPUTE);
        }
        let pool = path_roulette_descriptor_pool();
        assert_eq!(pool.max_sets, 1);
        assert_eq!(pool.pool_sizes.len(), 1);
        assert_eq!(pool.pool_sizes[0].descriptor_count, 7);
    }
}
