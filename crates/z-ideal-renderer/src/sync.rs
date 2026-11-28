//! Explicitly owned Vulkan synchronization primitives.
use ash::vk;

use crate::{VulkanDevice, VulkanError, api_error};

/// Fence creation options.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct FenceConfig {
    /// Create the fence in the signaled state.
    pub signaled: bool,
}

/// Result of waiting for a fence.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FenceWaitResult {
    /// The fence became signaled before the timeout.
    Signaled,
    /// The timeout elapsed while the fence remained unsignaled.
    Timeout,
}

/// Owns a Vulkan fence and borrows the logical device that created it.
///
/// A signaled fence is destroyed immediately. If it is still unsignaled, dropping
/// the owner waits for device idle before destruction. Higher-level frame scheduling
/// should retain and recycle fences rather than create them in the frame-critical path.
pub struct VulkanFence {
    device: std::sync::Arc<VulkanDevice>,
    handle: vk::Fence,
}

impl VulkanFence {
    /// Creates a fence owned by the supplied logical device.
    pub fn new(device: &VulkanDevice, config: FenceConfig) -> Result<Self, VulkanError> {
        let flags = if config.signaled {
            vk::FenceCreateFlags::SIGNALED
        } else {
            vk::FenceCreateFlags::empty()
        };
        let info = vk::FenceCreateInfo::default().flags(flags);
        // SAFETY: The device is live and the create info contains no borrowed pointers.
        let handle = unsafe {
            device
                .handle()
                .create_fence(&info, None)
                .map_err(|error| api_error("create Vulkan fence", error))?
        };
        Ok(Self {
            device: device.shared_owner()?,
            handle,
        })
    }

    /// Returns the raw fence handle for queue submission and presentation operations.
    #[must_use]
    pub const fn handle(&self) -> vk::Fence {
        self.handle
    }

    pub(crate) fn belongs_to(&self, device: &VulkanDevice) -> bool {
        std::ptr::eq(self.device.as_ref(), device)
    }

    /// Waits until this fence is signaled or the timeout expires.
    pub fn wait(&self, timeout_nanoseconds: u64) -> Result<FenceWaitResult, VulkanError> {
        // SAFETY: The fence is live and belongs to the retained logical device.
        match unsafe {
            self.device
                .handle()
                .wait_for_fences(&[self.handle], true, timeout_nanoseconds)
        } {
            Ok(()) => Ok(FenceWaitResult::Signaled),
            Err(vk::Result::TIMEOUT) => Ok(FenceWaitResult::Timeout),
            Err(error) => Err(api_error("wait for Vulkan fence", error)),
        }
    }

    /// Resets this fence to the unsignaled state.
    ///
    /// The caller must ensure the fence is not associated with pending work.
    pub fn reset(&self) -> Result<(), VulkanError> {
        // SAFETY: The fence is live and belongs to the retained logical device.
        unsafe {
            self.device
                .handle()
                .reset_fences(&[self.handle])
                .map_err(|error| api_error("reset Vulkan fence", error))
        }
    }

    /// Returns whether this fence is currently signaled.
    pub fn is_signaled(&self) -> Result<bool, VulkanError> {
        // SAFETY: The fence is live and belongs to the retained logical device.
        match unsafe { self.device.handle().get_fence_status(self.handle) } {
            Ok(signaled) => Ok(signaled),
            Err(vk::Result::NOT_READY) => Ok(false),
            Err(error) => Err(api_error("query Vulkan fence status", error)),
        }
    }
}

impl Drop for VulkanFence {
    fn drop(&mut self) {
        if !matches!(self.is_signaled(), Ok(true))
            && let Err(error) = self.device.wait_idle()
        {
            tracing::warn!(
                ?error,
                "Vulkan device idle wait failed before unsignaled fence destruction"
            );
        }
        // SAFETY: This owner uniquely owns the fence and retains its parent device.
        unsafe { self.device.handle().destroy_fence(self.handle, None) };
    }
}

/// Owns a Vulkan binary semaphore and borrows its creating logical device.
///
/// Dropping the owner waits for device idle before destroying the semaphore.
/// Retain and recycle semaphores in frame scheduling rather than creating them
/// repeatedly during rendering.
pub struct VulkanSemaphore {
    pub(super) device: std::sync::Arc<VulkanDevice>,
    handle: vk::Semaphore,
}

impl VulkanSemaphore {
    /// Creates a binary semaphore owned by the supplied logical device.
    pub fn new(device: &VulkanDevice) -> Result<Self, VulkanError> {
        let info = vk::SemaphoreCreateInfo::default();
        // SAFETY: The device is live and the create info contains no borrowed pointers.
        let handle = unsafe {
            device
                .handle()
                .create_semaphore(&info, None)
                .map_err(|error| api_error("create Vulkan semaphore", error))?
        };
        Ok(Self {
            device: device.shared_owner()?,
            handle,
        })
    }

    /// Returns the raw semaphore handle for queue submission and presentation operations.
    #[must_use]
    pub const fn handle(&self) -> vk::Semaphore {
        self.handle
    }

    pub(crate) fn belongs_to(&self, device: &VulkanDevice) -> bool {
        std::ptr::eq(self.device.as_ref(), device)
    }
}

impl Drop for VulkanSemaphore {
    fn drop(&mut self) {
        if let Err(error) = self.device.wait_idle() {
            tracing::warn!(
                ?error,
                "Vulkan device idle wait failed before semaphore destruction"
            );
        }
        // SAFETY: This owner uniquely owns the semaphore and retains its parent device.
        unsafe { self.device.handle().destroy_semaphore(self.handle, None) };
    }
}

#[cfg(test)]
mod tests {
    use super::{FenceConfig, FenceWaitResult};

    #[test]
    fn fence_defaults_to_unsignaled() {
        assert!(!FenceConfig::default().signaled);
    }

    #[test]
    fn fence_wait_result_distinguishes_timeout() {
        assert_ne!(FenceWaitResult::Signaled, FenceWaitResult::Timeout);
    }
}
