//! Device-owned Vulkan graphics pipeline cache.
use std::{fs, path::Path, sync::Arc};

use ash::vk;

use crate::{VulkanDevice, VulkanError, api_error};

/// Owns a Vulkan pipeline cache and retains its logical device.
///
/// Vulkan requires external synchronization when a cache is used concurrently.
/// Callers must serialize cache access with pipeline creation and cache-data queries.
pub struct VulkanPipelineCache {
    device: Arc<VulkanDevice>,
    handle: vk::PipelineCache,
}

impl VulkanPipelineCache {
    /// Creates an empty pipeline cache that keeps the logical device alive.
    pub fn new(device: &VulkanDevice) -> Result<Self, VulkanError> {
        Self::new_with_data(device, &[])
    }

    /// Creates a cache initialized from implementation-defined data.
    ///
    /// The data is validated by the Vulkan implementation for the active device and
    /// driver. Applications loading data from disk should treat an error as a cache
    /// miss and retry with new(). Cache blobs must never be shared blindly between
    /// devices or driver versions.
    pub fn new_with_data(device: &VulkanDevice, initial_data: &[u8]) -> Result<Self, VulkanError> {
        let device = device.shared_owner()?;
        let info = vk::PipelineCacheCreateInfo::default().initial_data(initial_data);
        // SAFETY: The device is retained and initial_data remains live through creation.
        let handle = unsafe {
            device
                .handle
                .create_pipeline_cache(&info, None)
                .map_err(|error| api_error("create Vulkan pipeline cache", error))?
        };
        Ok(Self { device, handle })
    }

    /// Loads a cache file, falling back to a fresh cache when it is missing or rejected.
    ///
    /// This helper deliberately does not write files; applications control when and
    /// where cache data is persisted.
    pub fn load_or_new(device: &VulkanDevice, path: &Path) -> Result<Self, VulkanError> {
        match fs::read(path) {
            Ok(data) => match Self::new_with_data(device, &data) {
                Ok(cache) => Ok(cache),
                Err(_) => Self::new(device),
            },
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Self::new(device),
            Err(_) => Self::new(device),
        }
    }

    pub(super) fn belongs_to(&self, device: &VulkanDevice) -> bool {
        std::ptr::eq(self.device.as_ref(), device)
    }

    /// Returns the opaque cache handle for pipeline creation.
    #[must_use]
    pub const fn handle(&self) -> vk::PipelineCache {
        self.handle
    }

    /// Extracts implementation-defined cache data for optional persistence by the caller.
    ///
    /// Cache data is device/driver-specific. Applications must validate its header and
    /// device identity before passing saved data to Vulkan on a later launch.
    pub fn data(&self) -> Result<Vec<u8>, VulkanError> {
        // SAFETY: Cache and device are alive; callers externally synchronize cache use.
        unsafe {
            self.device
                .handle
                .get_pipeline_cache_data(self.handle)
                .map_err(|error| api_error("read Vulkan pipeline cache data", error))
        }
    }

    /// Writes the current cache data to a file using an atomic same-directory rename.
    pub fn save(&self, path: &Path) -> Result<(), std::io::Error> {
        let data = self.data().map_err(std::io::Error::other)?;
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        fs::create_dir_all(parent)?;
        let file_name = path
            .file_name()
            .and_then(|name| name.to_str())
            .unwrap_or("pipeline.cache");
        let temporary = parent.join(format!(".{file_name}.{}.tmp", std::process::id()));
        fs::write(&temporary, data)?;
        if let Err(error) = fs::rename(&temporary, path) {
            let _ = fs::remove_file(&temporary);
            return Err(error);
        }
        Ok(())
    }
}

impl Drop for VulkanPipelineCache {
    fn drop(&mut self) {
        // SAFETY: This wrapper uniquely owns the cache and retains its device.
        unsafe {
            self.device.handle.destroy_pipeline_cache(self.handle, None);
        }
    }
}
