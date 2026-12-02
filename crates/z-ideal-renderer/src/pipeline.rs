//! Owned Vulkan compute pipelines.
use ash::vk;

use crate::{VulkanError, VulkanPipelineLayout, VulkanShaderModule, api_error};

/// Owns a compute pipeline and retains its pipeline layout and shader module.
pub struct VulkanComputePipeline<'pipeline, 'layouts, 'device> {
    pub(super) device: std::sync::Arc<crate::VulkanDevice>,
    handle: vk::Pipeline,
    pub(super) layout_handle: vk::PipelineLayout,
    _layout: &'pipeline VulkanPipelineLayout,
    _shader: &'pipeline VulkanShaderModule<'device>,
    _layout_lifetime: std::marker::PhantomData<&'layouts ()>,
}

impl<'pipeline, 'layouts, 'device> VulkanComputePipeline<'pipeline, 'layouts, 'device> {
    /// Creates a compute pipeline after validating the shader against its layout.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout,
        shader: &'pipeline VulkanShaderModule<'device>,
    ) -> Result<Self, VulkanError> {
        if !std::ptr::eq(layout.device.as_ref(), shader.device.as_ref()) {
            return Err(VulkanError::ShaderModuleDeviceMismatch);
        }
        if shader.reflection().stage != crate::ShaderStage::Compute {
            return Err(VulkanError::PipelineShaderStageMismatch);
        }
        layout.validate_shader_interface(shader.reflection())?;

        let stage = vk::PipelineShaderStageCreateInfo::default()
            .stage(vk::ShaderStageFlags::COMPUTE)
            .module(shader.handle())
            .name(c"main");
        let create_info = vk::ComputePipelineCreateInfo::default()
            .stage(stage)
            .layout(layout.handle());

        // SAFETY: The shader module and pipeline layout remain alive for the
        // returned pipeline's lifetime; the create-info is valid for this call.
        let handle = match unsafe {
            layout.device.handle.create_compute_pipelines(
                vk::PipelineCache::null(),
                &[create_info],
                None,
            )
        } {
            Ok(mut pipelines) => pipelines.pop().ok_or(VulkanError::Api {
                operation: "create Vulkan compute pipeline",
                result: vk::Result::ERROR_UNKNOWN,
            })?,
            Err((partial, error)) => {
                // SAFETY: Vulkan returned ownership of any partially created handles.
                unsafe {
                    for pipeline in partial {
                        if pipeline != vk::Pipeline::null() {
                            layout.device.handle.destroy_pipeline(pipeline, None);
                        }
                    }
                }
                return Err(api_error("create Vulkan compute pipeline", error));
            }
        };

        Ok(Self {
            device: layout.device.clone(),
            handle,
            layout_handle: layout.handle(),
            _layout: layout,
            _shader: shader,
            _layout_lifetime: std::marker::PhantomData,
        })
    }

    /// Returns the exact pipeline layout used to create this pipeline.
    ///
    /// Descriptor binding and push-constant recording must use this layout;
    /// merely supplying a structurally similar layout is not sufficient when
    /// push-constant ranges or descriptor-set compatibility differ.
    #[must_use]
    pub const fn layout(&self) -> &'pipeline VulkanPipelineLayout {
        self._layout
    }

    /// Returns the reflected local invocation dimensions of the retained compute shader.
    ///
    /// The dimensions come from the SPIR-V `LocalSize` execution mode used to
    /// create this pipeline, so dispatch schedulers do not need to duplicate
    /// shader workgroup constants in their stage metadata.
    #[must_use]
    pub const fn local_workgroup_size(&self) -> Option<[u32; 3]> {
        self._shader.reflection().local_workgroup_size
    }

    /// Returns the reflected byte size of the retained shader push-constant block.
    ///
    /// `None` means the shader does not declare push constants. Dispatch
    /// coordinators should require an exact payload match rather than merely
    /// checking that an arbitrary payload fits the pipeline layout.
    #[must_use]
    pub const fn push_constant_size(&self) -> Option<u32> {
        self._shader.reflection().push_constant_size
    }

    /// Returns the raw Vulkan pipeline handle.
    #[must_use]
    pub const fn handle(&self) -> vk::Pipeline {
        self.handle
    }
}

impl Drop for VulkanComputePipeline<'_, '_, '_> {
    fn drop(&mut self) {
        // SAFETY: Recorded command buffers retain this pipeline until their submission fence
        // completes; raw Vulkan users synchronize manually.
        unsafe {
            self.device.handle.destroy_pipeline(self.handle, None);
        }
    }
}
