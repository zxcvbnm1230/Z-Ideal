//! Vulkan compute implementation of first-hit metallic-roughness shading.
use ash::vk;
use thiserror::Error;
use z_ideal_renderer::{
    BufferBarrier, BufferMemoryLocation, CommandBufferRecording, CompiledShader,
    DescriptorSetLeaseRef, ShaderCompileConfig, ShaderStage, VulkanBuffer, VulkanComputePipeline,
    VulkanError, VulkanPipelineLayout, VulkanShaderModule, compile_glsl,
};

/// Compute shader that evaluates first-hit emissive and direct/ambient PBR lighting.
pub const FIRST_BOUNCE_COMPUTE_SHADER: &str = include_str!("../shaders/first_bounce.comp");

/// Compiles and reflects the first-bounce shading shader.
pub fn compile_first_bounce_shader() -> Result<CompiledShader, VulkanError> {
    let mut config = ShaderCompileConfig::new(ShaderStage::Compute);
    config.source_name = "z-ideal/first_bounce.comp".to_owned();
    compile_glsl(FIRST_BOUNCE_COMPUTE_SHADER, &config)
}

/// GPU material record: base RGB + metallic, emissive RGB + perceptual roughness.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct GpuPathMaterial {
    /// Linear base color and metallic factor.
    pub base_metallic: [f32; 4],
    /// Linear emissive radiance and perceptual roughness.
    pub emissive_roughness: [f32; 4],
}

/// One std430-compatible directional-light record (32 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct GpuPathDirectionalLight {
    /// Normalized XYZ direction toward the light; W is reserved and must be zero.
    pub direction: [f32; 4],
    /// Non-negative linear incident radiance; W is reserved and must be zero.
    pub radiance: [f32; 4],
}

impl GpuPathDirectionalLight {
    /// Creates a validated GPU light record from the CPU path-light contract.
    pub fn new(
        direction_to_light: [f32; 3],
        radiance: [f32; 3],
    ) -> Result<Self, FirstBounceGpuError> {
        let length_squared = direction_to_light
            .iter()
            .map(|value| value * value)
            .sum::<f32>();
        if !direction_to_light.iter().all(|value| value.is_finite())
            || (length_squared - 1.0).abs() > 1.0e-3
            || !radiance
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
        {
            return Err(FirstBounceGpuError::InvalidLight);
        }
        Ok(Self {
            direction: [
                direction_to_light[0],
                direction_to_light[1],
                direction_to_light[2],
                0.0,
            ],
            radiance: [radiance[0], radiance[1], radiance[2], 0.0],
        })
    }
}

/// Push constants for the first-bounce compute pass (64 bytes).
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct FirstBounceParameters {
    /// Number of ray/hit/output records.
    pub ray_count: u32,
    /// Number of triangle/material records.
    pub triangle_count: u32,
    /// Number of flattened BVH nodes.
    pub node_count: u32,
    /// Number of primitive-index entries in the BVH.
    pub primitive_count: u32,
    /// Number of entries in the caller-owned directional-light buffer.
    pub light_count: u32,
    /// Explicit padding to align the ambient vector at byte offset 32.
    pub _padding: [u32; 3],
    /// Linear constant ambient radiance; W reserved.
    pub ambient_radiance: [f32; 4],
    /// Reserved vec4 for ABI growth; must be zero.
    pub _reserved: [f32; 4],
}

/// Errors in first-bounce GPU dispatch.
#[derive(Debug, Error)]
pub enum FirstBounceGpuError {
    /// Dispatch counts must be non-zero and describe matching triangle/material arrays.
    #[error("first-bounce ray and triangle counts are invalid")]
    InvalidCounts,
    /// The output must be a sufficiently large host-readable storage buffer.
    #[error("first-bounce output must be a sufficiently large readback storage buffer")]
    InvalidOutputBuffer,
    /// Light vectors and radiance must be finite and valid.
    #[error("first-bounce light parameters must be finite and non-negative")]
    InvalidLight,
    /// Vulkan pipeline creation or command recording failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Reusable Vulkan first-bounce compute pipeline.
pub struct VulkanFirstBounceRenderer<'pipeline, 'layouts, 'device> {
    layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
    pipeline: VulkanComputePipeline<'pipeline, 'layouts, 'device>,
}

impl<'pipeline, 'layouts, 'device> VulkanFirstBounceRenderer<'pipeline, 'layouts, 'device> {
    /// Creates the pipeline for the eight-storage-buffer shader interface.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
        shader: &'pipeline VulkanShaderModule<'device>,
    ) -> Result<Self, FirstBounceGpuError> {
        Ok(Self {
            layout,
            pipeline: VulkanComputePipeline::new(layout, shader)?,
        })
    }

    /// Records first-bounce shading and a compute-write to host-read dependency.
    ///
    /// Bindings are triangles, rays, hits, materials, BVH nodes, primitive indices,
    /// directional lights, and output radiance, in that order. The caller owns and
    /// uploads all inputs and records upload dependencies before this pass. Light
    /// records should be constructed with [`GpuPathDirectionalLight::new`].
    /// The caller owns and uploads input buffers, writes descriptors, inserts upload
    /// dependencies, and waits for submission completion before reading output.
    pub fn record<'recording, 'pool>(
        &'recording self,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: FirstBounceParameters,
        output: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), FirstBounceGpuError> {
        if parameters.ray_count == 0
            || parameters.triangle_count == 0
            || parameters.node_count == 0
            || parameters.primitive_count != parameters.triangle_count
        {
            return Err(FirstBounceGpuError::InvalidCounts);
        }
        if !finite_nonnegative(parameters.ambient_radiance) {
            return Err(FirstBounceGpuError::InvalidLight);
        }
        let required_size = u64::from(parameters.ray_count) * 16;
        if !output
            .usage()
            .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
            || output.memory_location() != BufferMemoryLocation::Readback
            || output.size() < required_size
        {
            return Err(FirstBounceGpuError::InvalidOutputBuffer);
        }
        let mut push = Vec::with_capacity(64);
        for value in [
            parameters.ray_count,
            parameters.triangle_count,
            parameters.node_count,
            parameters.primitive_count,
            parameters.light_count,
            parameters._padding[0],
            parameters._padding[1],
            parameters._padding[2],
        ] {
            push.extend_from_slice(&value.to_ne_bytes());
        }
        for value in parameters
            .ambient_radiance
            .into_iter()
            .chain(parameters._reserved)
        {
            push.extend_from_slice(&value.to_ne_bytes());
        }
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
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[BufferBarrier {
                buffer: output,
                source_access: vk::AccessFlags::SHADER_WRITE,
                destination_access: vk::AccessFlags::HOST_READ,
                offset: 0,
                size: vk::WHOLE_SIZE,
            }],
            &[],
        )?;
        Ok(())
    }
}

fn finite_nonnegative(values: [f32; 4]) -> bool {
    values
        .into_iter()
        .all(|value| value.is_finite() && value >= 0.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn first_bounce_shader_compiles_with_eight_storage_buffers() {
        let shader = compile_first_bounce_shader().expect("compile first-bounce shader");
        assert_eq!(shader.reflection().stage, ShaderStage::Compute);
        assert_eq!(shader.reflection().descriptors.len(), 8);
        for binding in 0..8 {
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
        assert_eq!(shader.reflection().push_constant_size, Some(64));
    }

    #[test]
    fn gpu_directional_light_constructor_validates_shader_inputs() {
        let light = GpuPathDirectionalLight::new([0.0, 0.0, 1.0], [2.0, 1.0, 0.5])
            .expect("valid normalized light");
        assert_eq!(light.direction, [0.0, 0.0, 1.0, 0.0]);
        assert_eq!(light.radiance, [2.0, 1.0, 0.5, 0.0]);
        assert!(matches!(
            GpuPathDirectionalLight::new([0.0, 0.0, 2.0], [1.0; 3]),
            Err(FirstBounceGpuError::InvalidLight)
        ));
        assert!(matches!(
            GpuPathDirectionalLight::new([0.0, 0.0, 1.0], [1.0, -1.0, 1.0]),
            Err(FirstBounceGpuError::InvalidLight)
        ));
        assert!(matches!(
            GpuPathDirectionalLight::new([f32::NAN, 0.0, 1.0], [1.0; 3]),
            Err(FirstBounceGpuError::InvalidLight)
        ));
    }

    #[test]
    fn material_and_push_constant_layouts_match_std430_and_vulkan_abi() {
        assert_eq!(std::mem::size_of::<GpuPathMaterial>(), 32);
        assert_eq!(std::mem::align_of::<GpuPathMaterial>(), 16);
        assert_eq!(std::mem::size_of::<GpuPathDirectionalLight>(), 32);
        assert_eq!(std::mem::align_of::<GpuPathDirectionalLight>(), 16);
        assert_eq!(std::mem::size_of::<FirstBounceParameters>(), 64);
        assert_eq!(std::mem::align_of::<FirstBounceParameters>(), 16);
        assert_eq!(std::mem::offset_of!(FirstBounceParameters, node_count), 8);
        assert_eq!(
            std::mem::offset_of!(FirstBounceParameters, primitive_count),
            12
        );
        assert_eq!(std::mem::offset_of!(FirstBounceParameters, light_count), 16);
        assert_eq!(std::mem::offset_of!(FirstBounceParameters, _padding), 20);
        assert_eq!(
            std::mem::offset_of!(FirstBounceParameters, ambient_radiance),
            32
        );
        assert_eq!(std::mem::offset_of!(FirstBounceParameters, _reserved), 48);
    }
}
