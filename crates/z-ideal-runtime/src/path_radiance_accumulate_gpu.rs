//! Shader interface for combining the independent lighting contributions of one path bounce.
use crate::PathTraceDispatchPlan;
use z_ideal_renderer::{
    CompiledShader, ShaderCompileConfig, ShaderStage, VulkanError, compile_glsl,
};

/// Compute shader that merges emissive, direct-light, and optional environment-miss radiance.
pub const PATH_RADIANCE_ACCUMULATE_COMPUTE_SHADER: &str =
    include_str!("../shaders/path_radiance_accumulate.comp");

/// Push constants for one fixed-index path-radiance accumulation dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PathRadianceAccumulateParameters {
    /// Number of fixed-index path records.
    pub path_count: u32,
    /// One for the terminal bounce, where no later queue step consumes miss radiance.
    pub include_bounce_radiance: u32,
    /// Reserved ABI fields; must remain zero.
    pub reserved: [u32; 2],
}

impl PathRadianceAccumulateParameters {
    /// Derives parameters from a planned accumulation dispatch.
    #[must_use]
    pub fn for_plan_dispatch(plan: &PathTraceDispatchPlan, dispatch_index: usize) -> Option<Self> {
        let include_bounce_radiance = u32::from(plan.includes_bounce_radiance(dispatch_index)?);
        Some(Self {
            path_count: plan.path_count(),
            include_bounce_radiance,
            reserved: [0; 2],
        })
    }
}

/// Compiles and reflects the path-radiance accumulation shader.
pub fn compile_path_radiance_accumulate_shader() -> Result<CompiledShader, VulkanError> {
    let mut config = ShaderCompileConfig::new(ShaderStage::Compute);
    config.source_name = "z-ideal/path_radiance_accumulate.comp".to_owned();
    compile_glsl(PATH_RADIANCE_ACCUMULATE_COMPUTE_SHADER, &config)
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;

    #[test]
    fn accumulation_shader_has_six_storage_buffers_and_sixteen_byte_push_constants() {
        let shader =
            compile_path_radiance_accumulate_shader().expect("compile accumulation shader");
        assert_eq!(shader.reflection().stage, ShaderStage::Compute);
        assert_eq!(shader.reflection().descriptors.len(), 6);
        for binding in 0..6 {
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
        assert_eq!(std::mem::size_of::<PathRadianceAccumulateParameters>(), 16);
    }

    #[test]
    fn plan_dispatch_parameters_enable_miss_radiance_only_on_terminal_bounce() {
        let plan = PathTraceDispatchPlan::new(
            9,
            crate::PathTraceConfig::new(2, None).expect("valid path config"),
        )
        .expect("valid path plan");
        let indices: Vec<_> = plan
            .dispatches()
            .iter()
            .enumerate()
            .filter(|(_, dispatch)| {
                dispatch.stage == crate::PathTraceDispatchStage::PathRadianceAccumulate
            })
            .map(|(index, _)| index)
            .collect();
        assert_eq!(indices.len(), 3);
        for (bounce, index) in indices.into_iter().enumerate() {
            let parameters = PathRadianceAccumulateParameters::for_plan_dispatch(&plan, index)
                .expect("accumulation dispatch parameters");
            assert_eq!(parameters.path_count, 9);
            assert_eq!(parameters.include_bounce_radiance, u32::from(bounce == 2));
            assert_eq!(parameters.reserved, [0; 2]);
        }
        assert!(PathRadianceAccumulateParameters::for_plan_dispatch(&plan, usize::MAX).is_none());
    }
}
