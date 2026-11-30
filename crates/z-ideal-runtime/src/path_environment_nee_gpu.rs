//! Environment next-event estimation with BVH visibility and balance-heuristic MIS.
use crate::path_trace_execution::descriptor_matches_buffers;
use crate::{
    EnvironmentDirectionSample, PathBsdfError, PathEnvironmentError, PathMaterial,
    PathTraceDispatchPlan, PathTraceDispatchStage, evaluate_metallic_roughness_bsdf,
};
use ash::vk;
use thiserror::Error;
use z_ideal_math::Vec3;
use z_ideal_renderer::{
    BufferBarrier, CommandBufferRecording, CompiledShader, DescriptorSetLeaseRef,
    ShaderCompileConfig, ShaderStage, VulkanBuffer, VulkanComputePipeline, VulkanError,
    VulkanPipelineLayout, VulkanShaderModule, compile_glsl,
};

/// Compute shader for one-sample environment next-event estimation per hit.
pub const PATH_ENVIRONMENT_NEE_COMPUTE_SHADER: &str =
    include_str!("../shaders/path_environment_nee.comp");
/// Compiles and reflects the environment NEE shader.
pub fn compile_path_environment_nee_shader() -> Result<CompiledShader, VulkanError> {
    let mut config = ShaderCompileConfig::new(ShaderStage::Compute);
    config.source_name = "z-ideal/path_environment_nee.comp".to_owned();
    compile_glsl(PATH_ENVIRONMENT_NEE_COMPUTE_SHADER, &config)
}

/// Explicitly supplied environment proposal sample and surface frame for the CPU reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathEnvironmentNeeInput {
    /// Unit shading normal, oriented toward the view direction.
    pub normal: [f32; 3],
    /// Unit direction from the surface toward the previous vertex.
    pub view_direction: [f32; 3],
    /// Material at the surface.
    pub material: PathMaterial,
    /// Direction, radiance, and solid-angle PDF from `PathEnvironmentMap::sample`.
    pub environment_sample: EnvironmentDirectionSample,
    /// Whether the environment direction is visible through the scene BVH.
    pub visible: bool,
}

/// CPU reference result for one environment NEE sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathEnvironmentNeeContribution {
    /// Unbiased linear-RGB direct-light contribution after MIS weighting.
    pub radiance: [f32; 3],
    /// Full diffuse/GGX BSDF mixture PDF for the sampled direction.
    pub bsdf_pdf: f32,
    /// Balance-heuristic weight assigned to the environment proposal.
    pub mis_weight: f32,
}

/// Environment NEE input, BSDF evaluation, or arithmetic was invalid.
#[derive(Debug, Error)]
pub enum PathEnvironmentNeeError {
    #[error("environment NEE normal, view, radiance, or PDF is invalid")]
    InvalidInput,
    #[error(transparent)]
    Environment(#[from] PathEnvironmentError),
    #[error(transparent)]
    Bsdf(#[from] PathBsdfError),
    #[error("environment NEE contribution is non-finite")]
    NonFiniteResult,
    #[error("environment NEE dispatch parameters are invalid")]
    InvalidParameters,
    #[error("environment NEE buffers have incompatible usage, size, or aliasing")]
    InvalidBuffer,
    /// Descriptor lease must retain exactly the buffers supplied to this stage.
    #[error("compute descriptor resources do not match the stage buffer arguments")]
    DescriptorResourceMismatch,
    #[error("path-tracing plan entry is not a compatible environment NEE dispatch")]
    InvalidPlanDispatch,
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Evaluates one environment NEE sample using the balance heuristic.
///
/// The environment proposal contributes `Le * f * cos / p_env * p_env/(p_env+p_bsdf)`.
/// The CPU path integrator applies the complementary BSDF-proposal weight when a
/// BSDF continuation escapes to the environment; callers combining both estimators
/// must retain that complementary weighting to avoid double counting.
pub fn evaluate_path_environment_nee(
    input: PathEnvironmentNeeInput,
) -> Result<PathEnvironmentNeeContribution, PathEnvironmentNeeError> {
    let normal = Vec3::from_array(input.normal);
    let view = Vec3::from_array(input.view_direction);
    let light = Vec3::from_array(input.environment_sample.direction);
    let radiance = input.environment_sample.radiance;
    let p_env = input.environment_sample.pdf;
    if !normal.is_finite()
        || (normal.length_squared() - 1.0).abs() > 1.0e-3
        || !view.is_finite()
        || (view.length_squared() - 1.0).abs() > 1.0e-3
        || !light.is_finite()
        || (light.length_squared() - 1.0).abs() > 1.0e-3
        || !radiance.into_iter().all(|v| v.is_finite() && v >= 0.0)
        || !p_env.is_finite()
        || p_env <= 0.0
    {
        return Err(PathEnvironmentNeeError::InvalidInput);
    }
    let evaluation = evaluate_metallic_roughness_bsdf(
        input.normal,
        input.view_direction,
        input.environment_sample.direction,
        input.material,
    )?;
    let cosine = normal.dot(light).max(0.0);
    let denominator = p_env + evaluation.pdf;
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(PathEnvironmentNeeError::InvalidInput);
    }
    let mis_weight = p_env / denominator;
    let scale = if input.visible {
        cosine * mis_weight / p_env
    } else {
        0.0
    };
    let result = [
        radiance[0] * evaluation.value[0] * scale,
        radiance[1] * evaluation.value[1] * scale,
        radiance[2] * evaluation.value[2] * scale,
    ];
    if !result.into_iter().all(|v| v.is_finite() && v >= 0.0) {
        return Err(PathEnvironmentNeeError::NonFiniteResult);
    }
    Ok(PathEnvironmentNeeContribution {
        radiance: result,
        bsdf_pdf: evaluation.pdf,
        mis_weight,
    })
}

/// Four-u32 push-constant ABI for one environment NEE dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PathEnvironmentNeeParameters {
    pub ray_count: u32,
    pub triangle_count: u32,
    pub node_count: u32,
    pub primitive_count: u32,
}

/// Vulkan compute pipeline for environment NEE and BVH visibility.
pub struct VulkanPathEnvironmentNee<'pipeline, 'layouts, 'device> {
    layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
    pipeline: VulkanComputePipeline<'pipeline, 'layouts, 'device>,
}
impl<'pipeline, 'layouts, 'device> VulkanPathEnvironmentNee<'pipeline, 'layouts, 'device> {
    /// Creates the eight-storage-buffer compute pipeline.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
        shader: &'pipeline VulkanShaderModule<'device>,
    ) -> Result<Self, PathEnvironmentNeeError> {
        Ok(Self {
            layout,
            pipeline: VulkanComputePipeline::new(layout, shader)?,
        })
    }
    /// Records this NEE stage from a validated path-tracing plan entry.
    ///
    /// The selected entry must match the expected NEE stage, use a valid
    /// non-writing ray-buffer parity, and represent the same number of paths
    /// as `parameters.ray_count`. Resource descriptors remain caller-owned.
    #[allow(clippy::too_many_arguments)]
    pub fn record_plan_dispatch<'recording, 'pool>(
        &'recording self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathEnvironmentNeeParameters,
        triangles: &'recording VulkanBuffer<'device>,
        rays: &'recording VulkanBuffer<'device>,
        hits: &'recording VulkanBuffer<'device>,
        materials: &'recording VulkanBuffer<'device>,
        nodes: &'recording VulkanBuffer<'device>,
        primitive_indices: &'recording VulkanBuffer<'device>,
        samples: &'recording VulkanBuffer<'device>,
        output: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathEnvironmentNeeError> {
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(PathEnvironmentNeeError::InvalidPlanDispatch)?;
        if plan.path_count() != parameters.ray_count
            || dispatch.stage != PathTraceDispatchStage::EnvironmentNee
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer != dispatch.input_ray_buffer
        {
            return Err(PathEnvironmentNeeError::InvalidPlanDispatch);
        }
        self.record(
            descriptor_set,
            parameters,
            triangles,
            rays,
            hits,
            materials,
            nodes,
            primitive_indices,
            samples,
            output,
            recording,
        )
    }

    /// Records environment direct-light estimation. Bindings are triangles, rays, hits, materials, BVH nodes, primitive indices, environment samples, and output radiance.
    #[allow(clippy::too_many_arguments)]
    pub fn record<'recording, 'pool>(
        &'recording self,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathEnvironmentNeeParameters,
        triangles: &'recording VulkanBuffer<'device>,
        rays: &'recording VulkanBuffer<'device>,
        hits: &'recording VulkanBuffer<'device>,
        materials: &'recording VulkanBuffer<'device>,
        nodes: &'recording VulkanBuffer<'device>,
        primitive_indices: &'recording VulkanBuffer<'device>,
        environment_samples: &'recording VulkanBuffer<'device>,
        output: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathEnvironmentNeeError> {
        if !descriptor_matches_buffers(
            &descriptor_set,
            &[
                triangles,
                rays,
                hits,
                materials,
                nodes,
                primitive_indices,
                environment_samples,
                output,
            ],
        ) {
            return Err(PathEnvironmentNeeError::DescriptorResourceMismatch);
        }

        if parameters.ray_count == 0
            || parameters.triangle_count == 0
            || parameters.node_count == 0
            || parameters.primitive_count != parameters.triangle_count
        {
            return Err(PathEnvironmentNeeError::InvalidParameters);
        }
        let count = u64::from(parameters.ray_count);
        let triangle_count = u64::from(parameters.triangle_count);
        let node_count = u64::from(parameters.node_count);
        let primitive_count = u64::from(parameters.primitive_count);
        let required = [
            (triangles, triangle_count.checked_mul(48)),
            (rays, count.checked_mul(32)),
            (hits, count.checked_mul(32)),
            (materials, triangle_count.checked_mul(32)),
            (nodes, node_count.checked_mul(48)),
            (primitive_indices, primitive_count.checked_mul(4)),
            (environment_samples, count.checked_mul(48)),
            (output, count.checked_mul(16)),
        ];
        if required.iter().any(|(buffer, size)| {
            size.is_none_or(|size| {
                !buffer
                    .usage()
                    .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
                    || buffer.size() < size
            })
        }) {
            return Err(PathEnvironmentNeeError::InvalidBuffer);
        }
        let handles = [
            triangles.handle(),
            rays.handle(),
            hits.handle(),
            materials.handle(),
            nodes.handle(),
            primitive_indices.handle(),
            environment_samples.handle(),
            output.handle(),
        ];
        for i in 0..handles.len() {
            if handles[i + 1..].contains(&handles[i]) {
                return Err(PathEnvironmentNeeError::InvalidBuffer);
            }
        }
        let mut push = Vec::with_capacity(16);
        for v in [
            parameters.ray_count,
            parameters.triangle_count,
            parameters.node_count,
            parameters.primitive_count,
        ] {
            push.extend_from_slice(&v.to_ne_bytes());
        }
        recording.pipeline_barrier(
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[
                BufferBarrier {
                    buffer: triangles,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: rays,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: hits,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: materials,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: nodes,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: primitive_indices,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: environment_samples,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: output,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
            ],
            &[],
        )?;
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
            vk::PipelineStageFlags::COMPUTE_SHADER | vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[BufferBarrier {
                buffer: output,
                source_access: vk::AccessFlags::SHADER_WRITE,
                destination_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::HOST_READ,
                offset: 0,
                size: vk::WHOLE_SIZE,
            }],
            &[],
        )?;
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn input(visible: bool) -> PathEnvironmentNeeInput {
        PathEnvironmentNeeInput {
            normal: [0.0, 0.0, 1.0],
            view_direction: [0.0, 0.0, 1.0],
            material: PathMaterial {
                base_color: [0.8, 0.4, 0.2],
                metallic: 0.0,
                roughness: 0.5,
                emissive: [0.0; 3],
            },
            environment_sample: EnvironmentDirectionSample {
                direction: [0.0, 0.0, 1.0],
                radiance: [2.0, 1.0, 0.5],
                pdf: 0.25,
            },
            visible,
        }
    }
    #[test]
    fn visible_environment_nee_matches_balance_heuristic_formula() {
        let value = evaluate_path_environment_nee(input(true)).expect("visible NEE");
        assert!(value.radiance.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!((value.mis_weight - (0.25 / (0.25 + value.bsdf_pdf))).abs() < 1.0e-6);
    }
    #[test]
    fn occluded_environment_sample_contributes_zero() {
        let value = evaluate_path_environment_nee(input(false)).expect("occluded NEE");
        assert_eq!(value.radiance, [0.0; 3]);
        assert!(value.mis_weight > 0.0);
    }
    #[test]
    fn rejects_invalid_environment_pdf_and_frame() {
        let mut bad = input(true);
        bad.environment_sample.pdf = 0.0;
        assert!(matches!(
            evaluate_path_environment_nee(bad),
            Err(PathEnvironmentNeeError::InvalidInput)
        ));
        let mut bad = input(true);
        bad.normal = [0.0, 0.0, 2.0];
        assert!(matches!(
            evaluate_path_environment_nee(bad),
            Err(PathEnvironmentNeeError::InvalidInput)
        ));
    }
    #[test]
    fn shader_reflects_eight_storage_buffers_and_sixteen_byte_push_constants() {
        let shader = compile_path_environment_nee_shader().expect("compile NEE shader");
        assert_eq!(shader.reflection().descriptors.len(), 8);
        for binding in 0..8 {
            assert!(shader.reflection().descriptors.iter().any(|d| d.set == 0
                && d.binding == binding
                && d.descriptor_type == vk::DescriptorType::STORAGE_BUFFER));
        }
        assert_eq!(shader.reflection().push_constant_size, Some(16));
        assert_eq!(std::mem::size_of::<PathEnvironmentNeeParameters>(), 16);
    }
}
