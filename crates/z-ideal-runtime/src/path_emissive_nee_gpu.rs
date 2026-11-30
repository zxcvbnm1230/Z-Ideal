//! Emissive-triangle next-event estimation with BVH visibility and balance-heuristic MIS.
use crate::path_trace_execution::descriptor_matches_buffers;
use crate::{
    PathBsdfError, PathMaterial, PathTraceDispatchPlan, PathTraceDispatchStage,
    evaluate_metallic_roughness_bsdf,
};
use ash::vk;
use thiserror::Error;
use z_ideal_math::Vec3;
use z_ideal_renderer::CpuBvh;
use z_ideal_renderer::{
    BufferBarrier, CommandBufferRecording, CompiledShader, DescriptorSetLeaseRef,
    ShaderCompileConfig, ShaderStage, VulkanBuffer, VulkanComputePipeline, VulkanError,
    VulkanPipelineLayout, VulkanShaderModule, compile_glsl,
};

/// Compute shader for one-sample emissive-triangle next-event estimation per hit.
pub const PATH_EMISSIVE_NEE_COMPUTE_SHADER: &str =
    include_str!("../shaders/path_emissive_nee.comp");
/// Compiles and reflects the emissive-triangle NEE shader.
pub fn compile_path_emissive_nee_shader() -> Result<CompiledShader, VulkanError> {
    let mut config = ShaderCompileConfig::new(ShaderStage::Compute);
    config.source_name = "z-ideal/path_emissive_nee.comp".to_owned();
    compile_glsl(PATH_EMISSIVE_NEE_COMPUTE_SHADER, &config)
}

/// One sampled point on an emissive triangle, encoded as four std430 vec4 values.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct PathEmissiveTriangleSample {
    /// World-space point on the emitter.
    pub position: [f32; 4],
    /// Unit geometric normal of the emitter.
    pub normal: [f32; 4],
    /// Two-sided emitted linear RGB radiance.
    pub emissive: [f32; 4],
    /// X is the area-domain proposal density, including emitter selection; YZW are zero.
    pub pdf_area: [f32; 4],
}
impl PathEmissiveTriangleSample {
    /// Validates and constructs a sampled emitter record.
    pub fn new(
        position: [f32; 3],
        normal: [f32; 3],
        emissive: [f32; 3],
        pdf_area: f32,
    ) -> Result<Self, PathEmissiveNeeError> {
        let normal_length = normal.iter().map(|v| v * v).sum::<f32>().sqrt();
        if !position.into_iter().all(f32::is_finite)
            || !normal.into_iter().all(f32::is_finite)
            || !emissive.into_iter().all(|v| v.is_finite() && v >= 0.0)
            || !pdf_area.is_finite()
            || pdf_area <= 0.0
            || !normal_length.is_finite()
            || (normal_length - 1.0).abs() > 1.0e-3
        {
            return Err(PathEmissiveNeeError::InvalidInput);
        }
        Ok(Self {
            position: [position[0], position[1], position[2], 0.0],
            normal: [normal[0], normal[1], normal[2], 0.0],
            emissive: [emissive[0], emissive[1], emissive[2], 0.0],
            pdf_area: [pdf_area, 0.0, 0.0, 0.0],
        })
    }
}

/// Explicit surface and sampled-emitter input for the CPU reference.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathEmissiveNeeInput {
    /// Unit surface normal, oriented toward the view.
    pub normal: [f32; 3],
    /// Unit direction from the surface toward the previous vertex.
    pub view_direction: [f32; 3],
    /// World-space surface position.
    pub surface_position: [f32; 3],
    /// Surface material.
    pub material: PathMaterial,
    /// Sampled emitter point, normal, emission, and area PDF.
    pub emitter_sample: PathEmissiveTriangleSample,
    /// Whether the sampled point is visible through the scene BVH.
    pub visible: bool,
}

/// CPU reference result for one emissive-triangle NEE sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathEmissiveNeeContribution {
    /// Unbiased linear-RGB direct-light contribution after MIS weighting.
    pub radiance: [f32; 3],
    /// Emitter proposal density converted to solid angle.
    pub light_pdf: f32,
    /// Full diffuse/GGX BSDF mixture PDF.
    pub bsdf_pdf: f32,
    /// Balance-heuristic weight assigned to the emitter proposal.
    pub mis_weight: f32,
}

/// Emissive-triangle NEE input, BSDF evaluation, or arithmetic was invalid.
#[derive(Debug, Error)]
pub enum PathEmissiveNeeError {
    #[error("emissive NEE surface, emitter, or PDF is invalid")]
    InvalidInput,
    #[error(transparent)]
    Bsdf(#[from] PathBsdfError),
    #[error("emissive NEE contribution is non-finite")]
    NonFiniteResult,
    #[error("emissive NEE dispatch parameters are invalid")]
    InvalidParameters,
    #[error("emissive NEE buffers have incompatible usage, size, or aliasing")]
    InvalidBuffer,
    /// Descriptor lease must retain exactly the buffers supplied to this stage.
    #[error("compute descriptor resources do not match the stage buffer arguments")]
    DescriptorResourceMismatch,
    #[error("path-tracing plan entry is not a compatible emissive NEE dispatch")]
    InvalidPlanDispatch,
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Converts one sampled emitter's area PDF into solid angle and evaluates its MIS contribution.
pub fn evaluate_path_emissive_nee(
    input: PathEmissiveNeeInput,
) -> Result<PathEmissiveNeeContribution, PathEmissiveNeeError> {
    let normal = Vec3::from_array(input.normal);
    let view = Vec3::from_array(input.view_direction);
    let surface = Vec3::from_array(input.surface_position);
    let light_position = Vec3::from_array([
        input.emitter_sample.position[0],
        input.emitter_sample.position[1],
        input.emitter_sample.position[2],
    ]);
    let emitter_normal = Vec3::from_array([
        input.emitter_sample.normal[0],
        input.emitter_sample.normal[1],
        input.emitter_sample.normal[2],
    ]);
    let emission = [
        input.emitter_sample.emissive[0],
        input.emitter_sample.emissive[1],
        input.emitter_sample.emissive[2],
    ];
    let area_pdf = input.emitter_sample.pdf_area[0];
    if !normal.is_finite()
        || (normal.length_squared() - 1.0).abs() > 1.0e-3
        || !view.is_finite()
        || (view.length_squared() - 1.0).abs() > 1.0e-3
        || !surface.is_finite()
        || !light_position.is_finite()
        || !emitter_normal.is_finite()
        || (emitter_normal.length_squared() - 1.0).abs() > 1.0e-3
        || !emission.into_iter().all(|v| v.is_finite() && v >= 0.0)
        || !area_pdf.is_finite()
        || area_pdf <= 0.0
        || input.emitter_sample.position[3] != 0.0
        || input.emitter_sample.normal[3] != 0.0
        || input.emitter_sample.emissive[3] != 0.0
        || input.emitter_sample.pdf_area[1..] != [0.0; 3]
    {
        return Err(PathEmissiveNeeError::InvalidInput);
    }
    let offset = light_position - surface;
    let distance_squared = offset.length_squared();
    if !distance_squared.is_finite() || distance_squared <= 1.0e-12 {
        return Err(PathEmissiveNeeError::InvalidInput);
    }
    let distance = distance_squared.sqrt();
    let light = offset / distance;
    let surface_cosine = normal.dot(light).max(0.0);
    let emitter_cosine = emitter_normal.dot(-light).abs();
    if surface_cosine <= 0.0 || emitter_cosine <= 1.0e-7 {
        return Ok(PathEmissiveNeeContribution {
            radiance: [0.0; 3],
            light_pdf: 0.0,
            bsdf_pdf: 0.0,
            mis_weight: 0.0,
        });
    }
    let light_pdf = distance_squared * area_pdf / emitter_cosine;
    if !light_pdf.is_finite() || light_pdf <= 0.0 {
        return Err(PathEmissiveNeeError::InvalidInput);
    }
    let evaluation = evaluate_metallic_roughness_bsdf(
        input.normal,
        input.view_direction,
        light.to_array(),
        input.material,
    )?;
    let denominator = light_pdf + evaluation.pdf;
    if !denominator.is_finite() || denominator <= 0.0 {
        return Err(PathEmissiveNeeError::InvalidInput);
    }
    let mis_weight = light_pdf / denominator;
    let scale = if input.visible {
        surface_cosine * mis_weight / light_pdf
    } else {
        0.0
    };
    let radiance = [
        emission[0] * evaluation.value[0] * scale,
        emission[1] * evaluation.value[1] * scale,
        emission[2] * evaluation.value[2] * scale,
    ];
    if !radiance.into_iter().all(|v| v.is_finite() && v >= 0.0) {
        return Err(PathEmissiveNeeError::NonFiniteResult);
    }
    Ok(PathEmissiveNeeContribution {
        radiance,
        light_pdf,
        bsdf_pdf: evaluation.pdf,
        mis_weight,
    })
}

/// Samples one emissive triangle uniformly by emitter count, then uniformly by area.
/// The returned area PDF includes discrete emitter selection and matches the CPU path integrator.
pub fn sample_path_emissive_triangle(
    bvh: &CpuBvh,
    materials: &[PathMaterial],
    random: [f32; 3],
) -> Result<PathEmissiveTriangleSample, PathEmissiveNeeError> {
    if materials.len() != bvh.triangles().len()
        || !random
            .into_iter()
            .all(|v| v.is_finite() && (0.0..1.0).contains(&v))
    {
        return Err(PathEmissiveNeeError::InvalidInput);
    }
    let mut emitters = Vec::new();
    for (index, (triangle, material)) in bvh.triangles().iter().zip(materials).enumerate() {
        if !material
            .base_color
            .into_iter()
            .all(|v| v.is_finite() && v >= 0.0)
            || !material
                .emissive
                .into_iter()
                .all(|v| v.is_finite() && v >= 0.0)
            || !material.metallic.is_finite()
            || !(0.0..=1.0).contains(&material.metallic)
            || !material.roughness.is_finite()
            || !(0.0..=1.0).contains(&material.roughness)
        {
            return Err(PathEmissiveNeeError::InvalidInput);
        }
        if material.emissive.iter().any(|v| *v > 0.0) {
            let a = Vec3::from_array(triangle.a);
            let b = Vec3::from_array(triangle.b);
            let c = Vec3::from_array(triangle.c);
            let cross = (b - a).cross(c - a);
            let area = 0.5 * cross.length();
            if !area.is_finite() || area <= 1.0e-12 || !cross.is_finite() {
                return Err(PathEmissiveNeeError::InvalidInput);
            }
            emitters.push((index, area, cross.normalize()));
        }
    }
    if emitters.is_empty() {
        return Err(PathEmissiveNeeError::InvalidInput);
    }
    let selected = ((random[0] * emitters.len() as f32) as usize).min(emitters.len() - 1);
    let (index, area, normal) = emitters[selected];
    let triangle = bvh.triangles()[index];
    let root = random[1].sqrt();
    let bary_a = 1.0 - root;
    let bary_b = root * (1.0 - random[2]);
    let bary_c = root * random[2];
    let position = Vec3::from_array(triangle.a) * bary_a
        + Vec3::from_array(triangle.b) * bary_b
        + Vec3::from_array(triangle.c) * bary_c;
    PathEmissiveTriangleSample::new(
        position.to_array(),
        normal.to_array(),
        materials[index].emissive,
        1.0 / (emitters.len() as f32 * area),
    )
}

/// Encodes one 64-byte emitter sample record per path.
pub fn encode_path_emissive_samples(
    values: &[PathEmissiveTriangleSample],
) -> Result<Vec<u8>, PathEmissiveNeeError> {
    let mut bytes = Vec::with_capacity(
        values
            .len()
            .checked_mul(64)
            .ok_or(PathEmissiveNeeError::InvalidInput)?,
    );
    for v in values {
        PathEmissiveTriangleSample::new(
            [v.position[0], v.position[1], v.position[2]],
            [v.normal[0], v.normal[1], v.normal[2]],
            [v.emissive[0], v.emissive[1], v.emissive[2]],
            v.pdf_area[0],
        )?;
        if v.position[3] != 0.0
            || v.normal[3] != 0.0
            || v.emissive[3] != 0.0
            || v.pdf_area[1..] != [0.0; 3]
        {
            return Err(PathEmissiveNeeError::InvalidInput);
        }
        for x in v
            .position
            .into_iter()
            .chain(v.normal)
            .chain(v.emissive)
            .chain(v.pdf_area)
        {
            bytes.extend_from_slice(&x.to_ne_bytes());
        }
    }
    Ok(bytes)
}

/// Four-u32 push-constant ABI for one emissive-triangle NEE dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PathEmissiveNeeParameters {
    pub ray_count: u32,
    pub triangle_count: u32,
    pub node_count: u32,
    pub primitive_count: u32,
}

/// Vulkan compute pipeline for emissive-triangle NEE and BVH visibility.
pub struct VulkanPathEmissiveNee<'pipeline, 'layouts, 'device> {
    layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
    pipeline: VulkanComputePipeline<'pipeline, 'layouts, 'device>,
}
impl<'pipeline, 'layouts, 'device> VulkanPathEmissiveNee<'pipeline, 'layouts, 'device> {
    /// Creates the eight-storage-buffer compute pipeline.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
        shader: &'pipeline VulkanShaderModule<'device>,
    ) -> Result<Self, PathEmissiveNeeError> {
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
        parameters: PathEmissiveNeeParameters,
        triangles: &'recording VulkanBuffer<'device>,
        rays: &'recording VulkanBuffer<'device>,
        hits: &'recording VulkanBuffer<'device>,
        materials: &'recording VulkanBuffer<'device>,
        nodes: &'recording VulkanBuffer<'device>,
        primitive_indices: &'recording VulkanBuffer<'device>,
        samples: &'recording VulkanBuffer<'device>,
        output: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathEmissiveNeeError> {
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(PathEmissiveNeeError::InvalidPlanDispatch)?;
        if plan.path_count() != parameters.ray_count
            || dispatch.stage != PathTraceDispatchStage::EmissiveNee
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer != dispatch.input_ray_buffer
        {
            return Err(PathEmissiveNeeError::InvalidPlanDispatch);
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

    /// Records emissive-triangle direct-light estimation. Bindings are triangles, rays, hits, materials, BVH nodes, primitive indices, emitter samples, and output radiance.
    #[allow(clippy::too_many_arguments)]
    pub fn record<'recording, 'pool>(
        &'recording self,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathEmissiveNeeParameters,
        triangles: &'recording VulkanBuffer<'device>,
        rays: &'recording VulkanBuffer<'device>,
        hits: &'recording VulkanBuffer<'device>,
        materials: &'recording VulkanBuffer<'device>,
        nodes: &'recording VulkanBuffer<'device>,
        primitive_indices: &'recording VulkanBuffer<'device>,
        emitter_samples: &'recording VulkanBuffer<'device>,
        output: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathEmissiveNeeError> {
        if !descriptor_matches_buffers(
            &descriptor_set,
            &[
                triangles,
                rays,
                hits,
                materials,
                nodes,
                primitive_indices,
                emitter_samples,
                output,
            ],
        ) {
            return Err(PathEmissiveNeeError::DescriptorResourceMismatch);
        }

        if parameters.ray_count == 0
            || parameters.triangle_count == 0
            || parameters.node_count == 0
            || parameters.primitive_count != parameters.triangle_count
        {
            return Err(PathEmissiveNeeError::InvalidParameters);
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
            (emitter_samples, count.checked_mul(64)),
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
            return Err(PathEmissiveNeeError::InvalidBuffer);
        }
        let handles = [
            triangles.handle(),
            rays.handle(),
            hits.handle(),
            materials.handle(),
            nodes.handle(),
            primitive_indices.handle(),
            emitter_samples.handle(),
            output.handle(),
        ];
        for i in 0..handles.len() {
            if handles[i + 1..].contains(&handles[i]) {
                return Err(PathEmissiveNeeError::InvalidBuffer);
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
                    buffer: emitter_samples,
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
    fn input(visible: bool) -> PathEmissiveNeeInput {
        PathEmissiveNeeInput {
            normal: [0.0, 0.0, 1.0],
            view_direction: [0.0, 0.0, 1.0],
            surface_position: [0.0, 0.0, 0.0],
            material: PathMaterial {
                base_color: [0.8, 0.4, 0.2],
                metallic: 0.0,
                roughness: 0.5,
                emissive: [0.0; 3],
            },
            emitter_sample: PathEmissiveTriangleSample::new(
                [0.0, 0.0, 2.0],
                [0.0, 0.0, -1.0],
                [2.0, 1.0, 0.5],
                0.25,
            )
            .expect("sample"),
            visible,
        }
    }
    #[test]
    fn visible_emitter_nee_matches_balance_formula() {
        let v = evaluate_path_emissive_nee(input(true)).expect("visible");
        assert!(v.radiance.iter().all(|x| x.is_finite() && *x > 0.0));
        assert!((v.mis_weight - v.light_pdf / (v.light_pdf + v.bsdf_pdf)).abs() < 1e-6);
    }
    #[test]
    fn occluded_emitter_sample_contributes_zero() {
        assert_eq!(
            evaluate_path_emissive_nee(input(false))
                .expect("occluded")
                .radiance,
            [0.0; 3]
        );
    }
    #[test]
    fn rejects_invalid_emitter_record() {
        let mut v = input(true);
        v.emitter_sample.pdf_area[0] = 0.0;
        assert!(evaluate_path_emissive_nee(v).is_err());
    }
    #[test]
    fn samples_emitter_uniformly_by_count_and_area() {
        let triangle = z_ideal_renderer::Triangle {
            a: [-1.0, -1.0, 2.0],
            b: [0.0, 1.0, 2.0],
            c: [1.0, -1.0, 2.0],
        };
        let bvh = CpuBvh::build(&[triangle]).expect("BVH");
        let materials = [PathMaterial {
            base_color: [0.0; 3],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [2.0, 1.0, 0.5],
        }];
        let sample =
            sample_path_emissive_triangle(&bvh, &materials, [0.5, 0.25, 0.75]).expect("sample");
        assert!((sample.pdf_area[0] - 0.5).abs() < 1e-6);
        assert!((sample.normal[2] + 1.0).abs() < 1e-6);
        assert!(sample.position[..3].iter().all(|v| v.is_finite()));
    }
    #[test]
    fn encodes_four_vec4_emitter_record() {
        let v = input(true).emitter_sample;
        assert_eq!(
            encode_path_emissive_samples(&[v]).expect("encode").len(),
            64
        );
        assert_eq!(std::mem::size_of::<PathEmissiveTriangleSample>(), 64);
    }
    #[test]
    fn shader_reflects_eight_storage_buffers_and_push_constants() {
        let shader = compile_path_emissive_nee_shader().expect("compile");
        assert_eq!(shader.reflection().descriptors.len(), 8);
        assert_eq!(shader.reflection().push_constant_size, Some(16));
    }
}
