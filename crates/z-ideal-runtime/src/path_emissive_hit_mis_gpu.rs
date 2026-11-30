//! Complementary balance-heuristic MIS for BSDF paths that hit emissive triangles.
use crate::path_trace_execution::descriptor_matches_buffers;
use crate::{PathTraceDispatchPlan, PathTraceDispatchStage};
use ash::vk;
use thiserror::Error;
use z_ideal_math::Vec3;
use z_ideal_renderer::{
    BufferBarrier, CommandBufferRecording, CompiledShader, DescriptorSetLeaseRef,
    ShaderCompileConfig, ShaderStage, VulkanBuffer, VulkanComputePipeline, VulkanError,
    VulkanPipelineLayout, VulkanShaderModule, compile_glsl,
};

/// Compute shader that weights only the emissive contribution of BSDF-hit paths.
pub const PATH_EMISSIVE_HIT_MIS_COMPUTE_SHADER: &str =
    include_str!("../shaders/path_emissive_hit_mis.comp");

/// Compiles and reflects the complementary emissive-hit MIS shader.
pub fn compile_path_emissive_hit_mis_shader() -> Result<CompiledShader, VulkanError> {
    let mut config = ShaderCompileConfig::new(ShaderStage::Compute);
    config.source_name = "z-ideal/path_emissive_hit_mis.comp".to_owned();
    compile_glsl(PATH_EMISSIVE_HIT_MIS_COMPUTE_SHADER, &config)
}

/// Per-path previous-vertex information used to evaluate the competing emitter proposal.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct PathEmissiveHitMisInput {
    /// Exact world-space position of the previous surface, before ray-origin offset.
    pub previous_position: [f32; 4],
    /// X is the BSDF solid-angle PDF; Y is 1 when a previous surface exists; ZW are zero.
    pub proposal: [f32; 4],
}

impl PathEmissiveHitMisInput {
    /// Creates a record for a BSDF continuation or a primary camera ray.
    pub fn new(
        previous_position: Option<[f32; 3]>,
        bsdf_pdf: f32,
    ) -> Result<Self, PathEmissiveHitMisError> {
        if !bsdf_pdf.is_finite() || bsdf_pdf < 0.0 {
            return Err(PathEmissiveHitMisError::InvalidPdf);
        }
        let (position, has_previous) = match previous_position {
            Some(position) if position.into_iter().all(f32::is_finite) && bsdf_pdf > 0.0 => {
                (position, 1.0)
            }
            Some(_) => return Err(PathEmissiveHitMisError::InvalidInput),
            None if bsdf_pdf == 0.0 => ([0.0; 3], 0.0),
            None => return Err(PathEmissiveHitMisError::InvalidInput),
        };
        Ok(Self {
            previous_position: [position[0], position[1], position[2], 0.0],
            proposal: [bsdf_pdf, has_previous, 0.0, 0.0],
        })
    }
}

/// Encodes one 32-byte previous-vertex record per path.
pub fn encode_path_emissive_hit_mis_inputs(
    values: &[PathEmissiveHitMisInput],
) -> Result<Vec<u8>, PathEmissiveHitMisError> {
    let size = values
        .len()
        .checked_mul(32)
        .ok_or(PathEmissiveHitMisError::AllocationFailed)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(size)
        .map_err(|_| PathEmissiveHitMisError::AllocationFailed)?;
    for value in values {
        if value.previous_position[3] != 0.0 || value.proposal[2] != 0.0 || value.proposal[3] != 0.0
        {
            return Err(PathEmissiveHitMisError::InvalidInput);
        }
        let has_previous = value.proposal[1];
        if has_previous == 0.0 {
            if value.previous_position[..3] != [0.0; 3] || value.proposal[0] != 0.0 {
                return Err(PathEmissiveHitMisError::InvalidInput);
            }
        } else if has_previous != 1.0
            || !value.previous_position[..3].iter().all(|v| v.is_finite())
            || !value.proposal[0].is_finite()
            || value.proposal[0] <= 0.0
        {
            return Err(PathEmissiveHitMisError::InvalidInput);
        }
        for component in value.previous_position.into_iter().chain(value.proposal) {
            bytes.extend_from_slice(&component.to_ne_bytes());
        }
    }
    Ok(bytes)
}

/// Returns the balance-heuristic weight for a BSDF-sampled emissive hit.
pub fn path_emissive_hit_mis_weight(
    previous_position: Option<[f32; 3]>,
    hit_position: [f32; 3],
    emitter_normal: [f32; 3],
    emitter_area: f32,
    emitter_count: u32,
    bsdf_pdf: f32,
) -> Result<f32, PathEmissiveHitMisError> {
    if !hit_position.into_iter().all(f32::is_finite)
        || !emitter_normal.into_iter().all(f32::is_finite)
        || !emitter_area.is_finite()
        || emitter_area <= 1.0e-12
        || emitter_count == 0
        || !bsdf_pdf.is_finite()
        || bsdf_pdf < 0.0
    {
        return Err(PathEmissiveHitMisError::InvalidInput);
    }
    let Some(previous_position) = previous_position else {
        if bsdf_pdf != 0.0 {
            return Err(PathEmissiveHitMisError::InvalidInput);
        }
        return Ok(1.0);
    };
    if !previous_position.into_iter().all(f32::is_finite) || bsdf_pdf <= 0.0 {
        return Err(PathEmissiveHitMisError::InvalidInput);
    }
    let normal = Vec3::from_array(emitter_normal);
    if (normal.length_squared() - 1.0).abs() > 1.0e-3 {
        return Err(PathEmissiveHitMisError::InvalidInput);
    }
    let offset = Vec3::from_array(hit_position) - Vec3::from_array(previous_position);
    let distance_squared = offset.length_squared();
    if !distance_squared.is_finite() || distance_squared <= 1.0e-12 {
        return Err(PathEmissiveHitMisError::InvalidInput);
    }
    let direction = offset / distance_squared.sqrt();
    let emitter_cosine = normal.dot(-direction).abs();
    if emitter_cosine <= 1.0e-7 {
        // The area-light proposal has zero density at a grazing emitter angle,
        // so the BSDF proposal receives the full balance-heuristic weight.
        return Ok(1.0);
    }
    let light_pdf = distance_squared / (emitter_cosine * emitter_area * emitter_count as f32);
    let denominator = bsdf_pdf + light_pdf;
    if !light_pdf.is_finite() || light_pdf <= 0.0 || !denominator.is_finite() || denominator <= 0.0
    {
        return Err(PathEmissiveHitMisError::InvalidPdf);
    }
    Ok(bsdf_pdf / denominator)
}

/// Errors from input encoding, dispatch validation, or Vulkan recording.
#[derive(Debug, Error)]
pub enum PathEmissiveHitMisError {
    #[error("emissive-hit MIS input is invalid")]
    InvalidInput,
    #[error("emissive-hit MIS proposal PDF is invalid")]
    InvalidPdf,
    #[error("emissive-hit MIS input allocation failed")]
    AllocationFailed,
    #[error("emissive-hit MIS dispatch parameters are invalid")]
    InvalidParameters,
    #[error("emissive-hit MIS buffers have incompatible usage, size, or aliasing")]
    InvalidBuffer,
    /// Descriptor lease must retain exactly the buffers supplied to this stage.
    #[error("compute descriptor resources do not match the stage buffer arguments")]
    DescriptorResourceMismatch,
    #[error("path-tracing plan entry is not a compatible EmissiveHitMis dispatch")]
    InvalidPlanDispatch,
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Four-u32 push-constant ABI for one emissive-hit MIS dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PathEmissiveHitMisParameters {
    /// Number of path slots.
    pub ray_count: u32,
    /// Number of source triangles.
    pub triangle_count: u32,
    /// Number of emissive triangles used by the direct-light proposal.
    pub emitter_count: u32,
    /// Reserved and required to be zero.
    pub reserved: u32,
}

/// Vulkan compute pipeline for complementary BSDF-hit emitter MIS.
pub struct VulkanPathEmissiveHitMis<'pipeline, 'layouts, 'device> {
    layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
    pipeline: VulkanComputePipeline<'pipeline, 'layouts, 'device>,
}

impl<'pipeline, 'layouts, 'device> VulkanPathEmissiveHitMis<'pipeline, 'layouts, 'device> {
    /// Creates the six-storage-buffer compute pipeline.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
        shader: &'pipeline VulkanShaderModule<'device>,
    ) -> Result<Self, PathEmissiveHitMisError> {
        Ok(Self {
            layout,
            pipeline: VulkanComputePipeline::new(layout, shader)?,
        })
    }

    /// Records this MIS stage from a validated path-tracing plan entry.
    ///
    /// The selected entry must match `EmissiveHitMis`, preserve ray-buffer parity,
    /// and represent exactly `parameters.ray_count` paths. Descriptors and
    /// resource selection remain caller-managed.
    #[allow(clippy::too_many_arguments)]
    pub fn record_plan_dispatch<'recording, 'pool>(
        &'recording self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathEmissiveHitMisParameters,
        triangles: &'recording VulkanBuffer<'device>,
        rays: &'recording VulkanBuffer<'device>,
        hits: &'recording VulkanBuffer<'device>,
        materials: &'recording VulkanBuffer<'device>,
        previous_vertices: &'recording VulkanBuffer<'device>,
        emissive_radiance: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathEmissiveHitMisError> {
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(PathEmissiveHitMisError::InvalidPlanDispatch)?;
        if plan.path_count() != parameters.ray_count
            || dispatch.stage != PathTraceDispatchStage::EmissiveHitMis
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer != dispatch.input_ray_buffer
        {
            return Err(PathEmissiveHitMisError::InvalidPlanDispatch);
        }
        self.record(
            descriptor_set,
            parameters,
            triangles,
            rays,
            hits,
            materials,
            previous_vertices,
            emissive_radiance,
            recording,
        )
    }

    /// Applies the BSDF-proposal weight to a separate, unweighted emissive contribution buffer.
    ///
    /// Bindings are triangles, rays, hits, materials, previous-vertex records, and emissive
    /// contribution radiance. The radiance buffer must not contain diffuse or direct-light terms.
    #[allow(clippy::too_many_arguments)]
    pub fn record<'recording, 'pool>(
        &'recording self,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathEmissiveHitMisParameters,
        triangles: &'recording VulkanBuffer<'device>,
        rays: &'recording VulkanBuffer<'device>,
        hits: &'recording VulkanBuffer<'device>,
        materials: &'recording VulkanBuffer<'device>,
        previous_vertices: &'recording VulkanBuffer<'device>,
        emissive_radiance: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathEmissiveHitMisError> {
        if !descriptor_matches_buffers(
            &descriptor_set,
            &[
                triangles,
                rays,
                hits,
                materials,
                previous_vertices,
                emissive_radiance,
            ],
        ) {
            return Err(PathEmissiveHitMisError::DescriptorResourceMismatch);
        }

        if parameters.ray_count == 0
            || parameters.triangle_count == 0
            || parameters.emitter_count > parameters.triangle_count
            || parameters.reserved != 0
        {
            return Err(PathEmissiveHitMisError::InvalidParameters);
        }
        let count = u64::from(parameters.ray_count);
        let triangle_count = u64::from(parameters.triangle_count);
        let required = [
            (triangles, triangle_count.checked_mul(48)),
            (rays, count.checked_mul(32)),
            (hits, count.checked_mul(32)),
            (materials, triangle_count.checked_mul(32)),
            (previous_vertices, count.checked_mul(32)),
            (emissive_radiance, count.checked_mul(16)),
        ];
        if required.iter().any(|(buffer, size)| {
            size.is_none_or(|size| {
                !buffer
                    .usage()
                    .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
                    || buffer.size() < size
            })
        }) {
            return Err(PathEmissiveHitMisError::InvalidBuffer);
        }
        let handles = [
            triangles.handle(),
            rays.handle(),
            hits.handle(),
            materials.handle(),
            previous_vertices.handle(),
            emissive_radiance.handle(),
        ];
        for i in 0..handles.len() {
            if handles[i + 1..].contains(&handles[i]) {
                return Err(PathEmissiveHitMisError::InvalidBuffer);
            }
        }
        let mut push = Vec::with_capacity(16);
        for value in [
            parameters.ray_count,
            parameters.triangle_count,
            parameters.emitter_count,
            parameters.reserved,
        ] {
            push.extend_from_slice(&value.to_ne_bytes());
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
                    buffer: previous_vertices,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: emissive_radiance,
                    source_access: vk::AccessFlags::HOST_WRITE | vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE,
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
                buffer: emissive_radiance,
                source_access: vk::AccessFlags::SHADER_WRITE,
                destination_access: vk::AccessFlags::SHADER_READ
                    | vk::AccessFlags::SHADER_WRITE
                    | vk::AccessFlags::HOST_READ,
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

    #[test]
    fn emissive_hit_weight_matches_balance_heuristic() {
        let weight = path_emissive_hit_mis_weight(
            Some([0.0, 0.0, 0.0]),
            [0.0, 0.0, 2.0],
            [0.0, 0.0, -1.0],
            2.0,
            2,
            0.25,
        )
        .expect("valid emitter hit");
        let light_pdf = 4.0 / (1.0 * 2.0 * 2.0);
        assert!((weight - 0.25 / (0.25 + light_pdf)).abs() < 1.0e-6);
    }

    #[test]
    fn grazing_emitter_hit_keeps_full_bsdf_weight() {
        assert_eq!(
            path_emissive_hit_mis_weight(
                Some([0.0, 0.0, 0.0]),
                [0.0, 0.0, 2.0],
                [1.0, 0.0, 0.0],
                2.0,
                1,
                0.25,
            )
            .expect("grazing hit"),
            1.0
        );
    }

    #[test]
    fn primary_emissive_hit_has_no_competing_light_proposal() {
        assert_eq!(
            path_emissive_hit_mis_weight(None, [0.0, 0.0, 2.0], [0.0, 0.0, -1.0], 2.0, 1, 0.0)
                .expect("primary hit"),
            1.0
        );
    }

    #[test]
    fn rejects_invalid_proposal_and_geometry() {
        assert!(
            path_emissive_hit_mis_weight(Some([0.0; 3]), [0.0; 3], [0.0, 0.0, -1.0], 2.0, 1, 0.2)
                .is_err()
        );
        assert!(
            path_emissive_hit_mis_weight(
                Some([0.0; 3]),
                [0.0, 0.0, 2.0],
                [0.0, 0.0, -1.0],
                2.0,
                0,
                0.2
            )
            .is_err()
        );
    }

    #[test]
    fn encodes_previous_vertex_and_pdf_record() {
        let values = [
            PathEmissiveHitMisInput::new(None, 0.0).expect("primary"),
            PathEmissiveHitMisInput::new(Some([1.0, 2.0, 3.0]), 0.5).expect("continuation"),
        ];
        assert_eq!(
            encode_path_emissive_hit_mis_inputs(&values)
                .expect("encode")
                .len(),
            64
        );
        assert_eq!(std::mem::size_of::<PathEmissiveHitMisInput>(), 32);
    }

    #[test]
    fn shader_reflects_six_storage_bindings_and_push_constants() {
        let shader = compile_path_emissive_hit_mis_shader().expect("compile shader");
        assert_eq!(shader.reflection().stage, ShaderStage::Compute);
        assert_eq!(shader.reflection().descriptors.len(), 6);
        for binding in 0..6 {
            assert!(shader.reflection().descriptors.iter().any(|descriptor| {
                descriptor.set == 0
                    && descriptor.binding == binding
                    && descriptor.descriptor_type == vk::DescriptorType::STORAGE_BUFFER
                    && descriptor.stage.contains(vk::ShaderStageFlags::COMPUTE)
            }));
        }
        assert_eq!(shader.reflection().push_constant_size, Some(16));
    }
}
