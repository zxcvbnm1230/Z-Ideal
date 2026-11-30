//! Vulkan compute pass for uniform-by-emitter, uniform-by-area triangle sampling.
use crate::path_trace_execution::descriptor_matches_buffers;
use ash::vk;
use thiserror::Error;
use z_ideal_renderer::{
    BufferBarrier, CommandBufferRecording, CompiledShader, CpuBvh, DescriptorSetLeaseRef,
    ShaderCompileConfig, ShaderStage, VulkanBuffer, VulkanComputePipeline, VulkanError,
    VulkanPipelineLayout, VulkanShaderModule, compile_glsl,
};

use crate::{
    PathEmissiveNeeError, PathEmissiveTriangleSample, PathMaterial, PathTraceDispatchPlan,
    PathTraceDispatchStage,
};

/// Compute shader that generates one emissive-triangle sample per path slot.
pub const PATH_EMISSIVE_SAMPLE_COMPUTE_SHADER: &str =
    include_str!("../shaders/path_emissive_sample.comp");

/// Compiles and reflects the emissive-triangle sampling shader.
pub fn compile_path_emissive_sample_shader() -> Result<CompiledShader, VulkanError> {
    let mut config = ShaderCompileConfig::new(ShaderStage::Compute);
    config.source_name = "z-ideal/path_emissive_sample.comp".to_owned();
    compile_glsl(PATH_EMISSIVE_SAMPLE_COMPUTE_SHADER, &config)
}

/// Push constants for one emitter-sampling dispatch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct PathEmissiveSampleParameters {
    /// Number of per-path random/output records.
    pub sample_count: u32,
    /// Number of original triangle/material records.
    pub triangle_count: u32,
    /// Number of entries in the compact emissive-triangle index table.
    pub emitter_count: u32,
    /// Reserved ABI field; must be zero.
    pub reserved: u32,
}

/// Emissive sampling input, readback, or dispatch was invalid.
#[derive(Debug, Error)]
pub enum PathEmissiveSampleError {
    #[error("emissive sampling random buffer allocation failed")]
    AllocationFailed,
    #[error("emissive sampling parameters are invalid")]
    InvalidParameters,
    #[error("emissive sampling material data is invalid")]
    InvalidMaterial,
    #[error("emissive triangle geometry is invalid")]
    InvalidEmitterGeometry,
    #[error("emissive sampling buffers have incompatible usage, size, or aliasing")]
    InvalidBuffer,
    /// Descriptor lease must retain exactly the buffers supplied to this stage.
    #[error("compute descriptor resources do not match the stage buffer arguments")]
    DescriptorResourceMismatch,
    #[error("emissive sampling readback record is invalid")]
    InvalidReadback,
    #[error("emissive sampling random values must be finite and in [0, 1)")]
    InvalidRandomSample,
    #[error("path-tracing plan entry is not a compatible EmissiveSample dispatch")]
    InvalidPlanDispatch,
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
    #[error(transparent)]
    Sample(#[from] PathEmissiveNeeError),
}

/// Encodes original triangle indices for all emissive materials as a packed std430 u32 array.
///
/// The output preserves source triangle order, matching the triangle and material
/// arrays consumed by [`VulkanPathEmissiveSampler`]. A zero-length result means
/// the scene has no emitters. The BVH triangle array and material array must
/// have matching lengths and retain their order when uploaded.
pub fn encode_path_emissive_triangle_indices(
    bvh: &CpuBvh,
    materials: &[PathMaterial],
) -> Result<Vec<u8>, PathEmissiveSampleError> {
    if materials.len() != bvh.triangles().len() {
        return Err(PathEmissiveSampleError::InvalidParameters);
    }
    u32::try_from(materials.len()).map_err(|_| PathEmissiveSampleError::InvalidParameters)?;
    let byte_count = materials
        .len()
        .checked_mul(4)
        .ok_or(PathEmissiveSampleError::InvalidParameters)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(byte_count)
        .map_err(|_| PathEmissiveSampleError::AllocationFailed)?;
    for (index, material) in materials.iter().enumerate() {
        if !material
            .base_color
            .iter()
            .all(|value| value.is_finite() && *value >= 0.0)
            || !material
                .emissive
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
            || !material.metallic.is_finite()
            || !(0.0..=1.0).contains(&material.metallic)
            || !material.roughness.is_finite()
            || !(0.0..=1.0).contains(&material.roughness)
        {
            return Err(PathEmissiveSampleError::InvalidMaterial);
        }
        if material.emissive.iter().any(|value| *value > 0.0) {
            let triangle = &bvh.triangles()[index];
            let a = z_ideal_math::Vec3::from_array(triangle.a);
            let b = z_ideal_math::Vec3::from_array(triangle.b);
            let c = z_ideal_math::Vec3::from_array(triangle.c);
            let cross = (b - a).cross(c - a);
            let cross_length = cross.length();
            if !a.is_finite()
                || !b.is_finite()
                || !c.is_finite()
                || !cross.is_finite()
                || !cross_length.is_finite()
                || cross_length <= 2.0e-12
            {
                return Err(PathEmissiveSampleError::InvalidEmitterGeometry);
            }
            let index =
                u32::try_from(index).map_err(|_| PathEmissiveSampleError::InvalidParameters)?;
            bytes.extend_from_slice(&index.to_ne_bytes());
        }
    }
    Ok(bytes)
}

/// Encodes one validated random triplet per path as a std430 vec4 array.
pub fn encode_path_emissive_random_samples(
    samples: &[[f32; 3]],
) -> Result<Vec<u8>, PathEmissiveSampleError> {
    let byte_count = samples
        .len()
        .checked_mul(16)
        .ok_or(PathEmissiveSampleError::InvalidParameters)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(byte_count)
        .map_err(|_| PathEmissiveSampleError::AllocationFailed)?;
    for sample in samples {
        if !sample
            .iter()
            .all(|value| value.is_finite() && (0.0..1.0).contains(value))
        {
            return Err(PathEmissiveSampleError::InvalidRandomSample);
        }
        for value in [sample[0], sample[1], sample[2], 0.0] {
            bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
    Ok(bytes)
}

/// Decodes one 64-byte emitter sample. An all-zero record means no emissive triangles.
pub fn decode_path_emissive_sample(
    bytes: &[u8],
) -> Result<Option<PathEmissiveTriangleSample>, PathEmissiveSampleError> {
    if bytes.len() != 64 {
        return Err(PathEmissiveSampleError::InvalidReadback);
    }
    let mut values = [0.0_f32; 16];
    for (index, value) in values.iter_mut().enumerate() {
        let offset = index * 4;
        *value = f32::from_ne_bytes(
            bytes[offset..offset + 4]
                .try_into()
                .map_err(|_| PathEmissiveSampleError::InvalidReadback)?,
        );
    }
    if values.iter().all(|value| *value == 0.0) {
        return Ok(None);
    }
    if !values.iter().all(|value| value.is_finite())
        || values[3] != 0.0
        || values[7] != 0.0
        || values[11] != 0.0
        || values[13..16] != [0.0; 3]
    {
        return Err(PathEmissiveSampleError::InvalidReadback);
    }
    PathEmissiveTriangleSample::new(
        [values[0], values[1], values[2]],
        [values[4], values[5], values[6]],
        [values[8], values[9], values[10]],
        values[12],
    )
    .map(Some)
    .map_err(PathEmissiveSampleError::Sample)
}

/// Reusable Vulkan compute pipeline for emitter sampling.
pub struct VulkanPathEmissiveSampler<'pipeline, 'layouts, 'device> {
    layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
    pipeline: VulkanComputePipeline<'pipeline, 'layouts, 'device>,
}

impl<'pipeline, 'layouts, 'device> VulkanPathEmissiveSampler<'pipeline, 'layouts, 'device> {
    /// Creates the five-storage-buffer compute pipeline.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout<'layouts, 'device>,
        shader: &'pipeline VulkanShaderModule<'device>,
    ) -> Result<Self, PathEmissiveSampleError> {
        Ok(Self {
            layout,
            pipeline: VulkanComputePipeline::new(layout, shader)?,
        })
    }

    /// Records this sampling stage from a validated path-tracing plan entry.
    ///
    /// The selected entry must match the sampling stage, preserve the current
    /// ray-buffer parity, and represent exactly `parameters.sample_count` paths.
    /// Buffer descriptors and resource ownership remain caller-managed.
    #[allow(clippy::too_many_arguments)]
    pub fn record_plan_dispatch<'recording, 'pool>(
        &'recording self,
        plan: &PathTraceDispatchPlan,
        dispatch_index: usize,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathEmissiveSampleParameters,
        triangles: &'recording VulkanBuffer<'device>,
        materials: &'recording VulkanBuffer<'device>,
        random_samples: &'recording VulkanBuffer<'device>,
        emitter_indices: &'recording VulkanBuffer<'device>,
        output: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathEmissiveSampleError> {
        let dispatch = plan
            .dispatches()
            .get(dispatch_index)
            .ok_or(PathEmissiveSampleError::InvalidPlanDispatch)?;
        if plan.path_count() != parameters.sample_count
            || dispatch.stage != PathTraceDispatchStage::EmissiveSample
            || dispatch.input_ray_buffer > 1
            || dispatch.output_ray_buffer != dispatch.input_ray_buffer
        {
            return Err(PathEmissiveSampleError::InvalidPlanDispatch);
        }
        self.record(
            descriptor_set,
            parameters,
            triangles,
            materials,
            random_samples,
            emitter_indices,
            output,
            recording,
        )
    }

    /// Records one sample per path. Bindings are triangles, materials, random vec4s, compact u32 emitter indices, and 64-byte output records. `emitter_count` must match the encoded index-table length.
    #[allow(clippy::too_many_arguments)]
    pub fn record<'recording, 'pool>(
        &'recording self,
        descriptor_set: DescriptorSetLeaseRef<'recording>,
        parameters: PathEmissiveSampleParameters,
        triangles: &'recording VulkanBuffer<'device>,
        materials: &'recording VulkanBuffer<'device>,
        random_samples: &'recording VulkanBuffer<'device>,
        emitter_indices: &'recording VulkanBuffer<'device>,
        output: &'recording VulkanBuffer<'device>,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'device>,
    ) -> Result<(), PathEmissiveSampleError> {
        if !descriptor_matches_buffers(
            &descriptor_set,
            &[
                triangles,
                materials,
                random_samples,
                emitter_indices,
                output,
            ],
        ) {
            return Err(PathEmissiveSampleError::DescriptorResourceMismatch);
        }

        if parameters.sample_count == 0
            || parameters.triangle_count == 0
            || parameters.reserved != 0
            || parameters.emitter_count > parameters.triangle_count
        {
            return Err(PathEmissiveSampleError::InvalidParameters);
        }
        let sample_count = u64::from(parameters.sample_count);
        let triangle_count = u64::from(parameters.triangle_count);
        let emitter_count = u64::from(parameters.emitter_count);
        let required = [
            (triangles, triangle_count.checked_mul(48)),
            (materials, triangle_count.checked_mul(32)),
            (random_samples, sample_count.checked_mul(16)),
            (emitter_indices, emitter_count.checked_mul(4)),
            (output, sample_count.checked_mul(64)),
        ];
        if required.iter().any(|(buffer, size)| {
            size.is_none_or(|size| {
                !buffer
                    .usage()
                    .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
                    || buffer.size() < size
            })
        }) {
            return Err(PathEmissiveSampleError::InvalidBuffer);
        }
        let handles = [
            triangles.handle(),
            materials.handle(),
            random_samples.handle(),
            emitter_indices.handle(),
            output.handle(),
        ];
        for index in 0..handles.len() {
            if handles[index + 1..].contains(&handles[index]) {
                return Err(PathEmissiveSampleError::InvalidBuffer);
            }
        }
        let mut push = Vec::with_capacity(16);
        for value in [
            parameters.sample_count,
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
                    buffer: materials,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: random_samples,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: emitter_indices,
                    source_access: vk::AccessFlags::HOST_WRITE,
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
        recording.dispatch(parameters.sample_count.div_ceil(64), 1, 1)?;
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

    #[test]
    fn shader_reflects_five_storage_bindings_and_sixteen_byte_push_constants() {
        let shader = compile_path_emissive_sample_shader().expect("compile emitter sample shader");
        assert_eq!(shader.reflection().stage, ShaderStage::Compute);
        assert_eq!(shader.reflection().descriptors.len(), 5);
        for binding in 0..5 {
            assert!(shader.reflection().descriptors.iter().any(|descriptor| {
                descriptor.set == 0
                    && descriptor.binding == binding
                    && descriptor.descriptor_type == vk::DescriptorType::STORAGE_BUFFER
                    && descriptor.stage.contains(vk::ShaderStageFlags::COMPUTE)
            }));
        }
        assert_eq!(shader.reflection().push_constant_size, Some(16));
        assert_eq!(std::mem::size_of::<PathEmissiveSampleParameters>(), 16);
    }

    #[test]
    fn compact_emitter_table_preserves_original_triangle_indices_and_validates_materials() {
        let materials = [
            PathMaterial {
                base_color: [1.0; 3],
                metallic: 0.0,
                roughness: 0.5,
                emissive: [0.0; 3],
            },
            PathMaterial {
                base_color: [1.0; 3],
                metallic: 0.0,
                roughness: 0.5,
                emissive: [1.0, 0.0, 0.0],
            },
            PathMaterial {
                base_color: [1.0; 3],
                metallic: 0.0,
                roughness: 0.5,
                emissive: [0.0, 2.0, 0.0],
            },
        ];
        let triangles = [
            z_ideal_renderer::Triangle {
                a: [0.0, 0.0, 0.0],
                b: [1.0, 0.0, 0.0],
                c: [0.0, 1.0, 0.0],
            },
            z_ideal_renderer::Triangle {
                a: [0.0, 0.0, 1.0],
                b: [1.0, 0.0, 1.0],
                c: [0.0, 1.0, 1.0],
            },
            z_ideal_renderer::Triangle {
                a: [0.0, 0.0, 2.0],
                b: [1.0, 0.0, 2.0],
                c: [0.0, 1.0, 2.0],
            },
        ];
        let bvh = CpuBvh::build(&triangles).unwrap();
        let encoded = encode_path_emissive_triangle_indices(&bvh, &materials).unwrap();
        let expected = [1_u32, 2_u32]
            .into_iter()
            .flat_map(u32::to_ne_bytes)
            .collect::<Vec<_>>();
        assert_eq!(encoded, expected);
        let empty: Vec<_> = materials
            .iter()
            .map(|material| PathMaterial {
                emissive: [0.0; 3],
                ..*material
            })
            .collect();
        assert!(
            encode_path_emissive_triangle_indices(&bvh, &empty)
                .unwrap()
                .is_empty()
        );
        let mut invalid = materials;
        invalid[0].roughness = f32::NAN;
        assert!(matches!(
            encode_path_emissive_triangle_indices(&bvh, &invalid),
            Err(PathEmissiveSampleError::InvalidMaterial)
        ));
        let degenerate = CpuBvh::build(&[
            triangles[0],
            z_ideal_renderer::Triangle {
                a: [0.0, 0.0, 1.0],
                b: [1.0, 0.0, 1.0],
                c: [2.0, 0.0, 1.0],
            },
            triangles[2],
        ])
        .unwrap();
        assert!(matches!(
            encode_path_emissive_triangle_indices(&degenerate, &materials),
            Err(PathEmissiveSampleError::InvalidEmitterGeometry)
        ));
    }

    #[test]
    fn random_encoder_rejects_non_finite_and_out_of_range_values() {
        assert_eq!(
            encode_path_emissive_random_samples(&[[0.1, 0.2, 0.3]])
                .unwrap()
                .len(),
            16
        );
        assert!(encode_path_emissive_random_samples(&[[1.0, 0.0, 0.0]]).is_err());
        assert!(encode_path_emissive_random_samples(&[[f32::NAN, 0.0, 0.0]]).is_err());
    }

    #[test]
    fn decoder_distinguishes_no_emitters_from_invalid_records() {
        assert_eq!(decode_path_emissive_sample(&[0; 64]).unwrap(), None);
        let mut invalid = [0_u8; 64];
        invalid[48..52].copy_from_slice(&(-1.0_f32).to_ne_bytes());
        assert!(decode_path_emissive_sample(&invalid).is_err());
        assert!(decode_path_emissive_sample(&[0; 63]).is_err());
    }
}
