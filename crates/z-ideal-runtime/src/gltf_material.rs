//! Runtime-side descriptor contract for standard glTF metallic-roughness materials.
use ash::vk;
use std::{collections::BTreeMap, rc::Rc};
use thiserror::Error;
use z_ideal_assets::{
    AssetUri, GltfImport, ImagePixelFormat, ImportedImage, ImportedMaterial, ImportedTexture,
    MaterialAlphaMode, TextureWrapMode,
};
use z_ideal_renderer::{
    BufferDescriptorWrite, CommandBufferRecording, DescriptorResourceLease,
    DescriptorResourceWrite, GraphicsPipelineConfig, ImageDescriptorWrite, TextureColorSpace,
    TextureUploadError, VulkanBuffer, VulkanDescriptorSet, VulkanDescriptorSetOwned, VulkanDevice,
    VulkanError, VulkanImageView, VulkanSampler, VulkanTexture2D,
};

/// Byte size of the std140 material block shared with `gltf_pbr.frag`.
pub const GLTF_MATERIAL_UNIFORM_SIZE: usize = 112;

/// The exact std140-compatible material payload consumed by the glTF PBR shaders.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GltfMaterialUniform {
    /// Base color RGBA multiplier.
    pub base_color_factor: [f32; 4],
    /// Emissive RGB multiplier.
    pub emissive_factor: [f32; 3],
    /// Alpha cutoff used by MASK materials.
    pub alpha_cutoff: f32,
    /// Metallic multiplier.
    pub metallic_factor: f32,
    /// Roughness multiplier.
    pub roughness_factor: f32,
    /// Normal-map XY scale.
    pub normal_scale: f32,
    /// Occlusion strength.
    pub occlusion_strength: f32,
    /// OPAQUE=0, MASK=1, BLEND=2.
    pub alpha_mode: u32,
    /// Whether the material is double-sided.
    pub double_sided: u32,
    /// Clearcoat layer weight in the range 0..=1.
    pub clearcoat_factor: f32,
    /// Clearcoat microfacet roughness in the range 0.04..=1.
    pub clearcoat_roughness_factor: f32,
    /// Dielectric index of refraction; must be finite and within the supported range 1..=3.
    pub ior: f32,
    /// UV set selected by the base-color texture.
    pub base_color_tex_coord: u32,
    /// UV set selected by the metallic-roughness texture.
    pub metallic_roughness_tex_coord: u32,
    /// UV set selected by the normal texture.
    pub normal_tex_coord: u32,
    /// UV set selected by the occlusion texture.
    pub occlusion_tex_coord: u32,
    /// UV set selected by the emissive texture.
    pub emissive_tex_coord: u32,
}

impl From<&ImportedMaterial> for GltfMaterialUniform {
    fn from(material: &ImportedMaterial) -> Self {
        Self {
            base_color_factor: material.base_color_factor,
            emissive_factor: material.emissive_factor,
            alpha_cutoff: material.alpha_cutoff,
            metallic_factor: material.metallic_factor,
            roughness_factor: material.roughness_factor,
            normal_scale: material.normal_scale,
            occlusion_strength: material.occlusion_strength,
            alpha_mode: match material.alpha_mode {
                MaterialAlphaMode::Opaque => 0,
                MaterialAlphaMode::Mask => 1,
                MaterialAlphaMode::Blend => 2,
            },
            double_sided: u32::from(material.double_sided),
            clearcoat_factor: 0.0,
            clearcoat_roughness_factor: 0.2,
            ior: 1.5,
            base_color_tex_coord: material.base_color_tex_coord,
            metallic_roughness_tex_coord: material.metallic_roughness_tex_coord,
            normal_tex_coord: material.normal_tex_coord,
            occlusion_tex_coord: material.occlusion_tex_coord,
            emissive_tex_coord: material.emissive_tex_coord,
        }
    }
}

fn validate_material_uniform(uniform: GltfMaterialUniform) -> Result<(), GltfMaterialError> {
    let finite = uniform
        .base_color_factor
        .into_iter()
        .chain(uniform.emissive_factor)
        .chain([
            uniform.alpha_cutoff,
            uniform.metallic_factor,
            uniform.roughness_factor,
            uniform.normal_scale,
            uniform.occlusion_strength,
            uniform.clearcoat_factor,
            uniform.clearcoat_roughness_factor,
            uniform.ior,
        ])
        .all(f32::is_finite);
    let base_color_valid = uniform
        .base_color_factor
        .into_iter()
        .all(|value| (0.0..=1.0).contains(&value));
    let emissive_valid = uniform
        .emissive_factor
        .into_iter()
        .all(|value| value >= 0.0);
    let scalar_ranges_valid = (0.0..=1.0).contains(&uniform.alpha_cutoff)
        && (0.0..=1.0).contains(&uniform.metallic_factor)
        && (0.0..=1.0).contains(&uniform.roughness_factor)
        && uniform.normal_scale >= 0.0
        && (0.0..=1.0).contains(&uniform.occlusion_strength)
        && (0.0..=1.0).contains(&uniform.clearcoat_factor)
        && (0.04..=1.0).contains(&uniform.clearcoat_roughness_factor)
        && (1.0..=3.0).contains(&uniform.ior);
    let flags_valid = uniform.alpha_mode <= 2 && uniform.double_sided <= 1;
    let texture_coordinates_valid = [
        uniform.base_color_tex_coord,
        uniform.metallic_roughness_tex_coord,
        uniform.normal_tex_coord,
        uniform.occlusion_tex_coord,
        uniform.emissive_tex_coord,
    ]
    .into_iter()
    .all(|set| set <= 1);
    if !finite
        || !base_color_valid
        || !emissive_valid
        || !scalar_ranges_valid
        || !flags_valid
        || !texture_coordinates_valid
    {
        return Err(GltfMaterialError::InvalidMaterialUniformValues);
    }
    Ok(())
}

fn validate_material_uniform_buffer_size(size: u64) -> Result<(), GltfMaterialError> {
    if size < GLTF_MATERIAL_UNIFORM_SIZE as u64 {
        return Err(GltfMaterialError::UniformBufferTooSmall);
    }
    Ok(())
}

fn validate_imported_material(material: &ImportedMaterial) -> Result<(), GltfMaterialError> {
    let finite = material
        .base_color_factor
        .iter()
        .chain(material.emissive_factor.iter())
        .chain([
            &material.metallic_factor,
            &material.roughness_factor,
            &material.normal_scale,
            &material.occlusion_strength,
            &material.alpha_cutoff,
        ])
        .all(|value| value.is_finite());
    let base_color_valid = material
        .base_color_factor
        .iter()
        .all(|value| (0.0..=1.0).contains(value));
    let scalar_ranges_valid = (0.0..=1.0).contains(&material.metallic_factor)
        && (0.0..=1.0).contains(&material.roughness_factor)
        && material.normal_scale >= 0.0
        && (0.0..=1.0).contains(&material.occlusion_strength)
        && (0.0..=1.0).contains(&material.alpha_cutoff);
    let emissive_valid = material.emissive_factor.iter().all(|value| *value >= 0.0);
    let texture_coordinates_valid = [
        material.base_color_tex_coord,
        material.metallic_roughness_tex_coord,
        material.normal_tex_coord,
        material.occlusion_tex_coord,
        material.emissive_tex_coord,
    ]
    .into_iter()
    .all(|set| set <= 1);
    if !finite
        || !base_color_valid
        || !scalar_ranges_valid
        || !emissive_valid
        || !texture_coordinates_valid
    {
        return Err(GltfMaterialError::InvalidMaterialValues);
    }
    Ok(())
}

fn validate_scene_uniform(scene: GltfPbrSceneUniform) -> Result<(), GltfMaterialError> {
    let values = scene
        .camera_position
        .into_iter()
        .chain(scene.light_direction)
        .chain([scene.light_intensity])
        .chain(scene.light_color)
        .chain(scene.ambient_color)
        .chain([scene.environment_intensity, scene.environment_max_lod])
        .chain(scene.light_view_projection.into_iter().flatten())
        .chain(scene.shadow_parameters);
    if values.clone().any(|value| !value.is_finite())
        || scene.light_direction.iter().all(|value| *value == 0.0)
        || scene.light_intensity < 0.0
        || scene.light_color.iter().any(|value| *value < 0.0)
        || scene.ambient_color.iter().any(|value| *value < 0.0)
        || scene.environment_intensity < 0.0
        || scene.environment_max_lod < 0.0
        || scene.shadow_parameters[0] < 0.0
        || (scene.shadow_parameters[0] != 0.0 && scene.shadow_parameters[0] != 1.0)
        || scene.shadow_parameters[1] < 0.0
        || scene.shadow_parameters[2] < 0.0
        || scene.shadow_parameters[2] > 1.0
        || scene.shadow_parameters[3] < 0.0
        || scene.shadow_parameters[3] > 1.0
        || scene.local_light_count as usize > MAX_GLTF_PBR_LOCAL_LIGHTS
    {
        return Err(GltfMaterialError::InvalidSceneValues);
    }
    for light in scene
        .local_lights
        .iter()
        .take(scene.local_light_count as usize)
    {
        let finite = light
            .position
            .into_iter()
            .chain([light.range])
            .chain(light.color)
            .chain([light.intensity])
            .chain(light.direction)
            .chain([light.inner_cone_cos, light.outer_cone_cos])
            .all(f32::is_finite);
        let direction_length_squared = light.direction.iter().map(|v| v * v).sum::<f32>();
        if !finite
            || light.range <= 0.0
            || light.intensity < 0.0
            || light.color.iter().any(|value| *value < 0.0)
            || (light.kind == GltfPbrLocalLightKind::Spot
                && (direction_length_squared <= 1.0e-8
                    || !(-1.0..=1.0).contains(&light.outer_cone_cos)
                    || !(-1.0..=1.0).contains(&light.inner_cone_cos)
                    || light.inner_cone_cos < light.outer_cone_cos))
        {
            return Err(GltfMaterialError::InvalidSceneValues);
        }
    }
    Ok(())
}

impl GltfMaterialUniform {
    /// Encodes seven 16-byte std140 vectors (112 bytes), without relying on Rust struct padding.
    #[must_use]
    pub fn to_std140_bytes(self) -> [u8; 112] {
        let vectors = [
            self.base_color_factor,
            [
                self.emissive_factor[0],
                self.emissive_factor[1],
                self.emissive_factor[2],
                self.alpha_cutoff,
            ],
            [
                self.metallic_factor,
                self.roughness_factor,
                self.normal_scale,
                self.occlusion_strength,
            ],
            [0.0; 4],
            [0.0; 4],
            [0.0; 4],
            [
                self.clearcoat_factor,
                self.clearcoat_roughness_factor,
                self.ior,
                0.0,
            ],
        ];
        let mut bytes = [0_u8; 112];
        for (index, value) in vectors.into_iter().flatten().enumerate() {
            let offset = index * 4;
            bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
        }
        bytes[48..52].copy_from_slice(&self.alpha_mode.to_ne_bytes());
        bytes[52..56].copy_from_slice(&self.double_sided.to_ne_bytes());
        for (index, value) in [
            self.base_color_tex_coord,
            self.metallic_roughness_tex_coord,
            self.normal_tex_coord,
            self.occlusion_tex_coord,
        ]
        .into_iter()
        .enumerate()
        {
            let offset = 64 + index * 4;
            bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
        }
        bytes[80..84].copy_from_slice(&self.emissive_tex_coord.to_ne_bytes());
        bytes
    }
}

/// Maximum number of point or spot lights evaluated by the standard glTF PBR shader.
pub const MAX_GLTF_PBR_LOCAL_LIGHTS: usize = 4;

/// Local-light shape supported by the standard PBR scene contract.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum GltfPbrLocalLightKind {
    /// Omnidirectional point source.
    Point,
    /// Cone-shaped source whose direction points from the light into the scene.
    Spot,
}

/// One bounded point or spot light encoded in the PBR scene uniform.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GltfPbrLocalLight {
    /// World-space light position.
    pub position: [f32; 3],
    /// Positive influence radius in world units.
    pub range: f32,
    /// Linear-light RGB radiance multiplier.
    pub color: [f32; 3],
    /// Non-negative intensity multiplier.
    pub intensity: f32,
    /// World-space direction for spot lights; ignored for point lights.
    pub direction: [f32; 3],
    /// Cosine of the inner spotlight cone angle; must be >= outer cone cosine.
    pub inner_cone_cos: f32,
    /// Cosine of the outer spotlight cone angle.
    pub outer_cone_cos: f32,
    /// Point or spot attenuation model.
    pub kind: GltfPbrLocalLightKind,
}

impl Default for GltfPbrLocalLight {
    fn default() -> Self {
        Self {
            position: [0.0; 3],
            range: 1.0,
            color: [0.0; 3],
            intensity: 0.0,
            direction: [0.0, -1.0, 0.0],
            inner_cone_cos: 1.0,
            outer_cone_cos: 0.0,
            kind: GltfPbrLocalLightKind::Point,
        }
    }
}

/// Scene-wide values consumed by the PBR fragment shader.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GltfPbrSceneUniform {
    /// World-space camera position.
    pub camera_position: [f32; 3],
    /// Direction rays travel from the directional light.
    pub light_direction: [f32; 3],
    /// Directional-light radiant intensity multiplier.
    pub light_intensity: f32,
    /// Linear-light RGB color of the directional light.
    pub light_color: [f32; 3],
    /// Linear-light ambient irradiance approximation retained as an optional fill term.
    pub ambient_color: [f32; 3],
    /// Non-negative multiplier applied to diffuse and specular image-based lighting.
    pub environment_intensity: f32,
    /// Maximum roughness-prefiltered specular mip level.
    pub environment_max_lod: f32,
    /// Column-major light view-projection matrix used for the directional shadow map.
    pub light_view_projection: [[f32; 4]; 4],
    /// Shadow enable (0 or 1), depth bias, shadow strength (0..=1), and SSAO strength (0..=1).
    pub shadow_parameters: [f32; 4],
    /// Fixed-capacity local-light storage. Only the first `local_light_count` entries are active.
    pub local_lights: [GltfPbrLocalLight; MAX_GLTF_PBR_LOCAL_LIGHTS],
    /// Number of active entries in `local_lights`, at most four.
    pub local_light_count: u32,
}

impl GltfPbrSceneUniform {
    /// Encodes global vectors, four light records, a light VP matrix, and shadow parameters.
    #[must_use]
    pub fn to_std140_bytes(self) -> [u8; 432] {
        let vectors = [
            [
                self.camera_position[0],
                self.camera_position[1],
                self.camera_position[2],
                1.0,
            ],
            [
                self.light_direction[0],
                self.light_direction[1],
                self.light_direction[2],
                self.light_intensity,
            ],
            [
                self.light_color[0],
                self.light_color[1],
                self.light_color[2],
                1.0,
            ],
            [
                self.ambient_color[0],
                self.ambient_color[1],
                self.ambient_color[2],
                1.0,
            ],
            [
                self.environment_intensity,
                self.environment_max_lod,
                0.0,
                0.0,
            ],
        ];
        let mut bytes = [0_u8; 432];
        for (index, value) in vectors.into_iter().flatten().enumerate() {
            let offset = index * 4;
            bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
        }
        bytes[80..84].copy_from_slice(&self.local_light_count.to_ne_bytes());
        for (index, light) in self.local_lights.into_iter().enumerate() {
            let base = 96 + index * 64;
            let light_vectors = [
                [
                    light.position[0],
                    light.position[1],
                    light.position[2],
                    light.range,
                ],
                [
                    light.color[0],
                    light.color[1],
                    light.color[2],
                    light.intensity,
                ],
                [
                    light.direction[0],
                    light.direction[1],
                    light.direction[2],
                    light.outer_cone_cos,
                ],
                [
                    if light.kind == GltfPbrLocalLightKind::Spot {
                        1.0
                    } else {
                        0.0
                    },
                    light.inner_cone_cos,
                    0.0,
                    0.0,
                ],
            ];
            for (vector_index, value) in light_vectors.into_iter().flatten().enumerate() {
                let offset = base + vector_index * 4;
                bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
            }
        }
        for (index, value) in self.light_view_projection.into_iter().flatten().enumerate() {
            let offset = 352 + index * 4;
            bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
        }
        for (index, value) in self.shadow_parameters.into_iter().enumerate() {
            let offset = 416 + index * 4;
            bytes[offset..offset + 4].copy_from_slice(&value.to_ne_bytes());
        }
        bytes
    }
}

/// Validates and applies the fixed-function state required by one glTF material.
///
/// Alpha-blended instances must be submitted back-to-front by the caller. The
/// function disables depth writes for BLEND materials and configures conventional
/// source-alpha blending; it does not reorder scene instances.
pub fn apply_gltf_material_pipeline_state(
    config: &mut GraphicsPipelineConfig,
    material: &ImportedMaterial,
    color_attachment_count: usize,
) -> Result<(), GltfMaterialError> {
    validate_imported_material(material)?;
    apply_gltf_material_pipeline_variant(
        config,
        material.alpha_mode == MaterialAlphaMode::Blend,
        material.double_sided,
        color_attachment_count,
    )
}

pub(crate) fn apply_gltf_material_pipeline_variant(
    config: &mut GraphicsPipelineConfig,
    alpha_blend: bool,
    double_sided: bool,
    color_attachment_count: usize,
) -> Result<(), GltfMaterialError> {
    if color_attachment_count == 0 {
        return Err(GltfMaterialError::MissingColorAttachment);
    }
    // glTF uses counter-clockwise front faces in right-handed object space. With
    // the engine's positive-height Vulkan viewport and non-Y-flipped projection,
    // framebuffer winding is clockwise.
    config.front_face = vk::FrontFace::CLOCKWISE;
    config.cull_mode = if double_sided {
        vk::CullModeFlags::NONE
    } else {
        vk::CullModeFlags::BACK
    };
    if alpha_blend {
        config.depth_write_enable = false;
        let blend = vk::PipelineColorBlendAttachmentState::default()
            .blend_enable(true)
            .src_color_blend_factor(vk::BlendFactor::SRC_ALPHA)
            .dst_color_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .color_blend_op(vk::BlendOp::ADD)
            .src_alpha_blend_factor(vk::BlendFactor::ONE)
            .dst_alpha_blend_factor(vk::BlendFactor::ONE_MINUS_SRC_ALPHA)
            .alpha_blend_op(vk::BlendOp::ADD)
            .color_write_mask(vk::ColorComponentFlags::RGBA);
        config.color_blend_attachments = vec![blend; color_attachment_count];
    } else {
        config.color_blend_attachments.clear();
    }
    Ok(())
}

/// Borrowed environment and shadow textures consumed by the PBR scene descriptor.
#[derive(Clone, Copy)]
pub struct GltfPbrEnvironmentResources<'resource, 'image, 'device> {
    /// Diffuse irradiance cube, sampled with the world-space surface normal.
    pub diffuse_irradiance: GltfMaterialTextureResource<'resource, 'image, 'device>,
    /// GGX roughness-prefiltered specular cube.
    pub prefiltered_specular: GltfMaterialTextureResource<'resource, 'image, 'device>,
    /// Directional-light depth image with a comparison sampler.
    pub directional_shadow: GltfMaterialTextureResource<'resource, 'image, 'device>,
    /// Screen-space ambient-occlusion output with a regular sampler.
    pub screen_space_ao: GltfMaterialTextureResource<'resource, 'image, 'device>,
}

/// Writes the PBR scene uniform and image-based lighting resources to descriptor set 1.
///
/// Binding 0 is the 432-byte std140 scene block; bindings 1 and 2 are combined
/// cube samplers for diffuse irradiance and roughness-prefiltered specular radiance;
/// binding 3 is a comparison sampler for the directional-light depth map, and
/// binding 4 is the screen-space ambient-occlusion map.
/// The caller owns the views, images, samplers, buffer, and descriptor set. The
/// returned lease borrows all referenced resources for the duration of GPU use.
pub fn write_gltf_pbr_scene_descriptor<'set, 'resource, 'image, 'pool, 'layout, 'device>(
    descriptor_set: &'set mut VulkanDescriptorSet<'pool, 'layout, 'device>,
    uniform_buffer: &'resource mut VulkanBuffer<'device>,
    scene: GltfPbrSceneUniform,
    environment: GltfPbrEnvironmentResources<'resource, 'image, 'device>,
) -> Result<
    DescriptorResourceLease<'set, 'resource, 'image, 'pool, 'layout, 'device>,
    GltfMaterialError,
> {
    validate_scene_uniform(scene)?;
    let bindings = &descriptor_set.layout().config().bindings;
    if bindings.len() != 5
        || bindings.iter().any(|binding| {
            let expected_type = if binding.binding == 0 {
                vk::DescriptorType::UNIFORM_BUFFER
            } else {
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            };
            binding.binding > 4
                || binding.descriptor_type != expected_type
                || binding.descriptor_count != 1
                || !binding.stage_flags.contains(vk::ShaderStageFlags::FRAGMENT)
        })
    {
        return Err(GltfMaterialError::DescriptorLayoutMismatch);
    }
    if uniform_buffer.size() < 432 {
        return Err(GltfMaterialError::UniformBufferTooSmall);
    }
    uniform_buffer.write(0, &scene.to_std140_bytes())?;
    Ok(descriptor_set.write_descriptors(&[
        DescriptorResourceWrite::Buffer(BufferDescriptorWrite {
            binding: 0,
            array_element: 0,
            buffer: uniform_buffer,
            offset: 0,
            range: 432,
        }),
        DescriptorResourceWrite::Image(ImageDescriptorWrite {
            binding: 1,
            array_element: 0,
            view: environment.diffuse_irradiance.view,
            sampler: Some(environment.diffuse_irradiance.sampler),
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }),
        DescriptorResourceWrite::Image(ImageDescriptorWrite {
            binding: 2,
            array_element: 0,
            view: environment.prefiltered_specular.view,
            sampler: Some(environment.prefiltered_specular.sampler),
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }),
        DescriptorResourceWrite::Image(ImageDescriptorWrite {
            binding: 3,
            array_element: 0,
            view: environment.directional_shadow.view,
            sampler: Some(environment.directional_shadow.sampler),
            image_layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        }),
        DescriptorResourceWrite::Image(ImageDescriptorWrite {
            binding: 4,
            array_element: 0,
            view: environment.screen_space_ao.view,
            sampler: Some(environment.screen_space_ao.sampler),
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }),
    ])?)
}

/// Owned-set counterpart to [`write_gltf_pbr_scene_descriptor`]. The set retains its
/// pool/layout owners, while this lease retains the scene buffer and environment views.
pub fn write_gltf_pbr_scene_descriptor_owned<'set, 'resource, 'image>(
    descriptor_set: &'set mut VulkanDescriptorSetOwned,
    uniform_buffer: &'resource mut VulkanBuffer<'static>,
    scene: GltfPbrSceneUniform,
    environment: GltfPbrEnvironmentResources<'resource, 'image, 'static>,
) -> Result<
    DescriptorResourceLease<'set, 'resource, 'image, 'static, 'static, 'static>,
    GltfMaterialError,
> {
    validate_scene_uniform(scene)?;
    let bindings = &descriptor_set.layout().config().bindings;
    if bindings.len() != 5
        || bindings.iter().any(|binding| {
            let expected_type = if binding.binding == 0 {
                vk::DescriptorType::UNIFORM_BUFFER
            } else {
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            };
            binding.binding > 4
                || binding.descriptor_type != expected_type
                || binding.descriptor_count != 1
                || !binding.stage_flags.contains(vk::ShaderStageFlags::FRAGMENT)
        })
    {
        return Err(GltfMaterialError::DescriptorLayoutMismatch);
    }
    if uniform_buffer.size() < 432 {
        return Err(GltfMaterialError::UniformBufferTooSmall);
    }
    uniform_buffer.write(0, &scene.to_std140_bytes())?;
    Ok(descriptor_set.write_descriptors(&[
        DescriptorResourceWrite::Buffer(BufferDescriptorWrite {
            binding: 0,
            array_element: 0,
            buffer: uniform_buffer,
            offset: 0,
            range: 432,
        }),
        DescriptorResourceWrite::Image(ImageDescriptorWrite {
            binding: 1,
            array_element: 0,
            view: environment.diffuse_irradiance.view,
            sampler: Some(environment.diffuse_irradiance.sampler),
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }),
        DescriptorResourceWrite::Image(ImageDescriptorWrite {
            binding: 2,
            array_element: 0,
            view: environment.prefiltered_specular.view,
            sampler: Some(environment.prefiltered_specular.sampler),
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }),
        DescriptorResourceWrite::Image(ImageDescriptorWrite {
            binding: 3,
            array_element: 0,
            view: environment.directional_shadow.view,
            sampler: Some(environment.directional_shadow.sampler),
            image_layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
        }),
        DescriptorResourceWrite::Image(ImageDescriptorWrite {
            binding: 4,
            array_element: 0,
            view: environment.screen_space_ao.view,
            sampler: Some(environment.screen_space_ao.sampler),
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }),
    ])?)
}

#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord)]
struct MaterialTextureCacheKey {
    source_uri: AssetUri,
    texture_index: Option<usize>,
    color_space: TextureColorSpace,
    fallback_pixel: Option<[u8; 4]>,
}

/// Persistent, asset-scoped cache for glTF material textures.
///
/// The cache owns shared Rust handles to GPU textures that retain logical-device
/// ownership. A source texture is uploaded once per (asset URI, texture index,
/// color-space) tuple, while missing semantic slots share neutral fallback textures
/// when their pixel values and color spaces match. A cache is bound to one device.
#[derive(Default)]
pub struct GltfMaterialTextureCache {
    device_identity: Option<usize>,
    textures: BTreeMap<MaterialTextureCacheKey, Rc<VulkanTexture2D<'static>>>,
}

fn bind_texture_cache_device(
    cached_identity: &mut Option<usize>,
    requested_identity: usize,
) -> Result<(), GltfMaterialError> {
    if cached_identity.is_some_and(|identity| identity != requested_identity) {
        return Err(GltfMaterialError::DeviceMismatch);
    }
    *cached_identity = Some(requested_identity);
    Ok(())
}

impl GltfMaterialTextureCache {
    /// Returns the number of unique semantic texture resources retained by this cache.
    #[must_use]
    pub fn texture_count(&self) -> usize {
        self.textures.len()
    }

    /// Builds a material texture set using shared, persistent GPU texture resources.
    ///
    /// The first successful call binds this cache to `device`; later calls with a
    /// different logical device return `DeviceMismatch`.
    pub fn material_set(
        &mut self,
        device: &VulkanDevice,
        source_uri: &AssetUri,
        import: &GltfImport,
        material: &ImportedMaterial,
    ) -> Result<GltfMaterialTextureSet<'static>, GltfMaterialError> {
        validate_imported_material(material)?;
        for tex_coord in [
            material.base_color_tex_coord,
            material.metallic_roughness_tex_coord,
            material.normal_tex_coord,
            material.occlusion_tex_coord,
            material.emissive_tex_coord,
        ] {
            if tex_coord > 1 {
                return Err(GltfMaterialError::UnsupportedTextureCoordinateSet(
                    tex_coord,
                ));
            }
        }
        bind_texture_cache_device(
            &mut self.device_identity,
            std::ptr::from_ref(device) as usize,
        )?;

        Ok(GltfMaterialTextureSet {
            base_color: self.texture(
                device,
                source_uri,
                import,
                material.base_color_texture,
                TextureColorSpace::Srgb,
                [255, 255, 255, 255],
            )?,
            metallic_roughness: self.texture(
                device,
                source_uri,
                import,
                material.metallic_roughness_texture,
                TextureColorSpace::Linear,
                [255, 255, 255, 255],
            )?,
            normal: self.texture(
                device,
                source_uri,
                import,
                material.normal_texture,
                TextureColorSpace::Linear,
                [128, 128, 255, 255],
            )?,
            occlusion: self.texture(
                device,
                source_uri,
                import,
                material.occlusion_texture,
                TextureColorSpace::Linear,
                [255, 255, 255, 255],
            )?,
            emissive: self.texture(
                device,
                source_uri,
                import,
                material.emissive_texture,
                TextureColorSpace::Srgb,
                [0, 0, 0, 255],
            )?,
        })
    }

    /// Records uploads for every unique cached texture exactly once.
    ///
    /// Discard the command buffer and cache after any recording failure because
    /// successful or partially recorded texture uploads cannot be replayed.
    pub fn record_uploads<'recording, 'device>(
        &'recording self,
        recording: &mut CommandBufferRecording<'recording, '_, 'device>,
    ) -> Result<(), GltfMaterialError> {
        for texture in self.textures.values() {
            texture.record_upload(recording)?;
        }
        Ok(())
    }

    fn texture(
        &mut self,
        device: &VulkanDevice,
        source_uri: &AssetUri,
        import: &GltfImport,
        texture_index: Option<usize>,
        color_space: TextureColorSpace,
        fallback_pixel: [u8; 4],
    ) -> Result<Rc<VulkanTexture2D<'static>>, GltfMaterialError> {
        let key = MaterialTextureCacheKey {
            source_uri: source_uri.clone(),
            texture_index,
            color_space,
            fallback_pixel: texture_index.is_none().then_some(fallback_pixel),
        };
        if let Some(texture) = self.textures.get(&key) {
            return Ok(Rc::clone(texture));
        }

        let texture = Rc::new(semantic_texture_owned(
            device,
            import,
            texture_index,
            color_space,
            fallback_pixel,
        )?);
        self.textures.insert(key, Rc::clone(&texture));
        Ok(texture)
    }
}

fn semantic_texture_owned(
    device: &VulkanDevice,
    import: &GltfImport,
    texture_index: Option<usize>,
    color_space: TextureColorSpace,
    fallback_pixel: [u8; 4],
) -> Result<VulkanTexture2D<'static>, GltfMaterialError> {
    if let Some(texture_index) = texture_index {
        return Ok(VulkanTexture2D::from_import_owned(
            device,
            import,
            texture_index,
            color_space,
        )?);
    }
    let image = ImportedImage {
        width: 1,
        height: 1,
        format: ImagePixelFormat::Rgba8,
        pixels: fallback_pixel.to_vec(),
    };
    let sampler = ImportedTexture {
        source_image: 0,
        mag_filter: None,
        min_filter: None,
        wrap_s: TextureWrapMode::Repeat,
        wrap_t: TextureWrapMode::Repeat,
    };
    Ok(VulkanTexture2D::new_owned(
        device,
        &image,
        &sampler,
        color_space,
    )?)
}

/// Retains the five GPU texture handles used by one glTF material.
///
/// A set created directly by `from_import` creates its own semantic resources; a set
/// created by `GltfMaterialTextureCache::material_set` shares compatible cached
/// resources. A source texture used in both sRGB and linear slots requires distinct
/// Vulkan formats. Missing slots receive explicit glTF-neutral 1x1 images.
pub struct GltfMaterialTextureSet<'device> {
    base_color: Rc<VulkanTexture2D<'device>>,
    metallic_roughness: Rc<VulkanTexture2D<'device>>,
    normal: Rc<VulkanTexture2D<'device>>,
    occlusion: Rc<VulkanTexture2D<'device>>,
    emissive: Rc<VulkanTexture2D<'device>>,
}

impl<'device> GltfMaterialTextureSet<'device> {
    /// Creates the five semantic GPU texture handles for one imported material.
    pub fn from_import(
        device: &'device VulkanDevice,
        import: &GltfImport,
        material: &ImportedMaterial,
    ) -> Result<Self, GltfMaterialError> {
        validate_imported_material(material)?;
        for tex_coord in [
            material.base_color_tex_coord,
            material.metallic_roughness_tex_coord,
            material.normal_tex_coord,
            material.occlusion_tex_coord,
            material.emissive_tex_coord,
        ] {
            if tex_coord > 1 {
                return Err(GltfMaterialError::UnsupportedTextureCoordinateSet(
                    tex_coord,
                ));
            }
        }
        Ok(Self {
            base_color: Rc::new(semantic_texture(
                device,
                import,
                material.base_color_texture,
                TextureColorSpace::Srgb,
                [255, 255, 255, 255],
            )?),
            metallic_roughness: Rc::new(semantic_texture(
                device,
                import,
                material.metallic_roughness_texture,
                TextureColorSpace::Linear,
                [255, 255, 255, 255],
            )?),
            normal: Rc::new(semantic_texture(
                device,
                import,
                material.normal_texture,
                TextureColorSpace::Linear,
                [128, 128, 255, 255],
            )?),
            occlusion: Rc::new(semantic_texture(
                device,
                import,
                material.occlusion_texture,
                TextureColorSpace::Linear,
                [255, 255, 255, 255],
            )?),
            emissive: Rc::new(semantic_texture(
                device,
                import,
                material.emissive_texture,
                TextureColorSpace::Srgb,
                [0, 0, 0, 255],
            )?),
        })
    }

    /// Records all five image uploads and shader-read transitions.
    ///
    /// If any recording operation fails, discard the command buffer and this texture
    /// set; a partially recorded upload cannot safely be retried.
    pub fn record_upload<'recording>(
        &'recording self,
        recording: &mut CommandBufferRecording<'recording, '_, 'device>,
    ) -> Result<(), GltfMaterialError> {
        let mut uploaded = Vec::with_capacity(5);
        for texture in [
            &self.base_color,
            &self.metallic_roughness,
            &self.normal,
            &self.occlusion,
            &self.emissive,
        ] {
            if uploaded
                .iter()
                .any(|previous| Rc::ptr_eq(previous, texture))
            {
                continue;
            }
            texture.record_upload(recording)?;
            uploaded.push(Rc::clone(texture));
        }
        Ok(())
    }

    /// Creates borrowed image views for all five semantic textures.
    pub fn create_views<'resource>(
        &'resource self,
    ) -> Result<GltfMaterialTextureViews<'resource, 'device>, GltfMaterialError> {
        Ok(GltfMaterialTextureViews {
            base_color: self.base_color.create_view()?,
            metallic_roughness: self.metallic_roughness.create_view()?,
            normal: self.normal.create_view()?,
            occlusion: self.occlusion.create_view()?,
            emissive: self.emissive.create_view()?,
        })
    }
}

fn semantic_texture<'device>(
    device: &'device VulkanDevice,
    import: &GltfImport,
    texture_index: Option<usize>,
    color_space: TextureColorSpace,
    fallback_pixel: [u8; 4],
) -> Result<VulkanTexture2D<'device>, GltfMaterialError> {
    if let Some(texture_index) = texture_index {
        return Ok(VulkanTexture2D::from_import(
            device,
            import,
            texture_index,
            color_space,
        )?);
    }
    let image = ImportedImage {
        width: 1,
        height: 1,
        format: ImagePixelFormat::Rgba8,
        pixels: fallback_pixel.to_vec(),
    };
    let sampler = ImportedTexture {
        source_image: 0,
        mag_filter: None,
        min_filter: None,
        wrap_s: TextureWrapMode::Repeat,
        wrap_t: TextureWrapMode::Repeat,
    };
    Ok(VulkanTexture2D::new(device, &image, &sampler, color_space)?)
}

/// Borrowed views for the five textures owned by GltfMaterialTextureSet.
pub struct GltfMaterialTextureViews<'resource, 'device> {
    base_color: VulkanImageView<'resource, 'device>,
    metallic_roughness: VulkanImageView<'resource, 'device>,
    normal: VulkanImageView<'resource, 'device>,
    occlusion: VulkanImageView<'resource, 'device>,
    emissive: VulkanImageView<'resource, 'device>,
}

impl<'resource, 'device> GltfMaterialTextureViews<'resource, 'device> {
    /// Returns descriptor resources while borrowing both views and owning texture set.
    pub fn descriptor_resources<'borrow>(
        &'borrow self,
        textures: &'borrow GltfMaterialTextureSet<'device>,
    ) -> GltfMaterialTextureResources<'borrow, 'resource, 'device> {
        GltfMaterialTextureResources {
            base_color: GltfMaterialTextureResource {
                view: &self.base_color,
                sampler: textures.base_color.sampler(),
            },
            metallic_roughness: GltfMaterialTextureResource {
                view: &self.metallic_roughness,
                sampler: textures.metallic_roughness.sampler(),
            },
            normal: GltfMaterialTextureResource {
                view: &self.normal,
                sampler: textures.normal.sampler(),
            },
            occlusion: GltfMaterialTextureResource {
                view: &self.occlusion,
                sampler: textures.occlusion.sampler(),
            },
            emissive: GltfMaterialTextureResource {
                view: &self.emissive,
                sampler: textures.emissive.sampler(),
            },
        }
    }
}

/// One already-created texture view and sampler for a material texture semantic.
///
/// The caller supplies all five resources, including semantically neutral fallback
/// images for absent glTF slots. Fallback pixel values and their color spaces are
/// explicit asset/resource policy, not hidden renderer behavior.
#[derive(Clone, Copy)]
pub struct GltfMaterialTextureResource<'resource, 'image, 'device> {
    /// Image view sampled by the material shader.
    pub view: &'resource VulkanImageView<'image, 'device>,
    /// Sampler configured from the corresponding glTF texture or chosen fallback.
    pub sampler: &'resource VulkanSampler<'device>,
}

/// The five texture descriptors in fixed shader binding order.
#[derive(Clone, Copy)]
pub struct GltfMaterialTextureResources<'resource, 'image, 'device> {
    /// Binding 1: base color, sRGB.
    pub base_color: GltfMaterialTextureResource<'resource, 'image, 'device>,
    /// Binding 2: metallic (B) and roughness (G), linear.
    pub metallic_roughness: GltfMaterialTextureResource<'resource, 'image, 'device>,
    /// Binding 3: tangent-space normal, linear.
    pub normal: GltfMaterialTextureResource<'resource, 'image, 'device>,
    /// Binding 4: occlusion, linear.
    pub occlusion: GltfMaterialTextureResource<'resource, 'image, 'device>,
    /// Binding 5: emissive, sRGB.
    pub emissive: GltfMaterialTextureResource<'resource, 'image, 'device>,
}

impl<'resource, 'image, 'device> GltfMaterialTextureResources<'resource, 'image, 'device> {
    fn ordered(self) -> [GltfMaterialTextureResource<'resource, 'image, 'device>; 5] {
        [
            self.base_color,
            self.metallic_roughness,
            self.normal,
            self.occlusion,
            self.emissive,
        ]
    }
}

/// Material descriptor creation and update failures.
#[derive(Debug, Error)]
pub enum GltfMaterialError {
    /// A descriptor layout does not match the documented material or PBR scene contract.
    #[error(
        "glTF material or PBR scene descriptor layout does not match its documented binding contract"
    )]
    DescriptorLayoutMismatch,
    /// A supplied uniform buffer is smaller than its std140 payload.
    #[error(
        "glTF material and scene uniform buffers must contain at least their std140 payload sizes"
    )]
    UniformBufferTooSmall,
    /// Material factors, ranges, or texture-coordinate selections are invalid.
    #[error("glTF material factors or texture-coordinate selections are invalid")]
    InvalidMaterialValues,
    /// Scene camera or lighting values are non-finite or outside supported ranges.
    #[error("glTF PBR scene camera and lighting values are invalid")]
    InvalidSceneValues,
    /// A material pipeline requires at least one color attachment.
    #[error("glTF material pipeline requires at least one color attachment")]
    MissingColorAttachment,
    /// A supplied material uniform contains non-finite or out-of-range material values.
    #[error(
        "material uniform contains non-finite or out-of-range factors, flags, or texture coordinates"
    )]
    InvalidMaterialUniformValues,
    /// The cache was reused with a different Vulkan logical device.
    #[error("glTF material texture cache cannot be shared between Vulkan devices")]
    DeviceMismatch,
    /// A material texture selects a UV set beyond the uploaded UV0/UV1 attributes.
    #[error(
        "glTF material texture coordinate set {0} is unsupported; only UV0 and UV1 are uploaded"
    )]
    UnsupportedTextureCoordinateSet(u32),
    /// Imported texture decoding or Vulkan texture allocation/upload failed.
    #[error(transparent)]
    TextureUpload(#[from] TextureUploadError),
    /// Vulkan buffer update or descriptor update failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Writes one glTF material's factors and five explicit texture resources to a descriptor set.
///
/// Binding contract:
/// - binding 0: one fragment-visible UNIFORM_BUFFER containing the 112-byte GltfMaterialUniform.
/// - bindings 1..=5: one fragment-visible COMBINED_IMAGE_SAMPLER each, ordered
///   base-color, metallic-roughness, normal, occlusion, emissive.
///
/// The caller owns the descriptor pool, set layout, descriptor set, uniform buffer,
/// texture images, views, and samplers. The returned lease borrows the set and all
/// referenced resources. Keep it alive through command submission; renderer command
/// submissions retain its lease through fence completion.
///
/// Use [`write_gltf_material_descriptors`] for the glTF-default Principled values, or
/// supply an edited [`GltfMaterialUniform`] here to configure clearcoat and dielectric IOR.
pub fn write_gltf_material_descriptors_with_uniform<
    'set,
    'resource,
    'image,
    'pool,
    'layout,
    'device,
>(
    descriptor_set: &'set mut VulkanDescriptorSet<'pool, 'layout, 'device>,
    uniform_buffer: &'resource mut VulkanBuffer<'device>,
    material: &ImportedMaterial,
    uniform: GltfMaterialUniform,
    textures: GltfMaterialTextureResources<'resource, 'image, 'device>,
) -> Result<
    DescriptorResourceLease<'set, 'resource, 'image, 'pool, 'layout, 'device>,
    GltfMaterialError,
> {
    validate_imported_material(material)?;
    validate_material_uniform(uniform)?;
    let layout = descriptor_set.layout().config();
    if layout.bindings.len() != 6
        || layout.bindings.iter().any(|binding| {
            let expected_type = if binding.binding == 0 {
                vk::DescriptorType::UNIFORM_BUFFER
            } else {
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            };
            binding.binding > 5
                || binding.descriptor_type != expected_type
                || binding.descriptor_count != 1
                || !binding.stage_flags.contains(vk::ShaderStageFlags::FRAGMENT)
        })
    {
        return Err(GltfMaterialError::DescriptorLayoutMismatch);
    }
    validate_material_uniform_buffer_size(uniform_buffer.size())?;

    let uniform_bytes = uniform.to_std140_bytes();
    uniform_buffer.write(0, &uniform_bytes)?;

    let mut writes = Vec::with_capacity(6);
    writes.push(DescriptorResourceWrite::Buffer(BufferDescriptorWrite {
        binding: 0,
        array_element: 0,
        buffer: uniform_buffer,
        offset: 0,
        range: GLTF_MATERIAL_UNIFORM_SIZE as u64,
    }));
    for (index, texture) in textures.ordered().into_iter().enumerate() {
        writes.push(DescriptorResourceWrite::Image(ImageDescriptorWrite {
            binding: u32::try_from(index + 1)
                .map_err(|_| GltfMaterialError::DescriptorLayoutMismatch)?,
            array_element: 0,
            view: texture.view,
            sampler: Some(texture.sampler),
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }));
    }
    Ok(descriptor_set.write_descriptors(&writes)?)
}

/// Writes a glTF material using default Principled controls (clearcoat 0, roughness 0.2, IOR 1.5).
pub fn write_gltf_material_descriptors<'set, 'resource, 'image, 'pool, 'layout, 'device>(
    descriptor_set: &'set mut VulkanDescriptorSet<'pool, 'layout, 'device>,
    uniform_buffer: &'resource mut VulkanBuffer<'device>,
    material: &ImportedMaterial,
    textures: GltfMaterialTextureResources<'resource, 'image, 'device>,
) -> Result<
    DescriptorResourceLease<'set, 'resource, 'image, 'pool, 'layout, 'device>,
    GltfMaterialError,
> {
    write_gltf_material_descriptors_with_uniform(
        descriptor_set,
        uniform_buffer,
        material,
        GltfMaterialUniform::from(material),
        textures,
    )
}

/// Owned-set counterpart to [`write_gltf_material_descriptors_with_uniform`].
pub fn write_gltf_material_descriptors_with_uniform_owned<'set, 'resource, 'image>(
    descriptor_set: &'set mut VulkanDescriptorSetOwned,
    uniform_buffer: &'resource mut VulkanBuffer<'static>,
    material: &ImportedMaterial,
    uniform: GltfMaterialUniform,
    textures: GltfMaterialTextureResources<'resource, 'image, 'static>,
) -> Result<
    DescriptorResourceLease<'set, 'resource, 'image, 'static, 'static, 'static>,
    GltfMaterialError,
> {
    validate_imported_material(material)?;
    validate_material_uniform(uniform)?;
    let layout = descriptor_set.layout().config();
    if layout.bindings.len() != 6
        || layout.bindings.iter().any(|binding| {
            let expected_type = if binding.binding == 0 {
                vk::DescriptorType::UNIFORM_BUFFER
            } else {
                vk::DescriptorType::COMBINED_IMAGE_SAMPLER
            };
            binding.binding > 5
                || binding.descriptor_type != expected_type
                || binding.descriptor_count != 1
                || !binding.stage_flags.contains(vk::ShaderStageFlags::FRAGMENT)
        })
    {
        return Err(GltfMaterialError::DescriptorLayoutMismatch);
    }
    validate_material_uniform_buffer_size(uniform_buffer.size())?;
    uniform_buffer.write(0, &uniform.to_std140_bytes())?;
    let mut writes = Vec::with_capacity(6);
    writes.push(DescriptorResourceWrite::Buffer(BufferDescriptorWrite {
        binding: 0,
        array_element: 0,
        buffer: uniform_buffer,
        offset: 0,
        range: GLTF_MATERIAL_UNIFORM_SIZE as u64,
    }));
    for (index, texture) in textures.ordered().into_iter().enumerate() {
        writes.push(DescriptorResourceWrite::Image(ImageDescriptorWrite {
            binding: u32::try_from(index + 1)
                .map_err(|_| GltfMaterialError::DescriptorLayoutMismatch)?,
            array_element: 0,
            view: texture.view,
            sampler: Some(texture.sampler),
            image_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
        }));
    }
    Ok(descriptor_set.write_descriptors(&writes)?)
}

/// Writes a glTF material with default Principled controls into an owned descriptor set.
pub fn write_gltf_material_descriptors_owned<'set, 'resource, 'image>(
    descriptor_set: &'set mut VulkanDescriptorSetOwned,
    uniform_buffer: &'resource mut VulkanBuffer<'static>,
    material: &ImportedMaterial,
    textures: GltfMaterialTextureResources<'resource, 'image, 'static>,
) -> Result<
    DescriptorResourceLease<'set, 'resource, 'image, 'static, 'static, 'static>,
    GltfMaterialError,
> {
    write_gltf_material_descriptors_with_uniform_owned(
        descriptor_set,
        uniform_buffer,
        material,
        GltfMaterialUniform::from(material),
        textures,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    use z_ideal_assets::MaterialAlphaMode;

    #[test]
    fn material_texture_cache_rejects_reuse_across_logical_devices() {
        let mut cached_identity = None;
        assert!(bind_texture_cache_device(&mut cached_identity, 7).is_ok());
        assert!(bind_texture_cache_device(&mut cached_identity, 7).is_ok());
        assert!(matches!(
            bind_texture_cache_device(&mut cached_identity, 9),
            Err(GltfMaterialError::DeviceMismatch)
        ));
        assert_eq!(cached_identity, Some(7));
    }

    #[test]
    fn material_texture_cache_keys_share_only_semantically_compatible_resources() {
        let uri = AssetUri::new("models/material.gltf").expect("valid asset URI");
        let source_texture = MaterialTextureCacheKey {
            source_uri: uri.clone(),
            texture_index: Some(3),
            color_space: TextureColorSpace::Linear,
            fallback_pixel: None,
        };
        let same_source_texture = source_texture.clone();
        let srgb_texture = MaterialTextureCacheKey {
            color_space: TextureColorSpace::Srgb,
            ..source_texture.clone()
        };
        let other_asset = MaterialTextureCacheKey {
            source_uri: AssetUri::new("models/other.gltf").expect("valid asset URI"),
            ..source_texture.clone()
        };
        let white_fallback = MaterialTextureCacheKey {
            texture_index: None,
            fallback_pixel: Some([255, 255, 255, 255]),
            ..source_texture.clone()
        };
        let normal_fallback = MaterialTextureCacheKey {
            fallback_pixel: Some([128, 128, 255, 255]),
            ..white_fallback.clone()
        };

        assert_eq!(source_texture, same_source_texture);
        assert_ne!(source_texture, srgb_texture);
        assert_ne!(source_texture, other_asset);
        assert_ne!(white_fallback, normal_fallback);
        assert_eq!(
            [
                source_texture,
                same_source_texture,
                srgb_texture,
                other_asset
            ]
            .into_iter()
            .collect::<std::collections::BTreeSet<_>>()
            .len(),
            3
        );
    }

    fn material() -> ImportedMaterial {
        ImportedMaterial {
            name: None,
            base_color_factor: [0.1, 0.2, 0.3, 0.4],
            metallic_factor: 0.5,
            roughness_factor: 0.6,
            base_color_texture: None,
            base_color_tex_coord: 0,
            metallic_roughness_texture: None,
            metallic_roughness_tex_coord: 0,
            normal_texture: None,
            normal_tex_coord: 0,
            normal_scale: 0.7,
            occlusion_texture: None,
            occlusion_tex_coord: 0,
            occlusion_strength: 0.8,
            emissive_texture: None,
            emissive_tex_coord: 0,
            emissive_factor: [0.9, 1.0, 0.11],
            alpha_mode: MaterialAlphaMode::Mask,
            alpha_cutoff: 0.33,
            double_sided: true,
        }
    }

    #[test]
    fn scene_uniform_payload_has_expected_std140_layout() {
        let mut source = material();
        source.emissive_tex_coord = 1;
        let uniform = GltfMaterialUniform::from(&source);
        let bytes = uniform.to_std140_bytes();
        assert_eq!(bytes.len(), GLTF_MATERIAL_UNIFORM_SIZE);
        assert_eq!(
            f32::from_ne_bytes(bytes[0..4].try_into().expect("float")),
            0.1
        );
        assert_eq!(
            f32::from_ne_bytes(bytes[16..20].try_into().expect("float")),
            0.9
        );
        assert_eq!(
            u32::from_ne_bytes(bytes[48..52].try_into().expect("uint")),
            1
        );
        assert_eq!(
            u32::from_ne_bytes(bytes[52..56].try_into().expect("uint")),
            1
        );
        assert_eq!(
            u32::from_ne_bytes(bytes[80..84].try_into().expect("emissive UV set")),
            1,
            "the final std140 vector contains the emissive texture coordinate set"
        );
    }

    #[test]
    fn material_uniform_buffer_must_cover_all_112_std140_bytes() {
        assert!(matches!(
            validate_material_uniform_buffer_size(111),
            Err(GltfMaterialError::UniformBufferTooSmall)
        ));
        assert!(validate_material_uniform_buffer_size(112).is_ok());
        assert!(validate_material_uniform_buffer_size(128).is_ok());
    }

    #[test]
    fn principled_controls_are_encoded_and_range_checked() {
        let defaults = GltfMaterialUniform::from(&material());
        assert_eq!(defaults.clearcoat_factor, 0.0);
        assert_eq!(defaults.clearcoat_roughness_factor, 0.2);
        assert_eq!(defaults.ior, 1.5);

        let mut uniform = defaults;
        uniform.clearcoat_factor = 0.75;
        uniform.clearcoat_roughness_factor = 0.35;
        uniform.ior = 1.33;
        validate_material_uniform(uniform).expect("valid Principled controls");
        let bytes = uniform.to_std140_bytes();
        assert_eq!(
            f32::from_ne_bytes(bytes[96..100].try_into().expect("coat")),
            0.75
        );
        assert_eq!(
            f32::from_ne_bytes(bytes[100..104].try_into().expect("coat roughness")),
            0.35
        );
        assert_eq!(
            f32::from_ne_bytes(bytes[104..108].try_into().expect("IOR")),
            1.33
        );

        uniform.ior = f32::NAN;
        assert!(matches!(
            validate_material_uniform(uniform),
            Err(GltfMaterialError::InvalidMaterialUniformValues)
        ));

        let mut invalid_base_color = defaults;
        invalid_base_color.base_color_factor[0] = f32::NAN;
        assert!(matches!(
            validate_material_uniform(invalid_base_color),
            Err(GltfMaterialError::InvalidMaterialUniformValues)
        ));

        for (coat, coat_roughness, ior) in [(1.01, 0.2, 1.5), (0.5, 0.03, 1.5), (0.5, 0.2, 3.01)] {
            let mut invalid = defaults;
            invalid.clearcoat_factor = coat;
            invalid.clearcoat_roughness_factor = coat_roughness;
            invalid.ior = ior;
            assert!(matches!(
                validate_material_uniform(invalid),
                Err(GltfMaterialError::InvalidMaterialUniformValues)
            ));
        }
    }

    #[test]
    fn rejects_invalid_material_and_scene_uniform_values() {
        let mut source = material();
        source.metallic_factor = 1.5;
        assert!(matches!(
            validate_imported_material(&source),
            Err(GltfMaterialError::InvalidMaterialValues)
        ));
        source = material();
        source.normal_tex_coord = 2;
        assert!(matches!(
            validate_imported_material(&source),
            Err(GltfMaterialError::InvalidMaterialValues)
        ));
        let mut scene = GltfPbrSceneUniform {
            camera_position: [0.0, 0.0, 1.0],
            light_direction: [0.0, 0.0, 0.0],
            light_intensity: 1.0,
            light_color: [1.0; 3],
            ambient_color: [0.1; 3],
            environment_intensity: 1.0,
            environment_max_lod: 2.0,
            light_view_projection: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            shadow_parameters: [0.0, 0.001, 1.0, 0.0],
            local_lights: [GltfPbrLocalLight::default(); MAX_GLTF_PBR_LOCAL_LIGHTS],
            local_light_count: 0,
        };
        assert!(matches!(
            validate_scene_uniform(scene),
            Err(GltfMaterialError::InvalidSceneValues)
        ));
        scene.light_direction = [0.0, -1.0, 0.0];
        scene.light_intensity = f32::NAN;
        assert!(matches!(
            validate_scene_uniform(scene),
            Err(GltfMaterialError::InvalidSceneValues)
        ));
        scene.light_intensity = 1.0;
        scene.shadow_parameters[1] = f32::NAN;
        assert!(matches!(
            validate_scene_uniform(scene),
            Err(GltfMaterialError::InvalidSceneValues)
        ));
        scene.shadow_parameters[1] = 0.001;
        scene.shadow_parameters[0] = 0.5;
        assert!(matches!(
            validate_scene_uniform(scene),
            Err(GltfMaterialError::InvalidSceneValues)
        ));
        scene.shadow_parameters[0] = 0.0;
        scene.local_light_count = (MAX_GLTF_PBR_LOCAL_LIGHTS as u32) + 1;
        assert!(matches!(
            validate_scene_uniform(scene),
            Err(GltfMaterialError::InvalidSceneValues)
        ));
        scene.local_light_count = 1;
        scene.local_lights[0] = GltfPbrLocalLight {
            kind: GltfPbrLocalLightKind::Spot,
            direction: [0.0; 3],
            inner_cone_cos: 0.5,
            outer_cone_cos: 0.8,
            ..GltfPbrLocalLight::default()
        };
        assert!(matches!(
            validate_scene_uniform(scene),
            Err(GltfMaterialError::InvalidSceneValues)
        ));
    }

    #[test]
    fn scene_uniform_encodes_fixed_capacity_local_light_records() {
        let scene = GltfPbrSceneUniform {
            camera_position: [1.0, 2.0, 3.0],
            light_direction: [0.0, -1.0, 0.0],
            light_intensity: 4.0,
            light_color: [5.0, 6.0, 7.0],
            ambient_color: [0.1, 0.2, 0.3],
            environment_intensity: 0.75,
            environment_max_lod: 4.0,
            light_view_projection: [
                [1.0, 0.0, 0.0, 0.0],
                [0.0, 1.0, 0.0, 0.0],
                [0.0, 0.0, 1.0, 0.0],
                [0.0, 0.0, 0.0, 1.0],
            ],
            shadow_parameters: [0.0, 0.001, 1.0, 0.0],
            local_lights: [GltfPbrLocalLight::default(); MAX_GLTF_PBR_LOCAL_LIGHTS],
            local_light_count: 0,
        };
        let bytes = scene.to_std140_bytes();
        assert_eq!(bytes.len(), 432);
        assert_eq!(
            f32::from_ne_bytes(bytes[28..32].try_into().expect("float")),
            4.0
        );
        assert_eq!(
            f32::from_ne_bytes(bytes[48..52].try_into().expect("float")),
            0.1
        );
        assert_eq!(
            f32::from_ne_bytes(bytes[64..68].try_into().expect("float")),
            0.75
        );
        assert_eq!(
            f32::from_ne_bytes(bytes[68..72].try_into().expect("float")),
            4.0
        );
        assert_eq!(
            u32::from_ne_bytes(bytes[80..84].try_into().expect("count")),
            0
        );
        assert_eq!(
            f32::from_ne_bytes(bytes[352..356].try_into().expect("light matrix")),
            1.0
        );
        assert_eq!(
            f32::from_ne_bytes(bytes[416..420].try_into().expect("shadow enable")),
            0.0
        );
        assert_eq!(
            f32::from_ne_bytes(bytes[96..100].try_into().expect("light position")),
            0.0
        );
    }

    #[test]
    fn material_pipeline_state_respects_alpha_and_double_sided_flags() {
        let mut source = material();
        let mut config = GraphicsPipelineConfig::default();
        apply_gltf_material_pipeline_state(&mut config, &source, 1).expect("mask state");
        assert_eq!(config.cull_mode, vk::CullModeFlags::NONE);
        assert_eq!(config.front_face, vk::FrontFace::CLOCKWISE);
        assert!(config.color_blend_attachments.is_empty());
        source.alpha_mode = MaterialAlphaMode::Blend;
        config.depth_write_enable = true;
        apply_gltf_material_pipeline_state(&mut config, &source, 1).expect("blend state");
        assert!(!config.depth_write_enable);
        assert!(config.color_blend_attachments[0].blend_enable == vk::TRUE);
        source.double_sided = false;
        apply_gltf_material_pipeline_state(&mut config, &source, 1).expect("single-sided state");
        assert_eq!(config.cull_mode, vk::CullModeFlags::BACK);
        assert!(matches!(
            apply_gltf_material_pipeline_state(&mut config, &source, 0),
            Err(GltfMaterialError::MissingColorAttachment)
        ));
    }

    #[test]
    fn maps_all_material_factors_and_alpha_modes() {
        let mut source = material();
        assert_eq!(GltfMaterialUniform::from(&source).alpha_mode, 1);
        source.alpha_mode = MaterialAlphaMode::Opaque;
        assert_eq!(GltfMaterialUniform::from(&source).alpha_mode, 0);
        source.alpha_mode = MaterialAlphaMode::Blend;
        assert_eq!(GltfMaterialUniform::from(&source).alpha_mode, 2);
        assert_eq!(GltfMaterialUniform::from(&source).double_sided, 1);
    }
}
