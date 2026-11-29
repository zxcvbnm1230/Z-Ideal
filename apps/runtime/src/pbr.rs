//! Packaged-runtime glTF PBR frame construction.
use std::{collections::BTreeMap, sync::OnceLock};

use ash::vk;
use z_ideal_assets::{
    AssetCache, AssetId, AssetKind, AssetUri, GltfImport, HdrEnvironmentMap, ImportedMaterial,
    MaterialAlphaMode,
};
use z_ideal_renderer::{
    BufferConfig, BufferMemoryLocation, CommandPoolConfig, DescriptorBinding, DescriptorPoolConfig,
    DescriptorPoolSize, DescriptorSetLayoutConfig, EnvironmentLightingMaps, FenceWaitResult,
    ImageConfig, ImageViewConfig, RenderPassAttachmentConfig, RenderPassAttachmentReference,
    RenderPassConfig, RenderPassDependency, RenderPassSubpassConfig, SamplerConfig, VulkanBuffer,
    VulkanCommandPool, VulkanDescriptorPool, VulkanDescriptorSetLayout, VulkanEnvironmentCube,
    VulkanFramebuffer, VulkanImage, VulkanPipelineLayout, VulkanQueue, VulkanRenderPass,
    VulkanSampler, VulkanWindowRenderer, WindowFrameResult,
};
use z_ideal_runtime::{
    GltfMaterialTextureSet, GltfPbrEnvironmentResources, GltfPbrLocalLight, GltfPbrSceneUniform,
    VulkanSceneFrame, VulkanSceneMeshes, VulkanSceneRenderer, VulkanSceneViewport,
    compile_gltf_pbr_shaders, gltf_pbr_window_pipeline_config, render_vulkan_scene_frame,
    write_gltf_material_descriptors, write_gltf_pbr_scene_descriptor,
};
use z_ideal_scene::{Entity, World};

fn neutral_lighting_maps() -> Result<&'static EnvironmentLightingMaps, String> {
    static MAPS: OnceLock<Result<EnvironmentLightingMaps, String>> = OnceLock::new();
    match MAPS.get_or_init(|| {
        let hdr = HdrEnvironmentMap {
            source_path: "builtin://neutral-studio".into(),
            width: 4,
            height: 2,
            pixels: vec![[0.32, 0.34, 0.38]; 8],
        };
        EnvironmentLightingMaps::from_equirectangular(&hdr, 2, 4, 3, 32)
            .map_err(|error| format!("could not generate neutral IBL maps: {error}"))
    }) {
        Ok(maps) => Ok(maps),
        Err(error) => Err(error.clone()),
    }
}

fn pbr_shader_artifacts() -> Result<
    &'static (
        z_ideal_renderer::CompiledShader,
        z_ideal_renderer::CompiledShader,
    ),
    String,
> {
    static SHADERS: OnceLock<
        Result<
            (
                z_ideal_renderer::CompiledShader,
                z_ideal_renderer::CompiledShader,
            ),
            String,
        >,
    > = OnceLock::new();
    match SHADERS.get_or_init(|| {
        compile_gltf_pbr_shaders()
            .map_err(|error| format!("could not compile PBR shaders: {error}"))
    }) {
        Ok(shaders) => Ok(shaders),
        Err(error) => Err(error.clone()),
    }
}

/// Persistent device-owned image-based lighting resources for the packaged runtime.
pub struct PbrEnvironment {
    irradiance: VulkanEnvironmentCube<'static>,
    specular: VulkanEnvironmentCube<'static>,
    shadow_image: VulkanImage<'static>,
    ao_image: VulkanImage<'static>,
    shadow_sampler: VulkanSampler<'static>,
    ao_sampler: VulkanSampler<'static>,
}

impl PbrEnvironment {
    /// Creates and uploads the built-in neutral studio IBL once for this Vulkan device.
    pub fn new(device: std::sync::Arc<z_ideal_renderer::VulkanDevice>) -> Result<Self, String> {
        let lighting = neutral_lighting_maps()?;
        let irradiance = VulkanEnvironmentCube::from_cube_mips_owned(
            device.as_ref(),
            std::slice::from_ref(lighting.irradiance()),
        )
        .map_err(|error| format!("could not create diffuse IBL cube: {error}"))?;
        let specular =
            VulkanEnvironmentCube::from_cube_mips_owned(device.as_ref(), lighting.specular_mips())
                .map_err(|error| format!("could not create specular IBL cube: {error}"))?;

        let upload_pool =
            VulkanCommandPool::new_owned(device.clone(), CommandPoolConfig::default())
                .map_err(|error| format!("could not create PBR upload pool: {error}"))?;
        let mut upload_buffer = upload_pool
            .allocate_primary()
            .map_err(|error| format!("could not allocate PBR upload buffer: {error}"))?;
        let mut upload = upload_buffer
            .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
            .map_err(|error| format!("could not begin PBR uploads: {error}"))?;
        irradiance
            .record_upload(&mut upload)
            .map_err(|error| format!("could not upload irradiance cube: {error}"))?;
        specular
            .record_upload(&mut upload)
            .map_err(|error| format!("could not upload specular cube: {error}"))?;
        let executable = upload
            .end()
            .map_err(|error| format!("could not finish PBR uploads: {error}"))?;
        let mut submission = VulkanQueue::graphics(device.as_ref())
            .submit(executable, &[], &[], &[])
            .map_err(|error| format!("could not submit PBR uploads: {error}"))?;
        if submission
            .wait(u64::MAX)
            .map_err(|error| format!("could not wait for PBR uploads: {error}"))?
            != FenceWaitResult::Signaled
        {
            return Err("PBR environment upload did not complete".to_owned());
        }
        drop(submission);
        let (shadow_image, ao_image, shadow_sampler, ao_sampler) =
            create_neutral_targets(device.as_ref())?;
        Ok(Self {
            irradiance,
            specular,
            shadow_image,
            ao_image,
            shadow_sampler,
            ao_sampler,
        })
    }
}

/// Creates and initializes device-owned neutral shadow/AO resources.
///
/// These textures intentionally contain neutral values while the runtime has no
/// shadow-map or SSAO pass. Their layouts and contents are established once and
/// remain shader-readable for every subsequent scene frame.
fn create_neutral_targets(
    device: &z_ideal_renderer::VulkanDevice,
) -> Result<
    (
        VulkanImage<'static>,
        VulkanImage<'static>,
        VulkanSampler<'static>,
        VulkanSampler<'static>,
    ),
    String,
> {
    let shadow_image = VulkanImage::new_owned(
        device,
        ImageConfig {
            image_type: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            },
            format: vk::Format::D32_SFLOAT,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            tiling: vk::ImageTiling::OPTIMAL,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
            flags: vk::ImageCreateFlags::empty(),
        },
    )
    .map_err(|error| format!("could not create neutral shadow image: {error}"))?;
    let shadow_view = shadow_image
        .create_view(ImageViewConfig {
            aspect: vk::ImageAspectFlags::DEPTH,
            ..ImageViewConfig::default()
        })
        .map_err(|error| format!("could not create neutral shadow view: {error}"))?;
    let ao_image = VulkanImage::new_owned(
        device,
        ImageConfig {
            image_type: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            },
            format: vk::Format::R32_SFLOAT,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            tiling: vk::ImageTiling::OPTIMAL,
            usage: vk::ImageUsageFlags::SAMPLED | vk::ImageUsageFlags::COLOR_ATTACHMENT,
            flags: vk::ImageCreateFlags::empty(),
        },
    )
    .map_err(|error| format!("could not create neutral AO image: {error}"))?;
    let ao_view = ao_image
        .create_view(ImageViewConfig::default())
        .map_err(|error| format!("could not create neutral AO view: {error}"))?;

    let shadow_pass = VulkanRenderPass::new(
        device,
        RenderPassConfig {
            attachments: vec![RenderPassAttachmentConfig {
                format: vk::Format::D32_SFLOAT,
                samples: vk::SampleCountFlags::TYPE_1,
                load_op: vk::AttachmentLoadOp::CLEAR,
                store_op: vk::AttachmentStoreOp::STORE,
                stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
                stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
                initial_layout: vk::ImageLayout::UNDEFINED,
                final_layout: vk::ImageLayout::DEPTH_STENCIL_READ_ONLY_OPTIMAL,
            }],
            subpasses: vec![RenderPassSubpassConfig {
                depth_stencil_attachment: Some(RenderPassAttachmentReference {
                    attachment: 0,
                    layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                }),
                ..RenderPassSubpassConfig::default()
            }],
            dependencies: vec![RenderPassDependency {
                source_subpass: 0,
                destination_subpass: vk::SUBPASS_EXTERNAL,
                source_stage_mask: vk::PipelineStageFlags::LATE_FRAGMENT_TESTS,
                destination_stage_mask: vk::PipelineStageFlags::FRAGMENT_SHADER,
                source_access_mask: vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                destination_access_mask: vk::AccessFlags::SHADER_READ,
                flags: vk::DependencyFlags::BY_REGION,
            }],
        },
    )
    .map_err(|error| format!("could not create neutral shadow pass: {error}"))?;
    let shadow_fb = VulkanFramebuffer::new(
        &shadow_pass,
        &[&shadow_view],
        vk::Extent2D {
            width: 1,
            height: 1,
        },
        1,
    )
    .map_err(|error| format!("could not create neutral shadow framebuffer: {error}"))?;
    let ao_pass = VulkanRenderPass::new(
        device,
        RenderPassConfig {
            attachments: vec![RenderPassAttachmentConfig {
                format: vk::Format::R32_SFLOAT,
                samples: vk::SampleCountFlags::TYPE_1,
                load_op: vk::AttachmentLoadOp::CLEAR,
                store_op: vk::AttachmentStoreOp::STORE,
                stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
                stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
                initial_layout: vk::ImageLayout::UNDEFINED,
                final_layout: vk::ImageLayout::SHADER_READ_ONLY_OPTIMAL,
            }],
            subpasses: vec![RenderPassSubpassConfig {
                color_attachments: vec![RenderPassAttachmentReference {
                    attachment: 0,
                    layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                }],
                ..RenderPassSubpassConfig::default()
            }],
            dependencies: vec![RenderPassDependency {
                source_subpass: 0,
                destination_subpass: vk::SUBPASS_EXTERNAL,
                source_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                destination_stage_mask: vk::PipelineStageFlags::FRAGMENT_SHADER,
                source_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                destination_access_mask: vk::AccessFlags::SHADER_READ,
                flags: vk::DependencyFlags::BY_REGION,
            }],
        },
    )
    .map_err(|error| format!("could not create neutral AO pass: {error}"))?;
    let ao_fb = VulkanFramebuffer::new(
        &ao_pass,
        &[&ao_view],
        vk::Extent2D {
            width: 1,
            height: 1,
        },
        1,
    )
    .map_err(|error| format!("could not create neutral AO framebuffer: {error}"))?;

    let pool = VulkanCommandPool::new(device, CommandPoolConfig::default())
        .map_err(|error| format!("could not create neutral-target command pool: {error}"))?;
    let mut buffer = pool
        .allocate_primary()
        .map_err(|error| format!("could not allocate neutral-target command buffer: {error}"))?;
    let mut recording = buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .map_err(|error| format!("could not begin neutral-target initialization: {error}"))?;
    let depth_clear = [vk::ClearValue {
        depth_stencil: vk::ClearDepthStencilValue {
            depth: 1.0,
            stencil: 0,
        },
    }];
    recording
        .begin_render_pass(&shadow_pass, &shadow_fb, &depth_clear)
        .map_err(|error| format!("could not initialize neutral shadow map: {error}"))?;
    recording
        .end_render_pass()
        .map_err(|error| format!("could not finish neutral shadow map: {error}"))?;
    let ao_clear = [vk::ClearValue {
        color: vk::ClearColorValue {
            float32: [1.0, 0.0, 0.0, 1.0],
        },
    }];
    recording
        .begin_render_pass(&ao_pass, &ao_fb, &ao_clear)
        .map_err(|error| format!("could not initialize neutral AO map: {error}"))?;
    recording
        .end_render_pass()
        .map_err(|error| format!("could not finish neutral AO map: {error}"))?;
    let executable = recording
        .end()
        .map_err(|error| format!("could not finish neutral-target initialization: {error}"))?;
    let mut submission = VulkanQueue::graphics(device)
        .submit(executable, &[], &[], &[])
        .map_err(|error| format!("could not submit neutral-target initialization: {error}"))?;
    if submission
        .wait(u64::MAX)
        .map_err(|error| format!("could not wait for neutral-target initialization: {error}"))?
        != FenceWaitResult::Signaled
    {
        return Err("neutral PBR target initialization did not complete".to_owned());
    }
    drop(submission);

    let shadow_sampler = VulkanSampler::new_owned(
        device,
        SamplerConfig {
            mag_filter: vk::Filter::NEAREST,
            min_filter: vk::Filter::NEAREST,
            mipmap_mode: vk::SamplerMipmapMode::NEAREST,
            address_mode_u: vk::SamplerAddressMode::CLAMP_TO_BORDER,
            address_mode_v: vk::SamplerAddressMode::CLAMP_TO_BORDER,
            address_mode_w: vk::SamplerAddressMode::CLAMP_TO_BORDER,
            border_color: vk::BorderColor::FLOAT_OPAQUE_WHITE,
            compare_op: Some(vk::CompareOp::LESS_OR_EQUAL),
            max_lod: 0.0,
            ..SamplerConfig::default()
        },
    )
    .map_err(|error| format!("could not create shadow sampler: {error}"))?;
    let ao_sampler = VulkanSampler::new_owned(
        device,
        SamplerConfig {
            mag_filter: vk::Filter::NEAREST,
            min_filter: vk::Filter::NEAREST,
            mipmap_mode: vk::SamplerMipmapMode::NEAREST,
            address_mode_u: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_v: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            address_mode_w: vk::SamplerAddressMode::CLAMP_TO_EDGE,
            max_lod: 0.0,
            ..SamplerConfig::default()
        },
    )
    .map_err(|error| format!("could not create AO sampler: {error}"))?;

    // Destroy framebuffer/view/pass wrappers before moving their backing images
    // into the persistent environment owner.
    drop(ao_fb);
    drop(shadow_fb);
    drop(ao_view);
    drop(shadow_view);
    drop(ao_pass);
    drop(shadow_pass);
    Ok((shadow_image, ao_image, shadow_sampler, ao_sampler))
}

/// Renders one packaged scene frame through the standard glTF metallic/roughness PBR path.
///
/// Pipeline and descriptor wrappers currently borrow their layouts and shader modules.
/// This scoped implementation deliberately keeps those resources local through the
/// synchronous frame submission rather than manufacturing self-referential or leaked
/// Vulkan objects. Persistent mesh and material texture allocations remain app-owned.
pub fn render(
    world: &World,
    camera: Entity,
    meshes: &VulkanSceneMeshes,
    environment: &PbrEnvironment,
    assets: &AssetCache<GltfImport>,
    texture_sets: &BTreeMap<(AssetUri, usize), GltfMaterialTextureSet<'static>>,
    window: &mut VulkanWindowRenderer,
) -> Result<(WindowFrameResult, Option<usize>), String> {
    let extent = window.drawable_extent();
    if extent[0] == 0 || extent[1] == 0 {
        return Ok((WindowFrameResult::Suspended, None));
    }
    let device_owner = window.device_owner();
    let device = device_owner.as_ref();
    let snapshot = z_ideal_runtime::extract_render_scene(world, camera)
        .map_err(|error| format!("scene extraction failed: {error}"))?;

    let mut material_keys: Vec<_> = texture_sets.keys().cloned().collect();
    material_keys.sort();
    let mut asset_handles = Vec::with_capacity(material_keys.len());
    for (uri, _) in &material_keys {
        let handle = assets
            .get(AssetId::from_uri(AssetKind::Mesh, uri))
            .ok_or_else(|| format!("PBR material asset {uri} is not cached"))?;
        asset_handles.push(handle);
    }
    let default_material = ImportedMaterial {
        name: Some("runtime-default".to_owned()),
        base_color_factor: [1.0, 1.0, 1.0, 1.0],
        metallic_factor: 0.0,
        roughness_factor: 1.0,
        base_color_texture: None,
        base_color_tex_coord: 0,
        metallic_roughness_texture: None,
        metallic_roughness_tex_coord: 0,
        normal_texture: None,
        normal_tex_coord: 0,
        normal_scale: 1.0,
        occlusion_texture: None,
        occlusion_tex_coord: 0,
        occlusion_strength: 1.0,
        emissive_texture: None,
        emissive_tex_coord: 0,
        emissive_factor: [0.0, 0.0, 0.0],
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.5,
        double_sided: false,
    };
    let mut material_refs: Vec<&ImportedMaterial> = Vec::with_capacity(material_keys.len());
    for (handle, (uri, index)) in asset_handles.iter().zip(&material_keys) {
        if *index == usize::MAX {
            material_refs.push(&default_material);
        } else {
            let material = handle
                .get()
                .materials
                .get(*index)
                .ok_or_else(|| format!("PBR material {index} is missing from {uri}"))?;
            material_refs.push(material);
        }
    }

    // The neutral shadow/AO images and samplers are initialized once with the
    // device-owned PBR environment. Only their borrowed views are frame-local.
    let shadow_view = environment
        .shadow_image
        .create_view(ImageViewConfig {
            aspect: vk::ImageAspectFlags::DEPTH,
            ..ImageViewConfig::default()
        })
        .map_err(|error| format!("could not create neutral shadow view: {error}"))?;
    let ao_view = environment
        .ao_image
        .create_view(ImageViewConfig::default())
        .map_err(|error| format!("could not create neutral AO view: {error}"))?;

    let irradiance_view = environment
        .irradiance
        .create_view()
        .map_err(|error| format!("could not create irradiance view: {error}"))?;
    let specular_view = environment
        .specular
        .create_view()
        .map_err(|error| format!("could not create specular view: {error}"))?;
    let material_layout = VulkanDescriptorSetLayout::new(
        device,
        DescriptorSetLayoutConfig {
            bindings: std::iter::once(DescriptorBinding {
                binding: 0,
                descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::FRAGMENT,
            })
            .chain((1..=5).map(|binding| DescriptorBinding {
                binding,
                descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::FRAGMENT,
            }))
            .collect(),
        },
    )
    .map_err(|error| format!("could not create PBR material layout: {error}"))?;
    let scene_layout = VulkanDescriptorSetLayout::new(
        device,
        DescriptorSetLayoutConfig {
            bindings: vec![
                DescriptorBinding {
                    binding: 0,
                    descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::FRAGMENT,
                },
                DescriptorBinding {
                    binding: 1,
                    descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::FRAGMENT,
                },
                DescriptorBinding {
                    binding: 2,
                    descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::FRAGMENT,
                },
                DescriptorBinding {
                    binding: 3,
                    descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::FRAGMENT,
                },
                DescriptorBinding {
                    binding: 4,
                    descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::FRAGMENT,
                },
            ],
        },
    )
    .map_err(|error| format!("could not create PBR scene layout: {error}"))?;
    let material_count =
        u32::try_from(material_keys.len()).map_err(|_| "too many PBR materials".to_owned())?;
    let total_sets = material_count
        .checked_add(1)
        .ok_or_else(|| "PBR descriptor count overflow".to_owned())?;
    let image_count = material_count
        .checked_mul(5)
        .and_then(|value| value.checked_add(4))
        .ok_or_else(|| "PBR image descriptor count overflow".to_owned())?;
    let descriptor_pool = VulkanDescriptorPool::new(
        device,
        DescriptorPoolConfig {
            max_sets: total_sets,
            pool_sizes: vec![
                DescriptorPoolSize {
                    descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
                    descriptor_count: total_sets,
                },
                DescriptorPoolSize {
                    descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                    descriptor_count: image_count,
                },
            ],
        },
    )
    .map_err(|error| format!("could not create PBR descriptor pool: {error}"))?;

    let mut material_sets = Vec::with_capacity(material_keys.len());
    let mut material_buffers = Vec::with_capacity(material_keys.len());
    let mut material_views = Vec::with_capacity(material_keys.len());
    for key in &material_keys {
        let set = texture_sets
            .get(key)
            .ok_or_else(|| "PBR material texture set disappeared".to_owned())?;
        material_views.push(
            set.create_views()
                .map_err(|error| format!("could not create PBR material views: {error}"))?,
        );
        material_buffers.push(
            VulkanBuffer::new(
                device,
                BufferConfig {
                    size: 112,
                    usage: vk::BufferUsageFlags::UNIFORM_BUFFER,
                    memory: BufferMemoryLocation::Upload,
                },
            )
            .map_err(|error| format!("could not create PBR material uniform buffer: {error}"))?,
        );
        material_sets.push(
            descriptor_pool
                .allocate_set(&material_layout)
                .map_err(|error| {
                    format!("could not allocate PBR material descriptor set: {error}")
                })?,
        );
    }
    let mut material_leases = Vec::with_capacity(material_keys.len());
    let mut descriptor_sets_iter = material_sets.iter_mut();
    let mut material_buffers_iter = material_buffers.iter_mut();
    for (index, (descriptor_set, material_buffer)) in descriptor_sets_iter
        .by_ref()
        .zip(material_buffers_iter.by_ref())
        .enumerate()
    {
        let texture_set = texture_sets
            .get(&material_keys[index])
            .ok_or_else(|| "PBR texture set disappeared".to_owned())?;
        let lease = write_gltf_material_descriptors(
            descriptor_set,
            material_buffer,
            material_refs[index],
            material_views[index].descriptor_resources(texture_set),
        )
        .map_err(|error| format!("could not write PBR material descriptors: {error}"))?;
        material_leases.push(lease);
    }

    let mut scene_set = descriptor_pool
        .allocate_set(&scene_layout)
        .map_err(|error| format!("could not allocate PBR scene descriptor set: {error}"))?;
    let mut scene_buffer = VulkanBuffer::new(
        device,
        BufferConfig {
            size: 432,
            usage: vk::BufferUsageFlags::UNIFORM_BUFFER,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .map_err(|error| format!("could not create PBR scene uniform buffer: {error}"))?;
    let camera_position = snapshot
        .view
        .inverse()
        .transform_point3(z_ideal_math::Vec3::ZERO);
    let scene_uniform = GltfPbrSceneUniform {
        camera_position: camera_position.to_array(),
        light_direction: [0.35, -0.8, -0.45],
        light_intensity: 3.0,
        light_color: [1.0, 0.96, 0.9],
        ambient_color: [0.0, 0.0, 0.0],
        environment_intensity: 1.0,
        environment_max_lod: (environment.specular.mip_levels() - 1) as f32,
        light_view_projection: z_ideal_math::Mat4::IDENTITY.to_cols_array_2d(),
        shadow_parameters: [0.0, 0.001, 1.0, 0.0],
        local_lights: [GltfPbrLocalLight::default(); z_ideal_runtime::MAX_GLTF_PBR_LOCAL_LIGHTS],
        local_light_count: 0,
    };
    let scene_lease = write_gltf_pbr_scene_descriptor(
        &mut scene_set,
        &mut scene_buffer,
        scene_uniform,
        GltfPbrEnvironmentResources {
            diffuse_irradiance: z_ideal_runtime::GltfMaterialTextureResource {
                view: &irradiance_view,
                sampler: environment.irradiance.sampler(),
            },
            prefiltered_specular: z_ideal_runtime::GltfMaterialTextureResource {
                view: &specular_view,
                sampler: environment.specular.sampler(),
            },
            directional_shadow: z_ideal_runtime::GltfMaterialTextureResource {
                view: &shadow_view,
                sampler: &environment.shadow_sampler,
            },
            screen_space_ao: z_ideal_runtime::GltfMaterialTextureResource {
                view: &ao_view,
                sampler: &environment.ao_sampler,
            },
        },
    )
    .map_err(|error| format!("could not write PBR scene descriptors: {error}"))?;

    let (vertex_artifact, fragment_artifact) = pbr_shader_artifacts()?;
    let vertex_shader = z_ideal_renderer::VulkanShaderModule::new(device, vertex_artifact.clone())
        .map_err(|error| format!("could not create PBR vertex shader: {error}"))?;
    let fragment_shader =
        z_ideal_renderer::VulkanShaderModule::new(device, fragment_artifact.clone())
            .map_err(|error| format!("could not create PBR fragment shader: {error}"))?;
    let push_constants = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::VERTEX)
        .offset(0)
        .size(128)];
    let pipeline_layout =
        VulkanPipelineLayout::new(device, &[&material_layout, &scene_layout], &push_constants)
            .map_err(|error| format!("could not create PBR pipeline layout: {error}"))?;
    let scene_pass = window
        .create_compatible_scene_render_pass()
        .map_err(|error| format!("could not create swapchain-compatible PBR pass: {error}"))?;
    let pipeline_config = gltf_pbr_window_pipeline_config();
    let scene_renderer = VulkanSceneRenderer::new(
        &pipeline_layout,
        &vertex_shader,
        &fragment_shader,
        &scene_pass,
        &pipeline_config,
    )
    .map_err(|error| format!("could not create PBR scene pipelines: {error}"))?;
    let viewport = VulkanSceneViewport::from_extent(extent)
        .map_err(|error| format!("invalid PBR viewport: {error}"))?;

    let fallback_material_index = material_keys
        .iter()
        .position(|(_, index)| *index == usize::MAX)
        .ok_or_else(|| "PBR default material descriptor was not prepared".to_owned())?;
    let frame = VulkanSceneFrame::new(
        world,
        camera,
        meshes,
        &scene_renderer,
        scene_lease.as_ref(),
        viewport,
        |material, recording, layout| {
            let index = if let Some(material) = material {
                material_refs
                    .iter()
                    .position(|candidate| std::ptr::eq(*candidate, material))
                    .ok_or(z_ideal_renderer::VulkanError::DescriptorBindingNotFound)?
            } else {
                fallback_material_index
            };
            recording.bind_descriptor_sets(
                vk::PipelineBindPoint::GRAPHICS,
                layout,
                0,
                &[material_leases[index].as_ref()],
                &[],
            )
        },
    )
    .map_err(|error| format!("could not prepare PBR scene frame: {error}"))?;
    let result = render_vulkan_scene_frame(window, frame)
        .map_err(|error| format!("PBR scene frame failed: {error}"))?;
    // The leases and every referenced resource stay alive until render_frame_with's
    // submission fence has signaled, then this scoped frame resource graph is dropped.
    Ok(result)
}
