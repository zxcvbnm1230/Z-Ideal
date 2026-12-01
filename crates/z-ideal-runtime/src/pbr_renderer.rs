//! Packaged-runtime glTF PBR frame construction.
use std::{
    collections::BTreeMap,
    path::PathBuf,
    sync::{Arc, Mutex, OnceLock},
};

use crate::{
    GltfMaterialTextureSet, GltfPbrEnvironmentResources, GltfPbrLocalLight, GltfPbrSceneUniform,
    PbrSceneRenderQueue, RenderSceneSnapshot, VulkanSceneMeshes, VulkanSceneMeshesError,
    VulkanSceneRenderer, VulkanSceneRendererError, VulkanSceneViewport, compile_gltf_pbr_shaders,
    gltf_pbr_window_pipeline_config, write_gltf_material_descriptors_owned,
    write_gltf_pbr_scene_descriptor_owned,
};
use ash::vk;
use z_ideal_assets::{
    AssetCache, AssetId, AssetKind, AssetUri, GltfImport, HdrEnvironmentMap, ImportedMaterial,
    MaterialAlphaMode,
};
use z_ideal_renderer::{
    BufferConfig, BufferMemoryLocation, CommandBufferRecording, CommandPoolConfig,
    DescriptorBinding, DescriptorPoolConfig, DescriptorPoolSize, DescriptorResourceLease,
    DescriptorSetLayoutConfig, DescriptorSetLeaseRef, EnvironmentLightingMaps, FenceWaitResult,
    ImageConfig, ImageViewConfig, RenderPassAttachmentConfig, RenderPassAttachmentReference,
    RenderPassConfig, RenderPassDependency, RenderPassSubpassConfig, SamplerConfig, ViewportPixels,
    VulkanBuffer, VulkanCommandPool, VulkanDescriptorPool, VulkanDescriptorSetLayout,
    VulkanDescriptorSetOwned, VulkanEnvironmentCube, VulkanFramebuffer, VulkanImage,
    VulkanOffscreenSceneRecorder, VulkanOffscreenTarget, VulkanPipelineCache, VulkanPipelineLayout,
    VulkanQueue, VulkanRenderPass, VulkanSampler, VulkanShaderModule, VulkanSwapchainFramebuffer,
    VulkanWindowRenderer, WindowFrameRecorder, WindowFrameResult,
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

/// Uniform buffers reused by the packaged PBR renderer after each completed frame.
struct PbrUniformBuffers {
    scene: VulkanBuffer<'static>,
    materials: BTreeMap<(AssetUri, usize), VulkanBuffer<'static>>,
}

/// Owned descriptor sets scoped to one packaged PBR frame.
/// The set wrappers retain their pool/layout owners through the frame submission.
struct PbrFrameDescriptorSets {
    scene: VulkanDescriptorSetOwned,
    materials: Vec<VulkanDescriptorSetOwned>,
}

#[derive(Debug)]
enum PbrFrameRecorderError {
    Vulkan(z_ideal_renderer::VulkanError),
    Meshes(VulkanSceneMeshesError),
    Renderer(VulkanSceneRendererError),
}

impl From<z_ideal_renderer::VulkanError> for PbrFrameRecorderError {
    fn from(error: z_ideal_renderer::VulkanError) -> Self {
        Self::Vulkan(error)
    }
}

impl From<VulkanSceneMeshesError> for PbrFrameRecorderError {
    fn from(error: VulkanSceneMeshesError) -> Self {
        Self::Meshes(error)
    }
}

impl From<VulkanSceneRendererError> for PbrFrameRecorderError {
    fn from(error: VulkanSceneRendererError) -> Self {
        Self::Renderer(error)
    }
}

impl std::fmt::Display for PbrFrameRecorderError {
    fn fmt(&self, formatter: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Vulkan(error) => write!(formatter, "Vulkan frame recording failed: {error}"),
            Self::Meshes(error) => write!(formatter, "scene mesh recording failed: {error}"),
            Self::Renderer(error) => write!(formatter, "PBR renderer recording failed: {error}"),
        }
    }
}

impl std::error::Error for PbrFrameRecorderError {}

/// Frame-local recorder that borrows descriptor leases for exactly the command-recording
/// lifetime. Keeping the binder as a recorder field (rather than an HRTB closure capture)
/// lets the recording retain each lease until its submission fence completes.
struct PbrFrameRecorder<'assets, 'pipeline, 'layouts, 'device, 'set, 'resource, 'image> {
    queue: PbrSceneRenderQueue,
    meshes: &'assets VulkanSceneMeshes,
    scene_renderer: &'assets VulkanSceneRenderer<'pipeline, 'layouts, 'device>,
    scene_descriptor: DescriptorSetLeaseRef<'assets>,
    viewport: VulkanSceneViewport,
    material_refs: Vec<&'assets ImportedMaterial>,
    material_leases:
        Vec<DescriptorResourceLease<'set, 'resource, 'image, 'static, 'static, 'static>>,
    fallback_material_index: usize,
}

impl<'assets, 'pipeline, 'layouts, 'device, 'set, 'resource, 'image> WindowFrameRecorder<'device>
    for PbrFrameRecorder<'assets, 'pipeline, 'layouts, 'device, 'set, 'resource, 'image>
{
    type Error = PbrFrameRecorderError;
    type Output = usize;

    fn record_frame<'frame, 'pool, 'render_pass, 'swapchain>(
        &'frame mut self,
        recording: &mut CommandBufferRecording<'frame, 'pool, 'device>,
        framebuffer: &'frame VulkanSwapchainFramebuffer<'render_pass, 'swapchain, 'device>,
        clear_values: &[vk::ClearValue],
    ) -> Result<Self::Output, Self::Error>
    where
        'render_pass: 'frame,
        'swapchain: 'frame,
    {
        let Self {
            queue,
            meshes,
            scene_renderer,
            scene_descriptor,
            viewport,
            material_refs,
            material_leases,
            fallback_material_index,
        } = self;
        meshes.record_upload_barriers(recording)?;
        recording.begin_swapchain_render_pass(
            framebuffer.render_pass(),
            framebuffer,
            clear_values,
        )?;
        let draw_count = scene_renderer.record(
            meshes,
            queue,
            recording,
            *scene_descriptor,
            *viewport,
            |material, recording, layout| {
                let index = if let Some(material) = material {
                    material_refs
                        .iter()
                        .position(|candidate| std::ptr::eq(*candidate, material))
                        .ok_or(z_ideal_renderer::VulkanError::DescriptorBindingNotFound)?
                } else {
                    *fallback_material_index
                };
                let lease = material_leases
                    .get(index)
                    .ok_or(z_ideal_renderer::VulkanError::DescriptorBindingNotFound)?;
                recording.bind_descriptor_sets(
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[lease.as_ref()],
                    &[],
                )
            },
        )?;
        recording.end_render_pass()?;
        Ok(draw_count)
    }
}

impl<'assets, 'pipeline, 'layouts, 'device, 'set, 'resource, 'image>
    VulkanOffscreenSceneRecorder<'assets, 'device>
    for PbrFrameRecorder<'assets, 'pipeline, 'layouts, 'device, 'set, 'resource, 'image>
{
    type Output = usize;
    type Error = PbrFrameRecorderError;

    fn record<'recording, 'pool, 'recording_device>(
        &'recording mut self,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'recording_device>,
        framebuffer: &'recording VulkanFramebuffer<'_, '_, '_, 'recording_device>,
        clear_values: &[vk::ClearValue],
    ) -> Result<Self::Output, Self::Error>
    where
        'assets: 'recording,
        'device: 'recording_device,
        'recording_device: 'recording,
    {
        let Self {
            queue,
            meshes,
            scene_renderer,
            scene_descriptor,
            viewport,
            material_refs,
            material_leases,
            fallback_material_index,
        } = self;
        meshes.record_upload_barriers(recording)?;
        recording.begin_render_pass(framebuffer.render_pass(), framebuffer, clear_values)?;
        let draw_count = scene_renderer.record(
            meshes,
            queue,
            recording,
            *scene_descriptor,
            *viewport,
            |material, recording, layout| {
                let index = if let Some(material) = material {
                    material_refs
                        .iter()
                        .position(|candidate| std::ptr::eq(*candidate, material))
                        .ok_or(z_ideal_renderer::VulkanError::DescriptorBindingNotFound)?
                } else {
                    *fallback_material_index
                };
                let lease = material_leases
                    .get(index)
                    .ok_or(z_ideal_renderer::VulkanError::DescriptorBindingNotFound)?;
                recording.bind_descriptor_sets(
                    vk::PipelineBindPoint::GRAPHICS,
                    layout,
                    0,
                    &[lease.as_ref()],
                    &[],
                )
            },
        )?;
        recording.end_render_pass()?;
        Ok(draw_count)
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
    // Pipelines are dropped before the shared pipeline layout and device resources.
    scene_renderer: Mutex<Option<VulkanSceneRenderer<'static, 'static, 'static>>>,
    pipeline_layout: Arc<VulkanPipelineLayout>,
    // The pool/layouts persist; descriptor sets are allocated per frame and dropped
    // after its synchronous submission completes.
    descriptor_pool: Mutex<Option<(Arc<VulkanDescriptorPool<'static>>, u32)>>,
    // Uniform buffers are rewritten only after the previous synchronous frame has completed.
    uniform_buffers: Mutex<PbrUniformBuffers>,
    pipeline_cache: VulkanPipelineCache,
    material_layout: Arc<VulkanDescriptorSetLayout<'static>>,
    scene_layout: Arc<VulkanDescriptorSetLayout<'static>>,
    vertex_shader: VulkanShaderModule<'static>,
    fragment_shader: VulkanShaderModule<'static>,
    pipeline_cache_path: Option<PathBuf>,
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
        let pipeline_cache_path = pbr_pipeline_cache_path();
        let pipeline_cache = match pipeline_cache_path.as_deref() {
            Some(path) => VulkanPipelineCache::load_or_new(device.as_ref(), path),
            None => VulkanPipelineCache::new(device.as_ref()),
        }
        .map_err(|error| format!("could not create persistent PBR pipeline cache: {error}"))?;
        let material_layout = Arc::new(
            VulkanDescriptorSetLayout::new_owned(
                device.as_ref(),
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
            .map_err(|error| format!("could not create persistent PBR material layout: {error}"))?,
        );
        let scene_layout = Arc::new(
            VulkanDescriptorSetLayout::new_owned(
                device.as_ref(),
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
            .map_err(|error| format!("could not create persistent PBR scene layout: {error}"))?,
        );
        let (vertex_artifact, fragment_artifact) = pbr_shader_artifacts()?;
        let vertex_shader = VulkanShaderModule::new_owned(device.as_ref(), vertex_artifact.clone())
            .map_err(|error| format!("could not create persistent PBR vertex shader: {error}"))?;
        let fragment_shader =
            VulkanShaderModule::new_owned(device.as_ref(), fragment_artifact.clone()).map_err(
                |error| format!("could not create persistent PBR fragment shader: {error}"),
            )?;
        let push_constants = [vk::PushConstantRange::default()
            .stage_flags(vk::ShaderStageFlags::VERTEX)
            .offset(0)
            .size(128)];
        let pipeline_layout = Arc::new(
            VulkanPipelineLayout::new_owned(
                device.clone(),
                &[material_layout.as_ref(), scene_layout.as_ref()],
                &push_constants,
            )
            .map_err(|error| format!("could not create persistent PBR pipeline layout: {error}"))?,
        );
        let scene_uniform_buffer = VulkanBuffer::new_owned(
            device.as_ref(),
            BufferConfig {
                size: 432,
                usage: vk::BufferUsageFlags::UNIFORM_BUFFER,
                memory: BufferMemoryLocation::Upload,
            },
        )
        .map_err(|error| {
            format!("could not create persistent PBR scene uniform buffer: {error}")
        })?;
        Ok(Self {
            irradiance,
            specular,
            shadow_image,
            ao_image,
            shadow_sampler,
            ao_sampler,
            scene_renderer: Mutex::new(None),
            pipeline_layout,
            descriptor_pool: Mutex::new(None),
            uniform_buffers: Mutex::new(PbrUniformBuffers {
                scene: scene_uniform_buffer,
                materials: BTreeMap::new(),
            }),
            pipeline_cache,
            material_layout,
            scene_layout,
            vertex_shader,
            fragment_shader,
            pipeline_cache_path,
        })
    }

    /// Allocates owned descriptor sets for one frame from the persistent pool.
    /// The caller drops the returned sets after the synchronous submission fence.
    fn allocate_frame_descriptor_sets(
        &self,
        device: &z_ideal_renderer::VulkanDevice,
        material_keys: &[(AssetUri, usize)],
    ) -> Result<PbrFrameDescriptorSets, String> {
        let material_count =
            u32::try_from(material_keys.len()).map_err(|_| "too many PBR materials".to_owned())?;
        let mut pool_state = self
            .descriptor_pool
            .lock()
            .map_err(|_| "PBR descriptor pool lock was poisoned".to_owned())?;
        let previous_capacity = pool_state.as_ref().map_or(0, |(_, capacity)| *capacity);
        let capacity = material_count.max(previous_capacity).max(1);
        let pool_is_shared = pool_state
            .as_ref()
            .is_some_and(|(pool, _)| Arc::strong_count(pool) > 1);
        let needs_replacement =
            pool_state.is_none() || capacity > previous_capacity || pool_is_shared;
        if needs_replacement {
            let capacity = if pool_is_shared {
                capacity.max(previous_capacity)
            } else {
                capacity
            };
            let max_sets = capacity
                .checked_add(1)
                .ok_or_else(|| "PBR descriptor pool capacity overflow".to_owned())?;
            let image_count = capacity
                .checked_mul(5)
                .and_then(|value| value.checked_add(4))
                .ok_or_else(|| "PBR image descriptor capacity overflow".to_owned())?;
            let pool = Arc::new(
                VulkanDescriptorPool::new_owned(
                    device,
                    DescriptorPoolConfig {
                        max_sets,
                        pool_sizes: vec![
                            DescriptorPoolSize {
                                descriptor_type: vk::DescriptorType::UNIFORM_BUFFER,
                                descriptor_count: max_sets,
                            },
                            DescriptorPoolSize {
                                descriptor_type: vk::DescriptorType::COMBINED_IMAGE_SAMPLER,
                                descriptor_count: image_count,
                            },
                        ],
                    },
                )
                .map_err(|error| format!("could not create PBR descriptor pool: {error}"))?,
            );
            *pool_state = Some((pool, capacity));
        } else if let Some((pool, _)) = pool_state.as_mut() {
            // All frame-owned set wrappers from the previous render have been dropped.
            Arc::get_mut(pool)
                .ok_or_else(|| "PBR descriptor pool is still referenced by owned sets".to_owned())?
                .reset()
                .map_err(|error| format!("could not reset PBR descriptor pool: {error}"))?;
        }
        let pool = &pool_state
            .as_ref()
            .ok_or_else(|| "PBR descriptor pool was not initialized".to_owned())?
            .0;

        let mut materials = Vec::with_capacity(material_keys.len());
        for _ in material_keys {
            materials.push(
                pool.allocate_set_owned(&self.material_layout)
                    .map_err(|error| {
                        format!("could not allocate PBR material descriptor set: {error}")
                    })?,
            );
        }
        let scene = pool
            .allocate_set_owned(&self.scene_layout)
            .map_err(|error| format!("could not allocate PBR scene descriptor set: {error}"))?;
        Ok(PbrFrameDescriptorSets { scene, materials })
    }
}

impl Drop for PbrEnvironment {
    fn drop(&mut self) {
        if let Some(path) = self.pipeline_cache_path.as_deref()
            && let Err(error) = self.pipeline_cache.save(path)
        {
            eprintln!(
                "could not persist PBR Vulkan pipeline cache at {}: {error}",
                path.display()
            );
        }
    }
}

/// Resolves the optional on-disk cache location without requiring an application config.
///
/// Z_IDEAL_PBR_PIPELINE_CACHE overrides the default. Otherwise the platform cache
/// directory is used. The Vulkan implementation validates cache blobs on load.
fn pbr_pipeline_cache_path() -> Option<PathBuf> {
    if let Some(path) = std::env::var_os("Z_IDEAL_PBR_PIPELINE_CACHE") {
        return Some(PathBuf::from(path));
    }
    if let Some(path) = std::env::var_os("XDG_CACHE_HOME") {
        return Some(PathBuf::from(path).join("z-ideal/pbr-pipeline.cache"));
    }
    if let Some(path) = std::env::var_os("LOCALAPPDATA") {
        return Some(PathBuf::from(path).join("Z-Ideal/pbr-pipeline.cache"));
    }
    std::env::var_os("HOME")
        .map(PathBuf::from)
        .map(|path| path.join(".cache/z-ideal/pbr-pipeline.cache"))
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
/// Device-owned shader modules, descriptor-set layouts, pipeline layout, four graphics
/// pipelines, descriptor pool, uniform buffers, and Vulkan pipeline cache survive across
/// frames. Pipelines are created lazily against the first compatible swapchain render pass
/// and reused after compatible swapchain recreation. Each frame allocates owned material and
/// scene descriptor sets from the persistent pool; their resource leases remain alive through
/// that frame's submission fence, and the sets are dropped before the next pool reset. Pool
/// capacity grows when the concurrent material count increases. Descriptor sets are not
/// cached across packaged-runtime frames. Material uniform buffers are retained by their
/// (asset URI, material index) key.
pub fn render_window_frame(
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
    let snapshot = crate::extract_render_scene(world, camera)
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
    let mut uniform_buffers = environment
        .uniform_buffers
        .lock()
        .map_err(|_| "PBR uniform buffer lock was poisoned".to_owned())?;
    uniform_buffers
        .materials
        .retain(|key, _| material_keys.binary_search(key).is_ok());
    for key in &material_keys {
        if !uniform_buffers.materials.contains_key(key) {
            let buffer = VulkanBuffer::new_owned(
                device,
                BufferConfig {
                    size: 112,
                    usage: vk::BufferUsageFlags::UNIFORM_BUFFER,
                    memory: BufferMemoryLocation::Upload,
                },
            )
            .map_err(|error| {
                format!("could not create persistent PBR material uniform buffer: {error}")
            })?;
            uniform_buffers.materials.insert(key.clone(), buffer);
        }
    }
    let mut descriptor_sets = environment.allocate_frame_descriptor_sets(device, &material_keys)?;

    let mut material_views = Vec::with_capacity(material_keys.len());
    for key in &material_keys {
        let set = texture_sets
            .get(key)
            .ok_or_else(|| "PBR material texture set disappeared".to_owned())?;
        material_views.push(
            set.create_views()
                .map_err(|error| format!("could not create PBR material views: {error}"))?,
        );
    }
    let PbrUniformBuffers {
        scene: scene_buffer,
        materials: material_buffer_cache,
    } = &mut *uniform_buffers;
    let mut material_leases = Vec::with_capacity(material_keys.len());
    for (index, ((key, (cached_key, material_buffer)), descriptor_set)) in material_keys
        .iter()
        .zip(material_buffer_cache.iter_mut())
        .zip(descriptor_sets.materials.iter_mut())
        .enumerate()
    {
        if cached_key != key {
            return Err(
                "persistent PBR material uniform buffer ordering is inconsistent".to_owned(),
            );
        }
        let texture_set = texture_sets
            .get(key)
            .ok_or_else(|| "PBR material texture set disappeared".to_owned())?;
        let lease = write_gltf_material_descriptors_owned(
            descriptor_set,
            material_buffer,
            material_refs[index],
            material_views[index].descriptor_resources(texture_set),
        )
        .map_err(|error| format!("could not write PBR material descriptors: {error}"))?;
        material_leases.push(lease);
    }

    let scene_set = &mut descriptor_sets.scene;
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
        local_lights: [GltfPbrLocalLight::default(); crate::MAX_GLTF_PBR_LOCAL_LIGHTS],
        local_light_count: 0,
    };
    let scene_lease = write_gltf_pbr_scene_descriptor_owned(
        scene_set,
        scene_buffer,
        scene_uniform,
        GltfPbrEnvironmentResources {
            diffuse_irradiance: crate::GltfMaterialTextureResource {
                view: &irradiance_view,
                sampler: environment.irradiance.sampler(),
            },
            prefiltered_specular: crate::GltfMaterialTextureResource {
                view: &specular_view,
                sampler: environment.specular.sampler(),
            },
            directional_shadow: crate::GltfMaterialTextureResource {
                view: &shadow_view,
                sampler: &environment.shadow_sampler,
            },
            screen_space_ao: crate::GltfMaterialTextureResource {
                view: &ao_view,
                sampler: &environment.ao_sampler,
            },
        },
    )
    .map_err(|error| format!("could not write PBR scene descriptors: {error}"))?;

    let scene_pass = window
        .create_compatible_scene_render_pass()
        .map_err(|error| format!("could not create swapchain-compatible PBR pass: {error}"))?;
    let pipeline_config = gltf_pbr_window_pipeline_config();
    let mut scene_renderer_state = environment
        .scene_renderer
        .lock()
        .map_err(|_| "PBR scene renderer lock was poisoned".to_owned())?;
    let pipelines_need_rebuild = scene_renderer_state
        .as_ref()
        .is_none_or(|renderer| !renderer.is_compatible_with(&scene_pass));
    if pipelines_need_rebuild {
        let replacement = VulkanSceneRenderer::new_owned_with_cache(
            environment.pipeline_layout.clone(),
            &environment.vertex_shader,
            &environment.fragment_shader,
            &scene_pass,
            &environment.pipeline_cache,
            &pipeline_config,
        )
        .map_err(|error| format!("could not create persistent PBR scene pipelines: {error}"))?;
        *scene_renderer_state = Some(replacement);
        // Checkpoint whenever a new compatibility variant is created; the four
        // VkPipeline objects themselves remain retained independently of this cache.
        if let Some(path) = environment.pipeline_cache_path.as_deref() {
            environment
                .pipeline_cache
                .save(path)
                .map_err(|error| format!("could not checkpoint PBR pipeline cache: {error}"))?;
        }
    }
    let scene_renderer = scene_renderer_state
        .as_ref()
        .ok_or_else(|| "persistent PBR scene renderer was not initialized".to_owned())?;
    let viewport = VulkanSceneViewport::from_extent(extent)
        .map_err(|error| format!("invalid PBR viewport: {error}"))?;

    let fallback_material_index = material_keys
        .iter()
        .position(|(_, index)| *index == usize::MAX)
        .ok_or_else(|| "PBR default material descriptor was not prepared".to_owned())?;
    let frame_queue = meshes
        .build_pbr_render_queue(&snapshot)
        .map_err(|error| format!("could not prepare PBR scene draw queue: {error}"))?;
    let mut frame = PbrFrameRecorder {
        queue: frame_queue,
        meshes,
        scene_renderer,
        scene_descriptor: scene_lease.as_ref(),
        viewport,
        material_refs,
        material_leases,
        fallback_material_index,
    };
    let result = window
        .render_frame_with([0.025, 0.03, 0.04, 1.0], &mut frame)
        .map_err(|error| format!("PBR scene frame failed: {error}"))?;
    // The leases and every referenced resource stay alive until render_frame_with's
    // submission fence has signaled, then this scoped frame resource graph is dropped.
    Ok(result)
}

/// Renders one ECS scene through the persistent packaged PBR pipeline into an
/// offscreen RGBA8 target and returns fence-complete CPU pixels for UI upload.
///
/// Meshes and imported assets must already be uploaded/cached on the target's
/// Vulkan device. Material texture uploads must be submitted with
/// `render_vulkan_material_texture_upload_offscreen_frame` before the first
/// scene draw. The target's render pass determines pipeline compatibility; the
/// renderer rebuilds its cached pipeline variants when that compatibility changes.
pub fn render_offscreen_frame(
    snapshot: &RenderSceneSnapshot,
    meshes: &VulkanSceneMeshes,
    environment: &PbrEnvironment,
    assets: &AssetCache<GltfImport>,
    texture_sets: &BTreeMap<(AssetUri, usize), GltfMaterialTextureSet<'static>>,
    target: &mut VulkanOffscreenTarget,
) -> Result<(usize, ViewportPixels), String> {
    let extent = target.extent();
    if extent[0] == 0 || extent[1] == 0 {
        return Err("PBR offscreen target has a zero extent".to_owned());
    }
    let device_owner = target.device_owner();
    let device = device_owner.as_ref();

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
    let mut uniform_buffers = environment
        .uniform_buffers
        .lock()
        .map_err(|_| "PBR uniform buffer lock was poisoned".to_owned())?;
    uniform_buffers
        .materials
        .retain(|key, _| material_keys.binary_search(key).is_ok());
    for key in &material_keys {
        if !uniform_buffers.materials.contains_key(key) {
            let buffer = VulkanBuffer::new_owned(
                device,
                BufferConfig {
                    size: 112,
                    usage: vk::BufferUsageFlags::UNIFORM_BUFFER,
                    memory: BufferMemoryLocation::Upload,
                },
            )
            .map_err(|error| {
                format!("could not create persistent PBR material uniform buffer: {error}")
            })?;
            uniform_buffers.materials.insert(key.clone(), buffer);
        }
    }
    let mut descriptor_sets = environment.allocate_frame_descriptor_sets(device, &material_keys)?;

    let mut material_views = Vec::with_capacity(material_keys.len());
    for key in &material_keys {
        let set = texture_sets
            .get(key)
            .ok_or_else(|| "PBR material texture set disappeared".to_owned())?;
        material_views.push(
            set.create_views()
                .map_err(|error| format!("could not create PBR material views: {error}"))?,
        );
    }
    let PbrUniformBuffers {
        scene: scene_buffer,
        materials: material_buffer_cache,
    } = &mut *uniform_buffers;
    let mut material_leases = Vec::with_capacity(material_keys.len());
    for (index, ((key, (cached_key, material_buffer)), descriptor_set)) in material_keys
        .iter()
        .zip(material_buffer_cache.iter_mut())
        .zip(descriptor_sets.materials.iter_mut())
        .enumerate()
    {
        if cached_key != key {
            return Err(
                "persistent PBR material uniform buffer ordering is inconsistent".to_owned(),
            );
        }
        let texture_set = texture_sets
            .get(key)
            .ok_or_else(|| "PBR material texture set disappeared".to_owned())?;
        let lease = write_gltf_material_descriptors_owned(
            descriptor_set,
            material_buffer,
            material_refs[index],
            material_views[index].descriptor_resources(texture_set),
        )
        .map_err(|error| format!("could not write PBR material descriptors: {error}"))?;
        material_leases.push(lease);
    }

    let scene_set = &mut descriptor_sets.scene;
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
        local_lights: [GltfPbrLocalLight::default(); crate::MAX_GLTF_PBR_LOCAL_LIGHTS],
        local_light_count: 0,
    };
    let scene_lease = write_gltf_pbr_scene_descriptor_owned(
        scene_set,
        scene_buffer,
        scene_uniform,
        GltfPbrEnvironmentResources {
            diffuse_irradiance: crate::GltfMaterialTextureResource {
                view: &irradiance_view,
                sampler: environment.irradiance.sampler(),
            },
            prefiltered_specular: crate::GltfMaterialTextureResource {
                view: &specular_view,
                sampler: environment.specular.sampler(),
            },
            directional_shadow: crate::GltfMaterialTextureResource {
                view: &shadow_view,
                sampler: &environment.shadow_sampler,
            },
            screen_space_ao: crate::GltfMaterialTextureResource {
                view: &ao_view,
                sampler: &environment.ao_sampler,
            },
        },
    )
    .map_err(|error| format!("could not write PBR scene descriptors: {error}"))?;

    let scene_pass = target.render_pass();
    let pipeline_config = gltf_pbr_window_pipeline_config();
    let mut scene_renderer_state = environment
        .scene_renderer
        .lock()
        .map_err(|_| "PBR scene renderer lock was poisoned".to_owned())?;
    let pipelines_need_rebuild = scene_renderer_state
        .as_ref()
        .is_none_or(|renderer| !renderer.is_compatible_with(scene_pass));
    if pipelines_need_rebuild {
        let replacement = VulkanSceneRenderer::new_owned_with_cache(
            environment.pipeline_layout.clone(),
            &environment.vertex_shader,
            &environment.fragment_shader,
            scene_pass,
            &environment.pipeline_cache,
            &pipeline_config,
        )
        .map_err(|error| format!("could not create persistent PBR scene pipelines: {error}"))?;
        *scene_renderer_state = Some(replacement);
        // Checkpoint whenever a new compatibility variant is created; the four
        // VkPipeline objects themselves remain retained independently of this cache.
        if let Some(path) = environment.pipeline_cache_path.as_deref() {
            environment
                .pipeline_cache
                .save(path)
                .map_err(|error| format!("could not checkpoint PBR pipeline cache: {error}"))?;
        }
    }
    let scene_renderer = scene_renderer_state
        .as_ref()
        .ok_or_else(|| "persistent PBR scene renderer was not initialized".to_owned())?;
    let viewport = VulkanSceneViewport::from_extent(extent)
        .map_err(|error| format!("invalid PBR viewport: {error}"))?;

    let fallback_material_index = material_keys
        .iter()
        .position(|(_, index)| *index == usize::MAX)
        .ok_or_else(|| "PBR default material descriptor was not prepared".to_owned())?;
    let frame_queue = meshes
        .build_pbr_render_queue(snapshot)
        .map_err(|error| format!("could not prepare PBR scene draw queue: {error}"))?;
    let mut frame = PbrFrameRecorder {
        queue: frame_queue,
        meshes,
        scene_renderer,
        scene_descriptor: scene_lease.as_ref(),
        viewport,
        material_refs,
        material_leases,
        fallback_material_index,
    };
    let result = target
        .render_with([0.025, 0.03, 0.04, 1.0], &mut frame)
        .map_err(|error| format!("PBR offscreen scene frame failed: {error}"))?;
    // render_with waits for the readback submission fence before the descriptor
    // leases and referenced resources are released.
    let (draw_count, pixels) = result;
    Ok((draw_count, pixels))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::GltfMaterialTextureCache;
    use z_ideal_assets::GltfImporter;
    use z_ideal_math::{PerspectiveCamera, Quat, Transform, Vec3};
    use z_ideal_renderer::{
        CommandPoolConfig, FenceWaitResult, ShaderCompileConfig, ShaderStage, VulkanCommandPool,
        VulkanComputePipeline, VulkanConfig, VulkanDevice, VulkanInstance, VulkanOffscreenTarget,
        VulkanPipelineLayout, VulkanQueue, VulkanShaderModule, compile_glsl,
    };

    /// Exercises the packaged PBR environment's actual owned descriptor sets and
    /// command-submission lease path. Run explicitly on a Vulkan validation runner.
    #[test]
    #[ignore = "requires a Vulkan ICD and VK_LAYER_KHRONOS_validation"]
    fn packaged_pbr_environment_reuses_owned_sets_after_submission_fence() {
        let instance = Arc::new(
            VulkanInstance::new(&VulkanConfig {
                application_name: "Z Ideal packaged PBR descriptor ownership test".to_owned(),
                enable_validation: true,
            })
            .expect("create validation-enabled Vulkan instance"),
        );
        let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
        let environment =
            PbrEnvironment::new(device.clone()).expect("create packaged PBR environment");
        // Do not persist this test's implementation-specific pipeline cache in the
        // user's normal runtime cache directory.
        let mut environment = environment;
        environment.pipeline_cache_path = None;

        let material_key = (
            AssetUri::new("test/persistent-material.glb").expect("asset URI"),
            0,
        );
        let mut frame_sets = environment
            .allocate_frame_descriptor_sets(device.as_ref(), std::slice::from_ref(&material_key))
            .expect("allocate packaged PBR material and scene descriptor sets");
        let first_scene_handle = frame_sets.scene.handle();
        let first_material_handle = frame_sets.materials[0].handle();

        let shadow_view = environment
            .shadow_image
            .create_view(ImageViewConfig {
                aspect: vk::ImageAspectFlags::DEPTH,
                ..ImageViewConfig::default()
            })
            .expect("create shadow descriptor view");
        let ao_view = environment
            .ao_image
            .create_view(ImageViewConfig::default())
            .expect("create AO descriptor view");
        let irradiance_view = environment
            .irradiance
            .create_view()
            .expect("create irradiance descriptor view");
        let specular_view = environment
            .specular
            .create_view()
            .expect("create specular descriptor view");
        let command_pool =
            VulkanCommandPool::new_owned(device.clone(), CommandPoolConfig::default())
                .expect("create command pool");
        let queue = VulkanQueue::graphics(device.as_ref());
        let compute_shader = VulkanShaderModule::new(
            device.as_ref(),
            compile_glsl(
                "#version 450\nlayout(local_size_x = 1) in;\nvoid main() {}\n",
                &ShaderCompileConfig::new(ShaderStage::Compute),
            )
            .expect("compile descriptor-use compute shader"),
        )
        .expect("create descriptor-use compute shader module");
        let compute_layout =
            VulkanPipelineLayout::new(device.as_ref(), &[environment.scene_layout.as_ref()], &[])
                .expect("create descriptor-use compute pipeline layout");
        let compute_pipeline = VulkanComputePipeline::new(&compute_layout, &compute_shader)
            .expect("create descriptor-use compute pipeline");

        for frame in 0..2 {
            let mut uniforms = environment.uniform_buffers.lock().expect("uniform buffers");
            let scene_set = &mut frame_sets.scene;
            let scene_uniform = GltfPbrSceneUniform {
                camera_position: [0.0, 0.0, 0.0],
                light_direction: [0.35, -0.8, -0.45],
                light_intensity: 3.0,
                light_color: [1.0, 0.96, 0.9],
                ambient_color: [0.0, 0.0, 0.0],
                environment_intensity: 1.0,
                environment_max_lod: (environment.specular.mip_levels() - 1) as f32,
                light_view_projection: z_ideal_math::Mat4::IDENTITY.to_cols_array_2d(),
                shadow_parameters: [0.0, 0.001, 1.0, 0.0],
                local_lights: [GltfPbrLocalLight::default(); crate::MAX_GLTF_PBR_LOCAL_LIGHTS],
                local_light_count: 0,
            };
            let lease = write_gltf_pbr_scene_descriptor_owned(
                scene_set,
                &mut uniforms.scene,
                scene_uniform,
                GltfPbrEnvironmentResources {
                    diffuse_irradiance: crate::GltfMaterialTextureResource {
                        view: &irradiance_view,
                        sampler: environment.irradiance.sampler(),
                    },
                    prefiltered_specular: crate::GltfMaterialTextureResource {
                        view: &specular_view,
                        sampler: environment.specular.sampler(),
                    },
                    directional_shadow: crate::GltfMaterialTextureResource {
                        view: &shadow_view,
                        sampler: &environment.shadow_sampler,
                    },
                    screen_space_ao: crate::GltfMaterialTextureResource {
                        view: &ao_view,
                        sampler: &environment.ao_sampler,
                    },
                },
            )
            .expect("rewrite retained PBR scene descriptor set");
            let mut command_buffer = command_pool
                .allocate_primary()
                .expect("allocate descriptor-use command buffer");
            let mut recording = command_buffer
                .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
                .expect("begin descriptor-use command buffer");
            recording
                .bind_compute_pipeline(&compute_pipeline)
                .expect("bind descriptor-use compute pipeline");
            recording
                .bind_descriptor_sets(
                    vk::PipelineBindPoint::COMPUTE,
                    &compute_layout,
                    0,
                    &[lease.as_ref()],
                    &[],
                )
                .expect("bind persistent PBR scene descriptor set");
            recording
                .dispatch(1, 1, 1)
                .expect("dispatch descriptor-use compute shader");
            let executable = recording
                .end()
                .expect("finish descriptor-use command buffer");
            let mut submission = queue
                .submit(executable, &[], &[], &[])
                .expect("submit PBR descriptor-set use");
            assert_eq!(
                submission
                    .wait(u64::MAX)
                    .expect("wait for PBR descriptor fence"),
                FenceWaitResult::Signaled,
                "PBR descriptor submission {frame} did not complete"
            );
            drop(submission);
            drop(lease);
            drop(uniforms);
        }

        assert_eq!(frame_sets.scene.handle(), first_scene_handle);
        assert_eq!(frame_sets.materials[0].handle(), first_material_handle);
        drop(frame_sets);

        let old_pool_handle = environment
            .descriptor_pool
            .lock()
            .expect("descriptor pool")
            .as_ref()
            .expect("initialized descriptor pool")
            .0
            .handle();
        let next_frame_sets = environment
            .allocate_frame_descriptor_sets(device.as_ref(), std::slice::from_ref(&material_key))
            .expect("reset and reuse the pool after frame-owned sets are dropped");
        let reset_pool_handle = environment
            .descriptor_pool
            .lock()
            .expect("descriptor pool")
            .as_ref()
            .expect("reused descriptor pool")
            .0
            .handle();
        assert_eq!(
            reset_pool_handle, old_pool_handle,
            "same-capacity frame should reuse the pool"
        );
        drop(next_frame_sets);

        let growth_keys = [
            (AssetUri::new("test/growth-a.glb").expect("asset URI"), 0),
            (AssetUri::new("test/growth-b.glb").expect("asset URI"), 1),
        ];
        let grown_sets = environment
            .allocate_frame_descriptor_sets(device.as_ref(), &growth_keys)
            .expect("grow descriptor pool after completed submissions");
        let new_pool_handle = environment
            .descriptor_pool
            .lock()
            .expect("descriptor pool")
            .as_ref()
            .expect("grown descriptor pool")
            .0
            .handle();
        assert_ne!(
            new_pool_handle, old_pool_handle,
            "pool growth must replace the pool"
        );
        assert_eq!(grown_sets.materials.len(), 2);
        drop(grown_sets);

        drop(shadow_view);
        drop(ao_view);
        drop(irradiance_view);
        drop(specular_view);
        drop(environment);
        drop(compute_pipeline);
        drop(compute_layout);
        drop(compute_shader);
        drop(command_pool);
        drop(device);
        let validation_errors: Vec<_> = instance
            .validation_messages()
            .expect("read Vulkan validation messages")
            .into_iter()
            .filter(|message| {
                message
                    .severity
                    .contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
            })
            .collect();
        assert!(
            validation_errors.is_empty(),
            "Vulkan validation errors: {validation_errors:#?}"
        );
    }

    /// Exercises the packaged PBR renderer through the exact offscreen/readback
    /// API consumed by the editor's eframe OpenGL presentation path.
    #[test]
    #[ignore = "requires a Vulkan ICD and VK_LAYER_KHRONOS_validation"]
    fn packaged_pbr_scene_renders_through_offscreen_viewport_bridge() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("tests/fixtures/sample_scene.gltf");
        let imported = GltfImporter::import(&fixture).expect("import sample glTF scene");
        let source_uri = AssetUri::new("fixtures/sample_scene.gltf").expect("asset URI");

        let mut world = World::new();
        crate::instantiate_default_gltf_scene(&mut world, &imported, source_uri.clone())
            .expect("instantiate imported scene");
        world
            .register_component::<PerspectiveCamera>()
            .expect("register perspective camera");
        let camera = world.spawn().expect("spawn viewport camera");
        world
            .insert(
                camera,
                PerspectiveCamera::new(1.0, 1.0, 0.1, 100.0).expect("camera projection"),
            )
            .expect("attach camera projection");
        world
            .insert(
                camera,
                Transform::new(Vec3::new(0.0, 0.0, 5.0), Quat::IDENTITY, Vec3::ONE)
                    .expect("camera transform"),
            )
            .expect("attach camera transform");
        let snapshot = crate::extract_render_scene(&world, camera).expect("extract scene");
        assert_eq!(snapshot.meshes.len(), 1);

        let mut assets = AssetCache::new();
        assets
            .insert(
                AssetId::from_uri(AssetKind::Mesh, &source_uri),
                imported.clone(),
            )
            .expect("cache imported mesh");
        let instance = Arc::new(
            VulkanInstance::new(&VulkanConfig {
                application_name: "Z Ideal editor PBR viewport bridge regression".to_owned(),
                enable_validation: true,
            })
            .expect("create validation-enabled Vulkan instance"),
        );
        let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
        let mut texture_cache = GltfMaterialTextureCache::default();
        let mut texture_sets = BTreeMap::new();
        for (index, material) in imported.materials.iter().enumerate() {
            let textures = texture_cache
                .material_set(&device, &source_uri, &imported, material)
                .expect("create imported material textures");
            texture_sets.insert((source_uri.clone(), index), textures);
        }
        let fallback_material = ImportedMaterial {
            name: Some("editor-default".to_owned()),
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
        let fallback = texture_cache
            .material_set(&device, &source_uri, &imported, &fallback_material)
            .expect("create default material textures");
        texture_sets.insert((source_uri.clone(), usize::MAX), fallback);

        let meshes = VulkanSceneMeshes::upload(&device, &assets, &snapshot)
            .expect("upload scene mesh resources");
        let mut environment =
            PbrEnvironment::new(device.clone()).expect("create persistent PBR environment");
        environment.pipeline_cache_path = None;
        let mut target =
            VulkanOffscreenTarget::new(&device, 48, 48).expect("create offscreen viewport");
        crate::render_vulkan_material_texture_upload_offscreen_frame(&mut target, &texture_cache)
            .expect("upload material textures before PBR rendering");
        let (draws, pixels) = render_offscreen_frame(
            &snapshot,
            &meshes,
            &environment,
            &assets,
            &texture_sets,
            &mut target,
        )
        .expect("render imported scene with packaged PBR renderer");
        assert_eq!(draws, 1);
        assert_eq!([pixels.width, pixels.height], [48, 48]);
        let (rgba_pixels, remainder) = pixels.rgba8.as_chunks::<4>();
        assert!(remainder.is_empty());
        assert!(rgba_pixels.iter().any(|pixel| pixel[..3] != [6, 8, 10]));

        drop(target);
        drop(environment);
        drop(meshes);
        drop(texture_sets);
        drop(texture_cache);
        drop(assets);
        drop(device);
        let errors: Vec<_> = instance
            .validation_messages()
            .expect("read Vulkan validation messages")
            .into_iter()
            .filter(|message| {
                message
                    .severity
                    .contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
            })
            .collect();
        assert!(errors.is_empty(), "Vulkan validation errors: {errors:#?}");
    }
}
