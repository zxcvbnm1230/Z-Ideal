//! ECS-to-Vulkan swapchain scene-frame orchestration.
use ash::vk;
use thiserror::Error;
use z_ideal_assets::ImportedMaterial;
use z_ideal_renderer::{
    CommandBufferRecording, DescriptorSetLeaseRef, GraphicsPipelineConfig, ViewportPixels,
    VulkanError, VulkanFramebuffer, VulkanOffscreenSceneRecorder, VulkanOffscreenTarget,
    VulkanPipelineLayout, VulkanSwapchainFramebuffer, VulkanWindowRenderer, WindowFrameRecorder,
    WindowFrameResult,
};
use z_ideal_scene::{Entity, World};

use crate::{
    GltfMaterialError, GltfMaterialTextureCache, PbrSceneRenderQueue, RenderSceneExtractionError,
    RenderSceneSnapshot, VulkanSceneMeshes, VulkanSceneMeshesError, VulkanSceneRenderer,
    VulkanSceneRendererError, VulkanSceneViewport, extract_render_scene,
};

/// Errors while extracting and submitting one ECS scene frame.
#[derive(Debug, Error)]
pub enum VulkanSceneFrameError {
    /// Camera or mesh state could not be extracted from the selected world.
    #[error(transparent)]
    Extraction(#[from] RenderSceneExtractionError),
    /// Persistent mesh assets could not be synchronized or recorded.
    #[error(transparent)]
    Meshes(#[from] VulkanSceneMeshesError),
    /// PBR pipeline or draw recording failed.
    #[error(transparent)]
    Renderer(#[from] VulkanSceneRendererError),
    /// Swapchain acquisition, render-pass recording, or presentation failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Returns a pipeline configuration compatible with the runtime glTF PBR shaders
/// and the persistent `MeshGpu` vertex/push-constant contract.
#[must_use]
pub fn gltf_pbr_window_pipeline_config() -> GraphicsPipelineConfig {
    GraphicsPipelineConfig {
        vertex_bindings: vec![z_ideal_renderer::MeshGpu::vertex_binding()],
        vertex_attributes: z_ideal_renderer::MeshGpu::vertex_attributes().to_vec(),
        depth_test_enable: true,
        depth_write_enable: true,
        depth_compare_op: vk::CompareOp::LESS,
        front_face: vk::FrontFace::CLOCKWISE,
        cull_mode: vk::CullModeFlags::BACK,
        ..GraphicsPipelineConfig::default()
    }
}

/// Prepared scene state for one actual Vulkan window-frame submission.
///
/// The frontend extracts the selected camera and builds an owned CPU draw queue
/// before backend command recording. GPU meshes, pipeline objects, scene descriptors,
/// and the material callback remain borrowed so their application-owned lifetimes are
/// visible and checked.
pub struct VulkanSceneFrame<'assets, 'pipeline, 'layouts, 'device, F> {
    camera_entity: Entity,
    mesh_instance_count: usize,
    queue: PbrSceneRenderQueue,
    meshes: &'assets VulkanSceneMeshes,
    scene_renderer: &'assets VulkanSceneRenderer<'pipeline, 'layouts, 'device>,
    scene_descriptor: DescriptorSetLeaseRef<'assets>,
    viewport: VulkanSceneViewport,
    bind_material: F,
}

impl<'assets, 'pipeline, 'layouts, 'device, F>
    VulkanSceneFrame<'assets, 'pipeline, 'layouts, 'device, F>
where
    F: for<'recording, 'pool, 'recording_device> FnMut(
        Option<&'recording ImportedMaterial>,
        &mut CommandBufferRecording<'recording, 'pool, 'recording_device>,
        &'recording VulkanPipelineLayout,
    ) -> Result<(), VulkanError>,
{
    /// Extracts the selected camera and prepares an owned CPU PBR draw queue.
    pub fn new(
        world: &World,
        camera_entity: Entity,
        meshes: &'assets VulkanSceneMeshes,
        scene_renderer: &'assets VulkanSceneRenderer<'pipeline, 'layouts, 'device>,
        scene_descriptor: DescriptorSetLeaseRef<'assets>,
        viewport: VulkanSceneViewport,
        bind_material: F,
    ) -> Result<Self, VulkanSceneFrameError> {
        let snapshot = extract_render_scene(world, camera_entity)?;
        Self::from_snapshot(
            snapshot,
            meshes,
            scene_renderer,
            scene_descriptor,
            viewport,
            bind_material,
        )
    }

    /// Prepares a PBR frame from an already extracted renderer-neutral scene snapshot.
    ///
    /// This is useful for editor frontends that cache their own immutable scene
    /// extraction between authoring changes and render frames.
    pub fn from_snapshot(
        snapshot: RenderSceneSnapshot,
        meshes: &'assets VulkanSceneMeshes,
        scene_renderer: &'assets VulkanSceneRenderer<'pipeline, 'layouts, 'device>,
        scene_descriptor: DescriptorSetLeaseRef<'assets>,
        viewport: VulkanSceneViewport,
        bind_material: F,
    ) -> Result<Self, VulkanSceneFrameError> {
        viewport.validate()?;
        let queue = meshes.build_pbr_render_queue(&snapshot)?;
        Ok(Self {
            camera_entity: snapshot.camera_entity,
            mesh_instance_count: snapshot.meshes.len(),
            queue,
            meshes,
            scene_renderer,
            scene_descriptor,
            viewport,
            bind_material,
        })
    }

    /// Returns the camera entity captured by this frame snapshot.
    #[must_use]
    pub const fn camera_entity(&self) -> Entity {
        self.camera_entity
    }

    /// Returns the number of ECS mesh instances captured by this frame snapshot.
    #[must_use]
    pub fn mesh_instance_count(&self) -> usize {
        self.mesh_instance_count
    }

    /// Records this prepared PBR scene into an already active compatible render pass.
    ///
    /// The caller owns render-pass boundaries and final submission. Mesh upload
    /// visibility barriers are recorded before the draws. The supplied frame
    /// descriptor and material callback remain borrowed for the recording lifetime.
    pub fn record_draws<'recording, 'pool, 'recording_device>(
        &'recording mut self,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'recording_device>,
    ) -> Result<usize, VulkanSceneFrameError>
    where
        'assets: 'recording,
        'pipeline: 'recording,
        'layouts: 'recording,
        'device: 'recording_device,
        'recording_device: 'recording,
    {
        Ok(self.scene_renderer.record(
            self.meshes,
            &self.queue,
            recording,
            self.scene_descriptor,
            self.viewport,
            |material, recording, layout| (self.bind_material)(material, recording, layout),
        )?)
    }
}

impl<'assets, 'pipeline, 'layouts, 'device, F> VulkanOffscreenSceneRecorder<'assets, 'device>
    for VulkanSceneFrame<'assets, 'pipeline, 'layouts, 'device, F>
where
    F: for<'recording, 'pool, 'recording_device> FnMut(
        Option<&'recording ImportedMaterial>,
        &mut CommandBufferRecording<'recording, 'pool, 'recording_device>,
        &'recording VulkanPipelineLayout,
    ) -> Result<(), VulkanError>,
{
    type Output = usize;
    type Error = VulkanSceneFrameError;

    fn record<'recording, 'pool, 'recording_device>(
        &'recording mut self,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'recording_device>,
        framebuffer: &'recording VulkanFramebuffer<'_, '_, '_, 'recording_device>,
        clear_values: &[vk::ClearValue],
    ) -> Result<usize, VulkanSceneFrameError>
    where
        'assets: 'recording,
        'device: 'recording_device,
        'recording_device: 'recording,
        'pipeline: 'recording,
        'layouts: 'recording,
    {
        self.meshes.record_upload_barriers(recording)?;
        recording.begin_render_pass(framebuffer.render_pass(), framebuffer, clear_values)?;
        let draw_count = self.record_draws(recording)?;
        recording.end_render_pass()?;
        Ok(draw_count)
    }
}

impl<'assets, 'pipeline, 'layouts, 'device, F> WindowFrameRecorder<'device>
    for VulkanSceneFrame<'assets, 'pipeline, 'layouts, 'device, F>
where
    F: for<'recording, 'pool, 'recording_device> FnMut(
        Option<&'recording ImportedMaterial>,
        &mut CommandBufferRecording<'recording, 'pool, 'recording_device>,
        &'recording VulkanPipelineLayout,
    ) -> Result<(), VulkanError>,
{
    type Error = VulkanSceneFrameError;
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
        self.meshes.record_upload_barriers(recording)?;
        recording.begin_swapchain_render_pass(
            framebuffer.render_pass(),
            framebuffer,
            clear_values,
        )?;
        let draw_count = self.record_draws(recording)?;
        recording.end_render_pass()?;
        Ok(draw_count)
    }
}

/// Records and submits all pending material texture uploads before rendering begins.
///
/// The texture cache is borrowed through submission completion. Uploads are recorded
/// outside the swapchain render pass, then the acquired image is cleared and presented.
/// The returned boolean is true only when the upload command buffer was submitted.
pub fn render_vulkan_material_texture_upload_frame(
    window: &mut VulkanWindowRenderer,
    cache: &GltfMaterialTextureCache,
) -> Result<(WindowFrameResult, bool), GltfMaterialError> {
    struct UploadRecorder<'cache> {
        cache: &'cache GltfMaterialTextureCache,
    }

    impl<'device, 'cache> WindowFrameRecorder<'device> for UploadRecorder<'cache> {
        type Error = GltfMaterialError;
        type Output = ();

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
            self.cache.record_uploads(recording)?;
            recording.begin_swapchain_render_pass(
                framebuffer.render_pass(),
                framebuffer,
                clear_values,
            )?;
            recording.end_render_pass()?;
            Ok(())
        }
    }

    let mut recorder = UploadRecorder { cache };
    let (result, output) = window.render_frame_with([0.035, 0.055, 0.085, 1.0], &mut recorder)?;
    Ok((result, output.is_some()))
}

/// Records and submits pending material texture uploads for an offscreen viewport.
pub fn render_vulkan_material_texture_upload_offscreen_frame(
    target: &mut VulkanOffscreenTarget,
    cache: &GltfMaterialTextureCache,
) -> Result<ViewportPixels, GltfMaterialError> {
    struct UploadRecorder<'cache> {
        cache: &'cache GltfMaterialTextureCache,
    }

    impl<'resources> VulkanOffscreenSceneRecorder<'resources, 'static> for UploadRecorder<'resources> {
        type Output = ();
        type Error = GltfMaterialError;

        fn record<'recording, 'pool, 'recording_device>(
            &'recording mut self,
            recording: &mut CommandBufferRecording<'recording, 'pool, 'recording_device>,
            framebuffer: &'recording VulkanFramebuffer<'_, '_, '_, 'recording_device>,
            clear_values: &[vk::ClearValue],
        ) -> Result<(), Self::Error>
        where
            'resources: 'recording,
            'recording_device: 'recording,
        {
            self.cache.record_uploads(recording)?;
            recording.begin_render_pass(framebuffer.render_pass(), framebuffer, clear_values)?;
            recording.end_render_pass()?;
            Ok(())
        }
    }

    let mut recorder = UploadRecorder { cache };
    let (_, pixels) = target.render_with([0.035, 0.055, 0.085, 1.0], &mut recorder)?;
    Ok(pixels)
}

/// Renders a prepared ECS/PBR scene into a CPU-presentable Vulkan offscreen target.
///
/// The target owns its RGBA8/depth attachments and readback buffer. The returned
/// pixels are ready for upload to a non-Vulkan UI texture (for example eframe's
/// OpenGL renderer); no Vulkan surface or swapchain is created for that UI window.
/// The synchronous fence wait keeps all scene, descriptor, and mesh resources
/// alive until their GPU use has completed.
pub fn render_vulkan_scene_offscreen_frame<'assets, 'pipeline, 'layouts, F>(
    target: &mut VulkanOffscreenTarget,
    mut frame: VulkanSceneFrame<'assets, 'pipeline, 'layouts, 'static, F>,
    clear_color: [f32; 4],
) -> Result<(usize, ViewportPixels), VulkanSceneFrameError>
where
    F: for<'recording, 'pool, 'recording_device> FnMut(
        Option<&'recording ImportedMaterial>,
        &mut CommandBufferRecording<'recording, 'pool, 'recording_device>,
        &'recording VulkanPipelineLayout,
    ) -> Result<(), VulkanError>,
{
    target.render_with(clear_color, &mut frame)
}

/// Submits a prepared ECS/PBR scene through the acquired swapchain frame.
///
/// `frame` owns the selected-camera CPU draw queue and borrows persistent uploaded meshes,
/// the four-variant PBR renderer, a live set-1 scene descriptor lease, and the
/// per-primitive set-0 material binder. The renderer records upload-visibility
/// barriers before its color+depth pass, submits indexed PBR draws, waits for
/// completion, and presents. A missing/invalid camera or unresolved GPU mesh is
/// reported before successful frame submission. The draw count is `None` when the
/// frame was suspended, skipped, or used to recreate the swapchain.
pub fn render_vulkan_scene_frame<'device, 'assets, 'pipeline, 'layouts, F>(
    window: &'device mut VulkanWindowRenderer,
    mut frame: VulkanSceneFrame<'assets, 'pipeline, 'layouts, 'device, F>,
) -> Result<(WindowFrameResult, Option<usize>), VulkanSceneFrameError>
where
    F: for<'recording, 'pool, 'recording_device> FnMut(
        Option<&'recording ImportedMaterial>,
        &mut CommandBufferRecording<'recording, 'pool, 'recording_device>,
        &'recording VulkanPipelineLayout,
    ) -> Result<(), VulkanError>,
{
    window.render_frame_with([0.025, 0.03, 0.04, 1.0], &mut frame)
}

#[cfg(test)]
mod tests {
    use super::gltf_pbr_window_pipeline_config;
    use ash::vk;
    use z_ideal_renderer::MeshGpu;

    #[test]
    fn pbr_window_pipeline_config_matches_persistent_mesh_and_depth_contracts() {
        let config = gltf_pbr_window_pipeline_config();
        let binding = MeshGpu::vertex_binding();
        assert_eq!(config.vertex_bindings.len(), 1);
        assert_eq!(config.vertex_bindings[0].binding, binding.binding);
        assert_eq!(config.vertex_bindings[0].stride, binding.stride);
        assert_eq!(config.vertex_bindings[0].input_rate, binding.input_rate);
        let expected_attributes = MeshGpu::vertex_attributes();
        assert_eq!(config.vertex_attributes.len(), expected_attributes.len());
        for (actual, expected) in config.vertex_attributes.iter().zip(expected_attributes) {
            assert_eq!(actual.location, expected.location);
            assert_eq!(actual.binding, expected.binding);
            assert_eq!(actual.format, expected.format);
            assert_eq!(actual.offset, expected.offset);
        }
        assert!(config.depth_test_enable);
        assert!(config.depth_write_enable);
        assert_eq!(config.depth_compare_op, vk::CompareOp::LESS);
        assert_eq!(config.front_face, vk::FrontFace::CLOCKWISE);
        assert_eq!(config.cull_mode, vk::CullModeFlags::BACK);
    }
}
