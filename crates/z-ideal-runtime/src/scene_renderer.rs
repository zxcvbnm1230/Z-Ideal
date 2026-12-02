//! Runtime-owned orchestration for drawing a scene with the standard glTF PBR pipeline.
use ash::vk;
use thiserror::Error;
use z_ideal_assets::ImportedMaterial;
use z_ideal_renderer::{
    CommandBufferRecording, DescriptorSetLeaseRef, GraphicsPipelineConfig, VulkanError,
    VulkanGraphicsPipeline, VulkanPipelineLayout, VulkanRenderPass, VulkanShaderModule,
};

use crate::gltf_material::apply_gltf_material_pipeline_variant;
use crate::{GltfMaterialError, PbrSceneRenderQueue, VulkanSceneMeshes};

/// Failures while creating or recording the runtime PBR scene renderer.
#[derive(Debug, Error)]
pub enum VulkanSceneRendererError {
    /// The selected render-pass subpass has no color attachment.
    #[error("PBR scene renderer requires a render-pass subpass with a color attachment")]
    MissingColorAttachment,
    /// Dynamic viewport or scissor dimensions are invalid.
    #[error(
        "PBR scene viewport must be finite, positive-sized, and have a valid depth range; scissor extent must be nonzero"
    )]
    InvalidViewport,
    /// Material pipeline-state configuration failed.
    #[error(transparent)]
    Material(#[from] GltfMaterialError),
    /// Pipeline creation, binding, or command recording failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
    /// Scene mesh lookup or indexed draw recording failed.
    #[error(transparent)]
    SceneMeshes(#[from] crate::VulkanSceneMeshesError),
}

/// Dynamic viewport and scissor state for one scene-rendering pass.
#[derive(Debug, Clone, Copy)]
pub struct VulkanSceneViewport {
    /// Dynamic Vulkan viewport.
    pub viewport: vk::Viewport,
    /// Dynamic Vulkan scissor rectangle.
    pub scissor: vk::Rect2D,
}

impl VulkanSceneViewport {
    /// Creates a full-target viewport and scissor for a non-zero framebuffer extent.
    ///
    /// The extent is shared by the dynamic viewport and scissor so callers cannot
    /// accidentally render with mismatched target dimensions. A zero-sized target
    /// is suspended and must not be used to construct a scene frame.
    pub fn from_extent(extent: [u32; 2]) -> Result<Self, VulkanSceneRendererError> {
        if extent[0] == 0 || extent[1] == 0 {
            return Err(VulkanSceneRendererError::InvalidViewport);
        }
        let viewport = Self {
            viewport: vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: extent[0] as f32,
                height: extent[1] as f32,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: extent[0],
                    height: extent[1],
                },
            },
        };
        viewport.validate()?;
        Ok(viewport)
    }

    /// Validates values before they are emitted into a command buffer.
    pub fn validate(self) -> Result<(), VulkanSceneRendererError> {
        let viewport = self.viewport;
        let finite = [
            viewport.x,
            viewport.y,
            viewport.width,
            viewport.height,
            viewport.min_depth,
            viewport.max_depth,
        ]
        .into_iter()
        .all(f32::is_finite);
        if !finite
            || viewport.width <= 0.0
            || viewport.height <= 0.0
            || viewport.min_depth < 0.0
            || viewport.max_depth > 1.0
            || viewport.min_depth > viewport.max_depth
            || self.scissor.extent.width == 0
            || self.scissor.extent.height == 0
        {
            return Err(VulkanSceneRendererError::InvalidViewport);
        }
        Ok(())
    }
}

/// Reusable runtime PBR renderer with opaque/masked/blended and sidedness variants.
///
/// The renderer owns four fixed-function pipeline variants. `new` borrows the
/// caller's pipeline layout, while `new_owned_with_cache` retains shared ownership
/// for persistent application renderers. Shader modules and the creation render pass
/// are needed only during construction; each pipeline retains its render-pass
/// compatibility signature so it can be reused with a distinct compatible pass.
/// Render-target allocation, descriptor resources, and frame synchronization remain
/// explicit.
enum ScenePipelineLayout<'pipeline> {
    Borrowed(&'pipeline VulkanPipelineLayout),
    Owned(std::sync::Arc<VulkanPipelineLayout>),
}

pub struct VulkanSceneRenderer<'pipeline, 'layouts, 'device> {
    layout: ScenePipelineLayout<'pipeline>,
    pipelines: Vec<VulkanGraphicsPipeline<'pipeline, 'layouts, 'device>>,
}

impl<'pipeline, 'layouts, 'device> VulkanSceneRenderer<'pipeline, 'layouts, 'device> {
    /// Creates opaque/masked and blended variants for single- and double-sided materials.
    pub fn new(
        layout: &'pipeline VulkanPipelineLayout,
        vertex_shader: &VulkanShaderModule<'device>,
        fragment_shader: &VulkanShaderModule<'device>,
        render_pass: &VulkanRenderPass,
        base_config: &GraphicsPipelineConfig,
    ) -> Result<Self, VulkanSceneRendererError> {
        Self::create(
            layout,
            vertex_shader,
            fragment_shader,
            render_pass,
            None,
            base_config,
        )
    }

    /// Creates material variants using a persistent device-owned pipeline cache.
    pub fn new_with_cache(
        layout: &'pipeline VulkanPipelineLayout,
        vertex_shader: &VulkanShaderModule<'device>,
        fragment_shader: &VulkanShaderModule<'device>,
        render_pass: &VulkanRenderPass,
        cache: &'_ z_ideal_renderer::VulkanPipelineCache,
        base_config: &GraphicsPipelineConfig,
    ) -> Result<Self, VulkanSceneRendererError> {
        Self::create(
            layout,
            vertex_shader,
            fragment_shader,
            render_pass,
            Some(cache),
            base_config,
        )
    }

    fn create(
        layout: &'pipeline VulkanPipelineLayout,
        vertex_shader: &VulkanShaderModule<'device>,
        fragment_shader: &VulkanShaderModule<'device>,
        render_pass: &VulkanRenderPass,
        cache: Option<&z_ideal_renderer::VulkanPipelineCache>,
        base_config: &GraphicsPipelineConfig,
    ) -> Result<Self, VulkanSceneRendererError> {
        let color_attachment_count = render_pass
            .color_attachment_count(base_config.subpass)
            .ok_or(VulkanSceneRendererError::MissingColorAttachment)?;
        let color_attachment_count = usize::try_from(color_attachment_count)
            .map_err(|_| VulkanSceneRendererError::MissingColorAttachment)?;
        if color_attachment_count == 0 {
            return Err(VulkanSceneRendererError::MissingColorAttachment);
        }

        let mut pipelines = Vec::with_capacity(4);
        for (alpha_blend, double_sided) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let mut config = base_config.clone();
            apply_gltf_material_pipeline_variant(
                &mut config,
                alpha_blend,
                double_sided,
                color_attachment_count,
            )?;
            let pipeline = if let Some(cache) = cache {
                VulkanGraphicsPipeline::new_with_cache(
                    layout,
                    vertex_shader,
                    fragment_shader,
                    render_pass,
                    cache,
                    &config,
                )?
            } else {
                VulkanGraphicsPipeline::new(
                    layout,
                    vertex_shader,
                    fragment_shader,
                    render_pass,
                    &config,
                )?
            };
            pipelines.push(pipeline);
        }
        Ok(Self {
            layout: ScenePipelineLayout::Borrowed(layout),
            pipelines,
        })
    }

    /// Reports whether all retained material pipelines match a replacement render pass.
    ///
    /// This allows swapchain recreation to reuse pipelines when attachment formats and
    /// subpass compatibility are unchanged, and rebuild them when the surface format changes.
    #[must_use]
    pub fn is_compatible_with(&self, render_pass: &VulkanRenderPass) -> bool {
        self.pipelines
            .iter()
            .all(|pipeline| pipeline.is_compatible_with(render_pass))
    }

    fn layout(&self) -> &VulkanPipelineLayout {
        match &self.layout {
            ScenePipelineLayout::Borrowed(layout) => layout,
            ScenePipelineLayout::Owned(layout) => layout.as_ref(),
        }
    }

    fn pipeline_index(material: Option<&ImportedMaterial>) -> usize {
        let alpha_blend = material.is_some_and(|material| {
            material.alpha_mode == z_ideal_assets::MaterialAlphaMode::Blend
        });
        let double_sided = material.is_some_and(|material| material.double_sided);
        match (alpha_blend, double_sided) {
            (false, false) => 0,
            (false, true) => 1,
            (true, false) => 2,
            (true, true) => 3,
        }
    }

    fn pipeline_for(
        &self,
        material: Option<&ImportedMaterial>,
    ) -> &VulkanGraphicsPipeline<'pipeline, 'layouts, 'device> {
        &self.pipelines[Self::pipeline_index(material)]
    }

    /// Records a prepared queue's indexed draws, selecting the matching material-pass pipeline.
    ///
    /// Call inside the compatible render pass after recording mesh upload barriers.
    /// The scene descriptor lease must match pipeline set 1; the material callback
    /// binds set 0 for every primitive (including an explicit default material for
    /// primitives without an imported material). Viewport/scissor
    /// are rebound only after pipeline switches. If a callback or draw fails, discard
    /// the command buffer rather than submitting a partially recorded frame.
    pub fn record<'recording, 'pool, 'recording_device, F>(
        &'recording self,
        meshes: &'recording VulkanSceneMeshes,
        queue: &PbrSceneRenderQueue,
        recording: &mut CommandBufferRecording<'recording, 'pool, 'recording_device>,
        scene_descriptor: DescriptorSetLeaseRef<'recording>,
        viewport: VulkanSceneViewport,
        mut bind_material: F,
    ) -> Result<usize, VulkanSceneRendererError>
    where
        F: FnMut(
            Option<&'recording ImportedMaterial>,
            &mut CommandBufferRecording<'recording, 'pool, 'recording_device>,
            &'recording VulkanPipelineLayout,
        ) -> Result<(), VulkanError>,
    {
        viewport.validate()?;
        let mut active_pipeline = None;
        let mut scene_descriptor_bound = false;
        Ok(meshes.record_pbr_draw_queue(
            queue,
            recording,
            self.layout(),
            |material, recording, layout| {
                let pipeline_index = Self::pipeline_index(material);
                if active_pipeline != Some(pipeline_index) {
                    recording.bind_graphics_pipeline(self.pipeline_for(material))?;
                    recording.set_viewport(viewport.viewport)?;
                    recording.set_scissor(viewport.scissor)?;
                    active_pipeline = Some(pipeline_index);
                }
                if !scene_descriptor_bound {
                    recording.bind_descriptor_sets(
                        vk::PipelineBindPoint::GRAPHICS,
                        layout,
                        1,
                        &[scene_descriptor],
                        &[],
                    )?;
                    scene_descriptor_bound = true;
                }
                bind_material(material, recording, layout)
            },
        )?)
    }
}

impl VulkanSceneRenderer<'static, 'static, 'static> {
    /// Creates and retains all four material pipelines with shared pipeline-layout ownership.
    pub fn new_owned_with_cache(
        layout: std::sync::Arc<VulkanPipelineLayout>,
        vertex_shader: &VulkanShaderModule<'static>,
        fragment_shader: &VulkanShaderModule<'static>,
        render_pass: &VulkanRenderPass,
        cache: &z_ideal_renderer::VulkanPipelineCache,
        base_config: &GraphicsPipelineConfig,
    ) -> Result<Self, VulkanSceneRendererError> {
        let color_attachment_count = render_pass
            .color_attachment_count(base_config.subpass)
            .ok_or(VulkanSceneRendererError::MissingColorAttachment)?;
        let color_attachment_count = usize::try_from(color_attachment_count)
            .map_err(|_| VulkanSceneRendererError::MissingColorAttachment)?;
        if color_attachment_count == 0 {
            return Err(VulkanSceneRendererError::MissingColorAttachment);
        }
        let mut pipelines = Vec::with_capacity(4);
        for (alpha_blend, double_sided) in
            [(false, false), (false, true), (true, false), (true, true)]
        {
            let mut config = base_config.clone();
            apply_gltf_material_pipeline_variant(
                &mut config,
                alpha_blend,
                double_sided,
                color_attachment_count,
            )?;
            pipelines.push(VulkanGraphicsPipeline::new_owned_with_cache(
                layout.clone(),
                vertex_shader,
                fragment_shader,
                render_pass,
                cache,
                &config,
            )?);
        }
        Ok(Self {
            layout: ScenePipelineLayout::Owned(layout),
            pipelines,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::{VulkanSceneRendererError, VulkanSceneViewport};
    use ash::vk;

    fn viewport() -> VulkanSceneViewport {
        VulkanSceneViewport {
            viewport: vk::Viewport {
                x: 0.0,
                y: 0.0,
                width: 640.0,
                height: 480.0,
                min_depth: 0.0,
                max_depth: 1.0,
            },
            scissor: vk::Rect2D {
                offset: vk::Offset2D { x: 0, y: 0 },
                extent: vk::Extent2D {
                    width: 640,
                    height: 480,
                },
            },
        }
    }

    #[test]
    fn scene_viewport_accepts_finite_positive_extent_and_valid_depth_range() {
        assert!(viewport().validate().is_ok());
    }

    #[test]
    fn scene_viewport_from_extent_matches_viewport_and_scissor_dimensions() {
        let value = VulkanSceneViewport::from_extent([1280, 720]).expect("valid target extent");
        assert_eq!(value.viewport.x, 0.0);
        assert_eq!(value.viewport.y, 0.0);
        assert_eq!(value.viewport.width, 1280.0);
        assert_eq!(value.viewport.height, 720.0);
        assert_eq!(value.viewport.min_depth, 0.0);
        assert_eq!(value.viewport.max_depth, 1.0);
        assert_eq!(value.scissor.offset, vk::Offset2D { x: 0, y: 0 });
        assert_eq!(
            value.scissor.extent,
            vk::Extent2D {
                width: 1280,
                height: 720
            }
        );
        assert!(value.validate().is_ok());
    }

    #[test]
    fn scene_viewport_from_extent_rejects_suspended_targets() {
        assert!(matches!(
            VulkanSceneViewport::from_extent([0, 720]),
            Err(VulkanSceneRendererError::InvalidViewport)
        ));
        assert!(matches!(
            VulkanSceneViewport::from_extent([1280, 0]),
            Err(VulkanSceneRendererError::InvalidViewport)
        ));
    }

    #[test]
    fn scene_viewport_rejects_non_finite_coordinates() {
        let mut value = viewport();
        value.viewport.x = f32::NAN;
        assert!(matches!(
            value.validate(),
            Err(VulkanSceneRendererError::InvalidViewport)
        ));
    }

    #[test]
    fn scene_viewport_rejects_non_positive_dimensions() {
        let mut value = viewport();
        value.viewport.width = 0.0;
        assert!(matches!(
            value.validate(),
            Err(VulkanSceneRendererError::InvalidViewport)
        ));

        let mut value = viewport();
        value.scissor.extent.height = 0;
        assert!(matches!(
            value.validate(),
            Err(VulkanSceneRendererError::InvalidViewport)
        ));
    }

    #[test]
    fn scene_viewport_rejects_invalid_depth_ranges() {
        let mut value = viewport();
        value.viewport.min_depth = -0.1;
        assert!(matches!(
            value.validate(),
            Err(VulkanSceneRendererError::InvalidViewport)
        ));

        let mut value = viewport();
        value.viewport.min_depth = 0.8;
        value.viewport.max_depth = 0.2;
        assert!(matches!(
            value.validate(),
            Err(VulkanSceneRendererError::InvalidViewport)
        ));
    }
}
