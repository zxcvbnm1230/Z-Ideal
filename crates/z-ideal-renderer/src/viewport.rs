//! Vulkan offscreen color target with a synchronized CPU presentation readback.
use ash::vk;

use crate::{
    BufferBarrier, BufferConfig, BufferMemoryLocation, CommandPoolConfig, ImageConfig,
    ImageViewConfig, RenderPassAttachmentConfig, RenderPassAttachmentReference, RenderPassConfig,
    RenderPassDependency, RenderPassSubpassConfig, VulkanBuffer, VulkanCommandBuffer,
    VulkanCommandPool, VulkanDevice, VulkanError, VulkanFramebuffer, VulkanImage, VulkanQueue,
    VulkanRenderPass,
};

/// Maximum allocation accepted for a CPU-presented viewport image (256 MiB).
pub const MAX_VIEWPORT_READBACK_BYTES: u64 = 256 * 1024 * 1024;

/// Records caller-owned scene commands inside a VulkanOffscreenTarget pass.
pub trait VulkanOffscreenSceneRecorder<'resources, 'device> {
    /// Result produced by the recorded scene (normally a draw count).
    type Output;
    /// Error type that can represent Vulkan command and submission failures.
    type Error: From<VulkanError>;

    /// Records scene commands while borrowing resources for the duration of this frame.
    fn record<'recording, 'pool, 'recording_device>(
        &'recording mut self,
        recording: &mut crate::CommandBufferRecording<'recording, 'pool, 'recording_device>,
        framebuffer: &'recording crate::VulkanFramebuffer<'_, '_, '_, 'recording_device>,
        clear_values: &[vk::ClearValue],
    ) -> Result<Self::Output, Self::Error>
    where
        'resources: 'recording,
        'device: 'recording_device,
        'recording_device: 'recording;
}

/// An owned RGBA8 image suitable for copying into a CPU-backed UI texture.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ViewportPixels {
    /// Image width in pixels.
    pub width: u32,
    /// Image height in pixels.
    pub height: u32,
    /// Tightly packed row-major RGBA8 bytes.
    pub rgba8: Vec<u8>,
}

struct ClearOnly;

impl<'resources, 'device> VulkanOffscreenSceneRecorder<'resources, 'device> for ClearOnly {
    type Output = ();
    type Error = VulkanError;

    fn record<'recording, 'pool, 'recording_device>(
        &'recording mut self,
        recording: &mut crate::CommandBufferRecording<'recording, 'pool, 'recording_device>,
        framebuffer: &'recording crate::VulkanFramebuffer<'_, '_, '_, 'recording_device>,
        clear_values: &[vk::ClearValue],
    ) -> Result<(), Self::Error>
    where
        'resources: 'recording,
        'device: 'recording_device,
        'recording_device: 'recording,
    {
        recording.begin_render_pass(framebuffer.render_pass(), framebuffer, clear_values)?;
        recording.end_render_pass()
    }
}

/// Owns an offscreen Vulkan color/depth target and a host-visible readback buffer.
///
/// This is the supported presentation boundary for UI toolkits whose native
/// renderer is not Vulkan (including eframe's OpenGL backend): Vulkan renders
/// into an ordinary offscreen image, then an explicit transfer and fence-backed
/// readback produces tightly packed RGBA8 bytes for upload as a UI texture.
/// No Vulkan swapchain is created for, or attached to, the UI native window.
///
/// The caller is responsible for writing display-encoded RGBA8 values into the
/// UNORM color attachment (normally after the scene's tone-mapping pass). The
/// returned bytes are not implicitly gamma converted or vertically flipped.
pub struct VulkanOffscreenTarget {
    device: std::sync::Arc<VulkanDevice>,
    width: u32,
    height: u32,
    color: VulkanImage<'static>,
    depth: VulkanImage<'static>,
    render_pass: VulkanRenderPass,
    readback: VulkanBuffer<'static>,
    command_pool: VulkanCommandPool<'static>,
    command_buffer: vk::CommandBuffer,
}

impl VulkanOffscreenTarget {
    /// Creates a single-sample RGBA8 color target and D32 depth attachment.
    pub fn new(device: &VulkanDevice, width: u32, height: u32) -> Result<Self, VulkanError> {
        if width == 0 || height == 0 {
            return Err(VulkanError::InvalidImageExtent);
        }
        let byte_count = u64::from(width)
            .checked_mul(u64::from(height))
            .and_then(|pixels| pixels.checked_mul(4))
            .ok_or(VulkanError::BufferOffsetTooLarge)?;
        if byte_count > MAX_VIEWPORT_READBACK_BYTES {
            return Err(VulkanError::InvalidImageExtent);
        }

        let color = VulkanImage::new_owned(
            device,
            ImageConfig {
                image_type: vk::ImageType::TYPE_2D,
                extent: vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                },
                format: vk::Format::R8G8B8A8_UNORM,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                tiling: vk::ImageTiling::OPTIMAL,
                usage: vk::ImageUsageFlags::COLOR_ATTACHMENT | vk::ImageUsageFlags::TRANSFER_SRC,
                flags: vk::ImageCreateFlags::empty(),
            },
        )?;
        let depth = VulkanImage::new_owned(
            device,
            ImageConfig {
                image_type: vk::ImageType::TYPE_2D,
                extent: vk::Extent3D {
                    width,
                    height,
                    depth: 1,
                },
                format: vk::Format::D32_SFLOAT,
                mip_levels: 1,
                array_layers: 1,
                samples: vk::SampleCountFlags::TYPE_1,
                tiling: vk::ImageTiling::OPTIMAL,
                usage: vk::ImageUsageFlags::DEPTH_STENCIL_ATTACHMENT,
                flags: vk::ImageCreateFlags::empty(),
            },
        )?;
        let render_pass = VulkanRenderPass::new(
            device,
            RenderPassConfig {
                attachments: vec![
                    RenderPassAttachmentConfig {
                        format: vk::Format::R8G8B8A8_UNORM,
                        samples: vk::SampleCountFlags::TYPE_1,
                        load_op: vk::AttachmentLoadOp::CLEAR,
                        store_op: vk::AttachmentStoreOp::STORE,
                        stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
                        stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
                        initial_layout: vk::ImageLayout::UNDEFINED,
                        final_layout: vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
                    },
                    RenderPassAttachmentConfig {
                        format: vk::Format::D32_SFLOAT,
                        samples: vk::SampleCountFlags::TYPE_1,
                        load_op: vk::AttachmentLoadOp::CLEAR,
                        store_op: vk::AttachmentStoreOp::DONT_CARE,
                        stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
                        stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
                        initial_layout: vk::ImageLayout::UNDEFINED,
                        final_layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    },
                ],
                subpasses: vec![RenderPassSubpassConfig {
                    color_attachments: vec![RenderPassAttachmentReference {
                        attachment: 0,
                        layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                    }],
                    depth_stencil_attachment: Some(RenderPassAttachmentReference {
                        attachment: 1,
                        layout: vk::ImageLayout::DEPTH_STENCIL_ATTACHMENT_OPTIMAL,
                    }),
                    ..RenderPassSubpassConfig::default()
                }],
                dependencies: vec![
                    RenderPassDependency {
                        source_subpass: vk::SUBPASS_EXTERNAL,
                        destination_subpass: 0,
                        source_stage_mask: vk::PipelineStageFlags::TOP_OF_PIPE,
                        destination_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT
                            | vk::PipelineStageFlags::EARLY_FRAGMENT_TESTS,
                        source_access_mask: vk::AccessFlags::empty(),
                        destination_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_WRITE
                            | vk::AccessFlags::DEPTH_STENCIL_ATTACHMENT_WRITE,
                        flags: vk::DependencyFlags::BY_REGION,
                    },
                    RenderPassDependency {
                        source_subpass: 0,
                        destination_subpass: vk::SUBPASS_EXTERNAL,
                        source_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                        destination_stage_mask: vk::PipelineStageFlags::TRANSFER,
                        source_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                        destination_access_mask: vk::AccessFlags::TRANSFER_READ,
                        flags: vk::DependencyFlags::BY_REGION,
                    },
                ],
            },
        )?;
        let readback = VulkanBuffer::new_owned(
            device,
            BufferConfig {
                size: byte_count,
                usage: vk::BufferUsageFlags::TRANSFER_DST,
                memory: BufferMemoryLocation::Readback,
            },
        )?;
        let device = device.shared_owner()?;
        let command_pool = VulkanCommandPool::new_owned(
            std::sync::Arc::clone(&device),
            CommandPoolConfig::default(),
        )?;
        let command_buffer = command_pool.allocate_primary()?.handle();

        Ok(Self {
            device,
            width,
            height,
            color,
            depth,
            render_pass,
            readback,
            command_pool,
            command_buffer,
        })
    }

    /// Returns a shared owner for the device used by this offscreen target.
    #[must_use]
    pub fn device_owner(&self) -> std::sync::Arc<VulkanDevice> {
        std::sync::Arc::clone(&self.device)
    }

    /// Returns the target dimensions in pixels.
    #[must_use]
    pub const fn extent(&self) -> [u32; 2] {
        [self.width, self.height]
    }

    /// Returns the render pass used by this target's color/depth framebuffer.
    ///
    /// Graphics pipelines intended for this target must be created against a
    /// compatible render pass. Attachment formats and sample counts must match.
    #[must_use]
    pub const fn render_pass(&self) -> &VulkanRenderPass {
        &self.render_pass
    }

    /// Records a caller-provided scene into the offscreen pass, then copies the
    /// completed RGBA8 attachment to host-visible memory.
    ///
    /// The callback runs inside the target's color/depth render pass. It may bind
    /// pipelines, descriptors, and issue draws through the supplied recording.
    /// All referenced resources must remain alive until this method returns; the
    /// method waits for its submission fence before releasing the recording.
    pub fn render_with<'target, 'resources, R>(
        &'target mut self,
        clear_color: [f32; 4],
        recorder: &mut R,
    ) -> Result<(R::Output, ViewportPixels), R::Error>
    where
        R: VulkanOffscreenSceneRecorder<'resources, 'static>,
    {
        if clear_color.iter().any(|channel| !channel.is_finite()) {
            return Err(VulkanError::InvalidClearColor.into());
        }

        let color_view = self.color.create_view(ImageViewConfig::default())?;
        let depth_view = self.depth.create_view(ImageViewConfig {
            aspect: vk::ImageAspectFlags::DEPTH,
            ..ImageViewConfig::default()
        })?;
        let attachments = [&color_view, &depth_view];
        let framebuffer = VulkanFramebuffer::new(
            &self.render_pass,
            &attachments,
            vk::Extent2D {
                width: self.width,
                height: self.height,
            },
            1,
        )?;

        let mut command_buffer: VulkanCommandBuffer<'_, 'target> =
            VulkanCommandBuffer::from_existing(&self.command_pool, self.command_buffer);
        let mut recording = command_buffer.begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)?;
        let clear_values = [
            vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: clear_color,
                },
            },
            vk::ClearValue {
                depth_stencil: vk::ClearDepthStencilValue {
                    depth: 1.0,
                    stencil: 0,
                },
            },
        ];
        let scene_result = recorder.record(&mut recording, &framebuffer, &clear_values)?;

        let region = [vk::BufferImageCopy::default()
            .buffer_offset(0)
            .buffer_row_length(0)
            .buffer_image_height(0)
            .image_subresource(
                vk::ImageSubresourceLayers::default()
                    .aspect_mask(vk::ImageAspectFlags::COLOR)
                    .mip_level(0)
                    .base_array_layer(0)
                    .layer_count(1),
            )
            .image_offset(vk::Offset3D { x: 0, y: 0, z: 0 })
            .image_extent(vk::Extent3D {
                width: self.width,
                height: self.height,
                depth: 1,
            })];
        recording.copy_image_to_buffer(
            &self.color,
            vk::ImageLayout::TRANSFER_SRC_OPTIMAL,
            &self.readback,
            &region,
        )?;
        recording.pipeline_barrier(
            vk::PipelineStageFlags::TRANSFER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[BufferBarrier {
                buffer: &self.readback,
                source_access: vk::AccessFlags::TRANSFER_WRITE,
                destination_access: vk::AccessFlags::HOST_READ,
                offset: 0,
                size: vk::WHOLE_SIZE,
            }],
            &[],
        )?;
        let executable = recording.end()?;
        let queue = VulkanQueue::graphics(self.device.as_ref());
        let mut submission = queue.submit(executable, &[], &[], &[])?;
        if submission.wait(u64::MAX)? != crate::FenceWaitResult::Signaled {
            return Err(VulkanError::Api {
                operation: "wait for Vulkan viewport readback",
                result: vk::Result::TIMEOUT,
            }
            .into());
        }
        drop(submission);

        let byte_count =
            usize::try_from(self.readback.size()).map_err(|_| VulkanError::BufferOffsetTooLarge)?;
        let mut rgba8 = vec![0; byte_count];
        self.readback.read(0, &mut rgba8)?;
        Ok((
            scene_result,
            ViewportPixels {
                width: self.width,
                height: self.height,
                rgba8,
            },
        ))
    }

    /// Clears the target, copies its RGBA8 pixels to host-visible memory, and waits
    /// for completion before returning the image.
    ///
    /// The synchronous readback is intentionally simple and portable. A future
    /// asynchronous presentation path can pipeline multiple readback buffers
    /// without changing the returned pixel contract.
    pub fn render_clear_and_readback(
        &mut self,
        clear_color: [f32; 4],
    ) -> Result<ViewportPixels, VulkanError> {
        self.render_with(clear_color, &mut ClearOnly)
            .map(|(_, pixels)| pixels)
    }
}
