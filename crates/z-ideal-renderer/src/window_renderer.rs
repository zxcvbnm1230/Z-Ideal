//! Persistent Vulkan window presentation and clear-frame orchestration.
use std::{sync::Arc, time::Duration};

use ash::vk;
use winit::window::Window;

use crate::{
    CommandPoolConfig, FrameStart, ImageConfig, ImageViewConfig, RenderPassAttachmentConfig,
    RenderPassAttachmentReference, RenderPassConfig, RenderPassDependency, RenderPassSubpassConfig,
    SwapchainConfig, VulkanCommandBuffer, VulkanCommandPool, VulkanConfig, VulkanContext,
    VulkanDevice, VulkanError, VulkanFrameScheduler, VulkanImage, VulkanQueue, VulkanRenderPass,
    VulkanSwapchainFramebuffer,
};

/// Outcome of attempting to render one window frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowFrameResult {
    /// A frame was submitted and queued for presentation.
    Presented,
    /// The swapchain was recreated; the caller should request another redraw.
    Recreated,
    /// The window has no drawable extent (for example, it is minimized).
    Suspended,
    /// The frame scheduler did not have a frame slot or image ready before its timeout.
    Skipped,
}

/// Backend-neutral callbacks for recording work into an acquired window frame.
pub trait WindowFrameRecorder<'device> {
    /// Error type returned by the caller's recording implementation.
    type Error: From<VulkanError>;
    /// Value produced after recording the frame's scene pass.
    type Output;

    /// Records resource barriers, begins/ends the render pass, and records scene draws.
    fn record_frame<'frame, 'pool, 'render_pass, 'swapchain>(
        &'frame mut self,
        recording: &mut crate::CommandBufferRecording<'frame, 'pool, 'device>,
        framebuffer: &'frame crate::VulkanSwapchainFramebuffer<'render_pass, 'swapchain, 'device>,
        clear_values: &[vk::ClearValue],
    ) -> Result<Self::Output, Self::Error>
    where
        'render_pass: 'frame,
        'swapchain: 'frame;
}

struct GpuFrameTimestampQueries {
    device: Arc<VulkanDevice>,
    pool: vk::QueryPool,
    valid_bits: u32,
    timestamp_period_ns: f32,
}

impl GpuFrameTimestampQueries {
    fn new(device: Arc<VulkanDevice>) -> Result<Option<Self>, VulkanError> {
        let valid_bits = device.graphics_timestamp_valid_bits();
        if valid_bits == 0 {
            return Ok(None);
        }
        let timestamp_period_ns = device.timestamp_period_ns();
        if valid_bits > 64 || !timestamp_period_ns.is_finite() || timestamp_period_ns <= 0.0 {
            return Err(VulkanError::Api {
                operation: "validate graphics queue timestamp properties",
                result: vk::Result::ERROR_INITIALIZATION_FAILED,
            });
        }
        let create_info = vk::QueryPoolCreateInfo::default()
            .query_type(vk::QueryType::TIMESTAMP)
            .query_count(2);
        // SAFETY: The logical device is live and the query pool configuration is valid.
        let pool =
            unsafe { device.handle().create_query_pool(&create_info, None) }.map_err(|result| {
                VulkanError::Api {
                    operation: "create GPU frame timestamp query pool",
                    result,
                }
            })?;
        Ok(Some(Self {
            device,
            pool,
            valid_bits,
            timestamp_period_ns,
        }))
    }

    fn record_start(
        &self,
        recording: &mut crate::CommandBufferRecording<'_, '_, '_>,
    ) -> Result<(), VulkanError> {
        recording.reset_query_pool(self.pool, 0, 2)?;
        recording.write_timestamp(self.pool, 0, vk::PipelineStageFlags::TOP_OF_PIPE)
    }

    fn record_end(
        &self,
        recording: &mut crate::CommandBufferRecording<'_, '_, '_>,
    ) -> Result<(), VulkanError> {
        recording.write_timestamp(self.pool, 1, vk::PipelineStageFlags::BOTTOM_OF_PIPE)
    }

    fn resolve(&self) -> Result<Duration, VulkanError> {
        let mut timestamps = [0_u64; 2];
        // SAFETY: The frame submission fence has signaled, so both timestamp queries
        // have completed and the two-element result buffer is correctly sized.
        unsafe {
            self.device.handle().get_query_pool_results(
                self.pool,
                0,
                &mut timestamps,
                vk::QueryResultFlags::TYPE_64,
            )
        }
        .map_err(|result| VulkanError::Api {
            operation: "read GPU frame timestamp queries",
            result,
        })?;
        let ticks = timestamp_delta_ticks(timestamps[0], timestamps[1], self.valid_bits).ok_or(
            VulkanError::Api {
                operation: "calculate GPU frame timestamp delta",
                result: vk::Result::ERROR_UNKNOWN,
            },
        )?;
        let elapsed_ns = ticks as f64 * f64::from(self.timestamp_period_ns);
        Ok(Duration::from_secs_f64(elapsed_ns / 1_000_000_000.0))
    }
}

impl Drop for GpuFrameTimestampQueries {
    fn drop(&mut self) {
        // SAFETY: The query pool was created by this still-live device owner.
        unsafe {
            self.device.handle().destroy_query_pool(self.pool, None);
        }
    }
}

fn timestamp_delta_ticks(start: u64, end: u64, valid_bits: u32) -> Option<u64> {
    if valid_bits == 0 || valid_bits > 64 {
        return None;
    }
    let mask = if valid_bits == 64 {
        u64::MAX
    } else {
        (1_u64 << valid_bits) - 1
    };
    Some(end.wrapping_sub(start) & mask)
}

/// Owns persistent Vulkan presentation state for one native window.
///
/// The frame recorder interface accepts backend-specific scene extraction and draw
/// submission while keeping swapchain acquisition, depth attachment, synchronization,
/// submission and presentation centralized here.
pub struct VulkanWindowRenderer {
    context: VulkanContext,
    swapchain: crate::VulkanSwapchain,
    scheduler: VulkanFrameScheduler,
    render_pass: VulkanRenderPass,
    depth_image: VulkanImage<'static>,
    command_pool: VulkanCommandPool<'static>,
    command_buffer: vk::CommandBuffer,
    drawable_extent: [u32; 2],
    gpu_timestamp_queries: Option<GpuFrameTimestampQueries>,
    last_gpu_frame_elapsed: Option<Duration>,
}

impl VulkanWindowRenderer {
    /// Creates a presentation-capable Vulkan context, swapchain, frame scheduler and clear pass.
    pub fn new(
        window: &Window,
        config: &VulkanConfig,
        swapchain_config: SwapchainConfig,
    ) -> Result<Self, VulkanError> {
        Self::new_internal(window, config, swapchain_config, false)
    }

    /// Creates a window renderer that also records optional graphics-queue GPU timestamps.
    ///
    /// If the selected graphics queue reports no valid timestamp bits, rendering remains
    /// available and [`gpu_timestamps_enabled`](Self::gpu_timestamps_enabled) returns false.
    pub fn new_with_gpu_timestamps(
        window: &Window,
        config: &VulkanConfig,
        swapchain_config: SwapchainConfig,
    ) -> Result<Self, VulkanError> {
        Self::new_internal(window, config, swapchain_config, true)
    }

    fn new_internal(
        window: &Window,
        config: &VulkanConfig,
        swapchain_config: SwapchainConfig,
        enable_gpu_timestamps: bool,
    ) -> Result<Self, VulkanError> {
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Err(VulkanError::ZeroExtent);
        }
        let context = VulkanContext::new_for_window(config, window)?;
        let swapchain = context.create_swapchain([size.width, size.height], swapchain_config)?;
        let scheduler = VulkanFrameScheduler::new(context.device_owner(), 1)?;
        let format = swapchain.format().ok_or(VulkanError::MissingSwapchain)?;
        let render_pass = create_window_render_pass(context.device(), format)?;
        let depth_image = create_depth_image(context.device(), [size.width, size.height])?;
        let command_pool =
            VulkanCommandPool::new_owned(context.device_owner(), CommandPoolConfig::default())?;
        let command_buffer = command_pool.allocate_primary()?.handle();
        let gpu_timestamp_queries = if enable_gpu_timestamps {
            GpuFrameTimestampQueries::new(context.device_owner())?
        } else {
            None
        };
        Ok(Self {
            context,
            swapchain,
            scheduler,
            render_pass,
            depth_image,
            command_pool,
            command_buffer,
            drawable_extent: [size.width, size.height],
            gpu_timestamp_queries,
            last_gpu_frame_elapsed: None,
        })
    }

    /// Returns whether GPU frame timestamp queries are active.
    #[must_use]
    pub fn gpu_timestamps_enabled(&self) -> bool {
        self.gpu_timestamp_queries.is_some()
    }

    /// Returns the GPU elapsed time for the most recently submitted frame, if available.
    #[must_use]
    pub fn last_gpu_frame_elapsed(&self) -> Option<Duration> {
        self.last_gpu_frame_elapsed
    }

    /// Clones shared logical-device ownership for persistent resources that outlive a frame.
    #[must_use]
    pub fn device_owner(&self) -> std::sync::Arc<crate::VulkanDevice> {
        self.context.device_owner()
    }

    /// Creates a render-pass-compatible scene pass on the same device.
    ///
    /// The returned pass has the same color/depth attachment contract as the window pass,
    /// allowing pipeline objects to be built without borrowing the window renderer itself.
    pub fn create_compatible_scene_render_pass(&self) -> Result<VulkanRenderPass, VulkanError> {
        let format = self
            .swapchain
            .format()
            .ok_or(VulkanError::MissingSwapchain)?;
        create_window_render_pass(self.context.device(), format)
    }

    /// Returns validation-layer warnings and errors received by this window renderer.
    pub fn validation_messages(&self) -> Result<Vec<crate::ValidationMessage>, VulkanError> {
        self.context.instance().validation_messages()
    }

    /// Returns the current drawable swapchain extent in pixels.
    ///
    /// Either dimension is zero while presentation is suspended for a minimized
    /// window. Scene renderers should use this value to construct matching dynamic
    /// viewport and scissor state after resize/recreation.
    #[must_use]
    pub const fn drawable_extent(&self) -> [u32; 2] {
        self.drawable_extent
    }

    /// Returns the selected physical device metadata.
    #[must_use]
    pub fn device_info(&self) -> &crate::PhysicalDeviceInfo {
        self.context.device().info()
    }

    /// Updates the swapchain extent after a native window resize.
    ///
    /// Zero-sized extents suspend presentation without destroying the current swapchain.
    pub fn resize(&mut self, extent: [u32; 2]) -> Result<WindowFrameResult, VulkanError> {
        if extent[0] == 0 || extent[1] == 0 {
            self.drawable_extent = extent;
            return Ok(WindowFrameResult::Suspended);
        }
        if extent == self.drawable_extent && self.swapchain.is_ready() {
            return Ok(WindowFrameResult::Skipped);
        }
        let replacement_depth = create_depth_image(self.context.device(), extent)?;
        self.swapchain.recreate(extent)?;
        self.depth_image = replacement_depth;
        self.drawable_extent = extent;
        Ok(WindowFrameResult::Recreated)
    }

    /// Records a clear-only frame, submits it, and queues the image for presentation.
    pub fn render_clear_frame(
        &mut self,
        clear_color: [f32; 4],
    ) -> Result<WindowFrameResult, VulkanError> {
        struct ClearRecorder;
        impl<'device> WindowFrameRecorder<'device> for ClearRecorder {
            type Error = VulkanError;
            type Output = ();
            fn record_frame<'frame, 'pool, 'render_pass, 'swapchain>(
                &'frame mut self,
                recording: &mut crate::CommandBufferRecording<'frame, 'pool, 'device>,
                framebuffer: &'frame crate::VulkanSwapchainFramebuffer<
                    'render_pass,
                    'swapchain,
                    'device,
                >,
                clear_values: &[vk::ClearValue],
            ) -> Result<Self::Output, Self::Error>
            where
                'render_pass: 'frame,
                'swapchain: 'frame,
            {
                recording.begin_swapchain_render_pass(
                    framebuffer.render_pass(),
                    framebuffer,
                    clear_values,
                )?;
                recording.end_render_pass()?;
                Ok(())
            }
        }
        self.render_frame_with(clear_color, &mut ClearRecorder)
            .map(|(result, _)| result)
    }

    /// Records caller-provided work into the actual acquired swapchain frame.
    ///
    /// The recorder owns the complete render-pass recording step, including resource
    /// barriers, draw submission, and ending the render pass. If it fails, the command
    /// buffer is discarded and the scheduler retains the acquired image for a later retry.
    /// The caller must keep every referenced GPU resource alive through submission.
    pub fn render_frame_with<'device, R: WindowFrameRecorder<'device>>(
        &'device mut self,
        clear_color: [f32; 4],
        recorder: &mut R,
    ) -> Result<(WindowFrameResult, Option<R::Output>), R::Error> {
        self.last_gpu_frame_elapsed = None;
        if self.drawable_extent[0] == 0 || self.drawable_extent[1] == 0 {
            return Ok((WindowFrameResult::Suspended, None));
        }
        if clear_color.iter().any(|channel| !channel.is_finite()) {
            return Err(R::Error::from(VulkanError::InvalidClearColor));
        }

        let ticket = match self
            .scheduler
            .begin_frame(&self.swapchain, u64::MAX)
            .map_err(R::Error::from)?
        {
            FrameStart::Ready(ticket) => ticket,
            FrameStart::OutOfDate => {
                self.swapchain
                    .recreate(self.drawable_extent)
                    .map_err(R::Error::from)?;
                return Ok((WindowFrameResult::Recreated, None));
            }
            FrameStart::Timeout | FrameStart::Pending => {
                return Ok((WindowFrameResult::Skipped, None));
            }
        };

        let acquired_suboptimal = ticket.is_suboptimal();
        let (present, output, gpu_elapsed) = {
            let depth_view = self
                .depth_image
                .create_view(ImageViewConfig {
                    aspect: vk::ImageAspectFlags::DEPTH,
                    ..ImageViewConfig::default()
                })
                .map_err(R::Error::from)?;
            let depth_attachments = [&depth_view];
            let framebuffer = VulkanSwapchainFramebuffer::with_attachments(
                &self.render_pass,
                &self.swapchain,
                ticket.image_index(),
                0,
                &depth_attachments,
            )
            .map_err(R::Error::from)?;
            let mut command_buffer =
                VulkanCommandBuffer::from_existing(&self.command_pool, self.command_buffer);
            let mut recording = command_buffer
                .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
                .map_err(R::Error::from)?;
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
            if let Some(timestamp_queries) = &self.gpu_timestamp_queries {
                timestamp_queries
                    .record_start(&mut recording)
                    .map_err(R::Error::from)?;
            }
            let output = recorder.record_frame(&mut recording, &framebuffer, &clear_values)?;
            if let Some(timestamp_queries) = &self.gpu_timestamp_queries {
                timestamp_queries
                    .record_end(&mut recording)
                    .map_err(R::Error::from)?;
            }
            let executable = recording.end().map_err(R::Error::from)?;
            let queue = VulkanQueue::graphics(self.context.device());
            let (present, mut submission) = ticket
                .submit_and_present(&queue, executable)
                .map_err(R::Error::from)?;
            if submission.wait(u64::MAX).map_err(R::Error::from)?
                != crate::FenceWaitResult::Signaled
            {
                return Err(VulkanError::Api {
                    operation: "wait for submitted Vulkan window frame",
                    result: vk::Result::TIMEOUT,
                }
                .into());
            }
            let gpu_elapsed = self
                .gpu_timestamp_queries
                .as_ref()
                .map(GpuFrameTimestampQueries::resolve)
                .transpose()
                .map_err(R::Error::from)?;
            (present, output, gpu_elapsed)
        };
        self.last_gpu_frame_elapsed = gpu_elapsed;
        if acquired_suboptimal
            || matches!(
                present,
                crate::PresentResult::OutOfDate
                    | crate::PresentResult::Presented { suboptimal: true }
            )
        {
            self.swapchain
                .recreate(self.drawable_extent)
                .map_err(R::Error::from)?;
            return Ok((WindowFrameResult::Recreated, Some(output)));
        }
        Ok((WindowFrameResult::Presented, Some(output)))
    }
}

fn create_depth_image(
    device: &crate::VulkanDevice,
    extent: [u32; 2],
) -> Result<VulkanImage<'static>, VulkanError> {
    VulkanImage::new_owned(
        device,
        ImageConfig {
            image_type: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D {
                width: extent[0],
                height: extent[1],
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
    )
}

fn create_window_render_pass(
    device: &crate::VulkanDevice,
    format: vk::Format,
) -> Result<VulkanRenderPass, VulkanError> {
    VulkanRenderPass::new(
        device,
        RenderPassConfig {
            attachments: vec![
                RenderPassAttachmentConfig {
                    format,
                    samples: vk::SampleCountFlags::TYPE_1,
                    load_op: vk::AttachmentLoadOp::CLEAR,
                    store_op: vk::AttachmentStoreOp::STORE,
                    stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
                    stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
                    initial_layout: vk::ImageLayout::UNDEFINED,
                    final_layout: vk::ImageLayout::PRESENT_SRC_KHR,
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
            dependencies: vec![RenderPassDependency {
                source_subpass: vk::SUBPASS_EXTERNAL,
                destination_subpass: 0,
                source_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                destination_stage_mask: vk::PipelineStageFlags::COLOR_ATTACHMENT_OUTPUT,
                source_access_mask: vk::AccessFlags::empty(),
                destination_access_mask: vk::AccessFlags::COLOR_ATTACHMENT_WRITE,
                flags: vk::DependencyFlags::empty(),
            }],
        },
    )
}

#[cfg(test)]
mod tests {
    use super::timestamp_delta_ticks;

    #[test]
    fn timestamp_delta_handles_normal_and_wrapping_counters() {
        assert_eq!(timestamp_delta_ticks(100, 175, 64), Some(75));
        assert_eq!(timestamp_delta_ticks(250, 5, 8), Some(11));
        assert_eq!(timestamp_delta_ticks(u64::MAX - 3, 2, 64), Some(6));
    }

    #[test]
    fn timestamp_delta_rejects_invalid_counter_widths() {
        assert_eq!(timestamp_delta_ticks(1, 2, 0), None);
        assert_eq!(timestamp_delta_ticks(1, 2, 65), None);
    }
}
