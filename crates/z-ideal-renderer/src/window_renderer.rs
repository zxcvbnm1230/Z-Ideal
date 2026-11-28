//! Persistent Vulkan window presentation and clear-frame orchestration.
use ash::vk;
use winit::window::Window;

use crate::{
    CommandPoolConfig, FrameStart, RenderPassAttachmentConfig, RenderPassAttachmentReference,
    RenderPassConfig, RenderPassDependency, RenderPassSubpassConfig, SwapchainConfig,
    VulkanCommandPool, VulkanConfig, VulkanContext, VulkanError, VulkanFrameScheduler, VulkanQueue,
    VulkanRenderPass, VulkanSwapchainFramebuffer,
};

/// Outcome of attempting to render one window frame.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum WindowFrameResult {
    /// A clear-only frame was submitted and queued for presentation.
    Presented,
    /// The swapchain was recreated; the caller should request another redraw.
    Recreated,
    /// The window has no drawable extent (for example, it is minimized).
    Suspended,
    /// The frame scheduler did not have a frame slot or image ready before its timeout.
    Skipped,
}

/// Owns all persistent Vulkan presentation state for one native window.
///
/// The renderer currently clears the swapchain image to a supplied color. Scene draw
/// submission is a separate integration layer; this type deliberately does not claim
/// that ECS meshes or materials are rendered.
pub struct VulkanWindowRenderer {
    context: VulkanContext,
    swapchain: crate::VulkanSwapchain,
    scheduler: VulkanFrameScheduler,
    render_pass: VulkanRenderPass,
    drawable_extent: [u32; 2],
}

impl VulkanWindowRenderer {
    /// Creates a presentation-capable Vulkan context, swapchain, frame scheduler and clear pass.
    pub fn new(
        window: &Window,
        config: &VulkanConfig,
        swapchain_config: SwapchainConfig,
    ) -> Result<Self, VulkanError> {
        let size = window.inner_size();
        if size.width == 0 || size.height == 0 {
            return Err(VulkanError::ZeroExtent);
        }
        let context = VulkanContext::new_for_window(config, window)?;
        let swapchain = context.create_swapchain([size.width, size.height], swapchain_config)?;
        let scheduler = VulkanFrameScheduler::new(context.device_owner(), 1)?;
        let format = swapchain.format().ok_or(VulkanError::MissingSwapchain)?;
        let render_pass = create_clear_render_pass(context.device(), format)?;
        Ok(Self {
            context,
            swapchain,
            scheduler,
            render_pass,
            drawable_extent: [size.width, size.height],
        })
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
        self.swapchain.recreate(extent)?;
        self.drawable_extent = extent;
        Ok(WindowFrameResult::Recreated)
    }

    /// Records a clear-only render pass, submits it, and queues the image for presentation.
    ///
    /// Submission completion is waited before returning. This intentionally starts with
    /// one frame in flight to keep command-pool and resource lifetimes explicit; asynchronous
    /// multi-frame overlap can be added without changing swapchain ownership.
    pub fn render_clear_frame(
        &mut self,
        clear_color: [f32; 4],
    ) -> Result<WindowFrameResult, VulkanError> {
        if self.drawable_extent[0] == 0 || self.drawable_extent[1] == 0 {
            return Ok(WindowFrameResult::Suspended);
        }
        if clear_color.iter().any(|channel| !channel.is_finite()) {
            return Err(VulkanError::InvalidClearColor);
        }

        let ticket = match self.scheduler.begin_frame(&self.swapchain, u64::MAX)? {
            FrameStart::Ready(ticket) => ticket,
            FrameStart::OutOfDate => {
                self.swapchain.recreate(self.drawable_extent)?;
                return Ok(WindowFrameResult::Recreated);
            }
            FrameStart::Timeout | FrameStart::Pending => return Ok(WindowFrameResult::Skipped),
        };

        let acquired_suboptimal = ticket.is_suboptimal();
        let present = {
            let framebuffer = VulkanSwapchainFramebuffer::new(
                &self.render_pass,
                &self.swapchain,
                ticket.image_index(),
            )?;
            let command_pool =
                VulkanCommandPool::new(self.context.device(), CommandPoolConfig::default())?;
            let mut command_buffer = command_pool.allocate_primary()?;
            let mut recording =
                command_buffer.begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)?;
            let clear_values = [vk::ClearValue {
                color: vk::ClearColorValue {
                    float32: clear_color,
                },
            }];
            recording.begin_swapchain_render_pass(
                &self.render_pass,
                &framebuffer,
                &clear_values,
            )?;
            recording.end_render_pass()?;
            let executable = recording.end()?;
            let queue = VulkanQueue::graphics(self.context.device());
            let (present, mut submission) = ticket.submit_and_present(&queue, executable)?;
            if submission.wait(u64::MAX)? != crate::FenceWaitResult::Signaled {
                return Err(VulkanError::Api {
                    operation: "wait for submitted Vulkan window frame",
                    result: vk::Result::TIMEOUT,
                });
            }
            present
        };
        if acquired_suboptimal
            || matches!(
                present,
                crate::PresentResult::OutOfDate
                    | crate::PresentResult::Presented { suboptimal: true }
            )
        {
            self.swapchain.recreate(self.drawable_extent)?;
            return Ok(WindowFrameResult::Recreated);
        }
        Ok(WindowFrameResult::Presented)
    }
}

fn create_clear_render_pass(
    device: &crate::VulkanDevice,
    format: vk::Format,
) -> Result<VulkanRenderPass, VulkanError> {
    VulkanRenderPass::new(
        device,
        RenderPassConfig {
            attachments: vec![RenderPassAttachmentConfig {
                format,
                samples: vk::SampleCountFlags::TYPE_1,
                load_op: vk::AttachmentLoadOp::CLEAR,
                store_op: vk::AttachmentStoreOp::STORE,
                stencil_load_op: vk::AttachmentLoadOp::DONT_CARE,
                stencil_store_op: vk::AttachmentStoreOp::DONT_CARE,
                initial_layout: vk::ImageLayout::UNDEFINED,
                final_layout: vk::ImageLayout::PRESENT_SRC_KHR,
            }],
            subpasses: vec![RenderPassSubpassConfig {
                color_attachments: vec![RenderPassAttachmentReference {
                    attachment: 0,
                    layout: vk::ImageLayout::COLOR_ATTACHMENT_OPTIMAL,
                }],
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
