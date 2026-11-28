# z-ideal-renderer

The renderer owns Vulkan instance/device bootstrap, window surfaces, swapchains,
frame synchronization, command recording, render passes, framebuffers, shaders,
pipelines and GPU resources.

## Persistent window presentation

VulkanContext::new_for_window creates a presentation-capable device and
surface. The context exposes a shared device owner for long-lived scheduler
objects, and create_swapchain returns an independently owned swapchain that
retains its device and surface. VulkanFrameScheduler retains its device and
reusable synchronization primitives. VulkanRenderPass and framebuffer owners
retain their parent device, so these objects can be stored in an application
renderer without self-referential Rust structs or unsafe lifetime extensions.

VulkanWindowRenderer composes those owners for one winit window. It handles
zero-sized extents, swapchain recreation, image acquisition, render-pass
recording, queue submission, fence completion and presentation. Its initial
render_clear_frame path deliberately clears and presents the swapchain; it
does not yet extract or draw ECS scene geometry.

## Validation

Window/swapchain tests are integration tests and require a working display,
Vulkan driver and VK_LAYER_KHRONOS_validation. The Linux presentation test
uses Wayland and requires a running Wayland compositor. The Vulkan validation
workflow starts a headless Weston compositor; local runs can use the current
Wayland desktop session. Environments without these prerequisites must report
those tests as unavailable rather than treating ignored tests as passed.
