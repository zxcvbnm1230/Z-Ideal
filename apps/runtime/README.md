# z-ideal-runtime-app

The packaged runtime executable owns a RuntimeSimulation for its full process
lifetime and runs it from the cross-platform z-ideal-platform winit event
loop. It creates the native window on resumed, advances simulation on
RedrawRequested using a monotonic elapsed duration, requests subsequent
redraws at a bounded 16 ms cadence while active, and waits without spinning
while minimized, and shuts down script attachments on event-loop exit.
Platform and simulation errors are propagated to the process exit status.

At startup, --scene loads a versioned ECS scene JSON document and --scripts
opens and verifies a cooked Lua script package. The script package is mounted
before scene entities are loaded, so ScriptSet attachments resolve during
the first simulation frame. Built-in Transform, perspective camera, physics,
script-set, and glTF scene-reference component schemas are registered by the
runtime simulation.

The runtime creates a persistent Vulkan presentation context, swapchain, frame
scheduler and clear render pass for its native window. Redraw events record a
clear-only swapchain render pass, submit it with fence/semaphore synchronization,
and queue presentation. Resize, zero-sized/minimized windows, out-of-date
acquisition and suboptimal presentation are handled explicitly.

This is now a real GPU-presented window, but not yet a rendered ECS scene:
mesh/material extraction, camera selection, draw-list generation, GPU resource
residency and scene draw submission remain separate renderer integration work.

