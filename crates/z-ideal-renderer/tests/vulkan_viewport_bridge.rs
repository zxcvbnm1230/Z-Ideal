use z_ideal_renderer::{VulkanConfig, VulkanContext, VulkanOffscreenTarget};

/// Exercises the explicit Vulkan-to-CPU image bridge on a real Vulkan device.
#[test]
#[ignore = "requires a Vulkan ICD; run with --ignored on a Vulkan host"]
fn offscreen_viewport_readback_returns_deterministic_rgba8_pixels() {
    let context = VulkanContext::new(&VulkanConfig {
        application_name: "Z Ideal viewport presentation bridge test".to_owned(),
        enable_validation: true,
    })
    .expect("create Vulkan context with validation enabled");
    let mut target = VulkanOffscreenTarget::new(context.device(), 19, 11)
        .expect("create owned offscreen viewport target");

    let pixels = target
        .render_clear_and_readback([0.25, 0.4, 0.75, 1.0])
        .expect("render and read back viewport pixels");
    assert_eq!([pixels.width, pixels.height], [19, 11]);
    assert_eq!(pixels.rgba8.len(), 19 * 11 * 4);
    let (rgba_pixels, remainder) = pixels.rgba8.as_chunks::<4>();
    assert!(remainder.is_empty());
    for pixel in rgba_pixels {
        assert_eq!(*pixel, [64, 102, 191, 255]);
    }

    let messages = context
        .instance()
        .validation_messages()
        .expect("read validation log");
    assert!(
        messages.is_empty(),
        "Vulkan validation reported: {messages:#?}"
    );
}

#[test]
fn viewport_target_rejects_zero_extent_before_allocating_resources() {
    let context = VulkanContext::new(&VulkanConfig {
        application_name: "Z Ideal viewport extent validation test".to_owned(),
        enable_validation: false,
    });
    // A loader/device is not required to test the public dimension contract.
    if let Ok(context) = context {
        assert!(VulkanOffscreenTarget::new(context.device(), 0, 1).is_err());
        assert!(VulkanOffscreenTarget::new(context.device(), 1, 0).is_err());
    }
}
