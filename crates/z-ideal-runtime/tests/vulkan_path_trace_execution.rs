use std::sync::Arc;

use ash::vk;
use ash::vk::Handle;
use z_ideal_renderer::{
    BufferBarrier, BufferConfig, BufferDescriptorWrite, BufferMemoryLocation, CommandPoolConfig,
    CpuBvh, DescriptorBinding, DescriptorPoolConfig, DescriptorPoolSize, DescriptorResourceWrite,
    DescriptorSetLayoutConfig, ImageBarrier, ImageConfig, ImageDescriptorWrite, ImageViewConfig,
    Ray, SamplerConfig, SamplerDescriptorWrite, ShaderCompileConfig, ShaderStage, Triangle,
    VulkanBuffer, VulkanCommandPool, VulkanComputePipeline, VulkanConfig, VulkanDescriptorPool,
    VulkanDescriptorSetLayout, VulkanDevice, VulkanImage, VulkanInstance, VulkanPipelineLayout,
    VulkanQueue, VulkanSampler, VulkanShaderModule, compile_glsl,
};
use z_ideal_runtime::{
    PATH_TRACE_STAGE_COUNT, PathBounceSamples, PathEnvironmentMap, PathMaterial, PathTraceConfig,
    PathTraceDispatchPlan, PathTraceDispatchStage, PathTraceExecutionCoordinator,
    PathTraceExecutionError, PathTraceImageAccess, PathTracePipelineSet, PathTraceResourceAccess,
    PathTraceStageCommand, PathTraceStageParameterConfig, VulkanPathQueueResources,
    VulkanPathTraceSceneResources, path_trace_stage_push_constants,
};

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn initializes_primary_path_queue_with_unit_throughput_and_zero_radiance() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal primary path queue initialization".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let mut queues = VulkanPathQueueResources::new(&device, 2).expect("allocate path queues");
    let rays = [
        Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0).expect("valid first camera ray"),
        Ray::new([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0).expect("valid second camera ray"),
    ];

    queues
        .write_primary_paths(&rays)
        .expect("upload primary rays, unit throughput, and zero radiance");
    device.wait_idle().expect("wait for primary path upload");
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

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn uploads_fixed_bounce_sample_packets_into_stage_specific_device_buffers() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal bounce sample upload".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let mut queues = VulkanPathQueueResources::new_with_bounce_count(&device, 2, 3)
        .expect("allocate path queues with three independent sample sets");
    let samples = [
        PathBounceSamples {
            environment: [0.1, 0.2, 0.3],
            emissive: [0.4, 0.5, 0.6],
            bsdf: [0.7, 0.8, 0.9],
            roulette: 0.25,
        },
        PathBounceSamples {
            environment: [0.11, 0.21, 0.31],
            emissive: [0.41, 0.51, 0.61],
            bsdf: [0.71, 0.81, 0.91],
            roulette: 0.35,
        },
    ];
    queues
        .write_bounce_samples(&samples)
        .expect("upload caller-provided per-stage random inputs");
    queues
        .generate_and_write_bounce_samples(4, 2)
        .expect("generate and upload CPU-reference-compatible bounce inputs");
    device.wait_idle().expect("wait for sample uploads");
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

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn coordinator_records_all_stages_validates_descriptor_identity_and_retains_until_fence() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal path trace execution coordinator validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue = VulkanQueue::compute(&device).expect("select compute queue");
    let command_pool =
        VulkanCommandPool::new_for_queue(&device, &queue, CommandPoolConfig::default())
            .expect("create compute command pool");

    let mut output = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: 4,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("allocate host-visible output storage");
    output
        .write(0, &0_u32.to_ne_bytes())
        .expect("initialize output");

    let mut other_output = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: 4,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("allocate intentionally mismatched descriptor storage");
    other_output
        .write(0, &0_u32.to_ne_bytes())
        .expect("initialize mismatched output");

    let descriptor_layout = VulkanDescriptorSetLayout::new(
        &device,
        DescriptorSetLayoutConfig {
            bindings: vec![DescriptorBinding {
                binding: 0,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::COMPUTE,
            }],
        },
    )
    .expect("create one-buffer compute descriptor layout");
    let descriptor_pool = VulkanDescriptorPool::new(
        &device,
        DescriptorPoolConfig {
            max_sets: 3,
            pool_sizes: vec![DescriptorPoolSize {
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 3,
            }],
        },
    )
    .expect("create two-set descriptor pool");
    let mut output_set = descriptor_pool
        .allocate_set(&descriptor_layout)
        .expect("allocate output descriptor set");
    let output_lease = output_set
        .write_buffer_descriptors(&[z_ideal_renderer::BufferDescriptorWrite {
            binding: 0,
            array_element: 0,
            buffer: &output,
            offset: 0,
            range: vk::WHOLE_SIZE,
        }])
        .expect("write output descriptor");
    let mut other_set = descriptor_pool
        .allocate_set(&descriptor_layout)
        .expect("allocate mismatched descriptor set");
    let alternate_descriptor_layout = VulkanDescriptorSetLayout::new(
        &device,
        DescriptorSetLayoutConfig {
            bindings: vec![DescriptorBinding {
                binding: 0,
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 1,
                stage_flags: vk::ShaderStageFlags::COMPUTE,
            }],
        },
    )
    .expect("create structurally identical but distinct descriptor layout");
    let mut alternate_set = descriptor_pool
        .allocate_set(&alternate_descriptor_layout)
        .expect("allocate descriptor set with alternate layout");
    let other_lease = other_set
        .write_buffer_descriptors(&[z_ideal_renderer::BufferDescriptorWrite {
            binding: 0,
            array_element: 0,
            buffer: &other_output,
            offset: 0,
            range: vk::WHOLE_SIZE,
        }])
        .expect("write mismatched output descriptor");
    let alternate_lease = alternate_set
        .write_buffer_descriptors(&[z_ideal_renderer::BufferDescriptorWrite {
            binding: 0,
            array_element: 0,
            buffer: &output,
            offset: 0,
            range: vk::WHOLE_SIZE,
        }])
        .expect("write alternate-layout output descriptor");

    let shader_source = r#"
#version 450
layout(local_size_x = 1, local_size_y = 1, local_size_z = 1) in;
layout(set = 0, binding = 0, std430) buffer Output { uint value; } output_data;
layout(push_constant) uniform Parameters { uint increment; } parameters;
void main() { output_data.value += parameters.increment; }
"#;
    let shader = VulkanShaderModule::new(
        &device,
        compile_glsl(
            shader_source,
            &ShaderCompileConfig::new(ShaderStage::Compute),
        )
        .expect("compile coordinator test shader"),
    )
    .expect("create coordinator test shader module");
    let push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(4)];
    let pipeline_layout = VulkanPipelineLayout::new(&device, &[&descriptor_layout], &push_range)
        .expect("create coordinator pipeline layout");
    let pipeline = VulkanComputePipeline::new(&pipeline_layout, &shader)
        .expect("create coordinator compute pipeline");
    // This plan includes every dispatch kind, including continuation, queue
    // advance, roulette, and terminal accumulation.
    let plan = PathTraceDispatchPlan::new(
        1,
        PathTraceConfig::new(1, Some(1)).expect("valid one-bounce roulette config"),
    )
    .expect("build complete dispatch plan");
    let accesses = [PathTraceResourceAccess::read_write_after_host_write(
        &output,
    )];
    let push_constants = 1_u32.to_ne_bytes();
    let coordinator = PathTraceExecutionCoordinator;
    let pipelines = PathTracePipelineSet::new([&pipeline; PATH_TRACE_STAGE_COUNT]);

    let output_ref = output_lease.as_ref();
    assert!(matches!(
        PathTraceStageCommand::for_dispatch(
            &plan,
            plan.dispatches().len(),
            &pipelines,
            output_ref,
            &[],
            vk::ShaderStageFlags::COMPUTE,
            &[],
        ),
        Err(PathTraceExecutionError::DispatchIndexOutOfRange)
    ));
    let malformed_push_constants = [1_u8, 2, 3];
    let mismatched_ref = other_lease.as_ref();
    let mismatched_commands: Vec<_> = plan
        .dispatches()
        .iter()
        .enumerate()
        .map(|(index, _dispatch)| {
            PathTraceStageCommand::for_dispatch(
                &plan,
                index,
                &pipelines,
                if index + 1 == plan.dispatches().len() {
                    mismatched_ref
                } else {
                    output_ref
                },
                &push_constants,
                vk::ShaderStageFlags::COMPUTE,
                &accesses,
            )
            .expect("construct command from planned dispatch")
        })
        .collect();
    let mut rejected_buffer = command_pool
        .allocate_primary()
        .expect("allocate mismatch-validation command buffer");
    let mut rejected_recording = rejected_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin mismatch-validation recording");
    assert!(matches!(
        coordinator.record(&plan, &mismatched_commands, &mut rejected_recording),
        Err(PathTraceExecutionError::DescriptorResourceMismatch)
    ));
    let alternate_descriptor_ref = alternate_lease.as_ref();
    let alternate_descriptor_commands: Vec<_> = plan
        .dispatches()
        .iter()
        .enumerate()
        .map(|(index, _dispatch)| {
            PathTraceStageCommand::for_dispatch(
                &plan,
                index,
                &pipelines,
                alternate_descriptor_ref,
                &push_constants,
                vk::ShaderStageFlags::COMPUTE,
                &accesses,
            )
            .expect("construct alternate descriptor command")
        })
        .collect();
    assert!(matches!(
        coordinator.record(
            &plan,
            &alternate_descriptor_commands,
            &mut rejected_recording
        ),
        Err(PathTraceExecutionError::DescriptorLayoutMismatch)
    ));
    let missing_push_commands: Vec<_> = plan
        .dispatches()
        .iter()
        .enumerate()
        .map(|(index, _dispatch)| {
            PathTraceStageCommand::for_dispatch(
                &plan,
                index,
                &pipelines,
                output_ref,
                &[],
                vk::ShaderStageFlags::COMPUTE,
                &accesses,
            )
            .expect("construct missing-push command")
        })
        .collect();
    assert!(matches!(
        coordinator.record(&plan, &missing_push_commands, &mut rejected_recording),
        Err(PathTraceExecutionError::InvalidPushConstants)
    ));
    drop(missing_push_commands);

    let malformed_push_commands: Vec<_> = plan
        .dispatches()
        .iter()
        .enumerate()
        .map(|(index, _dispatch)| {
            PathTraceStageCommand::for_dispatch(
                &plan,
                index,
                &pipelines,
                output_ref,
                if index + 1 == plan.dispatches().len() {
                    &malformed_push_constants
                } else {
                    &push_constants
                },
                vk::ShaderStageFlags::COMPUTE,
                &accesses,
            )
            .expect("construct malformed-push command")
        })
        .collect();
    assert!(matches!(
        coordinator.record(&plan, &malformed_push_commands, &mut rejected_recording),
        Err(PathTraceExecutionError::InvalidPushConstants)
    ));
    // Submit the rejected recording after publishing any hypothetical earlier
    // writes. The final read below proves preflight prevented partial execution.
    rejected_recording
        .pipeline_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[BufferBarrier {
                buffer: &output,
                source_access: vk::AccessFlags::SHADER_WRITE,
                destination_access: vk::AccessFlags::HOST_READ,
                offset: 0,
                size: vk::WHOLE_SIZE,
            }],
            &[],
        )
        .expect("publish any rejected-recording writes for the regression check");
    let rejected_executable = rejected_recording
        .end()
        .expect("finish rejected command recording");
    let mut rejected_submission = queue
        .submit(rejected_executable, &[], &[], &[])
        .expect("submit rejected command recording");
    assert_eq!(
        rejected_submission
            .wait(u64::MAX)
            .expect("wait for rejected recording fence"),
        z_ideal_renderer::FenceWaitResult::Signaled
    );
    drop(rejected_submission);
    drop(mismatched_commands);
    drop(alternate_descriptor_commands);
    drop(malformed_push_commands);

    let commands: Vec<_> = plan
        .dispatches()
        .iter()
        .enumerate()
        .map(|(index, _dispatch)| {
            PathTraceStageCommand::for_dispatch(
                &plan,
                index,
                &pipelines,
                output_ref,
                &push_constants,
                vk::ShaderStageFlags::COMPUTE,
                &accesses,
            )
            .expect("construct planned command")
        })
        .collect();
    let mut command_buffer = command_pool
        .allocate_primary()
        .expect("allocate coordinator command buffer");
    let mut recording = command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin coordinator recording");
    recording
        .pipeline_barrier(
            vk::PipelineStageFlags::HOST,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[BufferBarrier {
                buffer: &output,
                source_access: vk::AccessFlags::HOST_WRITE,
                destination_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                offset: 0,
                size: vk::WHOLE_SIZE,
            }],
            &[],
        )
        .expect("publish host initialization to compute");
    coordinator
        .record(&plan, &commands, &mut recording)
        .expect("record all planned compute stages and their barriers");
    recording
        .pipeline_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[BufferBarrier {
                buffer: &output,
                source_access: vk::AccessFlags::SHADER_WRITE,
                destination_access: vk::AccessFlags::HOST_READ,
                offset: 0,
                size: vk::WHOLE_SIZE,
            }],
            &[],
        )
        .expect("publish final compute output to host");
    let executable = recording.end().expect("finish coordinator command buffer");
    let mut submission = queue
        .submit(executable, &[], &[], &[])
        .expect("submit fence-backed coordinator work");
    assert_eq!(
        submission
            .wait(u64::MAX)
            .expect("wait for coordinator fence"),
        z_ideal_renderer::FenceWaitResult::Signaled
    );

    drop(submission);
    drop(commands);
    drop(output_lease);
    drop(other_lease);
    drop(alternate_lease);

    let mut actual = [0_u8; 4];
    output.read(0, &mut actual).expect("read completed output");
    assert_eq!(
        u32::from_ne_bytes(actual),
        u32::try_from(plan.dispatches().len()).expect("dispatch count fits u32")
    );
    device
        .wait_idle()
        .expect("wait before validation inspection");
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

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn coordinator_tracks_storage_image_write_hazards_and_descriptor_identity() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal path trace image hazard validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue = VulkanQueue::compute(&device).expect("select compute queue");
    let command_pool =
        VulkanCommandPool::new_for_queue(&device, &queue, CommandPoolConfig::default())
            .expect("create compute command pool");

    let mut output = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: 4,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("allocate output buffer");
    output
        .write(0, &0_u32.to_ne_bytes())
        .expect("initialize output");
    let image = VulkanImage::new(
        &device,
        ImageConfig {
            image_type: vk::ImageType::TYPE_2D,
            extent: vk::Extent3D {
                width: 1,
                height: 1,
                depth: 1,
            },
            format: vk::Format::R8G8B8A8_UNORM,
            mip_levels: 1,
            array_layers: 1,
            samples: vk::SampleCountFlags::TYPE_1,
            tiling: vk::ImageTiling::OPTIMAL,
            usage: vk::ImageUsageFlags::STORAGE,
            flags: vk::ImageCreateFlags::empty(),
        },
    )
    .expect("allocate storage image");
    let image_view = image
        .create_view(ImageViewConfig::default())
        .expect("create image view");

    let descriptor_layout = VulkanDescriptorSetLayout::new(
        &device,
        DescriptorSetLayoutConfig {
            bindings: vec![
                DescriptorBinding {
                    binding: 0,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                },
                DescriptorBinding {
                    binding: 1,
                    descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                },
                DescriptorBinding {
                    binding: 2,
                    descriptor_type: vk::DescriptorType::SAMPLER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                },
            ],
        },
    )
    .expect("create buffer and storage-image descriptor layout");
    let descriptor_pool = VulkanDescriptorPool::new(
        &device,
        DescriptorPoolConfig {
            max_sets: 1,
            pool_sizes: vec![
                DescriptorPoolSize {
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                },
                DescriptorPoolSize {
                    descriptor_type: vk::DescriptorType::STORAGE_IMAGE,
                    descriptor_count: 1,
                },
                DescriptorPoolSize {
                    descriptor_type: vk::DescriptorType::SAMPLER,
                    descriptor_count: 1,
                },
            ],
        },
    )
    .expect("create descriptor pool");
    let mut descriptor_set = descriptor_pool
        .allocate_set(&descriptor_layout)
        .expect("allocate descriptor set");
    let sampler = VulkanSampler::new(&device, SamplerConfig::default())
        .expect("create sampler for descriptor identity tracking");
    let descriptor_lease = descriptor_set
        .write_descriptors(&[
            DescriptorResourceWrite::Buffer(BufferDescriptorWrite {
                binding: 0,
                array_element: 0,
                buffer: &output,
                offset: 0,
                range: vk::WHOLE_SIZE,
            }),
            DescriptorResourceWrite::Image(ImageDescriptorWrite {
                binding: 1,
                array_element: 0,
                view: &image_view,
                sampler: None,
                image_layout: vk::ImageLayout::GENERAL,
            }),
            DescriptorResourceWrite::Sampler(SamplerDescriptorWrite {
                binding: 2,
                array_element: 0,
                sampler: &sampler,
            }),
        ])
        .expect("write storage-buffer, storage-image, and sampler descriptors");

    let shader_source = r#"
#version 450
layout(local_size_x = 1) in;
layout(set = 0, binding = 0, std430) buffer Output { uint value; } output_data;
layout(set = 0, binding = 1, rgba8) uniform writeonly image2D target_image;
layout(push_constant) uniform Parameters { uint increment; } parameters;
void main() {
    output_data.value += parameters.increment;
    imageStore(target_image, ivec2(0), vec4(1.0));
}
"#;
    let shader = VulkanShaderModule::new(
        &device,
        compile_glsl(
            shader_source,
            &ShaderCompileConfig::new(ShaderStage::Compute),
        )
        .expect("compile storage-image hazard shader"),
    )
    .expect("create shader module");
    let push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(4)];
    let pipeline_layout = VulkanPipelineLayout::new(&device, &[&descriptor_layout], &push_range)
        .expect("create pipeline layout");
    let pipeline = VulkanComputePipeline::new(&pipeline_layout, &shader)
        .expect("create storage-image pipeline");

    let plan = PathTraceDispatchPlan::new(
        1,
        PathTraceConfig::new(0, None).expect("valid terminal-only trace config"),
    )
    .expect("build terminal path plan");
    let accesses = [PathTraceResourceAccess::read_write(&output)];
    let image_accesses = [PathTraceImageAccess::write(
        &image_view,
        vk::ImageLayout::GENERAL,
    )];
    let push_constants = 1_u32.to_ne_bytes();
    let pipelines = PathTracePipelineSet::new([&pipeline; PATH_TRACE_STAGE_COUNT]);
    let descriptor_ref = descriptor_lease.as_ref();
    assert_eq!(descriptor_ref.image_view_ids().len(), 1);
    assert_eq!(descriptor_ref.sampler_ids().len(), 1);
    let sampler_accesses = [z_ideal_runtime::PathTraceSamplerAccess::new(&sampler)];
    let commands: Vec<_> = plan
        .dispatches()
        .iter()
        .enumerate()
        .map(|(index, _)| {
            PathTraceStageCommand::for_dispatch(
                &plan,
                index,
                &pipelines,
                descriptor_ref,
                &push_constants,
                vk::ShaderStageFlags::COMPUTE,
                &accesses,
            )
            .expect("construct stage command")
            .with_image_resources(&image_accesses, &sampler_accesses)
        })
        .collect();

    let mut command_buffer = command_pool
        .allocate_primary()
        .expect("allocate command buffer");
    let mut recording = command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin command recording");
    recording
        .pipeline_barrier(
            vk::PipelineStageFlags::TOP_OF_PIPE,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[],
            &[ImageBarrier {
                image: &image,
                old_layout: vk::ImageLayout::UNDEFINED,
                new_layout: vk::ImageLayout::GENERAL,
                source_access: vk::AccessFlags::empty(),
                destination_access: vk::AccessFlags::SHADER_WRITE,
                aspect: vk::ImageAspectFlags::COLOR,
                base_mip_level: 0,
                level_count: 1,
                base_array_layer: 0,
                layer_count: 1,
            }],
        )
        .expect("transition storage image for compute writes");
    PathTraceExecutionCoordinator
        .record(&plan, &commands, &mut recording)
        .expect("record image hazards between path stages");
    recording
        .pipeline_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::HOST,
            vk::DependencyFlags::empty(),
            &[BufferBarrier {
                buffer: &output,
                source_access: vk::AccessFlags::SHADER_WRITE,
                destination_access: vk::AccessFlags::HOST_READ,
                offset: 0,
                size: vk::WHOLE_SIZE,
            }],
            &[],
        )
        .expect("publish output to host");
    let executable = recording.end().expect("end command recording");
    let mut submission = queue
        .submit(executable, &[], &[], &[])
        .expect("submit path stages");
    assert_eq!(
        submission.wait(u64::MAX).expect("wait for completion"),
        z_ideal_renderer::FenceWaitResult::Signaled
    );
    drop(submission);
    drop(commands);
    drop(descriptor_lease);

    let mut actual = [0_u8; 4];
    output.read(0, &mut actual).expect("read output");
    assert_eq!(
        u32::from_ne_bytes(actual),
        u32::try_from(plan.dispatches().len()).expect("dispatch count fits u32")
    );
    device
        .wait_idle()
        .expect("wait before validation inspection");
    let errors: Vec<_> = instance
        .validation_messages()
        .expect("read validation messages")
        .into_iter()
        .filter(|message| {
            message
                .severity
                .contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        })
        .collect();
    assert!(errors.is_empty(), "Vulkan validation errors: {errors:#?}");
}

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn reflected_stage_descriptor_writer_binds_all_resources_and_retains_them() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal reflected path stage descriptor validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let layouts = z_ideal_runtime::PathTraceDescriptorLayoutSet::compile()
        .expect("compile all path shaders and reflect their interfaces");
    let stage = z_ideal_runtime::PathTraceDispatchStage::BvhRayQuery;
    let stage_layout = VulkanDescriptorSetLayout::new(&device, layouts.layout(stage).clone())
        .expect("create reflected BVH stage layout");
    let pool_config = layouts
        .pool_config(stage, 1)
        .expect("derive descriptor pool capacity");
    let pool =
        VulkanDescriptorPool::new(&device, pool_config).expect("create stage descriptor pool");
    let mut buffers = Vec::new();
    for _ in 0..layouts.layout(stage).bindings.len() {
        buffers.push(
            VulkanBuffer::new(
                &device,
                BufferConfig {
                    size: 64,
                    usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                    memory: BufferMemoryLocation::Readback,
                },
            )
            .expect("allocate stage storage buffer"),
        );
    }
    let roles = [
        z_ideal_runtime::PathTraceBindingRole::Hits,
        z_ideal_runtime::PathTraceBindingRole::Rays,
        z_ideal_runtime::PathTraceBindingRole::PrimitiveIndices,
        z_ideal_runtime::PathTraceBindingRole::Triangles,
        z_ideal_runtime::PathTraceBindingRole::BvhNodes,
    ];
    let semantic_bindings: Vec<_> = roles
        .into_iter()
        .zip(&buffers)
        .map(|(role, buffer)| {
            z_ideal_runtime::PathTraceBufferBinding::after_host_write(role, buffer)
        })
        .collect();
    let stage_resources =
        z_ideal_runtime::PathTraceStageResources::new(stage, &layouts, &semantic_bindings)
            .expect("resolve semantic scene resources into shader binding order");
    assert_eq!(stage_resources.accesses().len(), 5);
    assert_eq!(
        stage_resources.accesses()[4].access(),
        vk::AccessFlags::SHADER_WRITE
    );
    let mut descriptor_set = z_ideal_runtime::VulkanPathTraceStageDescriptorSet::new(
        stage,
        &layouts,
        &pool,
        &stage_layout,
    )
    .expect("allocate descriptor set against reflected stage layout");
    assert_eq!(descriptor_set.stage(), stage);
    let lease = descriptor_set
        .write_stage_resources(&layouts, &stage_resources)
        .expect("write descriptors from validated semantic stage resources");
    assert_eq!(
        lease.retained_buffer_count(),
        stage_resources.accesses().len()
    );
    assert_eq!(lease.retained_image_view_count(), 0);
    assert_eq!(lease.retained_sampler_count(), 0);
    device
        .wait_idle()
        .expect("wait before validation inspection");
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

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn plan_dispatch_automatically_binds_persistent_queue_resources() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal automatic path queue descriptor validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue_resources =
        z_ideal_runtime::VulkanPathQueueResources::new(&device, 4).expect("create path queues");
    let config = PathTraceConfig::new(1, None).expect("valid path configuration");
    let plan = PathTraceDispatchPlan::new(4, config).expect("build dispatch plan");
    let dispatch_index = plan
        .dispatches()
        .iter()
        .position(|dispatch| {
            dispatch.stage == z_ideal_runtime::PathTraceDispatchStage::PathQueueAdvance
        })
        .expect("queue advance stage in plan");
    let dispatch = plan.dispatches()[dispatch_index];
    let stage = dispatch.stage;
    let layouts = z_ideal_runtime::PathTraceDescriptorLayoutSet::compile()
        .expect("compile all stage shader layouts");
    let stage_resources = z_ideal_runtime::PathTraceStageResources::from_plan_dispatch(
        stage,
        &plan,
        dispatch_index,
        &layouts,
        &queue_resources,
        &[],
    )
    .expect("automatically resolve queue-owned semantic resources");
    let input = queue_resources
        .slot(dispatch.input_ray_buffer)
        .expect("input slot");
    let output = queue_resources
        .slot(dispatch.output_ray_buffer)
        .expect("output slot");
    let accesses = stage_resources.accesses();
    assert_eq!(accesses.len(), 7);
    assert_eq!(
        accesses[0].buffer_id(),
        queue_resources.secondary_rays().handle().as_raw()
    );
    assert_eq!(
        accesses[1].buffer_id(),
        input.throughput().handle().as_raw()
    );
    assert_eq!(
        accesses[2].buffer_id(),
        queue_resources.bounce_radiance().handle().as_raw()
    );
    assert_eq!(accesses[3].buffer_id(), input.radiance().handle().as_raw());
    assert_eq!(accesses[4].buffer_id(), output.rays().handle().as_raw());
    assert_eq!(
        accesses[5].buffer_id(),
        output.throughput().handle().as_raw()
    );
    assert_eq!(accesses[6].buffer_id(), output.radiance().handle().as_raw());

    let layout = VulkanDescriptorSetLayout::new(&device, layouts.layout(stage).clone())
        .expect("create reflected queue-step layout");
    let pool = VulkanDescriptorPool::new(
        &device,
        layouts.pool_config(stage, 1).expect("derive pool capacity"),
    )
    .expect("create descriptor pool");
    let mut descriptor_set =
        z_ideal_runtime::VulkanPathTraceStageDescriptorSet::new(stage, &layouts, &pool, &layout)
            .expect("allocate queue-step descriptor set");
    let lease = descriptor_set
        .write_stage_resources(&layouts, &stage_resources)
        .expect("write descriptors from automatic queue mapping");
    assert_eq!(lease.retained_buffer_count(), 7);
    drop(lease);
    device
        .wait_idle()
        .expect("wait before validation inspection");
    let errors: Vec<_> = instance
        .validation_messages()
        .expect("read validation messages")
        .into_iter()
        .filter(|message| {
            message
                .severity
                .contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        })
        .collect();
    assert!(errors.is_empty(), "Vulkan validation errors: {errors:#?}");
}

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn plan_dispatch_binds_queue_and_scene_resources_for_radiance_combination() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal radiance combination descriptor validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue_resources =
        z_ideal_runtime::VulkanPathQueueResources::new(&device, 4).expect("create path queues");
    let plan = PathTraceDispatchPlan::new(
        4,
        PathTraceConfig::new(1, None).expect("valid path configuration"),
    )
    .expect("build dispatch plan");
    let dispatch_index = plan
        .dispatches()
        .iter()
        .position(|dispatch| {
            dispatch.stage == z_ideal_runtime::PathTraceDispatchStage::PathRadianceAccumulate
        })
        .expect("radiance accumulation stage in plan");
    let stage = z_ideal_runtime::PathTraceDispatchStage::PathRadianceAccumulate;
    let layouts = z_ideal_runtime::PathTraceDescriptorLayoutSet::compile()
        .expect("compile all reflected stage layouts");

    let mut emissive_radiance = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: 4 * 16,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("allocate emissive-hit radiance");
    let mut environment_contributions = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: 4 * 16,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("allocate environment NEE contributions");
    let mut emissive_contributions = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: 4 * 16,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("allocate emissive NEE contributions");
    for buffer in [
        &mut emissive_radiance,
        &mut environment_contributions,
        &mut emissive_contributions,
    ] {
        buffer
            .write(0, &[0; 4 * 16])
            .expect("initialize scene contribution buffer");
    }

    let scene_resources = [
        z_ideal_runtime::PathTraceBufferBinding::after_host_write(
            z_ideal_runtime::PathTraceBindingRole::EmissiveRadiance,
            &emissive_radiance,
        ),
        z_ideal_runtime::PathTraceBufferBinding::after_host_write(
            z_ideal_runtime::PathTraceBindingRole::EnvironmentContributions,
            &environment_contributions,
        ),
        z_ideal_runtime::PathTraceBufferBinding::after_host_write(
            z_ideal_runtime::PathTraceBindingRole::EmissiveContributions,
            &emissive_contributions,
        ),
    ];
    let scene = z_ideal_runtime::PathTraceSceneBindings::new(&scene_resources)
        .expect("assemble shared scene resource map");
    assert_eq!(scene.len(), scene_resources.len());
    let resources = z_ideal_runtime::PathTraceStageResources::from_plan_dispatch_with_scene(
        stage,
        &plan,
        dispatch_index,
        &layouts,
        &queue_resources,
        &scene,
    )
    .expect("resolve queue and caller-owned radiance resources from shared scene map");
    let incomplete_scene = z_ideal_runtime::PathTraceSceneBindings::new(&[])
        .expect("an empty scene map is valid until a stage requires resources");
    assert!(matches!(
        z_ideal_runtime::PathTraceStageResources::from_plan_dispatch_with_scene(
            stage,
            &plan,
            dispatch_index,
            &layouts,
            &queue_resources,
            &incomplete_scene,
        ),
        Err(z_ideal_runtime::PathTraceStageResourcesError::MissingSceneRole)
    ));
    let accesses = resources.accesses();
    assert_eq!(accesses.len(), 6);
    assert_eq!(
        accesses[0].buffer_id(),
        queue_resources.bounce_radiance().handle().as_raw()
    );
    assert_eq!(accesses[1].buffer_id(), emissive_radiance.handle().as_raw());
    assert_eq!(
        accesses[2].buffer_id(),
        environment_contributions.handle().as_raw()
    );
    assert_eq!(
        accesses[3].buffer_id(),
        emissive_contributions.handle().as_raw()
    );
    assert_eq!(
        accesses[4].buffer_id(),
        queue_resources
            .slot(0)
            .expect("input slot")
            .throughput()
            .handle()
            .as_raw()
    );
    assert_eq!(
        accesses[5].buffer_id(),
        queue_resources
            .slot(0)
            .expect("input slot")
            .radiance()
            .handle()
            .as_raw()
    );
    assert_eq!(
        accesses[5].access(),
        vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE
    );

    let duplicate_scene = [scene_resources[0], scene_resources[0]];
    assert!(matches!(
        z_ideal_runtime::PathTraceSceneBindings::new(&duplicate_scene),
        Err(z_ideal_runtime::PathTraceStageResourcesError::DuplicateSceneRole)
    ));
    let queue_override = [z_ideal_runtime::PathTraceBufferBinding::new(
        z_ideal_runtime::PathTraceBindingRole::Rays,
        queue_resources.slot(0).expect("queue slot").rays(),
    )];
    assert!(matches!(
        z_ideal_runtime::PathTraceSceneBindings::new(&queue_override),
        Err(z_ideal_runtime::PathTraceStageResourcesError::QueueOwnedSceneRole)
    ));

    let layout = VulkanDescriptorSetLayout::new(&device, layouts.layout(stage).clone())
        .expect("create reflected radiance accumulation layout");
    let pool = VulkanDescriptorPool::new(
        &device,
        layouts.pool_config(stage, 1).expect("derive pool capacity"),
    )
    .expect("create descriptor pool");
    let mut descriptor_set =
        z_ideal_runtime::VulkanPathTraceStageDescriptorSet::new(stage, &layouts, &pool, &layout)
            .expect("allocate radiance accumulation descriptor set");
    let lease = descriptor_set
        .write_stage_resources(&layouts, &resources)
        .expect("write reflected radiance accumulation descriptors");
    assert_eq!(lease.retained_buffer_count(), 6);
    drop(lease);
    device
        .wait_idle()
        .expect("wait before validation inspection");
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

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn radiance_accumulation_compute_matches_cpu_reference_for_terminal_and_nonterminal_bounces() {
    use z_ideal_renderer::{FenceWaitResult, VulkanShaderModule};
    use z_ideal_runtime::{
        PathRadianceAccumulateParameters, compile_path_radiance_accumulate_shader,
    };

    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal radiance accumulation numerical validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue = VulkanQueue::compute(&device).expect("select compute queue");
    let pool = VulkanCommandPool::new_for_queue(&device, &queue, CommandPoolConfig::default())
        .expect("create compute command pool");

    let bounce = [[0.5_f32, 0.25, 0.125, 0.0], [0.2, 0.4, 0.6, 0.0]];
    let emissive = [[1.0_f32, 0.5, 0.25, 1.0], [0.0, 1.0, 0.5, 1.0]];
    let env = [[0.25_f32, 0.5, 0.75, 1.0], [0.1, 0.2, 0.3, 1.0]];
    let nee = [[0.125_f32, 0.25, 0.5, 1.0], [0.3, 0.2, 0.1, 1.0]];
    let throughput = [[2.0_f32, 0.5, 1.5, 0.0], [0.25, 3.0, 2.0, 0.0]];
    let initial = [[0.1_f32, 0.2, 0.3, 0.0], [1.0, 0.5, 0.25, 0.0]];
    let encode = |records: &[[f32; 4]]| -> Vec<u8> {
        records
            .iter()
            .flat_map(|r| r.iter().flat_map(|v| v.to_ne_bytes()))
            .collect()
    };
    let make_upload = |bytes: &[u8]| {
        let mut b = VulkanBuffer::new(
            &device,
            BufferConfig {
                size: bytes.len() as u64,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                memory: BufferMemoryLocation::Upload,
            },
        )
        .expect("allocate input");
        b.write(0, bytes).expect("write input");
        b
    };
    let bounce_b = make_upload(&encode(&bounce));
    let emissive_b = make_upload(&encode(&emissive));
    let env_b = make_upload(&encode(&env));
    let nee_b = make_upload(&encode(&nee));
    let throughput_b = make_upload(&encode(&throughput));
    let mut radiance_b = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: 32,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("allocate radiance readback");

    let layout = VulkanDescriptorSetLayout::new(
        &device,
        DescriptorSetLayoutConfig {
            bindings: (0..6)
                .map(|binding| DescriptorBinding {
                    binding,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                })
                .collect(),
        },
    )
    .expect("create descriptor layout");
    let descriptor_pool = VulkanDescriptorPool::new(
        &device,
        DescriptorPoolConfig {
            max_sets: 1,
            pool_sizes: vec![DescriptorPoolSize {
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 6,
            }],
        },
    )
    .expect("create descriptor pool");
    let mut set = descriptor_pool
        .allocate_set(&layout)
        .expect("allocate descriptor set");
    let shader = VulkanShaderModule::new(
        &device,
        compile_path_radiance_accumulate_shader().expect("compile radiance accumulator"),
    )
    .expect("create shader module");
    let push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let pipeline_layout = VulkanPipelineLayout::new(&device, &[&layout], &push_range)
        .expect("create pipeline layout");
    let pipeline =
        VulkanComputePipeline::new(&pipeline_layout, &shader).expect("create compute pipeline");

    for include_bounce in [0_u32, 1] {
        radiance_b
            .write(0, &encode(&initial))
            .expect("reset radiance");
        let lease = set
            .write_buffer_descriptors(&[
                BufferDescriptorWrite {
                    binding: 0,
                    array_element: 0,
                    buffer: &bounce_b,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                },
                BufferDescriptorWrite {
                    binding: 1,
                    array_element: 0,
                    buffer: &emissive_b,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                },
                BufferDescriptorWrite {
                    binding: 2,
                    array_element: 0,
                    buffer: &env_b,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                },
                BufferDescriptorWrite {
                    binding: 3,
                    array_element: 0,
                    buffer: &nee_b,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                },
                BufferDescriptorWrite {
                    binding: 4,
                    array_element: 0,
                    buffer: &throughput_b,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                },
                BufferDescriptorWrite {
                    binding: 5,
                    array_element: 0,
                    buffer: &radiance_b,
                    offset: 0,
                    range: vk::WHOLE_SIZE,
                },
            ])
            .expect("write descriptors");
        let mut command = pool.allocate_primary().expect("allocate command buffer");
        let mut recording = command
            .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
            .expect("begin command recording");
        let input_barriers = [&bounce_b, &emissive_b, &env_b, &nee_b, &throughput_b]
            .into_iter()
            .map(|buffer| BufferBarrier {
                buffer,
                source_access: vk::AccessFlags::HOST_WRITE,
                destination_access: vk::AccessFlags::SHADER_READ,
                offset: 0,
                size: vk::WHOLE_SIZE,
            })
            .chain(std::iter::once(BufferBarrier {
                buffer: &radiance_b,
                source_access: vk::AccessFlags::HOST_WRITE,
                destination_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
                offset: 0,
                size: vk::WHOLE_SIZE,
            }))
            .collect::<Vec<_>>();
        recording
            .pipeline_barrier(
                vk::PipelineStageFlags::HOST,
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::DependencyFlags::empty(),
                &input_barriers,
                &[],
            )
            .expect("publish host writes");
        recording
            .bind_compute_pipeline(&pipeline)
            .expect("bind pipeline");
        recording
            .bind_descriptor_sets(
                vk::PipelineBindPoint::COMPUTE,
                &pipeline_layout,
                0,
                &[lease.as_ref()],
                &[],
            )
            .expect("bind descriptor set");
        let p = PathRadianceAccumulateParameters {
            path_count: 2,
            include_bounce_radiance: include_bounce,
            reserved: [0; 2],
        };
        let push = [
            p.path_count.to_ne_bytes(),
            p.include_bounce_radiance.to_ne_bytes(),
            p.reserved[0].to_ne_bytes(),
            p.reserved[1].to_ne_bytes(),
        ]
        .concat();
        recording
            .push_constants(
                vk::PipelineBindPoint::COMPUTE,
                &pipeline_layout,
                vk::ShaderStageFlags::COMPUTE,
                0,
                &push,
            )
            .expect("push parameters");
        recording.dispatch(1, 1, 1).expect("dispatch accumulator");
        recording
            .pipeline_barrier(
                vk::PipelineStageFlags::COMPUTE_SHADER,
                vk::PipelineStageFlags::HOST,
                vk::DependencyFlags::empty(),
                &[BufferBarrier {
                    buffer: &radiance_b,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::HOST_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                }],
                &[],
            )
            .expect("publish shader result");
        let executable = recording.end().expect("end recording");
        let mut submission = queue
            .submit(executable, &[], &[], &[])
            .expect("submit compute");
        assert_eq!(
            submission.wait(u64::MAX).expect("wait for compute"),
            FenceWaitResult::Signaled
        );
        drop(submission);
        drop(lease);

        let mut actual_bytes = [0_u8; 32];
        radiance_b
            .read(0, &mut actual_bytes)
            .expect("read radiance");
        for i in 0..2 {
            for c in 0..3 {
                let offset = i * 16 + c * 4;
                let actual =
                    f32::from_ne_bytes(actual_bytes[offset..offset + 4].try_into().unwrap());
                let mut expected =
                    initial[i][c] + throughput[i][c] * (emissive[i][c] + env[i][c] + nee[i][c]);
                if include_bounce == 1 {
                    expected += throughput[i][c] * bounce[i][c];
                }
                assert!(
                    (actual - expected).abs() < 1.0e-5,
                    "terminal flag {include_bounce}, path {i}, channel {c}: {actual} != {expected}"
                );
            }
            let alpha =
                f32::from_ne_bytes(actual_bytes[i * 16 + 12..i * 16 + 16].try_into().unwrap());
            assert_eq!(alpha, 0.0);
        }
    }
    device
        .wait_idle()
        .expect("wait before validation inspection");
    let errors: Vec<_> = instance
        .validation_messages()
        .expect("read validation messages")
        .into_iter()
        .filter(|m| {
            m.severity
                .contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        })
        .collect();
    assert!(errors.is_empty(), "Vulkan validation errors: {errors:#?}");
}

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn plan_allocates_retained_descriptor_sets_for_every_dispatch() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal complete path descriptor arena validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let config = PathTraceConfig::new(2, Some(1)).expect("valid path configuration");
    let plan = PathTraceDispatchPlan::new(64, config).expect("build full multi-bounce plan");
    let layouts = z_ideal_runtime::PathTraceDescriptorLayoutSet::compile()
        .expect("compile all reflected path-stage layouts");
    let vulkan_layouts = layouts
        .create_vulkan_layouts(&device)
        .expect("create all thirteen Vulkan descriptor layouts");
    let pools = z_ideal_runtime::VulkanPathTraceDescriptorPools::new(&device, &layouts, &plan)
        .expect("create exact-capacity descriptor pools for the plan");
    let sets = pools
        .allocate_plan_sets(&layouts, &vulkan_layouts, &plan)
        .expect("allocate one retained descriptor set per dispatch");

    assert_eq!(sets.len(), plan.dispatches().len());
    for (set, dispatch) in sets.iter().zip(plan.dispatches()) {
        assert_eq!(set.stage(), dispatch.stage);
    }
    for stage in z_ideal_runtime::PathTraceDispatchStage::ALL {
        assert_eq!(
            pools.pool(stage).is_some(),
            plan.stage_dispatch_count(stage) != 0,
            "pool presence must exactly match planned stage usage: {stage:?}"
        );
    }

    drop(sets);
    drop(pools);
    drop(vulkan_layouts);
    device
        .wait_idle()
        .expect("wait before validation inspection");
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

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn planned_stages_bind_distinct_random_buffers_for_each_bounce_and_sampling_role() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal bounce-local sample binding validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let plan = PathTraceDispatchPlan::new(
        2,
        PathTraceConfig::new(2, Some(1)).expect("valid two-bounce roulette plan"),
    )
    .expect("build multi-bounce dispatch plan");
    let queues = VulkanPathQueueResources::new_for_plan(&device, &plan)
        .expect("allocate one independent sample set per planned bounce");
    assert_eq!(queues.bounce_sample_count(), 3);
    let layouts = z_ideal_runtime::PathTraceDescriptorLayoutSet::compile()
        .expect("compile reflected stage layouts");
    let queue_roles = [
        z_ideal_runtime::PathTraceBindingRole::EnvironmentRandomSamples,
        z_ideal_runtime::PathTraceBindingRole::EmissiveRandomSamples,
        z_ideal_runtime::PathTraceBindingRole::BsdfRandomSamples,
        z_ideal_runtime::PathTraceBindingRole::RouletteRandomSamples,
        z_ideal_runtime::PathTraceBindingRole::Rays,
        z_ideal_runtime::PathTraceBindingRole::PreviousVertices,
        z_ideal_runtime::PathTraceBindingRole::BounceRadiance,
        z_ideal_runtime::PathTraceBindingRole::RadianceSamples,
        z_ideal_runtime::PathTraceBindingRole::SecondaryRays,
        z_ideal_runtime::PathTraceBindingRole::CurrentThroughput,
        z_ideal_runtime::PathTraceBindingRole::CurrentRadiance,
        z_ideal_runtime::PathTraceBindingRole::NextRays,
        z_ideal_runtime::PathTraceBindingRole::NextThroughput,
        z_ideal_runtime::PathTraceBindingRole::NextRadiance,
        z_ideal_runtime::PathTraceBindingRole::InputRays,
        z_ideal_runtime::PathTraceBindingRole::InputThroughput,
        z_ideal_runtime::PathTraceBindingRole::InputRadiance,
        z_ideal_runtime::PathTraceBindingRole::OutputRays,
        z_ideal_runtime::PathTraceBindingRole::OutputThroughput,
        z_ideal_runtime::PathTraceBindingRole::OutputRadiance,
    ];
    let mut scene_roles = Vec::new();
    for stage in PathTraceDispatchStage::ALL {
        for binding in z_ideal_runtime::path_trace_stage_bindings(stage) {
            if !queue_roles.contains(&binding.role) && !scene_roles.contains(&binding.role) {
                scene_roles.push(binding.role);
            }
        }
    }
    let mut scene_buffers = Vec::new();
    for _ in &scene_roles {
        let mut buffer = VulkanBuffer::new(
            &device,
            BufferConfig {
                size: 4096,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                memory: BufferMemoryLocation::Readback,
            },
        )
        .expect("allocate scene role buffer");
        buffer
            .write(0, &[0; 4096])
            .expect("initialize scene role buffer");
        scene_buffers.push(buffer);
    }
    let scene_bindings: Vec<_> = scene_roles
        .iter()
        .copied()
        .zip(&scene_buffers)
        .map(|(role, buffer)| {
            z_ideal_runtime::PathTraceBufferBinding::after_host_write(role, buffer)
        })
        .collect();
    let _scene = z_ideal_runtime::PathTraceSceneBindings::new(&scene_bindings)
        .expect("create scene role map for sampling stage descriptors");

    let cases = [
        (
            PathTraceDispatchStage::EnvironmentSample,
            z_ideal_runtime::PathTraceBindingRole::EnvironmentRandomSamples,
        ),
        (
            PathTraceDispatchStage::EmissiveSample,
            z_ideal_runtime::PathTraceBindingRole::EmissiveRandomSamples,
        ),
        (
            PathTraceDispatchStage::SecondaryBounce,
            z_ideal_runtime::PathTraceBindingRole::BsdfRandomSamples,
        ),
        (
            PathTraceDispatchStage::RussianRoulette,
            z_ideal_runtime::PathTraceBindingRole::RouletteRandomSamples,
        ),
    ];
    for (stage, role) in cases {
        let mut ids = Vec::new();
        for (dispatch_index, dispatch) in plan.dispatches().iter().enumerate() {
            if dispatch.stage != stage {
                continue;
            }
            let resources =
                z_ideal_runtime::PathTraceStageResources::from_plan_dispatch_with_scene(
                    stage,
                    &plan,
                    dispatch_index,
                    &layouts,
                    &queues,
                    &_scene,
                )
                .expect("resolve the bounce-local random input automatically");
            let binding_index = z_ideal_runtime::path_trace_stage_bindings(stage)
                .iter()
                .position(|binding| binding.role == role)
                .expect("stage has its dedicated random role");
            let expected = match role {
                z_ideal_runtime::PathTraceBindingRole::EnvironmentRandomSamples => {
                    queues.environment_samples_for_bounce(dispatch.bounce_index)
                }
                z_ideal_runtime::PathTraceBindingRole::EmissiveRandomSamples => {
                    queues.emissive_samples_for_bounce(dispatch.bounce_index)
                }
                z_ideal_runtime::PathTraceBindingRole::BsdfRandomSamples => {
                    queues.bsdf_samples_for_bounce(dispatch.bounce_index)
                }
                z_ideal_runtime::PathTraceBindingRole::RouletteRandomSamples => {
                    queues.roulette_samples_for_bounce(dispatch.bounce_index)
                }
                _ => unreachable!("test case only contains random roles"),
            }
            .expect("sample buffer exists for every planned bounce");
            assert_eq!(
                resources.accesses()[binding_index].buffer_id(),
                expected.handle().as_raw()
            );
            ids.push(expected.handle().as_raw());
        }
        ids.sort_unstable();
        ids.dedup();
        assert_eq!(
            ids.len(),
            if matches!(
                stage,
                PathTraceDispatchStage::EnvironmentSample | PathTraceDispatchStage::EmissiveSample
            ) {
                3
            } else {
                2
            },
            "{stage:?} must use distinct buffers at every bounce"
        );
    }
    device
        .wait_idle()
        .expect("wait before validation inspection");
    let errors: Vec<_> = instance
        .validation_messages()
        .expect("read validation messages")
        .into_iter()
        .filter(|message| {
            message
                .severity
                .contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        })
        .collect();
    assert!(errors.is_empty(), "Vulkan validation errors: {errors:#?}");
}

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn creates_and_retains_all_stage_shader_modules_layouts_and_pipelines() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal complete path pipeline registry validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let reflected_layouts = z_ideal_runtime::PathTraceDescriptorLayoutSet::compile()
        .expect("compile all stage shaders and descriptor reflections");
    let descriptor_layouts = reflected_layouts
        .create_vulkan_layouts(&device)
        .expect("create all stage descriptor layouts");
    let shader_modules = z_ideal_runtime::compile_path_trace_shader_modules(&device)
        .expect("compile and create all stage shader modules");
    let pipeline_layouts = reflected_layouts
        .create_pipeline_layouts(&device, &descriptor_layouts, &shader_modules)
        .expect("create all stage pipeline layouts from reflected push constants");
    let pipelines =
        z_ideal_runtime::VulkanPathTracePipelines::new(&pipeline_layouts, &shader_modules)
            .expect("create and retain all thirteen stage compute pipelines");
    let _registry = pipelines.registry();

    drop(pipelines);
    drop(pipeline_layouts);
    drop(shader_modules);
    drop(descriptor_layouts);
    device
        .wait_idle()
        .expect("wait before validation inspection");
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

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn records_complete_multibounce_plan_with_real_stage_pipelines_and_scene_descriptors() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal complete multi-bounce path recording validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue = VulkanQueue::compute(&device).expect("select compute queue");
    let command_pool =
        VulkanCommandPool::new_for_queue(&device, &queue, CommandPoolConfig::default())
            .expect("create compute command pool");

    let config = PathTraceConfig::new(2, Some(1)).expect("valid multi-bounce configuration");
    let plan = PathTraceDispatchPlan::new(64, config).expect("build complete multi-bounce plan");
    let reflected_layouts = z_ideal_runtime::PathTraceDescriptorLayoutSet::compile()
        .expect("compile all stage descriptor interfaces");
    let descriptor_layouts = reflected_layouts
        .create_vulkan_layouts(&device)
        .expect("create all stage descriptor layouts");
    let shader_modules = z_ideal_runtime::compile_path_trace_shader_modules(&device)
        .expect("compile all stage shader modules");
    let pipeline_layouts = reflected_layouts
        .create_pipeline_layouts(&device, &descriptor_layouts, &shader_modules)
        .expect("create all reflected pipeline layouts");
    let pipelines =
        z_ideal_runtime::VulkanPathTracePipelines::new(&pipeline_layouts, &shader_modules)
            .expect("create all stage pipelines");
    let pipeline_registry = pipelines.registry();
    let descriptor_pools =
        z_ideal_runtime::VulkanPathTraceDescriptorPools::new(&device, &reflected_layouts, &plan)
            .expect("create plan-sized stage descriptor pools");
    let mut descriptor_sets = descriptor_pools
        .allocate_plan_sets(&reflected_layouts, &descriptor_layouts, &plan)
        .expect("allocate every planned stage descriptor set");
    let mut queues = z_ideal_runtime::VulkanPathQueueResources::new_for_plan(&device, &plan)
        .expect("allocate persistent ping-pong queues and per-bounce sample buffers");
    for bounce_index in 0..queues.bounce_sample_count() {
        queues
            .generate_and_write_bounce_samples(7, bounce_index)
            .expect("upload deterministic random inputs for each planned bounce");
    }

    let queue_owned_roles = [
        z_ideal_runtime::PathTraceBindingRole::EnvironmentRandomSamples,
        z_ideal_runtime::PathTraceBindingRole::EmissiveRandomSamples,
        z_ideal_runtime::PathTraceBindingRole::BsdfRandomSamples,
        z_ideal_runtime::PathTraceBindingRole::RouletteRandomSamples,
        z_ideal_runtime::PathTraceBindingRole::Rays,
        z_ideal_runtime::PathTraceBindingRole::PreviousVertices,
        z_ideal_runtime::PathTraceBindingRole::BounceRadiance,
        z_ideal_runtime::PathTraceBindingRole::RadianceSamples,
        z_ideal_runtime::PathTraceBindingRole::SecondaryRays,
        z_ideal_runtime::PathTraceBindingRole::CurrentThroughput,
        z_ideal_runtime::PathTraceBindingRole::CurrentRadiance,
        z_ideal_runtime::PathTraceBindingRole::NextRays,
        z_ideal_runtime::PathTraceBindingRole::NextThroughput,
        z_ideal_runtime::PathTraceBindingRole::NextRadiance,
        z_ideal_runtime::PathTraceBindingRole::InputRays,
        z_ideal_runtime::PathTraceBindingRole::InputThroughput,
        z_ideal_runtime::PathTraceBindingRole::InputRadiance,
        z_ideal_runtime::PathTraceBindingRole::OutputRays,
        z_ideal_runtime::PathTraceBindingRole::OutputThroughput,
        z_ideal_runtime::PathTraceBindingRole::OutputRadiance,
    ];
    let mut scene_roles = Vec::new();
    for stage in z_ideal_runtime::PathTraceDispatchStage::ALL {
        for binding in z_ideal_runtime::path_trace_stage_bindings(stage) {
            if !queue_owned_roles.contains(&binding.role) && !scene_roles.contains(&binding.role) {
                scene_roles.push(binding.role);
            }
        }
    }
    let mut scene_buffers = Vec::new();
    scene_buffers
        .try_reserve_exact(scene_roles.len())
        .expect("reserve scene buffer owners");
    for _role in &scene_roles {
        let mut buffer = VulkanBuffer::new(
            &device,
            BufferConfig {
                size: 4096,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                memory: BufferMemoryLocation::Readback,
            },
        )
        .expect("allocate scene storage buffer");
        buffer
            .write(0, &[0; 4096])
            .expect("initialize scene storage buffer");
        scene_buffers.push(buffer);
    }
    let scene_bindings: Vec<_> = scene_roles
        .iter()
        .copied()
        .zip(&scene_buffers)
        .map(|(role, buffer)| {
            z_ideal_runtime::PathTraceBufferBinding::after_host_write(role, buffer)
        })
        .collect();
    let scene = z_ideal_runtime::PathTraceSceneBindings::new(&scene_bindings)
        .expect("validate complete shared scene resource map");

    let mut stage_resources = Vec::new();
    stage_resources
        .try_reserve_exact(plan.dispatches().len())
        .expect("reserve per-dispatch resource metadata");
    for (dispatch_index, dispatch) in plan.dispatches().iter().enumerate() {
        stage_resources.push(
            z_ideal_runtime::PathTraceStageResources::from_plan_dispatch_with_scene(
                dispatch.stage,
                &plan,
                dispatch_index,
                &reflected_layouts,
                &queues,
                &scene,
            )
            .expect("resolve every dispatch's scene and queue resources"),
        );
    }

    let mut descriptor_leases = Vec::new();
    descriptor_leases
        .try_reserve_exact(descriptor_sets.len())
        .expect("reserve descriptor resource leases");
    for (set, resources) in descriptor_sets.iter_mut().zip(&stage_resources) {
        descriptor_leases.push(
            set.write_stage_resources(&reflected_layouts, resources)
                .expect("write each stage's reflected scene and queue descriptors"),
        );
    }

    let mut push_constants = Vec::new();
    push_constants
        .try_reserve_exact(plan.dispatches().len())
        .expect("reserve per-dispatch push constants");
    for dispatch in plan.dispatches() {
        let shader_index = z_ideal_runtime::PathTraceDispatchStage::ALL
            .iter()
            .position(|stage| *stage == dispatch.stage)
            .expect("planned stage has a shader module");
        let size = shader_modules[shader_index]
            .reflection()
            .push_constant_size
            .unwrap_or(0) as usize;
        push_constants.push(vec![0; size]);
    }

    let commands: Vec<_> = plan
        .dispatches()
        .iter()
        .enumerate()
        .map(|(index, _)| {
            PathTraceStageCommand::for_dispatch(
                &plan,
                index,
                &pipeline_registry,
                descriptor_leases[index].as_ref(),
                &push_constants[index],
                vk::ShaderStageFlags::COMPUTE,
                stage_resources[index].accesses(),
            )
            .expect("construct command from the exact planned stage resources")
        })
        .collect();

    let mut command_buffer = command_pool
        .allocate_primary()
        .expect("allocate complete path-trace command buffer");
    let mut recording = command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin complete path-trace recording");
    PathTraceExecutionCoordinator
        .record(&plan, &commands, &mut recording)
        .expect("record every multi-bounce stage with derived barriers");
    let executable = recording
        .end()
        .expect("finish complete multi-bounce command buffer");
    // The executable owns the recording's descriptor leases and references to
    // every bound pipeline. Keep all external owners in this scope until the
    // queue fence reports completion; dropping the submission then releases
    // those retained references in a known order.
    let mut submission = queue
        .submit(executable, &[], &[], &[])
        .expect("submit the complete multi-bounce command stream");
    assert_eq!(
        submission
            .wait(u64::MAX)
            .expect("wait for full path-trace submission"),
        z_ideal_renderer::FenceWaitResult::Signaled,
        "all planned bounces and terminal accumulation must complete",
    );
    drop(submission);
    drop(commands);
    drop(descriptor_leases);
    drop(descriptor_sets);
    drop(descriptor_pools);
    drop(stage_resources);
    drop(scene);
    drop(scene_bindings);
    drop(scene_buffers);
    drop(queues);
    drop(pipelines);
    drop(pipeline_layouts);
    drop(shader_modules);
    drop(descriptor_layouts);
    device
        .wait_idle()
        .expect("wait before validation inspection");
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

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn uploads_persistent_path_trace_scene_and_builds_semantic_bindings() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal persistent path-trace scene resources".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let triangle = Triangle {
        a: [-1.0, -1.0, 0.0],
        b: [1.0, -1.0, 0.0],
        c: [0.0, 1.0, 0.0],
    };
    let bvh = CpuBvh::build(&[triangle]).expect("build scene BVH");
    let materials = [PathMaterial {
        base_color: [0.7, 0.6, 0.5],
        metallic: 0.1,
        roughness: 0.4,
        emissive: [2.0, 1.0, 0.5],
    }];
    let environment = PathEnvironmentMap::new(2, 1, vec![[0.1, 0.2, 0.3], [0.4, 0.5, 0.6]])
        .expect("create linear HDR environment");

    let scene = VulkanPathTraceSceneResources::upload(&device, &bvh, &materials, &environment)
        .expect("upload immutable path-trace scene resources");
    assert_eq!(scene.material_count(), 1);
    assert_eq!(scene.emitter_count(), 1);
    assert_eq!(scene.environment_dimensions(), [2, 1]);
    assert_eq!(scene.bvh().triangle_count(), 1);
    assert_eq!(scene.bvh().node_count(), 1);
    let bindings = scene.bindings().expect("build validated semantic bindings");
    assert_eq!(bindings.len(), 7);

    let plan = PathTraceDispatchPlan::new(
        2,
        PathTraceConfig::new(1, Some(1)).expect("valid multi-bounce config"),
    )
    .expect("build full dispatch plan");
    let parameter_config =
        PathTraceStageParameterConfig::new(250.0, true).expect("valid stage parameters");
    for (index, dispatch) in plan.dispatches().iter().enumerate() {
        let parameters = path_trace_stage_push_constants(&plan, index, &scene, parameter_config)
            .expect("derive stage-specific push constants");
        assert_eq!(parameters.stage(), dispatch.stage);
        assert_eq!(parameters.as_bytes().len(), 16);
        if dispatch.stage == PathTraceDispatchStage::PathRadianceAccumulate {
            let include_miss = u32::from(
                plan.includes_bounce_radiance(index)
                    .expect("radiance dispatch"),
            );
            assert_eq!(
                u32::from_ne_bytes(parameters.as_bytes()[4..8].try_into().expect("flag bytes")),
                include_miss,
            );
        }
        if dispatch.stage == PathTraceDispatchStage::SecondaryBounce {
            assert_eq!(
                f32::from_ne_bytes(
                    parameters.as_bytes()[8..12]
                        .try_into()
                        .expect("distance bytes")
                ),
                250.0,
            );
        }
        if dispatch.stage == PathTraceDispatchStage::ProgressiveRadianceAccumulation {
            assert_eq!(
                u32::from_ne_bytes(parameters.as_bytes()[4..8].try_into().expect("reset bytes")),
                1,
            );
        }
    }

    device.wait_idle().expect("wait for all scene uploads");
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

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn complete_gpu_two_sample_progressive_radiance_matches_cpu_trace_path_reference() {
    use z_ideal_renderer::{CpuBvh, FenceWaitResult};
    use z_ideal_runtime::{
        PathEnvironmentMap, PathSampler, PathTraceBindingRole, PathTraceBufferBinding,
        PathTraceDescriptorLayoutSet, PathTraceSceneBindings, PathTraceStageParameterConfig,
        PathTraceStageResources, VulkanPathTraceSceneResources, path_trace_stage_push_constants,
        trace_path,
    };

    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal full GPU radiance versus CPU trace_path".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue = VulkanQueue::compute(&device).expect("select compute queue");
    let command_pool =
        VulkanCommandPool::new_for_queue(&device, &queue, CommandPoolConfig::default())
            .expect("create compute command pool");

    let triangles = [Triangle {
        a: [-4.0, -4.0, -2.0],
        b: [0.0, 4.0, -2.0],
        c: [4.0, -4.0, -2.0],
    }];
    let bvh = CpuBvh::build(&triangles).expect("build scene BVH");
    let materials = [PathMaterial {
        base_color: [0.0; 3],
        metallic: 1.0,
        roughness: 0.7,
        emissive: [2.0, 1.0, 0.5],
    }];
    let environment_radiance = [0.25, 0.5, 0.75];
    let environment = PathEnvironmentMap::new(1, 1, vec![environment_radiance])
        .expect("build constant one-texel environment");
    let scene = VulkanPathTraceSceneResources::upload(&device, &bvh, &materials, &environment)
        .expect("upload real BVH, material, and environment scene resources");
    assert_eq!(
        scene.emitter_count(),
        1,
        "uploaded scene must retain its emissive triangle"
    );

    let rays = [
        Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0).expect("first emissive-hit ray"),
        Ray::new([0.5, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0).expect("second emissive-hit ray"),
        Ray::new([5.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0)
            .expect("third environment-miss ray"),
    ];
    let config = PathTraceConfig::new(0, None).expect("zero-scattering path configuration");
    let plan = PathTraceDispatchPlan::new(rays.len() as u32, config).expect("build terminal plan");
    let mut queues = VulkanPathQueueResources::new_for_plan(&device, &plan)
        .expect("allocate path queues and bounce-local random inputs");
    queues
        .write_primary_paths(&rays)
        .expect("upload primary rays and initialize path state");
    queues
        .generate_and_write_bounce_samples(0, 0)
        .expect("upload deterministic sample packet");

    let mut scene_bindings = Vec::new();
    scene_bindings.extend([
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::BvhNodes,
            scene.bvh().nodes(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::Triangles,
            scene.bvh().triangles(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::PrimitiveIndices,
            scene.bvh().primitive_indices(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::Materials,
            scene.materials(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EnvironmentPixels,
            scene.environment_pixels(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EnvironmentCdf,
            scene.environment_cdf(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EmitterIndices,
            scene.emitter_indices(),
        ),
    ]);
    let queue_roles = [
        PathTraceBindingRole::EnvironmentRandomSamples,
        PathTraceBindingRole::EmissiveRandomSamples,
        PathTraceBindingRole::BsdfRandomSamples,
        PathTraceBindingRole::RouletteRandomSamples,
        PathTraceBindingRole::Rays,
        PathTraceBindingRole::PreviousVertices,
        PathTraceBindingRole::BounceRadiance,
        PathTraceBindingRole::RadianceSamples,
        PathTraceBindingRole::SecondaryRays,
        PathTraceBindingRole::CurrentThroughput,
        PathTraceBindingRole::CurrentRadiance,
        PathTraceBindingRole::NextRays,
        PathTraceBindingRole::NextThroughput,
        PathTraceBindingRole::NextRadiance,
        PathTraceBindingRole::InputRays,
        PathTraceBindingRole::InputThroughput,
        PathTraceBindingRole::InputRadiance,
        PathTraceBindingRole::OutputRays,
        PathTraceBindingRole::OutputThroughput,
        PathTraceBindingRole::OutputRadiance,
    ];
    let scene_roles = [
        PathTraceBindingRole::BvhNodes,
        PathTraceBindingRole::Triangles,
        PathTraceBindingRole::PrimitiveIndices,
        PathTraceBindingRole::Materials,
        PathTraceBindingRole::EnvironmentPixels,
        PathTraceBindingRole::EnvironmentCdf,
        PathTraceBindingRole::EmitterIndices,
    ];
    let mut transient_roles = Vec::new();
    for stage in PathTraceDispatchStage::ALL {
        for binding in z_ideal_runtime::path_trace_stage_bindings(stage) {
            if !queue_roles.contains(&binding.role)
                && !scene_roles.contains(&binding.role)
                && !transient_roles.contains(&binding.role)
            {
                transient_roles.push(binding.role);
            }
        }
    }
    let mut transient_buffers = Vec::new();
    for role in &transient_roles {
        let stride = match role {
            PathTraceBindingRole::Hits | PathTraceBindingRole::Accumulations => 32,
            PathTraceBindingRole::EnvironmentSamples | PathTraceBindingRole::EmitterSamples => 64,
            _ => 16,
        };
        let mut buffer = VulkanBuffer::new(
            &device,
            BufferConfig {
                size: rays.len() as u64 * stride,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                memory: BufferMemoryLocation::Readback,
            },
        )
        .expect("allocate invocation storage");
        let initial = vec![0_u8; rays.len() * stride as usize];
        buffer
            .write(0, &initial)
            .expect("initialize invocation storage");
        transient_buffers.push(buffer);
    }
    scene_bindings.extend(
        transient_roles
            .iter()
            .copied()
            .zip(&transient_buffers)
            .map(|(role, buffer)| PathTraceBufferBinding::after_host_write(role, buffer)),
    );
    let scene_map = PathTraceSceneBindings::new(&scene_bindings)
        .expect("assemble complete immutable and invocation resource map");

    let reflected_layouts =
        PathTraceDescriptorLayoutSet::compile().expect("compile all stage layouts");
    let descriptor_layouts = reflected_layouts
        .create_vulkan_layouts(&device)
        .expect("create reflected layouts");
    let shader_modules = z_ideal_runtime::compile_path_trace_shader_modules(&device)
        .expect("compile all path-trace shaders");
    let pipeline_layouts = reflected_layouts
        .create_pipeline_layouts(&device, &descriptor_layouts, &shader_modules)
        .expect("create reflected pipeline layouts");
    let pipelines =
        z_ideal_runtime::VulkanPathTracePipelines::new(&pipeline_layouts, &shader_modules)
            .expect("create all path-trace pipelines");
    let pipeline_registry = pipelines.registry();
    let descriptor_pools =
        z_ideal_runtime::VulkanPathTraceDescriptorPools::new(&device, &reflected_layouts, &plan)
            .expect("create plan-sized descriptor pools");
    let mut descriptor_sets = descriptor_pools
        .allocate_plan_sets(&reflected_layouts, &descriptor_layouts, &plan)
        .expect("allocate descriptors for every planned stage");

    let mut stage_resources = Vec::new();
    for (dispatch_index, dispatch) in plan.dispatches().iter().enumerate() {
        stage_resources.push(
            PathTraceStageResources::from_plan_dispatch_with_scene(
                dispatch.stage,
                &plan,
                dispatch_index,
                &reflected_layouts,
                &queues,
                &scene_map,
            )
            .expect("resolve real scene, queue, and invocation resources"),
        );
    }
    let mut descriptor_leases = Vec::new();
    for (set, resources) in descriptor_sets.iter_mut().zip(&stage_resources) {
        descriptor_leases.push(
            set.write_stage_resources(&reflected_layouts, resources)
                .expect("write reflected stage descriptors"),
        );
    }
    let parameter_config =
        PathTraceStageParameterConfig::new(100.0, true).expect("valid path-trace stage parameters");
    let push_constants: Vec<_> = (0..plan.dispatches().len())
        .map(|index| {
            path_trace_stage_push_constants(&plan, index, &scene, parameter_config)
                .expect("derive stage push constants from the actual plan and scene")
        })
        .collect();
    let commands: Vec<_> = plan
        .dispatches()
        .iter()
        .enumerate()
        .map(|(index, _)| {
            PathTraceStageCommand::for_dispatch(
                &plan,
                index,
                &pipeline_registry,
                descriptor_leases[index].as_ref(),
                push_constants[index].as_bytes(),
                vk::ShaderStageFlags::COMPUTE,
                stage_resources[index].accesses(),
            )
            .expect("construct stage command from matching resources and parameters")
        })
        .collect();

    let mut command_buffer = command_pool
        .allocate_primary()
        .expect("allocate path command buffer");
    let mut recording = command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin path command recording");
    PathTraceExecutionCoordinator
        .record(&plan, &commands, &mut recording)
        .expect("record complete scene-backed GPU path");
    let executable = recording.end().expect("end path command recording");
    let mut submission = queue
        .submit(executable, &[], &[], &[])
        .expect("submit GPU path");
    assert_eq!(
        submission.wait(u64::MAX).expect("wait for path completion"),
        FenceWaitResult::Signaled
    );
    drop(submission);
    // Release the first invocation's leases before reusing its descriptor sets.
    drop(commands);
    drop(descriptor_leases);
    drop(stage_resources);
    drop(scene_map);
    drop(scene_bindings);

    // Generate a second, independently seeded sample for every pixel and reset
    // only per-invocation scratch. Persistent accumulation and resolved buffers
    // intentionally survive this second full path-tracing invocation.
    queues
        .write_primary_paths(&rays)
        .expect("reinitialize primary paths for second sample");
    queues
        .generate_and_write_bounce_samples(1, 0)
        .expect("upload second deterministic sample packet");
    for (role, buffer) in transient_roles.iter().copied().zip(&mut transient_buffers) {
        if matches!(
            role,
            PathTraceBindingRole::Accumulations | PathTraceBindingRole::Resolved
        ) {
            continue;
        }
        let stride = match role {
            PathTraceBindingRole::Hits | PathTraceBindingRole::Accumulations => 32,
            PathTraceBindingRole::EnvironmentSamples | PathTraceBindingRole::EmitterSamples => 64,
            _ => 16,
        };
        buffer
            .write(0, &vec![0_u8; rays.len() * stride])
            .expect("reset per-invocation scratch before second sample");
    }

    // Rebuild the resource map after host-resetting invocation scratch so its
    // initial access declarations describe the second sample's uploads.
    let mut second_scene_bindings = Vec::new();
    second_scene_bindings.extend([
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::BvhNodes,
            scene.bvh().nodes(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::Triangles,
            scene.bvh().triangles(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::PrimitiveIndices,
            scene.bvh().primitive_indices(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::Materials,
            scene.materials(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EnvironmentPixels,
            scene.environment_pixels(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EnvironmentCdf,
            scene.environment_cdf(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EmitterIndices,
            scene.emitter_indices(),
        ),
    ]);
    second_scene_bindings.extend(
        transient_roles
            .iter()
            .copied()
            .zip(&transient_buffers)
            .map(|(role, buffer)| PathTraceBufferBinding::after_host_write(role, buffer)),
    );
    let second_scene_map = PathTraceSceneBindings::new(&second_scene_bindings)
        .expect("assemble second-invocation scene and scratch resource map");

    let mut second_stage_resources = Vec::new();
    for (dispatch_index, dispatch) in plan.dispatches().iter().enumerate() {
        second_stage_resources.push(
            PathTraceStageResources::from_plan_dispatch_with_scene(
                dispatch.stage,
                &plan,
                dispatch_index,
                &reflected_layouts,
                &queues,
                &second_scene_map,
            )
            .expect("resolve second-invocation scene, queue, and scratch resources"),
        );
    }
    let mut second_descriptor_leases = Vec::new();
    for (set, resources) in descriptor_sets.iter_mut().zip(&second_stage_resources) {
        second_descriptor_leases.push(
            set.write_stage_resources(&reflected_layouts, resources)
                .expect("rewrite descriptors for second sample invocation"),
        );
    }
    let second_parameter_config =
        PathTraceStageParameterConfig::new(100.0, false).expect("preserve progressive state");
    let second_push_constants: Vec<_> = (0..plan.dispatches().len())
        .map(|index| {
            path_trace_stage_push_constants(&plan, index, &scene, second_parameter_config)
                .expect("derive second-invocation stage push constants")
        })
        .collect();
    let second_commands: Vec<_> = plan
        .dispatches()
        .iter()
        .enumerate()
        .map(|(index, _)| {
            PathTraceStageCommand::for_dispatch(
                &plan,
                index,
                &pipeline_registry,
                second_descriptor_leases[index].as_ref(),
                second_push_constants[index].as_bytes(),
                vk::ShaderStageFlags::COMPUTE,
                second_stage_resources[index].accesses(),
            )
            .expect("construct second-invocation stage command")
        })
        .collect();
    let accumulation = transient_roles
        .iter()
        .position(|role| *role == PathTraceBindingRole::Accumulations)
        .expect("persistent accumulation state role");
    let resolved = transient_roles
        .iter()
        .position(|role| *role == PathTraceBindingRole::Resolved)
        .expect("resolved radiance output role");
    let mut second_command_buffer = command_pool
        .allocate_primary()
        .expect("allocate second path command buffer");
    let mut second_recording = second_command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin second path command recording");
    second_recording
        .pipeline_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[
                BufferBarrier {
                    buffer: &transient_buffers[accumulation],
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: &transient_buffers[resolved],
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
            ],
            &[],
        )
        .expect("order persistent progressive state across sample submissions");
    PathTraceExecutionCoordinator
        .record(&plan, &second_commands, &mut second_recording)
        .expect("record complete second scene-backed GPU path");
    let second_executable = second_recording
        .end()
        .expect("end second path command recording");
    let mut second_submission = queue
        .submit(second_executable, &[], &[], &[])
        .expect("submit second GPU path sample");
    assert_eq!(
        second_submission
            .wait(u64::MAX)
            .expect("wait for second path completion"),
        FenceWaitResult::Signaled
    );
    drop(second_submission);
    drop(second_commands);
    drop(second_descriptor_leases);
    drop(second_stage_resources);

    // Descriptor and stage-resource borrows are no longer needed after the
    // second fence; release them before reading the persistent host-visible state.
    drop(descriptor_sets);
    drop(descriptor_pools);
    drop(second_scene_map);
    drop(second_scene_bindings);

    let mut resolved_bytes = vec![0_u8; rays.len() * 16];
    transient_buffers[resolved]
        .read(0, &mut resolved_bytes)
        .expect("read back two-sample resolved GPU radiance");
    let mut accumulation_bytes = vec![0_u8; rays.len() * 32];
    transient_buffers[accumulation]
        .read(0, &mut accumulation_bytes)
        .expect("read back persistent two-sample accumulation state");
    for (index, ray) in rays.iter().copied().enumerate() {
        let pixel_index = index as u64;
        let mut cpu_sum = [0.0_f32; 3];
        for sample_index in 0..2_u64 {
            let seed = pixel_index
                .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                .wrapping_add(sample_index);
            let mut sampler = PathSampler::new(seed, pixel_index.wrapping_add(1));
            let cpu = trace_path(
                ray,
                &bvh,
                &materials,
                environment_radiance,
                config,
                &mut sampler,
            )
            .expect("evaluate CPU trace_path sample reference");
            for (sum, value) in cpu_sum.iter_mut().zip(cpu.radiance) {
                *sum += value;
            }
        }
        let state = z_ideal_runtime::decode_radiance_accumulation(
            &accumulation_bytes[index * 32..(index + 1) * 32],
        )
        .expect("decode two-sample accumulation state");
        assert_eq!(
            state.metadata[0], 2,
            "pixel {index} must retain two samples"
        );
        let average = z_ideal_runtime::decode_resolved_radiance(
            &resolved_bytes[index * 16..(index + 1) * 16],
        )
        .expect("decode two-sample resolved radiance");
        for channel in 0..3 {
            let expected_sum = cpu_sum[channel];
            let expected_average = expected_sum * 0.5;
            assert!(
                (state.radiance_sum[channel] - expected_sum).abs() <= 1.0e-4,
                "pixel {index}, channel {channel}: GPU sum {}, CPU sum {expected_sum}",
                state.radiance_sum[channel]
            );
            assert!(
                (average[channel] - expected_average).abs() <= 1.0e-4,
                "pixel {index}, channel {channel}: GPU average {}, CPU average {expected_average}",
                average[channel]
            );
        }
    }

    drop(transient_buffers);
    drop(queues);
    drop(scene);
    drop(pipelines);
    drop(pipeline_layouts);
    drop(shader_modules);
    drop(descriptor_layouts);
    device
        .wait_idle()
        .expect("wait before validation inspection");
    let errors: Vec<_> = instance
        .validation_messages()
        .expect("read validation messages")
        .into_iter()
        .filter(|message| {
            message
                .severity
                .contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        })
        .collect();
    assert!(errors.is_empty(), "Vulkan validation errors: {errors:#?}");
}

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn complete_gpu_secondary_bounce_radiance_matches_cpu_trace_path_reference() {
    use z_ideal_renderer::{CpuBvh, FenceWaitResult};
    use z_ideal_runtime::{
        PathEnvironmentMap, PathSampler, PathTraceBindingRole, PathTraceBufferBinding,
        PathTraceDescriptorLayoutSet, PathTraceSceneBindings, PathTraceStageParameterConfig,
        PathTraceStageResources, VulkanPathTraceSceneResources, path_trace_stage_push_constants,
        trace_path_with_environment_map,
    };

    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal secondary-bounce GPU radiance versus CPU trace_path"
                .to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue = VulkanQueue::compute(&device).expect("select compute queue");
    let command_pool =
        VulkanCommandPool::new_for_queue(&device, &queue, CommandPoolConfig::default())
            .expect("create compute command pool");

    let triangles = [Triangle {
        a: [-4.0, -4.0, -2.0],
        b: [0.0, 4.0, -2.0],
        c: [4.0, -4.0, -2.0],
    }];
    let bvh = CpuBvh::build(&triangles).expect("build scene BVH");
    let materials = [PathMaterial {
        base_color: [0.7, 0.6, 0.5],
        metallic: 0.0,
        roughness: 0.7,
        emissive: [0.0; 3],
    }];
    let environment_radiance = [1.25, 0.8, 0.45];
    let environment = PathEnvironmentMap::new(1, 1, vec![environment_radiance])
        .expect("build constant one-texel environment");
    let scene = VulkanPathTraceSceneResources::upload(&device, &bvh, &materials, &environment)
        .expect("upload real BVH, material, and environment scene resources");
    assert_eq!(
        scene.emitter_count(),
        0,
        "diffuse test scene has no emitters"
    );

    let rays = [
        Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0).expect("first emissive-hit ray"),
        Ray::new([0.5, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0).expect("second emissive-hit ray"),
        Ray::new([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0).expect("third diffuse-hit ray"),
    ];
    let config = PathTraceConfig::new(1, None).expect("one-scattering path configuration");
    let plan =
        PathTraceDispatchPlan::new(rays.len() as u32, config).expect("build two-iteration plan");
    let mut queues = VulkanPathQueueResources::new_for_plan(&device, &plan)
        .expect("allocate path queues and bounce-local random inputs");
    queues
        .write_primary_paths(&rays)
        .expect("upload primary rays and initialize path state");
    queues
        .generate_and_write_bounce_samples(0, 0)
        .expect("upload deterministic primary-bounce sample packet");
    queues
        .generate_and_write_bounce_samples(0, 1)
        .expect("upload deterministic terminal-bounce sample packet");

    let mut scene_bindings = Vec::new();
    scene_bindings.extend([
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::BvhNodes,
            scene.bvh().nodes(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::Triangles,
            scene.bvh().triangles(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::PrimitiveIndices,
            scene.bvh().primitive_indices(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::Materials,
            scene.materials(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EnvironmentPixels,
            scene.environment_pixels(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EnvironmentCdf,
            scene.environment_cdf(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EmitterIndices,
            scene.emitter_indices(),
        ),
    ]);
    let queue_roles = [
        PathTraceBindingRole::EnvironmentRandomSamples,
        PathTraceBindingRole::EmissiveRandomSamples,
        PathTraceBindingRole::BsdfRandomSamples,
        PathTraceBindingRole::RouletteRandomSamples,
        PathTraceBindingRole::Rays,
        PathTraceBindingRole::PreviousVertices,
        PathTraceBindingRole::BounceRadiance,
        PathTraceBindingRole::RadianceSamples,
        PathTraceBindingRole::SecondaryRays,
        PathTraceBindingRole::CurrentThroughput,
        PathTraceBindingRole::CurrentRadiance,
        PathTraceBindingRole::NextRays,
        PathTraceBindingRole::NextThroughput,
        PathTraceBindingRole::NextRadiance,
        PathTraceBindingRole::InputRays,
        PathTraceBindingRole::InputThroughput,
        PathTraceBindingRole::InputRadiance,
        PathTraceBindingRole::OutputRays,
        PathTraceBindingRole::OutputThroughput,
        PathTraceBindingRole::OutputRadiance,
    ];
    let scene_roles = [
        PathTraceBindingRole::BvhNodes,
        PathTraceBindingRole::Triangles,
        PathTraceBindingRole::PrimitiveIndices,
        PathTraceBindingRole::Materials,
        PathTraceBindingRole::EnvironmentPixels,
        PathTraceBindingRole::EnvironmentCdf,
        PathTraceBindingRole::EmitterIndices,
    ];
    let mut transient_roles = Vec::new();
    for stage in PathTraceDispatchStage::ALL {
        for binding in z_ideal_runtime::path_trace_stage_bindings(stage) {
            if !queue_roles.contains(&binding.role)
                && !scene_roles.contains(&binding.role)
                && !transient_roles.contains(&binding.role)
            {
                transient_roles.push(binding.role);
            }
        }
    }
    let mut transient_buffers = Vec::new();
    for role in &transient_roles {
        let stride = match role {
            PathTraceBindingRole::Hits | PathTraceBindingRole::Accumulations => 32,
            PathTraceBindingRole::EnvironmentSamples | PathTraceBindingRole::EmitterSamples => 64,
            _ => 16,
        };
        let mut buffer = VulkanBuffer::new(
            &device,
            BufferConfig {
                size: rays.len() as u64 * stride,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                memory: BufferMemoryLocation::Readback,
            },
        )
        .expect("allocate invocation storage");
        let initial = vec![0_u8; rays.len() * stride as usize];
        buffer
            .write(0, &initial)
            .expect("initialize invocation storage");
        transient_buffers.push(buffer);
    }
    scene_bindings.extend(
        transient_roles
            .iter()
            .copied()
            .zip(&transient_buffers)
            .map(|(role, buffer)| PathTraceBufferBinding::after_host_write(role, buffer)),
    );
    let scene_map = PathTraceSceneBindings::new(&scene_bindings)
        .expect("assemble complete immutable and invocation resource map");

    let reflected_layouts =
        PathTraceDescriptorLayoutSet::compile().expect("compile all stage layouts");
    let descriptor_layouts = reflected_layouts
        .create_vulkan_layouts(&device)
        .expect("create reflected layouts");
    let shader_modules = z_ideal_runtime::compile_path_trace_shader_modules(&device)
        .expect("compile all path-trace shaders");
    let pipeline_layouts = reflected_layouts
        .create_pipeline_layouts(&device, &descriptor_layouts, &shader_modules)
        .expect("create reflected pipeline layouts");
    let pipelines =
        z_ideal_runtime::VulkanPathTracePipelines::new(&pipeline_layouts, &shader_modules)
            .expect("create all path-trace pipelines");
    let pipeline_registry = pipelines.registry();
    let descriptor_pools =
        z_ideal_runtime::VulkanPathTraceDescriptorPools::new(&device, &reflected_layouts, &plan)
            .expect("create plan-sized descriptor pools");
    let mut descriptor_sets = descriptor_pools
        .allocate_plan_sets(&reflected_layouts, &descriptor_layouts, &plan)
        .expect("allocate descriptors for every planned stage");

    let mut stage_resources = Vec::new();
    for (dispatch_index, dispatch) in plan.dispatches().iter().enumerate() {
        stage_resources.push(
            PathTraceStageResources::from_plan_dispatch_with_scene(
                dispatch.stage,
                &plan,
                dispatch_index,
                &reflected_layouts,
                &queues,
                &scene_map,
            )
            .expect("resolve real scene, queue, and invocation resources"),
        );
    }
    let mut descriptor_leases = Vec::new();
    for (set, resources) in descriptor_sets.iter_mut().zip(&stage_resources) {
        descriptor_leases.push(
            set.write_stage_resources(&reflected_layouts, resources)
                .expect("write reflected stage descriptors"),
        );
    }
    let parameter_config =
        PathTraceStageParameterConfig::new(100.0, true).expect("valid path-trace stage parameters");
    let push_constants: Vec<_> = (0..plan.dispatches().len())
        .map(|index| {
            path_trace_stage_push_constants(&plan, index, &scene, parameter_config)
                .expect("derive stage push constants from the actual plan and scene")
        })
        .collect();
    let commands: Vec<_> = plan
        .dispatches()
        .iter()
        .enumerate()
        .map(|(index, _)| {
            PathTraceStageCommand::for_dispatch(
                &plan,
                index,
                &pipeline_registry,
                descriptor_leases[index].as_ref(),
                push_constants[index].as_bytes(),
                vk::ShaderStageFlags::COMPUTE,
                stage_resources[index].accesses(),
            )
            .expect("construct stage command from matching resources and parameters")
        })
        .collect();

    let mut command_buffer = command_pool
        .allocate_primary()
        .expect("allocate path command buffer");
    let mut recording = command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin path command recording");
    PathTraceExecutionCoordinator
        .record(&plan, &commands, &mut recording)
        .expect("record complete scene-backed GPU path");
    let executable = recording.end().expect("end path command recording");
    let mut submission = queue
        .submit(executable, &[], &[], &[])
        .expect("submit GPU path");
    assert_eq!(
        submission.wait(u64::MAX).expect("wait for path completion"),
        FenceWaitResult::Signaled
    );
    drop(submission);
    // Descriptor and stage-resource borrows are no longer needed after the
    // fence; release them before mutably reading the host-visible output.
    drop(commands);
    drop(descriptor_leases);
    drop(descriptor_sets);
    drop(descriptor_pools);
    drop(stage_resources);
    drop(scene_map);
    drop(scene_bindings);

    let resolved = transient_roles
        .iter()
        .position(|role| *role == PathTraceBindingRole::Resolved)
        .expect("resolved radiance output role");
    let mut resolved_bytes = vec![0_u8; rays.len() * 16];
    transient_buffers[resolved]
        .read(0, &mut resolved_bytes)
        .expect("read back resolved GPU radiance");
    for (index, ray) in rays.iter().copied().enumerate() {
        let pixel_index = index as u64;
        let seed = pixel_index.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut sampler = PathSampler::new(seed, pixel_index.wrapping_add(1));
        let cpu = trace_path_with_environment_map(
            ray,
            &bvh,
            &materials,
            &environment,
            config,
            &mut sampler,
        )
        .expect("evaluate CPU trace_path environment-map reference");
        assert_eq!(
            cpu.surface_bounces, 1,
            "the fixed CPU paths must miss after the receiver so emitter NEE is the only radiance source"
        );
        assert!(
            cpu.radiance.iter().sum::<f32>() > 0.0,
            "the CPU reference must receive nonzero direct radiance from the emissive triangle"
        );
        for (channel, cpu_value) in cpu.radiance.iter().copied().enumerate() {
            let offset = index * 16 + channel * 4;
            let gpu = f32::from_ne_bytes(
                resolved_bytes[offset..offset + 4]
                    .try_into()
                    .expect("radiance channel"),
            );
            assert!(
                (gpu - cpu_value).abs() <= 1.0e-4,
                "path {index}, channel {channel}: GPU {gpu}, CPU {cpu_value}"
            );
        }
        let alpha = f32::from_ne_bytes(
            resolved_bytes[index * 16 + 12..index * 16 + 16]
                .try_into()
                .expect("radiance alpha"),
        );
        assert_eq!(alpha, 1.0);
    }

    drop(transient_buffers);
    drop(queues);
    drop(scene);
    drop(pipelines);
    drop(pipeline_layouts);
    drop(shader_modules);
    drop(descriptor_layouts);
    device
        .wait_idle()
        .expect("wait before validation inspection");
    let errors: Vec<_> = instance
        .validation_messages()
        .expect("read validation messages")
        .into_iter()
        .filter(|message| {
            message
                .severity
                .contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        })
        .collect();
    assert!(errors.is_empty(), "Vulkan validation errors: {errors:#?}");
}

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn complete_gpu_emissive_nee_radiance_matches_cpu_trace_path_reference() {
    use z_ideal_renderer::{CpuBvh, FenceWaitResult};
    use z_ideal_runtime::{
        PathEnvironmentMap, PathSampler, PathTraceBindingRole, PathTraceBufferBinding,
        PathTraceDescriptorLayoutSet, PathTraceSceneBindings, PathTraceStageParameterConfig,
        PathTraceStageResources, VulkanPathTraceSceneResources, path_trace_stage_push_constants,
        trace_path_with_environment_map,
    };

    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal emissive NEE GPU radiance versus CPU trace_path".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue = VulkanQueue::compute(&device).expect("select compute queue");
    let command_pool =
        VulkanCommandPool::new_for_queue(&device, &queue, CommandPoolConfig::default())
            .expect("create compute command pool");

    let triangles = [
        Triangle {
            a: [-4.0, -4.0, -2.0],
            b: [0.0, 4.0, -2.0],
            c: [4.0, -4.0, -2.0],
        },
        Triangle {
            a: [-0.8, 1.5, -1.0],
            b: [0.8, 1.5, -1.0],
            c: [0.0, 2.5, -1.0],
        },
    ];
    let bvh = CpuBvh::build(&triangles).expect("build scene BVH");
    let materials = [
        PathMaterial {
            base_color: [0.7, 0.6, 0.5],
            metallic: 0.0,
            roughness: 0.7,
            emissive: [0.0; 3],
        },
        PathMaterial {
            base_color: [0.0; 3],
            metallic: 0.0,
            roughness: 0.7,
            emissive: [3.0, 2.0, 1.0],
        },
    ];
    let environment_radiance = [0.0, 0.0, 0.0];
    let environment = PathEnvironmentMap::new(1, 1, vec![environment_radiance])
        .expect("build constant one-texel environment");
    let scene = VulkanPathTraceSceneResources::upload(&device, &bvh, &materials, &environment)
        .expect("upload real BVH, material, and environment scene resources");
    assert_eq!(
        scene.emitter_count(),
        1,
        "scene must upload exactly one emissive triangle"
    );

    let rays = [
        Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0).expect("first emissive-hit ray"),
        Ray::new([0.5, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0).expect("second emissive-hit ray"),
        Ray::new([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0).expect("third diffuse-hit ray"),
    ];
    let config = PathTraceConfig::new(1, None).expect("one-scattering path configuration");
    let plan =
        PathTraceDispatchPlan::new(rays.len() as u32, config).expect("build two-iteration plan");
    let mut queues = VulkanPathQueueResources::new_for_plan(&device, &plan)
        .expect("allocate path queues and bounce-local random inputs");
    queues
        .write_primary_paths(&rays)
        .expect("upload primary rays and initialize path state");
    queues
        .generate_and_write_bounce_samples(0, 0)
        .expect("upload deterministic primary-bounce sample packet");
    queues
        .generate_and_write_bounce_samples(0, 1)
        .expect("upload deterministic terminal-bounce sample packet");

    let mut scene_bindings = Vec::new();
    scene_bindings.extend([
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::BvhNodes,
            scene.bvh().nodes(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::Triangles,
            scene.bvh().triangles(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::PrimitiveIndices,
            scene.bvh().primitive_indices(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::Materials,
            scene.materials(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EnvironmentPixels,
            scene.environment_pixels(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EnvironmentCdf,
            scene.environment_cdf(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EmitterIndices,
            scene.emitter_indices(),
        ),
    ]);
    let queue_roles = [
        PathTraceBindingRole::EnvironmentRandomSamples,
        PathTraceBindingRole::EmissiveRandomSamples,
        PathTraceBindingRole::BsdfRandomSamples,
        PathTraceBindingRole::RouletteRandomSamples,
        PathTraceBindingRole::Rays,
        PathTraceBindingRole::PreviousVertices,
        PathTraceBindingRole::BounceRadiance,
        PathTraceBindingRole::RadianceSamples,
        PathTraceBindingRole::SecondaryRays,
        PathTraceBindingRole::CurrentThroughput,
        PathTraceBindingRole::CurrentRadiance,
        PathTraceBindingRole::NextRays,
        PathTraceBindingRole::NextThroughput,
        PathTraceBindingRole::NextRadiance,
        PathTraceBindingRole::InputRays,
        PathTraceBindingRole::InputThroughput,
        PathTraceBindingRole::InputRadiance,
        PathTraceBindingRole::OutputRays,
        PathTraceBindingRole::OutputThroughput,
        PathTraceBindingRole::OutputRadiance,
    ];
    let scene_roles = [
        PathTraceBindingRole::BvhNodes,
        PathTraceBindingRole::Triangles,
        PathTraceBindingRole::PrimitiveIndices,
        PathTraceBindingRole::Materials,
        PathTraceBindingRole::EnvironmentPixels,
        PathTraceBindingRole::EnvironmentCdf,
        PathTraceBindingRole::EmitterIndices,
    ];
    let mut transient_roles = Vec::new();
    for stage in PathTraceDispatchStage::ALL {
        for binding in z_ideal_runtime::path_trace_stage_bindings(stage) {
            if !queue_roles.contains(&binding.role)
                && !scene_roles.contains(&binding.role)
                && !transient_roles.contains(&binding.role)
            {
                transient_roles.push(binding.role);
            }
        }
    }
    let mut transient_buffers = Vec::new();
    for role in &transient_roles {
        let stride = match role {
            PathTraceBindingRole::Hits | PathTraceBindingRole::Accumulations => 32,
            PathTraceBindingRole::EnvironmentSamples | PathTraceBindingRole::EmitterSamples => 64,
            _ => 16,
        };
        let mut buffer = VulkanBuffer::new(
            &device,
            BufferConfig {
                size: rays.len() as u64 * stride,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                memory: BufferMemoryLocation::Readback,
            },
        )
        .expect("allocate invocation storage");
        let initial = vec![0_u8; rays.len() * stride as usize];
        buffer
            .write(0, &initial)
            .expect("initialize invocation storage");
        transient_buffers.push(buffer);
    }
    scene_bindings.extend(
        transient_roles
            .iter()
            .copied()
            .zip(&transient_buffers)
            .map(|(role, buffer)| PathTraceBufferBinding::after_host_write(role, buffer)),
    );
    let scene_map = PathTraceSceneBindings::new(&scene_bindings)
        .expect("assemble complete immutable and invocation resource map");

    let reflected_layouts =
        PathTraceDescriptorLayoutSet::compile().expect("compile all stage layouts");
    let descriptor_layouts = reflected_layouts
        .create_vulkan_layouts(&device)
        .expect("create reflected layouts");
    let shader_modules = z_ideal_runtime::compile_path_trace_shader_modules(&device)
        .expect("compile all path-trace shaders");
    let pipeline_layouts = reflected_layouts
        .create_pipeline_layouts(&device, &descriptor_layouts, &shader_modules)
        .expect("create reflected pipeline layouts");
    let pipelines =
        z_ideal_runtime::VulkanPathTracePipelines::new(&pipeline_layouts, &shader_modules)
            .expect("create all path-trace pipelines");
    let pipeline_registry = pipelines.registry();
    let descriptor_pools =
        z_ideal_runtime::VulkanPathTraceDescriptorPools::new(&device, &reflected_layouts, &plan)
            .expect("create plan-sized descriptor pools");
    let mut descriptor_sets = descriptor_pools
        .allocate_plan_sets(&reflected_layouts, &descriptor_layouts, &plan)
        .expect("allocate descriptors for every planned stage");

    let mut stage_resources = Vec::new();
    for (dispatch_index, dispatch) in plan.dispatches().iter().enumerate() {
        stage_resources.push(
            PathTraceStageResources::from_plan_dispatch_with_scene(
                dispatch.stage,
                &plan,
                dispatch_index,
                &reflected_layouts,
                &queues,
                &scene_map,
            )
            .expect("resolve real scene, queue, and invocation resources"),
        );
    }
    let mut descriptor_leases = Vec::new();
    for (set, resources) in descriptor_sets.iter_mut().zip(&stage_resources) {
        descriptor_leases.push(
            set.write_stage_resources(&reflected_layouts, resources)
                .expect("write reflected stage descriptors"),
        );
    }
    let parameter_config =
        PathTraceStageParameterConfig::new(100.0, true).expect("valid path-trace stage parameters");
    let push_constants: Vec<_> = (0..plan.dispatches().len())
        .map(|index| {
            path_trace_stage_push_constants(&plan, index, &scene, parameter_config)
                .expect("derive stage push constants from the actual plan and scene")
        })
        .collect();
    let commands: Vec<_> = plan
        .dispatches()
        .iter()
        .enumerate()
        .map(|(index, _)| {
            PathTraceStageCommand::for_dispatch(
                &plan,
                index,
                &pipeline_registry,
                descriptor_leases[index].as_ref(),
                push_constants[index].as_bytes(),
                vk::ShaderStageFlags::COMPUTE,
                stage_resources[index].accesses(),
            )
            .expect("construct stage command from matching resources and parameters")
        })
        .collect();

    let mut command_buffer = command_pool
        .allocate_primary()
        .expect("allocate path command buffer");
    let mut recording = command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin path command recording");
    PathTraceExecutionCoordinator
        .record(&plan, &commands, &mut recording)
        .expect("record complete scene-backed GPU path");
    let executable = recording.end().expect("end path command recording");
    let mut submission = queue
        .submit(executable, &[], &[], &[])
        .expect("submit GPU path");
    assert_eq!(
        submission.wait(u64::MAX).expect("wait for path completion"),
        FenceWaitResult::Signaled
    );
    drop(submission);
    // Descriptor and stage-resource borrows are no longer needed after the
    // fence; release them before mutably reading the host-visible output.
    drop(commands);
    drop(descriptor_leases);
    drop(descriptor_sets);
    drop(descriptor_pools);
    drop(stage_resources);
    drop(scene_map);
    drop(scene_bindings);

    let resolved = transient_roles
        .iter()
        .position(|role| *role == PathTraceBindingRole::Resolved)
        .expect("resolved radiance output role");
    let mut resolved_bytes = vec![0_u8; rays.len() * 16];
    transient_buffers[resolved]
        .read(0, &mut resolved_bytes)
        .expect("read back resolved GPU radiance");

    for (index, ray) in rays.iter().copied().enumerate() {
        let pixel_index = index as u64;
        let seed = pixel_index.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut sampler = PathSampler::new(seed, pixel_index.wrapping_add(1));
        let cpu = trace_path_with_environment_map(
            ray,
            &bvh,
            &materials,
            &environment,
            config,
            &mut sampler,
        )
        .expect("evaluate CPU trace_path environment-map reference");
        for (channel, cpu_value) in cpu.radiance.iter().copied().enumerate() {
            let offset = index * 16 + channel * 4;
            let gpu = f32::from_ne_bytes(
                resolved_bytes[offset..offset + 4]
                    .try_into()
                    .expect("radiance channel"),
            );
            assert!(
                (gpu - cpu_value).abs() <= 1.0e-4,
                "path {index}, channel {channel}: GPU {gpu}, CPU {cpu_value}"
            );
        }
        let alpha = f32::from_ne_bytes(
            resolved_bytes[index * 16 + 12..index * 16 + 16]
                .try_into()
                .expect("radiance alpha"),
        );
        assert_eq!(alpha, 1.0);
    }

    drop(transient_buffers);
    drop(queues);
    drop(scene);
    drop(pipelines);
    drop(pipeline_layouts);
    drop(shader_modules);
    drop(descriptor_layouts);
    device
        .wait_idle()
        .expect("wait before validation inspection");
    let errors: Vec<_> = instance
        .validation_messages()
        .expect("read validation messages")
        .into_iter()
        .filter(|message| {
            message
                .severity
                .contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        })
        .collect();
    assert!(errors.is_empty(), "Vulkan validation errors: {errors:#?}");
}

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn complete_gpu_russian_roulette_radiance_matches_cpu_trace_path_reference() {
    use z_ideal_renderer::{CpuBvh, FenceWaitResult};
    use z_ideal_runtime::{
        PathEnvironmentMap, PathSampler, PathTraceBindingRole, PathTraceBufferBinding,
        PathTraceDescriptorLayoutSet, PathTraceSceneBindings, PathTraceStageParameterConfig,
        PathTraceStageResources, VulkanPathTraceSceneResources, path_trace_stage_push_constants,
        trace_path_with_environment_map,
    };

    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal Russian-roulette GPU radiance versus CPU trace_path"
                .to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue = VulkanQueue::compute(&device).expect("select compute queue");
    let command_pool =
        VulkanCommandPool::new_for_queue(&device, &queue, CommandPoolConfig::default())
            .expect("create compute command pool");

    let triangles = [Triangle {
        a: [-4.0, -4.0, -2.0],
        b: [0.0, 4.0, -2.0],
        c: [4.0, -4.0, -2.0],
    }];
    let bvh = CpuBvh::build(&triangles).expect("build scene BVH");
    let materials = [PathMaterial {
        base_color: [0.7, 0.6, 0.5],
        metallic: 0.0,
        roughness: 0.7,
        emissive: [0.0; 3],
    }];
    let environment_radiance = [1.25, 0.8, 0.45];
    let environment = PathEnvironmentMap::new(1, 1, vec![environment_radiance])
        .expect("build constant one-texel environment");
    let scene = VulkanPathTraceSceneResources::upload(&device, &bvh, &materials, &environment)
        .expect("upload real BVH, material, and environment scene resources");
    assert_eq!(
        scene.emitter_count(),
        0,
        "diffuse test scene has no emitters"
    );

    let rays = [
        Ray::new([0.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0).expect("first emissive-hit ray"),
        Ray::new([0.5, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0).expect("second emissive-hit ray"),
        Ray::new([1.0, 0.0, 0.0], [0.0, 0.0, -1.0], 0.001, 100.0).expect("third diffuse-hit ray"),
    ];
    let config =
        PathTraceConfig::new(1, Some(1)).expect("one-scattering roulette path configuration");
    let plan =
        PathTraceDispatchPlan::new(rays.len() as u32, config).expect("build two-iteration plan");
    let mut queues = VulkanPathQueueResources::new_for_plan(&device, &plan)
        .expect("allocate path queues and bounce-local random inputs");
    queues
        .write_primary_paths(&rays)
        .expect("upload primary rays and initialize path state");
    queues
        .generate_and_write_bounce_samples(0, 0)
        .expect("upload deterministic primary-bounce sample packet");
    queues
        .generate_and_write_bounce_samples(0, 1)
        .expect("upload deterministic terminal-bounce sample packet");

    let mut scene_bindings = Vec::new();
    scene_bindings.extend([
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::BvhNodes,
            scene.bvh().nodes(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::Triangles,
            scene.bvh().triangles(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::PrimitiveIndices,
            scene.bvh().primitive_indices(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::Materials,
            scene.materials(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EnvironmentPixels,
            scene.environment_pixels(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EnvironmentCdf,
            scene.environment_cdf(),
        ),
        PathTraceBufferBinding::after_transfer_write(
            PathTraceBindingRole::EmitterIndices,
            scene.emitter_indices(),
        ),
    ]);
    let queue_roles = [
        PathTraceBindingRole::EnvironmentRandomSamples,
        PathTraceBindingRole::EmissiveRandomSamples,
        PathTraceBindingRole::BsdfRandomSamples,
        PathTraceBindingRole::RouletteRandomSamples,
        PathTraceBindingRole::Rays,
        PathTraceBindingRole::PreviousVertices,
        PathTraceBindingRole::BounceRadiance,
        PathTraceBindingRole::RadianceSamples,
        PathTraceBindingRole::SecondaryRays,
        PathTraceBindingRole::CurrentThroughput,
        PathTraceBindingRole::CurrentRadiance,
        PathTraceBindingRole::NextRays,
        PathTraceBindingRole::NextThroughput,
        PathTraceBindingRole::NextRadiance,
        PathTraceBindingRole::InputRays,
        PathTraceBindingRole::InputThroughput,
        PathTraceBindingRole::InputRadiance,
        PathTraceBindingRole::OutputRays,
        PathTraceBindingRole::OutputThroughput,
        PathTraceBindingRole::OutputRadiance,
    ];
    let scene_roles = [
        PathTraceBindingRole::BvhNodes,
        PathTraceBindingRole::Triangles,
        PathTraceBindingRole::PrimitiveIndices,
        PathTraceBindingRole::Materials,
        PathTraceBindingRole::EnvironmentPixels,
        PathTraceBindingRole::EnvironmentCdf,
        PathTraceBindingRole::EmitterIndices,
    ];
    let mut transient_roles = Vec::new();
    for stage in PathTraceDispatchStage::ALL {
        for binding in z_ideal_runtime::path_trace_stage_bindings(stage) {
            if !queue_roles.contains(&binding.role)
                && !scene_roles.contains(&binding.role)
                && !transient_roles.contains(&binding.role)
            {
                transient_roles.push(binding.role);
            }
        }
    }
    let mut transient_buffers = Vec::new();
    for role in &transient_roles {
        let stride = match role {
            PathTraceBindingRole::Hits | PathTraceBindingRole::Accumulations => 32,
            PathTraceBindingRole::EnvironmentSamples | PathTraceBindingRole::EmitterSamples => 64,
            _ => 16,
        };
        let mut buffer = VulkanBuffer::new(
            &device,
            BufferConfig {
                size: rays.len() as u64 * stride,
                usage: vk::BufferUsageFlags::STORAGE_BUFFER,
                memory: BufferMemoryLocation::Readback,
            },
        )
        .expect("allocate invocation storage");
        let initial = vec![0_u8; rays.len() * stride as usize];
        buffer
            .write(0, &initial)
            .expect("initialize invocation storage");
        transient_buffers.push(buffer);
    }
    scene_bindings.extend(
        transient_roles
            .iter()
            .copied()
            .zip(&transient_buffers)
            .map(|(role, buffer)| PathTraceBufferBinding::after_host_write(role, buffer)),
    );
    let scene_map = PathTraceSceneBindings::new(&scene_bindings)
        .expect("assemble complete immutable and invocation resource map");

    let reflected_layouts =
        PathTraceDescriptorLayoutSet::compile().expect("compile all stage layouts");
    let descriptor_layouts = reflected_layouts
        .create_vulkan_layouts(&device)
        .expect("create reflected layouts");
    let shader_modules = z_ideal_runtime::compile_path_trace_shader_modules(&device)
        .expect("compile all path-trace shaders");
    let pipeline_layouts = reflected_layouts
        .create_pipeline_layouts(&device, &descriptor_layouts, &shader_modules)
        .expect("create reflected pipeline layouts");
    let pipelines =
        z_ideal_runtime::VulkanPathTracePipelines::new(&pipeline_layouts, &shader_modules)
            .expect("create all path-trace pipelines");
    let pipeline_registry = pipelines.registry();
    let descriptor_pools =
        z_ideal_runtime::VulkanPathTraceDescriptorPools::new(&device, &reflected_layouts, &plan)
            .expect("create plan-sized descriptor pools");
    let mut descriptor_sets = descriptor_pools
        .allocate_plan_sets(&reflected_layouts, &descriptor_layouts, &plan)
        .expect("allocate descriptors for every planned stage");

    let mut stage_resources = Vec::new();
    for (dispatch_index, dispatch) in plan.dispatches().iter().enumerate() {
        stage_resources.push(
            PathTraceStageResources::from_plan_dispatch_with_scene(
                dispatch.stage,
                &plan,
                dispatch_index,
                &reflected_layouts,
                &queues,
                &scene_map,
            )
            .expect("resolve real scene, queue, and invocation resources"),
        );
    }
    let mut descriptor_leases = Vec::new();
    for (set, resources) in descriptor_sets.iter_mut().zip(&stage_resources) {
        descriptor_leases.push(
            set.write_stage_resources(&reflected_layouts, resources)
                .expect("write reflected stage descriptors"),
        );
    }
    let parameter_config =
        PathTraceStageParameterConfig::new(100.0, true).expect("valid path-trace stage parameters");
    let push_constants: Vec<_> = (0..plan.dispatches().len())
        .map(|index| {
            path_trace_stage_push_constants(&plan, index, &scene, parameter_config)
                .expect("derive stage push constants from the actual plan and scene")
        })
        .collect();
    let commands: Vec<_> = plan
        .dispatches()
        .iter()
        .enumerate()
        .map(|(index, _)| {
            PathTraceStageCommand::for_dispatch(
                &plan,
                index,
                &pipeline_registry,
                descriptor_leases[index].as_ref(),
                push_constants[index].as_bytes(),
                vk::ShaderStageFlags::COMPUTE,
                stage_resources[index].accesses(),
            )
            .expect("construct stage command from matching resources and parameters")
        })
        .collect();

    let mut command_buffer = command_pool
        .allocate_primary()
        .expect("allocate path command buffer");
    let mut recording = command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin path command recording");
    PathTraceExecutionCoordinator
        .record(&plan, &commands, &mut recording)
        .expect("record complete scene-backed GPU path");
    let executable = recording.end().expect("end path command recording");
    let mut submission = queue
        .submit(executable, &[], &[], &[])
        .expect("submit GPU path");
    assert_eq!(
        submission.wait(u64::MAX).expect("wait for path completion"),
        FenceWaitResult::Signaled
    );
    drop(submission);
    // Descriptor and stage-resource borrows are no longer needed after the
    // fence; release them before mutably reading the host-visible output.
    drop(commands);
    drop(descriptor_leases);
    drop(descriptor_sets);
    drop(descriptor_pools);
    drop(stage_resources);
    drop(scene_map);
    drop(scene_bindings);

    let resolved = transient_roles
        .iter()
        .position(|role| *role == PathTraceBindingRole::Resolved)
        .expect("resolved radiance output role");
    let mut resolved_bytes = vec![0_u8; rays.len() * 16];
    transient_buffers[resolved]
        .read(0, &mut resolved_bytes)
        .expect("read back resolved GPU radiance");
    let mut roulette_terminated_paths = 0;
    let mut roulette_surviving_paths = 0;
    for (index, ray) in rays.iter().copied().enumerate() {
        let pixel_index = index as u64;
        let seed = pixel_index.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        let mut sampler = PathSampler::new(seed, pixel_index.wrapping_add(1));
        let cpu = trace_path_with_environment_map(
            ray,
            &bvh,
            &materials,
            &environment,
            config,
            &mut sampler,
        )
        .expect("evaluate CPU trace_path environment-map reference");
        if cpu.terminated_by_russian_roulette {
            roulette_terminated_paths += 1;
        } else if cpu.surface_bounces > 0 {
            roulette_surviving_paths += 1;
        }
        for (channel, cpu_value) in cpu.radiance.iter().copied().enumerate() {
            let offset = index * 16 + channel * 4;
            let gpu = f32::from_ne_bytes(
                resolved_bytes[offset..offset + 4]
                    .try_into()
                    .expect("radiance channel"),
            );
            assert!(
                (gpu - cpu_value).abs() <= 1.0e-4,
                "path {index}, channel {channel}: GPU {gpu}, CPU {cpu_value}"
            );
        }
        let alpha = f32::from_ne_bytes(
            resolved_bytes[index * 16 + 12..index * 16 + 16]
                .try_into()
                .expect("radiance alpha"),
        );
        assert_eq!(alpha, 1.0);
    }
    assert!(
        roulette_terminated_paths > 0,
        "fixture must exercise roulette termination"
    );
    assert!(
        roulette_surviving_paths > 0,
        "fixture must exercise roulette survival"
    );

    drop(transient_buffers);
    drop(queues);
    drop(scene);
    drop(pipelines);
    drop(pipeline_layouts);
    drop(shader_modules);
    drop(descriptor_layouts);
    device
        .wait_idle()
        .expect("wait before validation inspection");
    let errors: Vec<_> = instance
        .validation_messages()
        .expect("read validation messages")
        .into_iter()
        .filter(|message| {
            message
                .severity
                .contains(vk::DebugUtilsMessageSeverityFlagsEXT::ERROR)
        })
        .collect();
    assert!(errors.is_empty(), "Vulkan validation errors: {errors:#?}");
}
