use std::sync::Arc;

use ash::vk;
use z_ideal_renderer::{
    BufferConfig, BufferMemoryLocation, CommandPoolConfig, CpuBvh, DescriptorBinding,
    DescriptorPoolConfig, DescriptorPoolSize, DescriptorSetLayoutConfig, FenceWaitResult, Triangle,
    VulkanBuffer, VulkanCommandPool, VulkanConfig, VulkanDescriptorPool, VulkanDescriptorSetLayout,
    VulkanDevice, VulkanInstance, VulkanPipelineLayout, VulkanQueue, VulkanShaderModule,
};
use z_ideal_runtime::{
    PathEmissiveSampleParameters, PathMaterial, VulkanPathEmissiveSampler,
    compile_path_emissive_sample_shader, decode_path_emissive_sample,
    encode_path_emissive_random_samples, encode_path_emissive_triangle_indices,
    encode_path_materials, sample_path_emissive_triangle,
};

fn upload_buffer<'device>(
    device: &'device VulkanDevice,
    usage: vk::BufferUsageFlags,
    memory: BufferMemoryLocation,
    bytes: &[u8],
) -> VulkanBuffer<'device> {
    let mut buffer = VulkanBuffer::new(
        device,
        BufferConfig {
            size: (bytes.len() as u64).max(4),
            usage,
            memory,
        },
    )
    .expect("create buffer");
    if memory != BufferMemoryLocation::Readback {
        buffer.write(0, bytes).expect("upload buffer contents");
    }
    buffer
}

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn emissive_sampling_compute_matches_cpu_reference() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal emissive sampling validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue = VulkanQueue::compute(&device).expect("select compute queue");
    let command_pool =
        VulkanCommandPool::new_for_queue(&device, &queue, CommandPoolConfig::default())
            .expect("create command pool");

    let triangles = [
        Triangle {
            a: [-3.0, -3.0, 0.0],
            b: [3.0, -3.0, 0.0],
            c: [0.0, 3.0, 0.0],
        },
        Triangle {
            a: [0.0, 0.0, 2.0],
            b: [2.0, 0.0, 2.0],
            c: [0.0, 2.0, 2.0],
        },
        Triangle {
            a: [4.0, 0.0, 3.0],
            b: [6.0, 0.0, 3.0],
            c: [4.0, 1.0, 3.0],
        },
    ];
    let bvh = CpuBvh::build(&triangles).expect("build BVH");
    let materials = [
        PathMaterial {
            base_color: [0.7, 0.6, 0.5],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0; 3],
        },
        PathMaterial {
            base_color: [0.0; 3],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [2.0, 1.0, 0.5],
        },
        PathMaterial {
            base_color: [0.0; 3],
            metallic: 0.0,
            roughness: 0.25,
            emissive: [0.25, 1.0, 3.0],
        },
    ];
    let randoms = [
        [0.1, 0.25, 0.75],
        [0.9, 0.64, 0.2],
        [0.49, 0.04, 0.51],
        [0.51, 0.99, 0.01],
    ];
    let triangle_bytes = z_ideal_runtime::encode_bvh_triangles(&bvh);
    let material_bytes = encode_path_materials(&materials).expect("encode materials");
    let random_bytes =
        encode_path_emissive_random_samples(&randoms).expect("encode random samples");
    let emitter_index_bytes = encode_path_emissive_triangle_indices(&bvh, &materials)
        .expect("encode compact emitter indices");
    let emitter_count =
        u32::try_from(emitter_index_bytes.len() / 4).expect("emitter count fits shader ABI");
    let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let triangle_buffer = upload_buffer(
        &device,
        storage,
        BufferMemoryLocation::Upload,
        &triangle_bytes,
    );
    let material_buffer = upload_buffer(
        &device,
        storage,
        BufferMemoryLocation::Upload,
        &material_bytes,
    );
    let random_buffer = upload_buffer(
        &device,
        storage,
        BufferMemoryLocation::Upload,
        &random_bytes,
    );
    let emitter_index_buffer = upload_buffer(
        &device,
        storage,
        BufferMemoryLocation::Upload,
        &emitter_index_bytes,
    );
    let mut output_buffer = upload_buffer(
        &device,
        storage,
        BufferMemoryLocation::Readback,
        &vec![0; randoms.len() * 64],
    );

    let descriptor_layout = VulkanDescriptorSetLayout::new(
        &device,
        DescriptorSetLayoutConfig {
            bindings: (0..5)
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
                descriptor_count: 5,
            }],
        },
    )
    .expect("create descriptor pool");
    let mut descriptor_set = descriptor_pool
        .allocate_set(&descriptor_layout)
        .expect("allocate descriptor set");
    let descriptor_lease = descriptor_set
        .write_buffer_descriptors(&[
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 0,
                array_element: 0,
                buffer: &triangle_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 1,
                array_element: 0,
                buffer: &material_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 2,
                array_element: 0,
                buffer: &random_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 3,
                array_element: 0,
                buffer: &emitter_index_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 4,
                array_element: 0,
                buffer: &output_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("write descriptors");
    let shader = VulkanShaderModule::new(
        &device,
        compile_path_emissive_sample_shader().expect("compile shader"),
    )
    .expect("create shader module");
    let push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let pipeline_layout = VulkanPipelineLayout::new(&device, &[&descriptor_layout], &push_range)
        .expect("create pipeline layout");
    let sampler =
        VulkanPathEmissiveSampler::new(&pipeline_layout, &shader).expect("create sampler");
    let mut command_buffer = command_pool
        .allocate_primary()
        .expect("allocate command buffer");
    let mut recording = command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin recording");
    let sampling_plan = z_ideal_runtime::PathTraceDispatchPlan::new(
        randoms.len() as u32,
        z_ideal_runtime::PathTraceConfig::new(0, None).expect("valid sampling plan config"),
    )
    .expect("build sampling plan");
    let sampling_dispatch = sampling_plan
        .dispatches()
        .iter()
        .position(|dispatch| {
            dispatch.stage == z_ideal_runtime::PathTraceDispatchStage::EmissiveSample
        })
        .expect("emissive sample plan stage");
    let sampling_parameters = PathEmissiveSampleParameters {
        sample_count: randoms.len() as u32,
        triangle_count: triangles.len() as u32,
        emitter_count,
        reserved: 0,
    };
    assert!(
        sampler
            .record_plan_dispatch(
                &sampling_plan,
                sampling_dispatch + 1,
                descriptor_lease.as_ref(),
                sampling_parameters,
                &triangle_buffer,
                &material_buffer,
                &random_buffer,
                &emitter_index_buffer,
                &output_buffer,
                &mut recording,
            )
            .is_err(),
        "non-sampling plan stages must be rejected"
    );
    let mut mismatched_sampling_parameters = sampling_parameters;
    mismatched_sampling_parameters.sample_count += 1;
    assert!(
        sampler
            .record_plan_dispatch(
                &sampling_plan,
                sampling_dispatch,
                descriptor_lease.as_ref(),
                mismatched_sampling_parameters,
                &triangle_buffer,
                &material_buffer,
                &random_buffer,
                &emitter_index_buffer,
                &output_buffer,
                &mut recording,
            )
            .is_err(),
        "path-count mismatch must be rejected"
    );
    sampler
        .record_plan_dispatch(
            &sampling_plan,
            sampling_dispatch,
            descriptor_lease.as_ref(),
            sampling_parameters,
            &triangle_buffer,
            &material_buffer,
            &random_buffer,
            &emitter_index_buffer,
            &output_buffer,
            &mut recording,
        )
        .expect("record emitter sampling");
    let executable = recording.end().expect("finish recording");
    let mut submission = queue
        .submit(executable, &[], &[], &[])
        .expect("submit compute dispatch");
    assert_eq!(
        submission.wait(u64::MAX).expect("wait for dispatch"),
        FenceWaitResult::Signaled
    );
    drop(submission);
    drop(descriptor_lease);

    let mut output = vec![0_u8; randoms.len() * 64];
    output_buffer
        .read(0, &mut output)
        .expect("read emitter samples");
    for (index, random) in randoms.iter().enumerate() {
        let actual = decode_path_emissive_sample(&output[index * 64..(index + 1) * 64])
            .expect("decode GPU emitter sample")
            .expect("scene has emissive triangles");
        let expected =
            sample_path_emissive_triangle(&bvh, &materials, *random).expect("CPU emitter sample");
        for channel in 0..3 {
            assert!(
                (actual.position[channel] - expected.position[channel]).abs() < 2.0e-5,
                "sample {index} position channel {channel}: {} != {}",
                actual.position[channel],
                expected.position[channel]
            );
            assert!(
                (actual.normal[channel] - expected.normal[channel]).abs() < 2.0e-5,
                "sample {index} normal channel {channel}: {} != {}",
                actual.normal[channel],
                expected.normal[channel]
            );
            assert_eq!(actual.emissive[channel], expected.emissive[channel]);
        }
        assert!(
            (actual.pdf_area[0] - expected.pdf_area[0]).abs() < 2.0e-5,
            "sample {index} area PDF: {} != {}",
            actual.pdf_area[0],
            expected.pdf_area[0]
        );
    }

    // Reuse the completed descriptor set with a scene that has no emitters.
    // The sampler must produce explicit empty records, not malformed-data sentinels.
    let no_emissive_materials: Vec<_> = materials
        .iter()
        .map(|material| PathMaterial {
            emissive: [0.0; 3],
            ..*material
        })
        .collect();
    let no_emissive_bytes =
        encode_path_materials(&no_emissive_materials).expect("encode non-emissive materials");
    let no_emissive_buffer = upload_buffer(
        &device,
        storage,
        BufferMemoryLocation::Upload,
        &no_emissive_bytes,
    );
    let empty_emitter_indices = encode_path_emissive_triangle_indices(&bvh, &no_emissive_materials)
        .expect("encode empty emitter index table");
    let empty_emitter_index_buffer = upload_buffer(
        &device,
        storage,
        BufferMemoryLocation::Upload,
        &empty_emitter_indices,
    );
    let no_emitter_lease = descriptor_set
        .write_buffer_descriptors(&[
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 0,
                array_element: 0,
                buffer: &triangle_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 1,
                array_element: 0,
                buffer: &no_emissive_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 2,
                array_element: 0,
                buffer: &random_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 3,
                array_element: 0,
                buffer: &empty_emitter_index_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 4,
                array_element: 0,
                buffer: &output_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("update no-emitter descriptors");
    let mut empty_command_buffer = command_pool
        .allocate_primary()
        .expect("allocate no-emitter command buffer");
    let mut empty_recording = empty_command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin no-emitter recording");
    assert!(matches!(
        sampler.record(
            no_emitter_lease.as_ref(),
            PathEmissiveSampleParameters {
                sample_count: randoms.len() as u32,
                triangle_count: triangles.len() as u32,
                emitter_count: 0,
                reserved: 0,
            },
            &triangle_buffer,
            &no_emissive_buffer,
            &random_buffer,
            &emitter_index_buffer,
            &output_buffer,
            &mut empty_recording,
        ),
        Err(z_ideal_runtime::PathEmissiveSampleError::DescriptorResourceMismatch)
    ));
    sampler
        .record(
            no_emitter_lease.as_ref(),
            PathEmissiveSampleParameters {
                sample_count: randoms.len() as u32,
                triangle_count: triangles.len() as u32,
                emitter_count: 0,
                reserved: 0,
            },
            &triangle_buffer,
            &no_emissive_buffer,
            &random_buffer,
            &empty_emitter_index_buffer,
            &output_buffer,
            &mut empty_recording,
        )
        .expect("record no-emitter sampling");
    let empty_executable = empty_recording.end().expect("finish no-emitter recording");
    let mut empty_submission = queue
        .submit(empty_executable, &[], &[], &[])
        .expect("submit no-emitter sampling");
    assert_eq!(
        empty_submission
            .wait(u64::MAX)
            .expect("wait for no-emitter dispatch"),
        FenceWaitResult::Signaled
    );
    drop(empty_submission);
    drop(no_emitter_lease);
    output_buffer
        .read(0, &mut output)
        .expect("read empty emitter records");
    for index in 0..randoms.len() {
        assert_eq!(
            decode_path_emissive_sample(&output[index * 64..(index + 1) * 64])
                .expect("decode no-emitter record"),
            None
        );
    }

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
