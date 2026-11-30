use std::sync::Arc;

use ash::vk;
use z_ideal_renderer::{
    BufferConfig, BufferMemoryLocation, CommandPoolConfig, CpuBvh, DescriptorBinding,
    DescriptorPoolConfig, DescriptorPoolSize, DescriptorSetLayoutConfig, FenceWaitResult, Ray,
    Triangle, VulkanBuffer, VulkanCommandPool, VulkanConfig, VulkanDescriptorPool,
    VulkanDescriptorSetLayout, VulkanDevice, VulkanInstance, VulkanPipelineLayout, VulkanQueue,
    VulkanShaderModule,
};
use z_ideal_runtime::{
    PathEmissiveHitMisInput, PathEmissiveHitMisParameters, PathMaterial, PathTraceConfig,
    PathTraceDispatchPlan, PathTraceDispatchStage, VulkanBvhBuffers, VulkanPathEmissiveHitMis,
    compile_path_emissive_hit_mis_shader, encode_path_emissive_hit_mis_inputs,
    encode_path_materials, encode_query_rays, path_emissive_hit_mis_weight,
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
            size: bytes.len() as u64,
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
fn emissive_hit_mis_compute_matches_cpu_reference() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal emissive-hit MIS validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue = VulkanQueue::compute(&device).expect("select compute queue");
    let command_pool =
        VulkanCommandPool::new_for_queue(&device, &queue, CommandPoolConfig::default())
            .expect("create command pool");

    let floor = Triangle {
        a: [-2.0, -2.0, 0.0],
        b: [2.0, -2.0, 0.0],
        c: [0.0, 2.0, 0.0],
    };
    let emitter = Triangle {
        a: [-1.0, -1.0, 2.0],
        b: [0.0, 1.0, 2.0],
        c: [1.0, -1.0, 2.0],
    };
    let bvh = CpuBvh::build(&[floor, emitter]).expect("build BVH");
    let bvh_buffers = VulkanBvhBuffers::upload(&device, &bvh).expect("upload BVH");
    let ray = Ray::new([0.0, 0.0, 0.0001], [0.0, 0.0, 1.0], 0.0001, 10.0)
        .expect("construct continuation ray");
    let rays = [ray, ray];
    let hit = bvh.trace(ray).expect("continuation ray hits emitter");
    assert_eq!(hit.primitive_index, 1);
    let ray_bytes = encode_query_rays(&rays);
    let mut hit_bytes = Vec::with_capacity(64);
    for _ in 0..2 {
        for value in [hit.distance, hit.barycentric_u, hit.barycentric_v, 0.0] {
            hit_bytes.extend_from_slice(&value.to_ne_bytes());
        }
        for value in [hit.primitive_index, 1, 0, 0] {
            hit_bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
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
    ];
    let material_bytes = encode_path_materials(&materials).expect("encode materials");
    let previous = [
        PathEmissiveHitMisInput::new(Some([0.0, 0.0, 0.0]), 0.25).expect("secondary path"),
        PathEmissiveHitMisInput::new(None, 0.0).expect("primary path"),
    ];
    let previous_bytes =
        encode_path_emissive_hit_mis_inputs(&previous).expect("encode previous vertices");
    // The compute stage must produce complete outputs without a prefilled
    // emission buffer; zeroed storage catches accidental read-before-write.
    let contribution_bytes: Vec<u8> = (0..2)
        .flat_map(|_| [0.0_f32; 4])
        .flat_map(f32::to_ne_bytes)
        .collect();
    let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let ray_buffer = upload_buffer(&device, storage, BufferMemoryLocation::Upload, &ray_bytes);
    let hit_buffer = upload_buffer(&device, storage, BufferMemoryLocation::Upload, &hit_bytes);
    let material_buffer = upload_buffer(
        &device,
        storage,
        BufferMemoryLocation::Upload,
        &material_bytes,
    );
    let previous_buffer = upload_buffer(
        &device,
        storage,
        BufferMemoryLocation::Upload,
        &previous_bytes,
    );
    let mut contribution_buffer = upload_buffer(
        &device,
        storage,
        BufferMemoryLocation::Upload,
        &contribution_bytes,
    );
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
    let pool = VulkanDescriptorPool::new(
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
    let mut set = pool.allocate_set(&layout).expect("allocate descriptor set");
    let lease = set
        .write_buffer_descriptors(&[
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 0,
                array_element: 0,
                buffer: bvh_buffers.triangles(),
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 1,
                array_element: 0,
                buffer: &ray_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 2,
                array_element: 0,
                buffer: &hit_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 3,
                array_element: 0,
                buffer: &material_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 4,
                array_element: 0,
                buffer: &previous_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 5,
                array_element: 0,
                buffer: &contribution_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("write descriptors");
    let shader = VulkanShaderModule::new(
        &device,
        compile_path_emissive_hit_mis_shader().expect("compile shader"),
    )
    .expect("create shader module");
    let push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let pipeline_layout =
        VulkanPipelineLayout::new(&device, &[&layout], &push_range).expect("pipeline layout");
    let renderer =
        VulkanPathEmissiveHitMis::new(&pipeline_layout, &shader).expect("compute pipeline");
    let mut command_buffer = command_pool
        .allocate_primary()
        .expect("allocate command buffer");
    let mut recording = command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin recording");
    let plan = PathTraceDispatchPlan::new(
        2,
        PathTraceConfig::new(0, None).expect("valid MIS plan config"),
    )
    .expect("build MIS plan");
    let emissive_mis_dispatch = plan
        .dispatches()
        .iter()
        .position(|dispatch| dispatch.stage == PathTraceDispatchStage::EmissiveHitMis)
        .expect("emissive-hit MIS stage");
    let parameters = PathEmissiveHitMisParameters {
        ray_count: 2,
        triangle_count: 2,
        emitter_count: 1,
        reserved: 0,
    };
    assert!(
        renderer
            .record_plan_dispatch(
                &plan,
                emissive_mis_dispatch + 1,
                lease.as_ref(),
                parameters,
                bvh_buffers.triangles(),
                &ray_buffer,
                &hit_buffer,
                &material_buffer,
                &previous_buffer,
                &contribution_buffer,
                &mut recording,
            )
            .is_err(),
        "wrong planner stage must be rejected"
    );
    let mut mismatched_parameters = parameters;
    mismatched_parameters.ray_count += 1;
    assert!(
        renderer
            .record_plan_dispatch(
                &plan,
                emissive_mis_dispatch,
                lease.as_ref(),
                mismatched_parameters,
                bvh_buffers.triangles(),
                &ray_buffer,
                &hit_buffer,
                &material_buffer,
                &previous_buffer,
                &contribution_buffer,
                &mut recording,
            )
            .is_err(),
        "path-count mismatch must be rejected"
    );
    renderer
        .record_plan_dispatch(
            &plan,
            emissive_mis_dispatch,
            lease.as_ref(),
            parameters,
            bvh_buffers.triangles(),
            &ray_buffer,
            &hit_buffer,
            &material_buffer,
            &previous_buffer,
            &contribution_buffer,
            &mut recording,
        )
        .expect("record emissive-hit MIS");
    let executable = recording.end().expect("finish recording");
    let mut submission = queue
        .submit(executable, &[], &[], &[])
        .expect("submit compute dispatch");
    assert_eq!(
        submission.wait(u64::MAX).expect("wait for dispatch"),
        FenceWaitResult::Signaled
    );
    drop(submission);
    drop(lease);

    let mut output = vec![0_u8; 32];
    contribution_buffer
        .read(0, &mut output)
        .expect("read emissive contributions");
    let hit_position = [
        ray.origin()[0] + ray.direction()[0] * hit.distance,
        ray.origin()[1] + ray.direction()[1] * hit.distance,
        ray.origin()[2] + ray.direction()[2] * hit.distance,
    ];
    let normal = [0.0, 0.0, -1.0];
    let expected_weight =
        path_emissive_hit_mis_weight(Some([0.0, 0.0, 0.0]), hit_position, normal, 2.0, 1, 0.25)
            .expect("CPU MIS reference");
    for channel in 0..3 {
        let actual = f32::from_ne_bytes(
            output[channel * 4..channel * 4 + 4]
                .try_into()
                .expect("secondary channel"),
        );
        let expected = [2.0, 1.0, 0.5][channel] * expected_weight;
        assert!(
            (actual - expected).abs() < 2.0e-5,
            "secondary path channel {channel}: {actual} != {expected}"
        );
        let primary = f32::from_ne_bytes(
            output[16 + channel * 4..16 + channel * 4 + 4]
                .try_into()
                .expect("primary channel"),
        );
        assert_eq!(primary, [2.0, 1.0, 0.5][channel]);
    }
    assert_eq!(
        f32::from_ne_bytes(output[12..16].try_into().expect("secondary alpha")),
        1.0
    );
    assert_eq!(
        f32::from_ne_bytes(output[28..32].try_into().expect("primary alpha")),
        1.0
    );

    // Reacquire the descriptor lease after host readback so the output buffer
    // is no longer immutably borrowed while it is read.
    let empty_lease = set
        .write_buffer_descriptors(&[
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 0,
                array_element: 0,
                buffer: bvh_buffers.triangles(),
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 1,
                array_element: 0,
                buffer: &ray_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 2,
                array_element: 0,
                buffer: &hit_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 3,
                array_element: 0,
                buffer: &material_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 4,
                array_element: 0,
                buffer: &previous_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 5,
                array_element: 0,
                buffer: &contribution_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("rewrite no-emitter descriptors");
    // A valid scene with no emissive triangles must write a zero contribution
    // rather than an error sentinel, even when the output buffer was reused.
    let mut empty_command_buffer = command_pool
        .allocate_primary()
        .expect("allocate no-emitter command buffer");
    let mut empty_recording = empty_command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin no-emitter recording");
    let no_emitters = PathEmissiveHitMisParameters {
        emitter_count: 0,
        ..parameters
    };
    renderer
        .record_plan_dispatch(
            &plan,
            emissive_mis_dispatch,
            empty_lease.as_ref(),
            no_emitters,
            bvh_buffers.triangles(),
            &ray_buffer,
            &hit_buffer,
            &material_buffer,
            &previous_buffer,
            &contribution_buffer,
            &mut empty_recording,
        )
        .expect("record valid no-emitter scene");
    let empty_executable = empty_recording.end().expect("finish no-emitter recording");
    let mut empty_submission = queue
        .submit(empty_executable, &[], &[], &[])
        .expect("submit no-emitter dispatch");
    assert_eq!(
        empty_submission
            .wait(u64::MAX)
            .expect("wait for no-emitter dispatch"),
        FenceWaitResult::Signaled
    );
    drop(empty_submission);
    drop(empty_lease);
    let mut empty_output = vec![0_u8; 32];
    contribution_buffer
        .read(0, &mut empty_output)
        .expect("read no-emitter contributions");
    for path in 0..2 {
        let record = &empty_output[path * 16..(path + 1) * 16];
        for channel in 0..3 {
            let value = f32::from_ne_bytes(
                record[channel * 4..channel * 4 + 4]
                    .try_into()
                    .expect("radiance channel"),
            );
            assert_eq!(value, 0.0);
        }
        assert_eq!(
            f32::from_ne_bytes(record[12..16].try_into().expect("radiance status")),
            1.0,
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
