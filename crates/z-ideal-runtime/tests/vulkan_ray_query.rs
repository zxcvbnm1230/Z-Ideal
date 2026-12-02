use std::sync::Arc;

use ash::vk;
use z_ideal_renderer::{
    BufferBarrier, BufferConfig, BufferMemoryLocation, CommandPoolConfig, CpuBvh,
    DescriptorBinding, DescriptorPoolConfig, DescriptorPoolSize, DescriptorSetLayoutConfig,
    FenceWaitResult, Ray, Triangle, VulkanBuffer, VulkanCommandPool, VulkanConfig,
    VulkanDescriptorPool, VulkanDescriptorSetLayout, VulkanDevice, VulkanInstance,
    VulkanPipelineLayout, VulkanQueue, VulkanShaderModule,
};
use z_ideal_runtime::{
    PathTraceConfig, PathTraceDispatchPlan, PathTraceDispatchStage, VulkanBvhBuffers,
    VulkanBvhRayQueryRenderer, VulkanPathQueueResources, VulkanPathQueueStepDescriptorSet,
    VulkanPathRoulette, VulkanPathRouletteDescriptorSet, compile_bvh_ray_query_shader,
    compile_path_roulette_shader, decode_ray_hit, encode_query_rays,
    path_queue_step_descriptor_layout, path_queue_step_descriptor_pool,
    path_roulette_descriptor_layout, path_roulette_descriptor_pool,
};

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn persistent_path_queue_resources_allocate_distinct_initialized_storage() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal path queue resource validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let mut resources = VulkanPathQueueResources::new(&device, 3)
        .expect("allocate persistent fixed-index path storage");

    assert_eq!(resources.path_count(), 3);
    for slot_index in 0..=1 {
        let slot = resources
            .slot(slot_index)
            .expect("coherent path queue slot");
        assert_eq!(slot.index(), slot_index);
        assert_eq!(
            slot.rays().handle(),
            resources.ray_buffer(slot_index).expect("ray slot").handle()
        );
        assert_eq!(
            slot.throughput().handle(),
            resources
                .throughput_buffer(slot_index)
                .expect("throughput slot")
                .handle()
        );
        assert_eq!(
            slot.radiance().handle(),
            resources
                .radiance_buffer(slot_index)
                .expect("radiance slot")
                .handle()
        );
    }
    assert!(resources.slot(2).is_none());
    for slot in 0..=1 {
        let rays = resources.ray_buffer(slot).expect("ray parity slot");
        let throughput = resources
            .throughput_buffer(slot)
            .expect("throughput parity slot");
        let radiance = resources
            .radiance_buffer(slot)
            .expect("radiance parity slot");
        assert_eq!(rays.size(), 3 * 32);
        assert_eq!(throughput.size(), 3 * 16);
        assert_eq!(radiance.size(), 3 * 16);
        for buffer in [rays, throughput, radiance] {
            assert_eq!(buffer.memory_location(), BufferMemoryLocation::DeviceLocal);
            assert!(
                buffer
                    .memory_properties()
                    .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
            );
            assert!(buffer.usage().contains(vk::BufferUsageFlags::TRANSFER_DST));
        }
        assert!(rays.usage().contains(vk::BufferUsageFlags::STORAGE_BUFFER));
        assert!(
            throughput
                .usage()
                .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
        );
        assert!(
            radiance
                .usage()
                .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
        );
    }
    assert_eq!(resources.secondary_rays().size(), 3 * 64);
    assert_eq!(resources.bounce_radiance().size(), 3 * 16);
    for buffer in [resources.secondary_rays(), resources.bounce_radiance()] {
        assert_eq!(buffer.memory_location(), BufferMemoryLocation::DeviceLocal);
        assert!(
            buffer
                .memory_properties()
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        );
        assert!(buffer.usage().contains(vk::BufferUsageFlags::TRANSFER_DST));
    }
    assert!(resources.ray_buffer(2).is_none());

    let ray = Ray::new([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 0.001, 10.0).expect("valid initial ray");
    let ray_bytes = encode_query_rays(&[ray; 3]);
    resources
        .write_initial_rays(&ray_bytes)
        .expect("initialize primary ray queue");
    assert!(
        resources
            .write_initial_rays(&ray_bytes[..ray_bytes.len() - 1])
            .is_err()
    );
    device
        .wait_idle()
        .expect("wait for resource teardown safety");
}

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn persistent_path_queue_descriptor_set_retains_all_parity_resources() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal path queue descriptor validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue = VulkanQueue::compute(&device).expect("select compute queue");
    let command_pool =
        VulkanCommandPool::new_for_queue(&device, &queue, CommandPoolConfig::default())
            .expect("create compute command pool");
    let resources =
        VulkanPathQueueResources::new(&device, 4).expect("allocate persistent path queue buffers");
    let layout = VulkanDescriptorSetLayout::new(&device, path_queue_step_descriptor_layout())
        .expect("create queue-step descriptor layout");
    let pool = VulkanDescriptorPool::new(&device, path_queue_step_descriptor_pool())
        .expect("create queue-step descriptor pool");
    let incompatible_layout =
        VulkanDescriptorSetLayout::new(&device, DescriptorSetLayoutConfig::default())
            .expect("create intentionally incompatible descriptor layout");
    assert!(VulkanPathQueueStepDescriptorSet::new(&pool, &incompatible_layout).is_err());
    drop(incompatible_layout);
    let mut set = VulkanPathQueueStepDescriptorSet::new(&pool, &layout)
        .expect("allocate ABI-checked queue-step descriptor set");
    let lease = set
        .write_for_parity(&resources, 0)
        .expect("write parity-zero queue-step descriptors");
    assert_eq!(lease.retained_buffer_count(), 7);
    assert_eq!(lease.retained_image_view_count(), 0);
    assert_eq!(lease.retained_sampler_count(), 0);
    drop(lease);
    assert!(set.write_for_parity(&resources, 2).is_err());
    let lease = set
        .write_for_parity(&resources, 1)
        .expect("rewrite descriptors for parity-one queue step");
    assert_eq!(lease.retained_buffer_count(), 7);
    drop(lease);

    let queue_shader = VulkanShaderModule::new(
        &device,
        z_ideal_runtime::compile_path_queue_step_shader().expect("compile queue-step shader"),
    )
    .expect("create queue-step shader module");
    let push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let pipeline_layout = VulkanPipelineLayout::new(&device, &[&layout], &push_range)
        .expect("create queue-step pipeline layout");
    let queue_step = z_ideal_runtime::VulkanPathQueueStep::new(&pipeline_layout, &queue_shader)
        .expect("create queue-step compute pipeline");
    let plan = PathTraceDispatchPlan::new(
        resources.path_count(),
        PathTraceConfig::new(1, None).expect("valid one-bounce path configuration"),
    )
    .expect("build queue-step dispatch plan");
    let queue_dispatch_index = plan
        .dispatches()
        .iter()
        .position(|dispatch| dispatch.stage == PathTraceDispatchStage::PathQueueAdvance)
        .expect("plan contains a queue-advance dispatch");
    assert!(set.write_for_plan_dispatch(&plan, 0, &resources).is_err());
    let mismatched_plan = PathTraceDispatchPlan::new(
        resources.path_count() - 1,
        PathTraceConfig::new(1, None).expect("valid mismatched path configuration"),
    )
    .expect("build mismatched path-count plan");
    assert!(
        set.write_for_plan_dispatch(&mismatched_plan, queue_dispatch_index, &resources)
            .is_err()
    );
    let lease = set
        .write_for_plan_dispatch(&plan, queue_dispatch_index, &resources)
        .expect("bind persistent resources from planned queue-advance entry");
    let mut command_buffer = command_pool
        .allocate_primary()
        .expect("allocate queue-step command buffer");
    let mut recording = command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin queue-step command recording");
    assert!(matches!(
        queue_step.record_for_parity(&lease, &resources, 1, &mut recording),
        Err(z_ideal_runtime::PathQueueStepError::DescriptorParityMismatch)
    ));
    assert!(matches!(
        queue_step.record_plan_dispatch(&plan, 0, &lease, &resources, &mut recording),
        Err(z_ideal_runtime::PathQueueStepError::InvalidPlanDispatch)
    ));
    queue_step
        .record_plan_dispatch(
            &plan,
            queue_dispatch_index,
            &lease,
            &resources,
            &mut recording,
        )
        .expect("record planned queue step from persistent resources");
    let executable = recording.end().expect("finish queue-step recording");
    let mut submission = queue
        .submit(executable, &[], &[], &[])
        .expect("submit queue-step dispatch");
    assert_eq!(
        submission
            .wait(u64::MAX)
            .expect("wait for queue-step dispatch"),
        FenceWaitResult::Signaled
    );
    drop(submission);
    drop(lease);
    device
        .wait_idle()
        .expect("wait for descriptor resource teardown");
}

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn roulette_descriptor_lease_binds_and_validates_the_planned_queue_slots() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal roulette descriptor validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue = VulkanQueue::compute(&device).expect("select compute queue");
    let command_pool =
        VulkanCommandPool::new_for_queue(&device, &queue, CommandPoolConfig::default())
            .expect("create compute command pool");
    let resources = VulkanPathQueueResources::new(&device, 4).expect("allocate queue resources");
    let other_resources = VulkanPathQueueResources::new(&device, 4).expect("allocate second queue");
    let mut random = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: 4 * 16,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("allocate roulette random records");
    random
        .write(0, &[0; 64])
        .expect("initialize roulette random records");
    let layout = VulkanDescriptorSetLayout::new(&device, path_roulette_descriptor_layout())
        .expect("create roulette descriptor layout");
    let pool = VulkanDescriptorPool::new(&device, path_roulette_descriptor_pool())
        .expect("create roulette descriptor pool");
    let mut descriptor_set = VulkanPathRouletteDescriptorSet::new(&pool, &layout)
        .expect("allocate ABI-checked roulette descriptor set");
    let plan = PathTraceDispatchPlan::new(
        4,
        PathTraceConfig::new(1, Some(1)).expect("valid roulette config"),
    )
    .expect("build roulette dispatch plan");
    let roulette_index = plan
        .dispatches()
        .iter()
        .position(|entry| entry.stage == PathTraceDispatchStage::RussianRoulette)
        .expect("plan includes roulette");
    assert!(
        descriptor_set
            .write_for_plan_dispatch(&plan, 0, &resources, &random)
            .is_err()
    );
    let lease = descriptor_set
        .write_for_plan_dispatch(&plan, roulette_index, &resources, &random)
        .expect("bind planned roulette input/output slots");
    assert_eq!(lease.retained_buffer_count(), 7);
    assert_eq!(
        lease.input_slot(),
        plan.dispatches()[roulette_index].input_ray_buffer
    );
    assert_eq!(
        lease.output_slot(),
        plan.dispatches()[roulette_index].output_ray_buffer
    );
    let shader = VulkanShaderModule::new(
        &device,
        compile_path_roulette_shader().expect("compile roulette shader"),
    )
    .expect("create roulette shader module");
    let push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let pipeline_layout = VulkanPipelineLayout::new(&device, &[&layout], &push_range)
        .expect("create roulette pipeline layout");
    let roulette =
        VulkanPathRoulette::new(&pipeline_layout, &shader).expect("create roulette pipeline");
    let mut command_buffer = command_pool
        .allocate_primary()
        .expect("allocate command buffer");
    let mut recording = command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin command recording");
    let parameters = z_ideal_runtime::PathRouletteParameters {
        ray_count: 4,
        reserved: [0; 3],
    };
    assert!(matches!(
        roulette.record_plan_dispatch_with_resources(
            &plan,
            roulette_index,
            &lease,
            parameters,
            &other_resources,
            &random,
            &mut recording,
        ),
        Err(z_ideal_runtime::PathRouletteError::DescriptorParityMismatch)
    ));
    roulette
        .record_plan_dispatch_with_resources(
            &plan,
            roulette_index,
            &lease,
            parameters,
            &resources,
            &random,
            &mut recording,
        )
        .expect("record roulette using matching typed descriptor lease");
    let _executable = recording.end().expect("finish command recording");
}

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn bvh_ray_query_and_first_bounce_compute_match_cpu_reference() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal BVH ray-query validation".to_owned(),
            enable_validation: true,
        })
        .expect("create validation-enabled Vulkan instance"),
    );
    let device = VulkanDevice::new(Arc::clone(&instance)).expect("create Vulkan device");
    let queue = VulkanQueue::compute(&device).expect("select compute-capable queue");

    let empty_bvh = CpuBvh::build(&[]).expect("build empty BVH");
    let empty_gpu_bvh = VulkanBvhBuffers::upload(&device, &empty_bvh).expect("upload empty BVH");
    assert_eq!(empty_gpu_bvh.node_count(), 0);
    assert_eq!(empty_gpu_bvh.triangle_count(), 0);
    assert_eq!(empty_gpu_bvh.primitive_count(), 0);
    for buffer in [
        empty_gpu_bvh.nodes(),
        empty_gpu_bvh.triangles(),
        empty_gpu_bvh.primitive_indices(),
    ] {
        assert_eq!(buffer.memory_location(), BufferMemoryLocation::DeviceLocal);
        assert!(
            buffer
                .memory_properties()
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        );
        assert!(
            buffer
                .usage()
                .contains(vk::BufferUsageFlags::STORAGE_BUFFER)
        );
        assert!(buffer.usage().contains(vk::BufferUsageFlags::TRANSFER_DST));
    }
    assert_eq!(empty_gpu_bvh.nodes().size(), 4);
    assert_eq!(empty_gpu_bvh.triangles().size(), 4);
    assert_eq!(empty_gpu_bvh.primitive_indices().size(), 4);
    drop(empty_gpu_bvh);

    let triangles: Vec<_> = (0..5)
        .map(|index| {
            let x = index as f32 * 2.0;
            Triangle {
                a: [x, 0.0, 0.0],
                b: [x + 1.0, 0.0, 0.0],
                c: [x, 1.0, 0.0],
            }
        })
        .collect();
    // This blocker lies on the first hit's directional-light ray but outside its
    // diagonal camera ray, so it must affect shading without changing primary hits.
    let mut triangles = triangles;
    triangles.push(Triangle {
        a: [0.0, 0.0, 1.0],
        b: [1.0, 0.0, 1.0],
        c: [0.0, 1.0, 1.0],
    });
    let bvh = CpuBvh::build(&triangles).expect("build CPU reference BVH");
    assert!(
        bvh.nodes().len() > 1,
        "fixture must exercise internal BVH nodes"
    );
    let rays = [
        Ray::new([-0.75, 0.25, 1.0], [1.0, 0.0, -1.0], 0.0001, 10.0).expect("create first hit ray"),
        Ray::new([4.25, 0.25, 1.0], [0.0, 0.0, -1.0], 0.0001, 10.0).expect("create second hit ray"),
        Ray::new([20.0, 2.0, 1.0], [0.0, 0.0, -1.0], 0.0001, 30.0).expect("create miss ray"),
    ];
    let cpu_hits: Vec<_> = rays.iter().map(|ray| bvh.trace(*ray)).collect();

    let bvh_buffers =
        VulkanBvhBuffers::upload(&device, &bvh).expect("upload immutable BVH storage buffers");
    for buffer in [
        bvh_buffers.nodes(),
        bvh_buffers.triangles(),
        bvh_buffers.primitive_indices(),
    ] {
        assert_eq!(buffer.memory_location(), BufferMemoryLocation::DeviceLocal);
        assert!(
            buffer
                .memory_properties()
                .contains(vk::MemoryPropertyFlags::DEVICE_LOCAL)
        );
        assert!(buffer.usage().contains(vk::BufferUsageFlags::TRANSFER_DST));
    }
    let ray_data = encode_query_rays(&rays);
    let storage_usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let mut ray_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: ray_data.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create ray buffer");
    let mut hit_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: (rays.len() * 32) as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("create hit readback buffer");
    ray_buffer.write(0, &ray_data).expect("upload rays");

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
    .expect("create ray-query descriptor layout");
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
    .expect("create ray-query descriptor pool");
    let mut descriptor_set = descriptor_pool
        .allocate_set(&descriptor_layout)
        .expect("allocate ray-query descriptor set");
    let descriptor_lease = descriptor_set
        .write_buffer_descriptors(&[
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 0,
                array_element: 0,
                buffer: bvh_buffers.nodes(),
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 1,
                array_element: 0,
                buffer: bvh_buffers.triangles(),
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 2,
                array_element: 0,
                buffer: bvh_buffers.primitive_indices(),
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 3,
                array_element: 0,
                buffer: &ray_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 4,
                array_element: 0,
                buffer: &hit_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("write ray-query descriptors");

    let shader = VulkanShaderModule::new(
        &device,
        compile_bvh_ray_query_shader().expect("compile BVH ray-query shader"),
    )
    .expect("create BVH ray-query shader module");
    let push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let pipeline_layout = VulkanPipelineLayout::new(&device, &[&descriptor_layout], &push_range)
        .expect("create ray-query pipeline layout");
    let ray_query = VulkanBvhRayQueryRenderer::new(&pipeline_layout, &shader)
        .expect("create ray-query compute renderer");

    let command_pool =
        VulkanCommandPool::new_for_queue(&device, &queue, CommandPoolConfig::default())
            .expect("create ray-query command pool");
    let mut command_buffer = command_pool
        .allocate_primary()
        .expect("allocate ray-query command buffer");
    let mut recording = command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin ray-query recording");
    bvh_buffers
        .record_upload_barrier(&mut recording)
        .expect("make uploaded BVH arrays visible to compute");
    recording
        .pipeline_barrier(
            vk::PipelineStageFlags::HOST,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[BufferBarrier {
                buffer: &ray_buffer,
                source_access: vk::AccessFlags::HOST_WRITE,
                destination_access: vk::AccessFlags::SHADER_READ,
                offset: 0,
                size: vk::WHOLE_SIZE,
            }],
            &[],
        )
        .expect("make uploaded rays visible to compute");
    let query_plan = PathTraceDispatchPlan::new(
        rays.len() as u32,
        PathTraceConfig::new(0, None).expect("valid terminal-only path config"),
    )
    .expect("build BVH query plan");
    let query_dispatch = query_plan
        .dispatches()
        .iter()
        .position(|dispatch| dispatch.stage == PathTraceDispatchStage::BvhRayQuery)
        .expect("plan contains initial BVH query");
    assert!(
        ray_query
            .record_plan_dispatch(
                &query_plan,
                query_dispatch + 1,
                descriptor_lease.as_ref(),
                &bvh_buffers,
                rays.len() as u32,
                &ray_buffer,
                &hit_buffer,
                &mut recording,
            )
            .is_err(),
        "non-BVH plan stages must be rejected before recording"
    );
    assert!(
        ray_query
            .record_plan_dispatch(
                &query_plan,
                query_dispatch,
                descriptor_lease.as_ref(),
                &bvh_buffers,
                rays.len() as u32 + 1,
                &ray_buffer,
                &hit_buffer,
                &mut recording,
            )
            .is_err(),
        "path-count mismatches must be rejected before recording"
    );
    assert!(matches!(
        ray_query.record_plan_dispatch(
            &query_plan,
            query_dispatch,
            descriptor_lease.as_ref(),
            &bvh_buffers,
            rays.len() as u32,
            &ray_buffer,
            &ray_buffer,
            &mut recording,
        ),
        Err(z_ideal_runtime::BvhRayQueryError::DescriptorResourceMismatch)
    ));
    ray_query
        .record_plan_dispatch(
            &query_plan,
            query_dispatch,
            descriptor_lease.as_ref(),
            &bvh_buffers,
            rays.len() as u32,
            &ray_buffer,
            &hit_buffer,
            &mut recording,
        )
        .expect("record planned BVH ray-query compute pass");
    let executable = recording.end().expect("finish ray-query command buffer");
    let mut submission = queue
        .submit(executable, &[], &[], &[])
        .expect("submit ray-query compute work");
    assert_eq!(
        submission
            .wait(u64::MAX)
            .expect("wait for ray-query compute"),
        FenceWaitResult::Signaled
    );
    drop(submission);
    drop(descriptor_lease);

    let mut hit_bytes = vec![0_u8; rays.len() * 32];
    hit_buffer
        .read(0, &mut hit_bytes)
        .expect("read GPU ray hits");
    for (index, cpu_hit) in cpu_hits.iter().enumerate() {
        let record = &hit_bytes[index * 32..(index + 1) * 32];
        let gpu_hit = decode_ray_hit(record).expect("decode GPU ray hit");
        assert_eq!(
            gpu_hit.is_some(),
            cpu_hit.is_some(),
            "hit/miss mismatch for ray {index}"
        );
        if let (Some(gpu_hit), Some(cpu_hit)) = (gpu_hit, cpu_hit) {
            assert_eq!(gpu_hit.primitive_index, cpu_hit.primitive_index);
            assert!((gpu_hit.distance - cpu_hit.distance).abs() < 1.0e-5);
            assert!((gpu_hit.barycentric_u - cpu_hit.barycentric_u).abs() < 1.0e-5);
            assert!((gpu_hit.barycentric_v - cpu_hit.barycentric_v).abs() < 1.0e-5);
        }
    }

    let material = z_ideal_runtime::GpuPathMaterial {
        base_metallic: [0.8, 0.4, 0.2, 0.0],
        emissive_roughness: [0.0, 0.0, 0.0, 0.5],
    };
    let mut material_bytes = Vec::with_capacity(triangles.len() * 32);
    for _ in &triangles {
        for value in material
            .base_metallic
            .into_iter()
            .chain(material.emissive_roughness)
        {
            material_bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
    let mut material_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: material_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create path-material buffer");
    material_buffer
        .write(0, &material_bytes)
        .expect("upload path materials");

    // Exercise environment next-event estimation, BVH visibility, and balance MIS.
    // The first primary hit is shadowed by the fixture blocker; the second is visible.
    let mut nee_sample_bytes = Vec::with_capacity(rays.len() * 48);
    for _ in &rays {
        for value in [
            0.0_f32, 0.0, 1.0, 0.0, 2.0, 1.0, 0.5, 0.0, 0.25, 0.0, 0.0, 0.0,
        ] {
            nee_sample_bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
    let mut nee_sample_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: nee_sample_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create environment NEE sample buffer");
    nee_sample_buffer
        .write(0, &nee_sample_bytes)
        .expect("upload environment NEE samples");
    let mut nee_output = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: (rays.len() * 16) as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("create environment NEE output buffer");
    let nee_layout = VulkanDescriptorSetLayout::new(
        &device,
        DescriptorSetLayoutConfig {
            bindings: (0..8)
                .map(|binding| DescriptorBinding {
                    binding,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                })
                .collect(),
        },
    )
    .expect("create environment NEE descriptor layout");
    let nee_pool = VulkanDescriptorPool::new(
        &device,
        DescriptorPoolConfig {
            max_sets: 1,
            pool_sizes: vec![DescriptorPoolSize {
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 8,
            }],
        },
    )
    .expect("create environment NEE descriptor pool");
    let mut nee_set = nee_pool
        .allocate_set(&nee_layout)
        .expect("allocate environment NEE descriptor set");
    let nee_lease = nee_set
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
                buffer: bvh_buffers.nodes(),
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 5,
                array_element: 0,
                buffer: bvh_buffers.primitive_indices(),
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 6,
                array_element: 0,
                buffer: &nee_sample_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 7,
                array_element: 0,
                buffer: &nee_output,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("write environment NEE descriptors");
    let nee_shader = VulkanShaderModule::new(
        &device,
        z_ideal_runtime::compile_path_environment_nee_shader()
            .expect("compile environment NEE shader"),
    )
    .expect("create environment NEE shader module");
    let nee_push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let nee_pipeline_layout = VulkanPipelineLayout::new(&device, &[&nee_layout], &nee_push)
        .expect("create environment NEE pipeline layout");
    let nee_renderer =
        z_ideal_runtime::VulkanPathEnvironmentNee::new(&nee_pipeline_layout, &nee_shader)
            .expect("create environment NEE renderer");
    let mut nee_command = command_pool
        .allocate_primary()
        .expect("allocate environment NEE command buffer");
    let mut nee_recording = nee_command
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin environment NEE recording");
    let nee_plan = z_ideal_runtime::PathTraceDispatchPlan::new(
        rays.len() as u32,
        z_ideal_runtime::PathTraceConfig::new(0, None).expect("valid NEE plan config"),
    )
    .expect("build environment NEE plan");
    let nee_dispatch = nee_plan
        .dispatches()
        .iter()
        .position(|dispatch| {
            dispatch.stage == z_ideal_runtime::PathTraceDispatchStage::EnvironmentNee
        })
        .expect("environment NEE plan stage");
    let nee_parameters = z_ideal_runtime::PathEnvironmentNeeParameters {
        ray_count: rays.len() as u32,
        triangle_count: bvh_buffers.triangle_count(),
        node_count: bvh_buffers.node_count(),
        primitive_count: bvh_buffers.primitive_count(),
    };
    assert!(
        nee_renderer
            .record_plan_dispatch(
                &nee_plan,
                nee_dispatch + 1,
                nee_lease.as_ref(),
                nee_parameters,
                bvh_buffers.triangles(),
                &ray_buffer,
                &hit_buffer,
                &material_buffer,
                bvh_buffers.nodes(),
                bvh_buffers.primitive_indices(),
                &nee_sample_buffer,
                &nee_output,
                &mut nee_recording,
            )
            .is_err(),
        "non-NEE stages must be rejected"
    );
    let mut mismatched_nee_parameters = nee_parameters;
    mismatched_nee_parameters.ray_count += 1;
    assert!(
        nee_renderer
            .record_plan_dispatch(
                &nee_plan,
                nee_dispatch,
                nee_lease.as_ref(),
                mismatched_nee_parameters,
                bvh_buffers.triangles(),
                &ray_buffer,
                &hit_buffer,
                &material_buffer,
                bvh_buffers.nodes(),
                bvh_buffers.primitive_indices(),
                &nee_sample_buffer,
                &nee_output,
                &mut nee_recording,
            )
            .is_err(),
        "path-count mismatch must be rejected"
    );
    nee_renderer
        .record_plan_dispatch(
            &nee_plan,
            nee_dispatch,
            nee_lease.as_ref(),
            nee_parameters,
            bvh_buffers.triangles(),
            &ray_buffer,
            &hit_buffer,
            &material_buffer,
            bvh_buffers.nodes(),
            bvh_buffers.primitive_indices(),
            &nee_sample_buffer,
            &nee_output,
            &mut nee_recording,
        )
        .expect("record environment NEE dispatch");
    let nee_executable = nee_recording.end().expect("end environment NEE recording");
    let mut nee_submission = queue
        .submit(nee_executable, &[], &[], &[])
        .expect("submit environment NEE dispatch");
    assert_eq!(
        nee_submission
            .wait(u64::MAX)
            .expect("wait for environment NEE dispatch"),
        FenceWaitResult::Signaled
    );
    drop(nee_submission);
    drop(nee_lease);
    let mut nee_bytes = vec![0_u8; rays.len() * 16];
    nee_output
        .read(0, &mut nee_bytes)
        .expect("read environment NEE contributions");
    for index in 0..rays.len() {
        let record = &nee_bytes[index * 16..(index + 1) * 16];
        let gpu = [
            f32::from_ne_bytes(record[0..4].try_into().expect("NEE red")),
            f32::from_ne_bytes(record[4..8].try_into().expect("NEE green")),
            f32::from_ne_bytes(record[8..12].try_into().expect("NEE blue")),
            f32::from_ne_bytes(record[12..16].try_into().expect("NEE status")),
        ];
        if let Some(hit) = cpu_hits[index] {
            let normal = [0.0, 0.0, 1.0];
            let direction = rays[index].direction();
            let view = [-direction[0], -direction[1], -direction[2]];
            let expected = z_ideal_runtime::evaluate_path_environment_nee(
                z_ideal_runtime::PathEnvironmentNeeInput {
                    normal,
                    view_direction: view,
                    material: z_ideal_runtime::PathMaterial {
                        base_color: [0.8, 0.4, 0.2],
                        metallic: 0.0,
                        roughness: 0.5,
                        emissive: [0.0; 3],
                    },
                    environment_sample: z_ideal_runtime::EnvironmentDirectionSample {
                        direction: [0.0, 0.0, 1.0],
                        radiance: [2.0, 1.0, 0.5],
                        pdf: 0.25,
                    },
                    visible: index == 1,
                },
            )
            .expect("CPU environment NEE reference");
            for channel in 0..3 {
                assert!(
                    (gpu[channel] - expected.radiance[channel]).abs() < 4.0e-4,
                    "environment NEE mismatch ray {index}, channel {channel}: {} vs {}",
                    gpu[channel],
                    expected.radiance[channel]
                );
            }
            assert_eq!(gpu[3], 1.0);
            assert_eq!(
                hit.primitive_index,
                cpu_hits[index].expect("hit").primitive_index
            );
        } else {
            assert_eq!(gpu, [0.0; 4], "miss ray must not receive surface NEE");
        }
    }

    let lights = [
        z_ideal_runtime::PathDirectionalLight {
            direction_to_light: [0.0, 0.0, 1.0],
            radiance: [2.0, 2.0, 2.0],
        },
        z_ideal_runtime::PathDirectionalLight {
            direction_to_light: [
                std::f32::consts::FRAC_1_SQRT_2,
                0.0,
                std::f32::consts::FRAC_1_SQRT_2,
            ],
            radiance: [1.0, 1.0, 1.0],
        },
    ];
    let gpu_lights: Vec<_> = lights
        .iter()
        .map(|light| {
            z_ideal_runtime::GpuPathDirectionalLight::new(light.direction_to_light, light.radiance)
                .expect("validate GPU directional light")
        })
        .collect();
    let mut light_bytes = Vec::with_capacity(gpu_lights.len() * 32);
    for light in &gpu_lights {
        for value in light.direction.into_iter().chain(light.radiance) {
            light_bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
    let mut light_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: light_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create directional-light buffer");
    light_buffer
        .write(0, &light_bytes)
        .expect("upload directional lights");
    let mut radiance_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: (rays.len() * 16) as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("create radiance readback buffer");

    let shading_descriptor_layout = VulkanDescriptorSetLayout::new(
        &device,
        DescriptorSetLayoutConfig {
            bindings: (0..8)
                .map(|binding| DescriptorBinding {
                    binding,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                })
                .collect(),
        },
    )
    .expect("create first-bounce descriptor layout");
    let shading_descriptor_pool = VulkanDescriptorPool::new(
        &device,
        DescriptorPoolConfig {
            max_sets: 1,
            pool_sizes: vec![DescriptorPoolSize {
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 8,
            }],
        },
    )
    .expect("create first-bounce descriptor pool");
    let mut shading_descriptor_set = shading_descriptor_pool
        .allocate_set(&shading_descriptor_layout)
        .expect("allocate first-bounce descriptor set");
    let shading_descriptor_lease = shading_descriptor_set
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
                buffer: bvh_buffers.nodes(),
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 5,
                array_element: 0,
                buffer: bvh_buffers.primitive_indices(),
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 6,
                array_element: 0,
                buffer: &light_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 7,
                array_element: 0,
                buffer: &radiance_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("write first-bounce descriptors");
    let shading_shader = VulkanShaderModule::new(
        &device,
        z_ideal_runtime::compile_first_bounce_shader().expect("compile first-bounce shader"),
    )
    .expect("create first-bounce shader module");
    let shading_push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(64)];
    let shading_pipeline_layout =
        VulkanPipelineLayout::new(&device, &[&shading_descriptor_layout], &shading_push_range)
            .expect("create first-bounce pipeline layout");
    let shading_renderer =
        z_ideal_runtime::VulkanFirstBounceRenderer::new(&shading_pipeline_layout, &shading_shader)
            .expect("create first-bounce compute renderer");
    let mut shading_command_buffer = command_pool
        .allocate_primary()
        .expect("allocate first-bounce command buffer");
    let mut shading_recording = shading_command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin first-bounce recording");
    shading_recording
        .pipeline_barrier(
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[
                BufferBarrier {
                    buffer: bvh_buffers.triangles(),
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: &ray_buffer,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: &material_buffer,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: bvh_buffers.nodes(),
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: bvh_buffers.primitive_indices(),
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: &hit_buffer,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: &light_buffer,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
            ],
            &[],
        )
        .expect("make first-bounce inputs visible");
    let ambient = [0.1, 0.1, 0.1];
    shading_renderer
        .record(
            shading_descriptor_lease.as_ref(),
            z_ideal_runtime::FirstBounceParameters {
                ray_count: rays.len() as u32,
                triangle_count: triangles.len() as u32,
                node_count: bvh_buffers.node_count(),
                primitive_count: bvh_buffers.primitive_count(),
                light_count: lights.len() as u32,
                _padding: [0; 3],
                ambient_radiance: [0.1, 0.1, 0.1, 0.0],
                _reserved: [0.0; 4],
            },
            &radiance_buffer,
            &mut shading_recording,
        )
        .expect("record first-bounce shading");
    let shading_executable = shading_recording
        .end()
        .expect("finish first-bounce recording");
    let mut shading_submission = queue
        .submit(shading_executable, &[], &[], &[])
        .expect("submit first-bounce shading");
    assert_eq!(
        shading_submission
            .wait(u64::MAX)
            .expect("wait for first-bounce shading"),
        FenceWaitResult::Signaled
    );
    drop(shading_submission);
    drop(shading_descriptor_lease);

    let mut radiance_bytes = vec![0_u8; rays.len() * 16];
    radiance_buffer
        .read(0, &mut radiance_bytes)
        .expect("read first-bounce radiance");
    for (index, cpu_hit) in cpu_hits.iter().enumerate() {
        let offset = index * 16;
        let gpu = [
            f32::from_ne_bytes(radiance_bytes[offset..offset + 4].try_into().expect("red")),
            f32::from_ne_bytes(
                radiance_bytes[offset + 4..offset + 8]
                    .try_into()
                    .expect("green"),
            ),
            f32::from_ne_bytes(
                radiance_bytes[offset + 8..offset + 12]
                    .try_into()
                    .expect("blue"),
            ),
            f32::from_ne_bytes(
                radiance_bytes[offset + 12..offset + 16]
                    .try_into()
                    .expect("alpha"),
            ),
        ];
        if let Some(hit) = cpu_hit {
            let expected = z_ideal_runtime::evaluate_first_bounce_with_bvh_and_lights(
                rays[index],
                *hit,
                &bvh,
                z_ideal_runtime::PathMaterial {
                    base_color: [0.8, 0.4, 0.2],
                    metallic: 0.0,
                    roughness: 0.5,
                    emissive: [0.0; 3],
                },
                &lights,
                ambient,
            )
            .expect("evaluate CPU first-bounce reference");
            for channel in 0..3 {
                assert!(
                    (gpu[channel] - expected[channel]).abs() < 2.0e-4,
                    "GPU/CPU radiance mismatch for ray {index}, channel {channel}: {} vs {}",
                    gpu[channel],
                    expected[channel]
                );
            }
            assert_eq!(gpu[3], 1.0);
            if index == 0 {
                let unoccluded = z_ideal_runtime::evaluate_first_bounce_with_lights(
                    rays[index],
                    *hit,
                    triangles[hit.primitive_index as usize],
                    z_ideal_runtime::PathMaterial {
                        base_color: [0.8, 0.4, 0.2],
                        metallic: 0.0,
                        roughness: 0.5,
                        emissive: [0.0; 3],
                    },
                    &lights,
                    ambient,
                )
                .expect("evaluate unoccluded reference");
                assert!(
                    unoccluded[0] > expected[0] + 1.0e-4,
                    "blocker must suppress the direct-light contribution"
                );
            }
        } else {
            assert_eq!(
                gpu, [0.0; 4],
                "miss ray must write deterministic zero radiance"
            );
        }
    }

    let first_bounce_radiance_bytes = radiance_bytes.clone();
    // Evaluate the same Y-up lat-long HDR map on GPU misses. Hit radiance must
    // remain unchanged, while the primary miss receives the CPU map's bilinear sample.
    let environment = z_ideal_runtime::PathEnvironmentMap::new(
        4,
        2,
        vec![
            [0.2, 0.1, 0.05],
            [0.4, 0.2, 0.1],
            [0.6, 0.3, 0.15],
            [0.8, 0.4, 0.2],
            [1.0, 0.5, 0.25],
            [1.2, 0.6, 0.3],
            [1.4, 0.7, 0.35],
            [1.6, 0.8, 0.4],
        ],
    )
    .expect("create test HDR environment");
    let environment_bytes = z_ideal_runtime::encode_path_environment_pixels(&environment)
        .expect("encode HDR environment pixels");
    let mut environment_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: environment_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create environment pixel buffer");
    environment_buffer
        .write(0, &environment_bytes)
        .expect("upload environment pixels");
    let environment_layout = VulkanDescriptorSetLayout::new(
        &device,
        DescriptorSetLayoutConfig {
            bindings: (0..4)
                .map(|binding| DescriptorBinding {
                    binding,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                })
                .collect(),
        },
    )
    .expect("create environment-miss descriptor layout");
    let environment_pool = VulkanDescriptorPool::new(
        &device,
        DescriptorPoolConfig {
            max_sets: 1,
            pool_sizes: vec![DescriptorPoolSize {
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 4,
            }],
        },
    )
    .expect("create environment-miss descriptor pool");
    let mut environment_set = environment_pool
        .allocate_set(&environment_layout)
        .expect("allocate environment-miss descriptor set");
    let environment_lease = environment_set
        .write_buffer_descriptors(&[
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 0,
                array_element: 0,
                buffer: &ray_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 1,
                array_element: 0,
                buffer: &hit_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 2,
                array_element: 0,
                buffer: &environment_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 3,
                array_element: 0,
                buffer: &radiance_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("write environment-miss descriptors");
    let environment_shader = VulkanShaderModule::new(
        &device,
        z_ideal_runtime::compile_path_environment_miss_shader()
            .expect("compile environment-miss shader"),
    )
    .expect("create environment-miss shader module");
    let environment_push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let environment_pipeline_layout =
        VulkanPipelineLayout::new(&device, &[&environment_layout], &environment_push_range)
            .expect("create environment-miss pipeline layout");
    let environment_renderer = z_ideal_runtime::VulkanPathEnvironmentMiss::new(
        &environment_pipeline_layout,
        &environment_shader,
    )
    .expect("create environment-miss compute pipeline");
    let mut environment_command_buffer = command_pool
        .allocate_primary()
        .expect("allocate environment-miss command buffer");
    let mut environment_recording = environment_command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin environment-miss recording");
    let environment_plan = PathTraceDispatchPlan::new(
        rays.len() as u32,
        PathTraceConfig::new(0, None).expect("valid terminal-only path configuration"),
    )
    .expect("build environment-miss dispatch plan");
    let environment_dispatch_index = environment_plan
        .dispatches()
        .iter()
        .position(|dispatch| dispatch.stage == PathTraceDispatchStage::EnvironmentMiss)
        .expect("plan contains environment-miss stage");
    let environment_parameters = z_ideal_runtime::PathEnvironmentMissParameters {
        ray_count: rays.len() as u32,
        environment_width: environment.width(),
        environment_height: environment.height(),
        reserved: 0,
    };
    assert!(matches!(
        environment_renderer.record_plan_dispatch(
            &environment_plan,
            0,
            environment_lease.as_ref(),
            environment_parameters,
            &ray_buffer,
            &hit_buffer,
            &environment_buffer,
            &radiance_buffer,
            &mut environment_recording,
        ),
        Err(z_ideal_runtime::PathEnvironmentMissError::InvalidPlanDispatch)
    ));
    let mismatched_environment_plan = PathTraceDispatchPlan::new(
        rays.len() as u32 - 1,
        PathTraceConfig::new(0, None).expect("valid mismatched path configuration"),
    )
    .expect("build mismatched environment path-count plan");
    assert!(matches!(
        environment_renderer.record_plan_dispatch(
            &mismatched_environment_plan,
            environment_dispatch_index,
            environment_lease.as_ref(),
            environment_parameters,
            &ray_buffer,
            &hit_buffer,
            &environment_buffer,
            &radiance_buffer,
            &mut environment_recording,
        ),
        Err(z_ideal_runtime::PathEnvironmentMissError::InvalidPlanDispatch)
    ));
    environment_renderer
        .record_plan_dispatch(
            &environment_plan,
            environment_dispatch_index,
            environment_lease.as_ref(),
            environment_parameters,
            &ray_buffer,
            &hit_buffer,
            &environment_buffer,
            &radiance_buffer,
            &mut environment_recording,
        )
        .expect("record planned environment-miss dispatch");
    let environment_executable = environment_recording
        .end()
        .expect("finish environment-miss recording");
    let mut environment_submission = queue
        .submit(environment_executable, &[], &[], &[])
        .expect("submit environment-miss dispatch");
    assert_eq!(
        environment_submission
            .wait(u64::MAX)
            .expect("wait for environment-miss dispatch"),
        FenceWaitResult::Signaled
    );
    drop(environment_submission);
    drop(environment_lease);
    radiance_buffer
        .read(0, &mut radiance_bytes)
        .expect("read environment-completed bounce radiance");
    for index in 0..2 {
        assert_eq!(
            &radiance_bytes[index * 16..(index + 1) * 16],
            &first_bounce_radiance_bytes[index * 16..(index + 1) * 16],
            "environment pass must preserve hit radiance"
        );
    }
    let expected_environment = environment
        .evaluate(rays[2].direction())
        .expect("evaluate CPU environment reference");
    for channel in 0..3 {
        let actual = f32::from_ne_bytes(
            radiance_bytes[2 * 16 + channel * 4..2 * 16 + channel * 4 + 4]
                .try_into()
                .expect("environment radiance channel"),
        );
        assert!(
            (actual - expected_environment[channel]).abs() < 2.0e-5,
            "GPU/CPU environment mismatch at channel {channel}: {actual} vs {}",
            expected_environment[channel]
        );
    }
    assert_eq!(
        f32::from_ne_bytes(
            radiance_bytes[2 * 16 + 12..2 * 16 + 16]
                .try_into()
                .expect("environment alpha")
        ),
        0.0
    );

    // Apply the complementary BSDF-proposal MIS weight using the exact
    // environment CDF and the previous-vertex record produced by BSDF sampling.
    let previous_vertex_inputs = [
        z_ideal_runtime::PathEmissiveHitMisInput::new(None, 0.0).expect("primary path state"),
        z_ideal_runtime::PathEmissiveHitMisInput::new(None, 0.0).expect("primary path state"),
        z_ideal_runtime::PathEmissiveHitMisInput::new(Some([0.0, 0.0, 0.0]), 0.3)
            .expect("secondary path state"),
    ];
    let previous_vertex_bytes =
        z_ideal_runtime::encode_path_emissive_hit_mis_inputs(&previous_vertex_inputs)
            .expect("encode previous vertices");
    let mut previous_vertex_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: previous_vertex_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create previous-vertex buffer");
    previous_vertex_buffer
        .write(0, &previous_vertex_bytes)
        .expect("upload previous vertices");
    let miss_mis_cdf_bytes = z_ideal_runtime::encode_path_environment_sampling_cdf(&environment)
        .expect("encode miss-MIS environment CDF");
    let mut miss_mis_cdf_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: miss_mis_cdf_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create miss-MIS environment CDF buffer");
    miss_mis_cdf_buffer
        .write(0, &miss_mis_cdf_bytes)
        .expect("upload miss-MIS environment CDF");
    let miss_mis_layout = VulkanDescriptorSetLayout::new(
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
    .expect("create environment miss MIS descriptor layout");
    let miss_mis_pool = VulkanDescriptorPool::new(
        &device,
        DescriptorPoolConfig {
            max_sets: 1,
            pool_sizes: vec![DescriptorPoolSize {
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 5,
            }],
        },
    )
    .expect("create environment miss MIS descriptor pool");
    let mut miss_mis_set = miss_mis_pool
        .allocate_set(&miss_mis_layout)
        .expect("allocate environment miss MIS descriptor set");
    let miss_mis_lease = miss_mis_set
        .write_buffer_descriptors(&[
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 0,
                array_element: 0,
                buffer: &ray_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 1,
                array_element: 0,
                buffer: &hit_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 2,
                array_element: 0,
                buffer: &previous_vertex_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 3,
                array_element: 0,
                buffer: &radiance_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 4,
                array_element: 0,
                buffer: &miss_mis_cdf_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("write environment miss MIS descriptors");
    let miss_mis_shader = VulkanShaderModule::new(
        &device,
        z_ideal_runtime::compile_path_environment_miss_mis_shader()
            .expect("compile environment miss MIS shader"),
    )
    .expect("create environment miss MIS shader module");
    let miss_mis_push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let miss_mis_pipeline_layout =
        VulkanPipelineLayout::new(&device, &[&miss_mis_layout], &miss_mis_push)
            .expect("create environment miss MIS pipeline layout");
    let miss_mis_renderer = z_ideal_runtime::VulkanPathEnvironmentMissMis::new(
        &miss_mis_pipeline_layout,
        &miss_mis_shader,
    )
    .expect("create environment miss MIS renderer");
    let mut miss_mis_command = command_pool
        .allocate_primary()
        .expect("allocate environment miss MIS command buffer");
    let mut miss_mis_recording = miss_mis_command
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin environment miss MIS recording");
    let miss_mis_plan = PathTraceDispatchPlan::new(
        rays.len() as u32,
        PathTraceConfig::new(0, None).expect("valid terminal-only path configuration"),
    )
    .expect("build environment miss MIS dispatch plan");
    let miss_mis_dispatch_index = miss_mis_plan
        .dispatches()
        .iter()
        .position(|dispatch| dispatch.stage == PathTraceDispatchStage::EnvironmentMissMis)
        .expect("plan contains environment miss MIS stage");
    let miss_mis_parameters = z_ideal_runtime::PathEnvironmentMissMisParameters {
        ray_count: rays.len() as u32,
        environment_width: environment.width(),
        environment_height: environment.height(),
        reserved: 0,
    };
    assert!(matches!(
        miss_mis_renderer.record_plan_dispatch(
            &miss_mis_plan,
            0,
            miss_mis_lease.as_ref(),
            miss_mis_parameters,
            &ray_buffer,
            &hit_buffer,
            &previous_vertex_buffer,
            &radiance_buffer,
            &miss_mis_cdf_buffer,
            &mut miss_mis_recording,
        ),
        Err(z_ideal_runtime::PathEnvironmentMissMisError::InvalidPlanDispatch)
    ));
    let mismatched_miss_mis_plan = PathTraceDispatchPlan::new(
        rays.len() as u32 - 1,
        PathTraceConfig::new(0, None).expect("valid mismatched path configuration"),
    )
    .expect("build mismatched environment miss MIS plan");
    assert!(matches!(
        miss_mis_renderer.record_plan_dispatch(
            &mismatched_miss_mis_plan,
            miss_mis_dispatch_index,
            miss_mis_lease.as_ref(),
            miss_mis_parameters,
            &ray_buffer,
            &hit_buffer,
            &previous_vertex_buffer,
            &radiance_buffer,
            &miss_mis_cdf_buffer,
            &mut miss_mis_recording,
        ),
        Err(z_ideal_runtime::PathEnvironmentMissMisError::InvalidPlanDispatch)
    ));
    miss_mis_renderer
        .record_plan_dispatch(
            &miss_mis_plan,
            miss_mis_dispatch_index,
            miss_mis_lease.as_ref(),
            miss_mis_parameters,
            &ray_buffer,
            &hit_buffer,
            &previous_vertex_buffer,
            &radiance_buffer,
            &miss_mis_cdf_buffer,
            &mut miss_mis_recording,
        )
        .expect("record planned environment miss MIS dispatch");
    let miss_mis_executable = miss_mis_recording
        .end()
        .expect("end environment miss MIS recording");
    let mut miss_mis_submission = queue
        .submit(miss_mis_executable, &[], &[], &[])
        .expect("submit environment miss MIS dispatch");
    assert_eq!(
        miss_mis_submission
            .wait(u64::MAX)
            .expect("wait for environment miss MIS dispatch"),
        FenceWaitResult::Signaled
    );
    drop(miss_mis_submission);
    drop(miss_mis_lease);
    radiance_buffer
        .read(0, &mut radiance_bytes)
        .expect("read MIS-weighted environment radiance");
    let environment_pdf = environment
        .pdf(rays[2].direction())
        .expect("CPU environment proposal PDF");
    let complementary_weight =
        z_ideal_runtime::path_environment_miss_mis_weight(0.3, environment_pdf)
            .expect("CPU complementary MIS weight");
    for channel in 0..3 {
        let actual = f32::from_ne_bytes(
            radiance_bytes[2 * 16 + channel * 4..2 * 16 + channel * 4 + 4]
                .try_into()
                .expect("weighted environment channel"),
        );
        let expected = expected_environment[channel] * complementary_weight;
        assert!(
            (actual - expected).abs() < 2.0e-5,
            "GPU/CPU complementary MIS mismatch channel {channel}: {actual} vs {expected}"
        );
    }
    for index in 0..2 {
        assert_eq!(
            &radiance_bytes[index * 16..(index + 1) * 16],
            &first_bounce_radiance_bytes[index * 16..(index + 1) * 16],
            "miss MIS pass must preserve hit radiance"
        );
    }

    // Validate GPU luminance-weighted environment sampling against the CPU CDF,
    // direction mapping, bilinear radiance, and solid-angle PDF reference.
    let environment_random = [
        [0.0, 0.25, 0.75],
        [0.25, 0.5, 0.5],
        [0.5, 0.75, 0.25],
        [0.999, 0.1, 0.9],
    ];
    let environment_random_bytes =
        z_ideal_runtime::encode_path_environment_random_samples(&environment_random)
            .expect("encode environment samples");
    let environment_cdf_bytes = z_ideal_runtime::encode_path_environment_sampling_cdf(&environment)
        .expect("encode environment CDF");
    let mut environment_cdf_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: environment_cdf_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create environment CDF buffer");
    environment_cdf_buffer
        .write(0, &environment_cdf_bytes)
        .expect("upload environment CDF");
    let mut environment_random_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: environment_random_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create environment random buffer");
    environment_random_buffer
        .write(0, &environment_random_bytes)
        .expect("upload environment random samples");
    let mut environment_sample_output = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: (environment_random.len() * 48) as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("create environment sample output");
    let sample_layout = VulkanDescriptorSetLayout::new(
        &device,
        DescriptorSetLayoutConfig {
            bindings: (0..4)
                .map(|binding| DescriptorBinding {
                    binding,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                })
                .collect(),
        },
    )
    .expect("create environment sample descriptor layout");
    let sample_pool = VulkanDescriptorPool::new(
        &device,
        DescriptorPoolConfig {
            max_sets: 1,
            pool_sizes: vec![DescriptorPoolSize {
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 4,
            }],
        },
    )
    .expect("create environment sample descriptor pool");
    let mut sample_set = sample_pool
        .allocate_set(&sample_layout)
        .expect("allocate environment sample descriptor set");
    let sample_lease = sample_set
        .write_buffer_descriptors(&[
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 0,
                array_element: 0,
                buffer: &environment_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 1,
                array_element: 0,
                buffer: &environment_cdf_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 2,
                array_element: 0,
                buffer: &environment_random_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 3,
                array_element: 0,
                buffer: &environment_sample_output,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("write environment sample descriptors");
    let sample_shader = VulkanShaderModule::new(
        &device,
        z_ideal_runtime::compile_path_environment_sample_shader()
            .expect("compile environment sample shader"),
    )
    .expect("create environment sample shader module");
    let sample_push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let sample_pipeline_layout =
        VulkanPipelineLayout::new(&device, &[&sample_layout], &sample_push)
            .expect("create environment sample pipeline layout");
    let sample_renderer =
        z_ideal_runtime::VulkanPathEnvironmentSampler::new(&sample_pipeline_layout, &sample_shader)
            .expect("create environment sampler pipeline");
    let mut sample_command = command_pool
        .allocate_primary()
        .expect("allocate environment sample command buffer");
    let mut sample_recording = sample_command
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin environment sample recording");
    let sample_parameters = z_ideal_runtime::PathEnvironmentSampleParameters {
        sample_count: environment_random.len() as u32,
        environment_width: environment.width(),
        environment_height: environment.height(),
        reserved: 0,
    };
    let sample_plan = PathTraceDispatchPlan::new(
        sample_parameters.sample_count,
        PathTraceConfig::new(0, None).expect("valid environment sample plan config"),
    )
    .expect("build environment sample plan");
    let sample_dispatch_index = sample_plan
        .dispatches()
        .iter()
        .position(|dispatch| dispatch.stage == PathTraceDispatchStage::EnvironmentSample)
        .expect("environment sample plan stage");
    assert!(matches!(
        sample_renderer.record_plan_dispatch(
            &sample_plan,
            sample_dispatch_index + 1,
            sample_lease.as_ref(),
            sample_parameters,
            &environment_buffer,
            &environment_cdf_buffer,
            &environment_random_buffer,
            &environment_sample_output,
            &mut sample_recording,
        ),
        Err(z_ideal_runtime::PathEnvironmentSampleError::InvalidPlanDispatch)
    ));
    let mut mismatched_sample_parameters = sample_parameters;
    mismatched_sample_parameters.sample_count += 1;
    assert!(matches!(
        sample_renderer.record_plan_dispatch(
            &sample_plan,
            sample_dispatch_index,
            sample_lease.as_ref(),
            mismatched_sample_parameters,
            &environment_buffer,
            &environment_cdf_buffer,
            &environment_random_buffer,
            &environment_sample_output,
            &mut sample_recording,
        ),
        Err(z_ideal_runtime::PathEnvironmentSampleError::InvalidPlanDispatch)
    ));
    sample_renderer
        .record_plan_dispatch(
            &sample_plan,
            sample_dispatch_index,
            sample_lease.as_ref(),
            sample_parameters,
            &environment_buffer,
            &environment_cdf_buffer,
            &environment_random_buffer,
            &environment_sample_output,
            &mut sample_recording,
        )
        .expect("record planned environment sample dispatch");
    let sample_executable = sample_recording
        .end()
        .expect("end environment sample recording");
    let mut sample_submission = queue
        .submit(sample_executable, &[], &[], &[])
        .expect("submit environment sample dispatch");
    assert_eq!(
        sample_submission
            .wait(u64::MAX)
            .expect("wait for environment sample dispatch"),
        FenceWaitResult::Signaled
    );
    drop(sample_submission);
    drop(sample_lease);
    let mut sampled_bytes = vec![0u8; environment_random.len() * 48];
    environment_sample_output
        .read(0, &mut sampled_bytes)
        .expect("read environment samples");
    for (index, random) in environment_random.iter().enumerate() {
        let expected = environment.sample(*random).expect("CPU environment sample");
        let record = &sampled_bytes[index * 48..(index + 1) * 48];
        let read_f32 = |offset: usize| {
            f32::from_ne_bytes(record[offset..offset + 4].try_into().expect("sample field"))
        };
        for axis in 0..3 {
            assert!(
                (read_f32(axis * 4) - expected.direction[axis]).abs() < 3.0e-4,
                "environment direction mismatch sample {index}, axis {axis}"
            );
            assert!(
                (read_f32(16 + axis * 4) - expected.radiance[axis]).abs() < 3.0e-4,
                "environment radiance mismatch sample {index}, channel {axis}"
            );
        }
        assert!(
            (read_f32(32) - expected.pdf).abs() < 5.0e-4,
            "environment PDF mismatch sample {index}: {} vs {}",
            read_f32(32),
            expected.pdf
        );
        assert_eq!(read_f32(44), 0.0);
    }

    // Exercise GPU secondary-BSDF sampling against the explicit-sample CPU reference.
    let cpu_material = z_ideal_runtime::PathMaterial {
        base_color: [0.8, 0.4, 0.2],
        metallic: 0.0,
        roughness: 0.5,
        emissive: [0.0; 3],
    };
    let cpu_materials = vec![cpu_material; triangles.len()];
    let secondary_material_bytes = z_ideal_runtime::encode_path_materials(&cpu_materials)
        .expect("encode secondary-bounce materials");
    let mut secondary_material_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: secondary_material_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create secondary-bounce material buffer");
    secondary_material_buffer
        .write(0, &secondary_material_bytes)
        .expect("upload secondary-bounce materials");
    let random_samples = [[0.7, 0.2, 0.4], [0.1, 0.6, 0.4], [0.7, 0.3, 0.8]];
    let random_bytes = z_ideal_runtime::encode_path_random_samples(&random_samples)
        .expect("encode secondary-bounce random samples");
    let mut random_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: random_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create secondary-bounce random buffer");
    random_buffer
        .write(0, &random_bytes)
        .expect("upload secondary-bounce random samples");
    let mut secondary_output = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: (rays.len() * 64) as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("create secondary-bounce readback buffer");
    let mut previous_vertex_output = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: (rays.len() * 32) as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("create previous-vertex readback buffer");
    let secondary_layout = VulkanDescriptorSetLayout::new(
        &device,
        DescriptorSetLayoutConfig {
            bindings: (0..7)
                .map(|binding| DescriptorBinding {
                    binding,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                })
                .collect(),
        },
    )
    .expect("create secondary-bounce descriptor layout");
    let secondary_pool = VulkanDescriptorPool::new(
        &device,
        DescriptorPoolConfig {
            max_sets: 1,
            pool_sizes: vec![DescriptorPoolSize {
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 7,
            }],
        },
    )
    .expect("create secondary-bounce descriptor pool");
    let mut secondary_set = secondary_pool
        .allocate_set(&secondary_layout)
        .expect("allocate secondary-bounce descriptor set");
    let secondary_lease = secondary_set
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
                buffer: &secondary_material_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 4,
                array_element: 0,
                buffer: &random_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 5,
                array_element: 0,
                buffer: &secondary_output,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 6,
                array_element: 0,
                buffer: &previous_vertex_output,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("write secondary-bounce descriptors");
    let secondary_shader = VulkanShaderModule::new(
        &device,
        z_ideal_runtime::compile_secondary_bounce_shader()
            .expect("compile secondary-bounce shader"),
    )
    .expect("create secondary-bounce shader module");
    let secondary_push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let secondary_pipeline_layout =
        VulkanPipelineLayout::new(&device, &[&secondary_layout], &secondary_push_range)
            .expect("create secondary-bounce pipeline layout");
    let secondary_renderer = z_ideal_runtime::VulkanSecondaryBounceRenderer::new(
        &secondary_pipeline_layout,
        &secondary_shader,
    )
    .expect("create secondary-bounce compute renderer");
    let mut secondary_command_buffer = command_pool
        .allocate_primary()
        .expect("allocate secondary-bounce command buffer");
    let mut secondary_recording = secondary_command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin secondary-bounce recording");
    secondary_recording
        .pipeline_barrier(
            vk::PipelineStageFlags::HOST | vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[
                BufferBarrier {
                    buffer: &ray_buffer,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: &hit_buffer,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: &secondary_material_buffer,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: &random_buffer,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: bvh_buffers.triangles(),
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
            ],
            &[],
        )
        .expect("make secondary-bounce inputs visible");
    let secondary_plan = PathTraceDispatchPlan::new(
        rays.len() as u32,
        PathTraceConfig::new(1, None).expect("valid secondary-bounce plan config"),
    )
    .expect("build secondary-bounce dispatch plan");
    let secondary_dispatch = secondary_plan
        .dispatches()
        .iter()
        .position(|dispatch| dispatch.stage == PathTraceDispatchStage::SecondaryBounce)
        .expect("secondary-bounce stage in plan");
    let secondary_parameters = z_ideal_runtime::SecondaryBounceParameters {
        ray_count: rays.len() as u32,
        triangle_count: triangles.len() as u32,
        max_distance: 10.0,
        reserved: 0,
    };
    assert!(
        secondary_renderer
            .record_plan_dispatch(
                &secondary_plan,
                0,
                secondary_lease.as_ref(),
                secondary_parameters,
                &secondary_output,
                &previous_vertex_output,
                &mut secondary_recording,
            )
            .is_err()
    );
    assert!(
        secondary_renderer
            .record_plan_dispatch(
                &secondary_plan,
                secondary_dispatch,
                secondary_lease.as_ref(),
                z_ideal_runtime::SecondaryBounceParameters {
                    ray_count: rays.len() as u32 - 1,
                    ..secondary_parameters
                },
                &secondary_output,
                &previous_vertex_output,
                &mut secondary_recording,
            )
            .is_err()
    );
    secondary_renderer
        .record_plan_dispatch(
            &secondary_plan,
            secondary_dispatch,
            secondary_lease.as_ref(),
            secondary_parameters,
            &secondary_output,
            &previous_vertex_output,
            &mut secondary_recording,
        )
        .expect("record planned secondary-bounce sampling");
    let secondary_executable = secondary_recording
        .end()
        .expect("finish secondary-bounce recording");
    let mut secondary_submission = queue
        .submit(secondary_executable, &[], &[], &[])
        .expect("submit secondary-bounce sampling");
    assert_eq!(
        secondary_submission
            .wait(u64::MAX)
            .expect("wait for secondary-bounce sampling"),
        FenceWaitResult::Signaled
    );
    drop(secondary_submission);
    drop(secondary_lease);

    let mut secondary_bytes = vec![0_u8; rays.len() * 64];
    secondary_output
        .read(0, &mut secondary_bytes)
        .expect("read secondary-bounce results");
    let mut previous_vertex_bytes = vec![0_u8; rays.len() * 32];
    previous_vertex_output
        .read(0, &mut previous_vertex_bytes)
        .expect("read previous-vertex results");
    for index in 0..rays.len() {
        let record = &secondary_bytes[index * 64..(index + 1) * 64];
        let gpu = z_ideal_runtime::decode_secondary_bounce(record)
            .expect("decode secondary-bounce record");
        let Some(hit) = cpu_hits[index] else {
            assert!(gpu.is_none(), "miss ray must not generate a secondary ray");
            continue;
        };
        let triangle = triangles[hit.primitive_index as usize];
        let edge1 =
            z_ideal_math::Vec3::from_array(triangle.b) - z_ideal_math::Vec3::from_array(triangle.a);
        let edge2 =
            z_ideal_math::Vec3::from_array(triangle.c) - z_ideal_math::Vec3::from_array(triangle.a);
        let mut normal = edge1.cross(edge2).normalize();
        let view = -z_ideal_math::Vec3::from_array(rays[index].direction());
        if normal.dot(view) < 0.0 {
            normal = -normal;
        }
        let expected_sample = z_ideal_runtime::sample_metallic_roughness_bsdf_with_sample(
            normal.to_array(),
            view.to_array(),
            cpu_material,
            random_samples[index],
        )
        .expect("sample CPU secondary-bounce reference");
        let previous_record = &previous_vertex_bytes[index * 32..(index + 1) * 32];
        let read_previous = |offset: usize| {
            f32::from_ne_bytes(
                previous_record[offset..offset + 4]
                    .try_into()
                    .expect("previous-vertex field"),
            )
        };
        if expected_sample.throughput == [0.0; 3] {
            assert_eq!(previous_record, &[0; 32]);
            assert!(
                gpu.is_none(),
                "null BSDF sample must not generate a continuation"
            );
            continue;
        }
        let expected_ray = z_ideal_runtime::spawn_secondary_ray(
            rays[index],
            hit,
            triangle,
            expected_sample.direction,
            10.0,
        )
        .expect("spawn CPU secondary ray");
        let gpu = gpu.expect("valid BSDF sample must generate a continuation");
        let hit_position = z_ideal_math::Vec3::from_array(rays[index].origin())
            + z_ideal_math::Vec3::from_array(rays[index].direction()) * hit.distance;
        for axis in 0..3 {
            assert!(
                (read_previous(axis * 4) - hit_position.to_array()[axis]).abs() < 2.0e-5,
                "previous surface position mismatch at ray {index}, axis {axis}"
            );
        }
        assert_eq!(read_previous(12), 0.0);
        assert!((read_previous(16) - expected_sample.pdf).abs() < 3.0e-4);
        assert_eq!(read_previous(20), 1.0);
        assert_eq!(read_previous(24), 0.0);
        assert_eq!(read_previous(28), 0.0);
        for axis in 0..3 {
            assert!(
                (gpu.ray.origin()[axis] - expected_ray.origin()[axis]).abs() < 2.0e-5,
                "secondary-ray origin mismatch at ray {index}, axis {axis}"
            );
            assert!(
                (gpu.ray.direction()[axis] - expected_ray.direction()[axis]).abs() < 2.0e-4,
                "secondary-ray direction mismatch at ray {index}, axis {axis}"
            );
            assert!(
                (gpu.throughput[axis] - expected_sample.throughput[axis]).abs() < 3.0e-4,
                "secondary-ray throughput mismatch at ray {index}, channel {axis}: {} vs {}",
                gpu.throughput[axis],
                expected_sample.throughput[axis]
            );
        }
        assert!((gpu.ray.min_distance() - expected_ray.min_distance()).abs() < 1.0e-6);
        assert_eq!(gpu.ray.max_distance(), expected_ray.max_distance());
    }

    // Exercise progressive GPU accumulation over two identical sample dispatches.
    // The first dispatch resets state without reading uninitialized accumulation memory.
    let mut accumulation_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: (rays.len() * 32) as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("create progressive accumulation state buffer");
    let mut resolved_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: (rays.len() * 16) as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("create progressive resolved radiance buffer");
    let accumulation_layout = VulkanDescriptorSetLayout::new(
        &device,
        DescriptorSetLayoutConfig {
            bindings: (0..3)
                .map(|binding| DescriptorBinding {
                    binding,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                })
                .collect(),
        },
    )
    .expect("create progressive accumulation descriptor layout");
    let accumulation_pool = VulkanDescriptorPool::new(
        &device,
        DescriptorPoolConfig {
            max_sets: 1,
            pool_sizes: vec![DescriptorPoolSize {
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 3,
            }],
        },
    )
    .expect("create progressive accumulation descriptor pool");
    let mut accumulation_set = accumulation_pool
        .allocate_set(&accumulation_layout)
        .expect("allocate progressive accumulation descriptor set");
    let accumulation_lease = accumulation_set
        .write_buffer_descriptors(&[
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 0,
                array_element: 0,
                buffer: &radiance_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 1,
                array_element: 0,
                buffer: &accumulation_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 2,
                array_element: 0,
                buffer: &resolved_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("write progressive accumulation descriptors");
    let accumulation_shader = VulkanShaderModule::new(
        &device,
        z_ideal_runtime::compile_progressive_radiance_shader()
            .expect("compile progressive radiance shader"),
    )
    .expect("create progressive radiance shader module");
    let accumulation_push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let accumulation_pipeline_layout =
        VulkanPipelineLayout::new(&device, &[&accumulation_layout], &accumulation_push_range)
            .expect("create progressive accumulation pipeline layout");
    let accumulator = z_ideal_runtime::VulkanProgressiveRadianceAccumulator::new(
        &accumulation_pipeline_layout,
        &accumulation_shader,
    )
    .expect("create progressive accumulation pipeline");
    let mut accumulation_command_buffer = command_pool
        .allocate_primary()
        .expect("allocate progressive accumulation command buffer");
    let mut accumulation_recording = accumulation_command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin progressive accumulation recording");
    accumulation_recording
        .pipeline_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[BufferBarrier {
                buffer: &radiance_buffer,
                source_access: vk::AccessFlags::SHADER_WRITE,
                destination_access: vk::AccessFlags::SHADER_READ,
                offset: 0,
                size: vk::WHOLE_SIZE,
            }],
            &[],
        )
        .expect("make first-bounce radiance visible to accumulation");
    let accumulation_plan = PathTraceDispatchPlan::new(
        rays.len() as u32,
        PathTraceConfig::new(0, None).expect("valid terminal accumulation plan"),
    )
    .expect("build terminal accumulation plan");
    let accumulation_dispatch = accumulation_plan
        .dispatches()
        .iter()
        .position(|dispatch| {
            dispatch.stage == PathTraceDispatchStage::ProgressiveRadianceAccumulation
        })
        .expect("terminal accumulation stage in plan");
    let accumulation_parameters = z_ideal_runtime::ProgressiveRadianceParameters {
        pixel_count: rays.len() as u32,
        reset_accumulation: 1,
        reserved: [0; 2],
    };
    assert!(
        accumulator
            .record_plan_dispatch(
                &accumulation_plan,
                0,
                accumulation_lease.as_ref(),
                accumulation_parameters,
                &radiance_buffer,
                &accumulation_buffer,
                &resolved_buffer,
                &mut accumulation_recording,
            )
            .is_err()
    );
    assert!(
        accumulator
            .record_plan_dispatch(
                &accumulation_plan,
                accumulation_dispatch,
                accumulation_lease.as_ref(),
                z_ideal_runtime::ProgressiveRadianceParameters {
                    pixel_count: rays.len() as u32 - 1,
                    ..accumulation_parameters
                },
                &radiance_buffer,
                &accumulation_buffer,
                &resolved_buffer,
                &mut accumulation_recording,
            )
            .is_err()
    );
    accumulator
        .record_plan_dispatch(
            &accumulation_plan,
            accumulation_dispatch,
            accumulation_lease.as_ref(),
            accumulation_parameters,
            &radiance_buffer,
            &accumulation_buffer,
            &resolved_buffer,
            &mut accumulation_recording,
        )
        .expect("record first progressive sample");
    accumulation_recording
        .pipeline_barrier(
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[
                BufferBarrier {
                    buffer: &accumulation_buffer,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ
                        | vk::AccessFlags::SHADER_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: &resolved_buffer,
                    source_access: vk::AccessFlags::SHADER_WRITE,
                    destination_access: vk::AccessFlags::SHADER_WRITE,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
            ],
            &[],
        )
        .expect("order consecutive progressive accumulation dispatches");
    accumulator
        .record_plan_dispatch(
            &accumulation_plan,
            accumulation_dispatch,
            accumulation_lease.as_ref(),
            z_ideal_runtime::ProgressiveRadianceParameters {
                reset_accumulation: 0,
                ..accumulation_parameters
            },
            &radiance_buffer,
            &accumulation_buffer,
            &resolved_buffer,
            &mut accumulation_recording,
        )
        .expect("record second progressive sample");
    let accumulation_executable = accumulation_recording
        .end()
        .expect("finish progressive accumulation recording");
    let mut accumulation_submission = queue
        .submit(accumulation_executable, &[], &[], &[])
        .expect("submit progressive accumulation");
    assert_eq!(
        accumulation_submission
            .wait(u64::MAX)
            .expect("wait for progressive accumulation"),
        FenceWaitResult::Signaled
    );
    drop(accumulation_submission);
    drop(accumulation_lease);

    let mut accumulation_bytes = vec![0_u8; rays.len() * 32];
    accumulation_buffer
        .read(0, &mut accumulation_bytes)
        .expect("read progressive accumulation state");
    let mut resolved_bytes = vec![0_u8; rays.len() * 16];
    resolved_buffer
        .read(0, &mut resolved_bytes)
        .expect("read resolved progressive radiance");
    for index in 0..rays.len() {
        let state = z_ideal_runtime::decode_radiance_accumulation(
            &accumulation_bytes[index * 32..(index + 1) * 32],
        )
        .expect("decode progressive accumulation state");
        assert_eq!(state.metadata[0], 2, "two samples must be accumulated");
        let resolved = z_ideal_runtime::decode_resolved_radiance(
            &resolved_bytes[index * 16..(index + 1) * 16],
        )
        .expect("decode progressive resolved radiance");
        for channel in 0..3 {
            let sample = f32::from_ne_bytes(
                radiance_bytes[index * 16 + channel * 4..index * 16 + channel * 4 + 4]
                    .try_into()
                    .expect("radiance channel"),
            );
            assert!(
                (state.radiance_sum[channel] - sample * 2.0).abs() < 1.0e-5,
                "accumulated sum mismatch for pixel {index}, channel {channel}"
            );
            assert!(
                (resolved[channel] - sample).abs() < 1.0e-5,
                "progressive average mismatch for pixel {index}, channel {channel}"
            );
        }
    }

    // Advance the fixed-index GPU path queue once: combine this bounce's
    // radiance with prior throughput and prepare continuation rays/weights.
    let initial_throughput_bytes: Vec<u8> = (0..rays.len())
        .flat_map(|_| {
            [1.0_f32, 1.0, 1.0, 0.0]
                .into_iter()
                .flat_map(f32::to_ne_bytes)
        })
        .collect();
    let mut initial_throughput = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: initial_throughput_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create initial path throughput buffer");
    initial_throughput
        .write(0, &initial_throughput_bytes)
        .expect("upload initial path throughput");
    let initial_radiance_bytes = vec![0_u8; rays.len() * 16];
    let mut initial_radiance = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: initial_radiance_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create initial path radiance buffer");
    initial_radiance
        .write(0, &initial_radiance_bytes)
        .expect("initialize path radiance");
    let mut next_rays = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: (rays.len() * 32) as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("create next path rays");
    let mut next_throughput = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: (rays.len() * 16) as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("create next path throughput");
    let mut next_radiance = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: (rays.len() * 16) as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("create next path radiance");
    let queue_layout = VulkanDescriptorSetLayout::new(
        &device,
        DescriptorSetLayoutConfig {
            bindings: (0..7)
                .map(|binding| DescriptorBinding {
                    binding,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                })
                .collect(),
        },
    )
    .expect("create path queue descriptor layout");
    let queue_pool = VulkanDescriptorPool::new(
        &device,
        DescriptorPoolConfig {
            max_sets: 1,
            pool_sizes: vec![DescriptorPoolSize {
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 7,
            }],
        },
    )
    .expect("create path queue descriptor pool");
    let mut queue_set = queue_pool
        .allocate_set(&queue_layout)
        .expect("allocate path queue descriptor set");
    let queue_lease = queue_set
        .write_buffer_descriptors(&[
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 0,
                array_element: 0,
                buffer: &secondary_output,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 1,
                array_element: 0,
                buffer: &initial_throughput,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 2,
                array_element: 0,
                buffer: &radiance_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 3,
                array_element: 0,
                buffer: &initial_radiance,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 4,
                array_element: 0,
                buffer: &next_rays,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 5,
                array_element: 0,
                buffer: &next_throughput,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 6,
                array_element: 0,
                buffer: &next_radiance,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("write path queue descriptors");
    let queue_shader = VulkanShaderModule::new(
        &device,
        z_ideal_runtime::compile_path_queue_step_shader().expect("compile path queue step shader"),
    )
    .expect("create path queue shader module");
    let queue_push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let queue_pipeline_layout =
        VulkanPipelineLayout::new(&device, &[&queue_layout], &queue_push_range)
            .expect("create path queue pipeline layout");
    let queue_step =
        z_ideal_runtime::VulkanPathQueueStep::new(&queue_pipeline_layout, &queue_shader)
            .expect("create path queue compute pipeline");
    let mut queue_command_buffer = command_pool
        .allocate_primary()
        .expect("allocate path queue command buffer");
    let mut queue_recording = queue_command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin path queue recording");
    queue_step
        .record(
            queue_lease.as_ref(),
            z_ideal_runtime::PathQueueStepParameters {
                ray_count: rays.len() as u32,
                reserved: [0; 3],
            },
            &secondary_output,
            &initial_throughput,
            &radiance_buffer,
            &initial_radiance,
            &next_rays,
            &next_throughput,
            &next_radiance,
            &mut queue_recording,
        )
        .expect("record path queue step");
    let queue_executable = queue_recording.end().expect("finish path queue recording");
    let mut queue_submission = queue
        .submit(queue_executable, &[], &[], &[])
        .expect("submit path queue step");
    assert_eq!(
        queue_submission
            .wait(u64::MAX)
            .expect("wait for path queue step"),
        FenceWaitResult::Signaled
    );
    drop(queue_submission);
    drop(queue_lease);

    let mut next_ray_bytes = vec![0_u8; rays.len() * 32];
    next_rays
        .read(0, &mut next_ray_bytes)
        .expect("read next path rays");
    let mut next_weight_bytes = vec![0_u8; rays.len() * 16];
    next_throughput
        .read(0, &mut next_weight_bytes)
        .expect("read next path throughput");
    let mut next_radiance_bytes = vec![0_u8; rays.len() * 16];
    next_radiance
        .read(0, &mut next_radiance_bytes)
        .expect("read next path radiance");
    for index in 0..rays.len() {
        let active = u32::from_ne_bytes(
            secondary_bytes[index * 64 + 48..index * 64 + 52]
                .try_into()
                .expect("secondary ray validity"),
        ) == 1;
        let weight = &next_weight_bytes[index * 16..(index + 1) * 16];
        let accumulated = &next_radiance_bytes[index * 16..(index + 1) * 16];
        for channel in 0..3 {
            let actual_weight = f32::from_ne_bytes(
                weight[channel * 4..channel * 4 + 4]
                    .try_into()
                    .expect("weight"),
            );
            let expected_weight = if active {
                f32::from_ne_bytes(
                    secondary_bytes[index * 64 + 32 + channel * 4..index * 64 + 36 + channel * 4]
                        .try_into()
                        .expect("secondary throughput"),
                )
            } else {
                0.0
            };
            assert!((actual_weight - expected_weight).abs() < 3.0e-4);
            let actual_radiance = f32::from_ne_bytes(
                accumulated[channel * 4..channel * 4 + 4]
                    .try_into()
                    .expect("accumulated radiance"),
            );
            let expected_radiance = f32::from_ne_bytes(
                radiance_bytes[index * 16 + channel * 4..index * 16 + channel * 4 + 4]
                    .try_into()
                    .expect("bounce radiance"),
            );
            assert!((actual_radiance - expected_radiance).abs() < 2.0e-4);
        }
        assert_eq!(
            f32::from_ne_bytes(weight[12..16].try_into().expect("weight metadata")),
            0.0
        );
        assert_eq!(
            f32::from_ne_bytes(accumulated[12..16].try_into().expect("radiance metadata")),
            0.0
        );
        if active {
            assert_eq!(
                &next_ray_bytes[index * 32..(index + 1) * 32],
                &secondary_bytes[index * 64..index * 64 + 32],
                "continuation ray must retain its 32-byte BVH ray ABI"
            );
        } else {
            // Inactive fixed-index slots carry the finite +Z sentinel used by
            // later bounce dispatches; zero throughput keeps the path inactive.
            let inactive_ray = &next_ray_bytes[index * 32..(index + 1) * 32];
            let one = 1.0_f32.to_ne_bytes();
            assert_eq!(&inactive_ray[..16], &[0_u8; 16]);
            assert_eq!(&inactive_ray[16..24], &[0_u8; 8]);
            assert_eq!(&inactive_ray[24..28], &one);
            assert_eq!(&inactive_ray[28..32], &one);
        }
    }

    // Feed the queue-step output directly into a second BVH dispatch. This
    // validates the first real ping-pong edge: queue output visibility, a new
    // descriptor lease for the alternate ray buffer, and per-slot hit parity.
    let second_query_lease = descriptor_set
        .write_buffer_descriptors(&[
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 0,
                array_element: 0,
                buffer: bvh_buffers.nodes(),
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 1,
                array_element: 0,
                buffer: bvh_buffers.triangles(),
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 2,
                array_element: 0,
                buffer: bvh_buffers.primitive_indices(),
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 3,
                array_element: 0,
                buffer: &next_rays,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 4,
                array_element: 0,
                buffer: &hit_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("rebind ray-query descriptors to next path queue");
    let mut second_query_command_buffer = command_pool
        .allocate_primary()
        .expect("allocate second-bounce ray-query command buffer");
    let mut second_query_recording = second_query_command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin second-bounce ray-query recording");
    ray_query
        .record(
            second_query_lease.as_ref(),
            bvh_buffers.node_count(),
            bvh_buffers.triangle_count(),
            rays.len() as u32,
            &hit_buffer,
            &mut second_query_recording,
        )
        .expect("record second-bounce BVH ray query");
    let second_query_executable = second_query_recording
        .end()
        .expect("finish second-bounce ray-query recording");
    let mut second_query_submission = queue
        .submit(second_query_executable, &[], &[], &[])
        .expect("submit second-bounce BVH ray query");
    assert_eq!(
        second_query_submission
            .wait(u64::MAX)
            .expect("wait for second-bounce BVH ray query"),
        FenceWaitResult::Signaled
    );
    drop(second_query_submission);
    drop(second_query_lease);
    hit_buffer
        .read(0, &mut hit_bytes)
        .expect("read second-bounce BVH hits");
    for index in 0..rays.len() {
        let ray_record = &next_ray_bytes[index * 32..(index + 1) * 32];
        let hit_record = &hit_bytes[index * 32..(index + 1) * 32];
        if ray_record.iter().all(|byte| *byte == 0) {
            assert_eq!(
                decode_ray_hit(hit_record).expect("decode inactive path hit"),
                None
            );
            continue;
        }
        let read = |offset: usize| {
            f32::from_ne_bytes(
                ray_record[offset..offset + 4]
                    .try_into()
                    .expect("decode secondary ray float"),
            )
        };
        let secondary_ray = Ray::new(
            [read(0), read(4), read(8)],
            [read(16), read(20), read(24)],
            read(12),
            read(28),
        )
        .expect("construct queued secondary ray");
        let expected_hit = bvh.trace(secondary_ray);
        let actual_hit = decode_ray_hit(hit_record).expect("decode second-bounce GPU hit");
        assert_eq!(actual_hit.is_some(), expected_hit.is_some());
        if let (Some(actual), Some(expected)) = (actual_hit, expected_hit) {
            assert_eq!(actual.primitive_index, expected.primitive_index);
            assert!((actual.distance - expected.distance).abs() < 2.0e-4);
            assert!((actual.barycentric_u - expected.barycentric_u).abs() < 2.0e-4);
            assert!((actual.barycentric_v - expected.barycentric_v).abs() < 2.0e-4);
        }
    }

    // Exercise the GPU Russian-roulette stage with one survivor, one
    // terminated path, and one already-inactive slot.
    let mut roulette_ray_bytes = encode_query_rays(&rays);
    roulette_ray_bytes[64..80].fill(0);
    roulette_ray_bytes[80..88].fill(0);
    let one = 1.0_f32.to_ne_bytes();
    roulette_ray_bytes[88..92].copy_from_slice(&one);
    roulette_ray_bytes[92..96].copy_from_slice(&one);
    let mut roulette_input_rays = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: roulette_ray_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create roulette input rays");
    roulette_input_rays
        .write(0, &roulette_ray_bytes)
        .expect("upload roulette input rays");
    let roulette_throughput_values = [
        [0.4_f32, 0.2, 0.1, 0.0],
        [1.0_f32, 0.5, 0.25, 0.0],
        [0.0_f32; 4],
    ];
    let roulette_throughput_bytes: Vec<u8> = roulette_throughput_values
        .into_iter()
        .flatten()
        .flat_map(f32::to_ne_bytes)
        .collect();
    let mut roulette_input_throughput = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: roulette_throughput_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create roulette input throughput");
    roulette_input_throughput
        .write(0, &roulette_throughput_bytes)
        .expect("upload roulette input throughput");
    let roulette_samples = [
        [0.1_f32, 0.0, 0.0, 0.0],
        [0.95_f32, 0.0, 0.0, 0.0],
        [0.5_f32, 0.0, 0.0, 0.0],
    ];
    let roulette_sample_bytes: Vec<u8> = roulette_samples
        .into_iter()
        .flatten()
        .flat_map(f32::to_ne_bytes)
        .collect();
    let mut roulette_sample_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: roulette_sample_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create roulette random sample buffer");
    roulette_sample_buffer
        .write(0, &roulette_sample_bytes)
        .expect("upload roulette random samples");
    let roulette_radiance_values = [
        [0.25_f32, 0.5, 0.75, 0.0],
        [1.0_f32, 2.0, 3.0, 0.0],
        [4.0_f32, 5.0, 6.0, 0.0],
    ];
    let roulette_radiance_bytes: Vec<u8> = roulette_radiance_values
        .into_iter()
        .flatten()
        .flat_map(f32::to_ne_bytes)
        .collect();
    let mut roulette_input_radiance = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: roulette_radiance_bytes.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create roulette input accumulated radiance");
    roulette_input_radiance
        .write(0, &roulette_radiance_bytes)
        .expect("upload roulette accumulated radiance");
    let mut roulette_output_radiance = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: (rays.len() * 16) as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("create roulette output accumulated radiance");
    let mut roulette_output_rays = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: (rays.len() * 32) as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("create roulette output rays");
    let mut roulette_output_throughput = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: (rays.len() * 16) as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("create roulette output throughput");
    let roulette_layout = VulkanDescriptorSetLayout::new(
        &device,
        DescriptorSetLayoutConfig {
            bindings: (0..7)
                .map(|binding| DescriptorBinding {
                    binding,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                })
                .collect(),
        },
    )
    .expect("create roulette descriptor layout");
    let roulette_pool = VulkanDescriptorPool::new(
        &device,
        DescriptorPoolConfig {
            max_sets: 1,
            pool_sizes: vec![DescriptorPoolSize {
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 7,
            }],
        },
    )
    .expect("create roulette descriptor pool");
    let mut roulette_set = roulette_pool
        .allocate_set(&roulette_layout)
        .expect("allocate roulette descriptor set");
    let roulette_lease = roulette_set
        .write_buffer_descriptors(&[
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 0,
                array_element: 0,
                buffer: &roulette_input_rays,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 1,
                array_element: 0,
                buffer: &roulette_input_throughput,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 2,
                array_element: 0,
                buffer: &roulette_sample_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 3,
                array_element: 0,
                buffer: &roulette_output_rays,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 4,
                array_element: 0,
                buffer: &roulette_output_throughput,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 5,
                array_element: 0,
                buffer: &roulette_input_radiance,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 6,
                array_element: 0,
                buffer: &roulette_output_radiance,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("write roulette descriptors");
    let roulette_shader = VulkanShaderModule::new(
        &device,
        z_ideal_runtime::compile_path_roulette_shader().expect("compile path roulette shader"),
    )
    .expect("create path roulette shader module");
    let roulette_push_range = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let roulette_pipeline_layout =
        VulkanPipelineLayout::new(&device, &[&roulette_layout], &roulette_push_range)
            .expect("create roulette pipeline layout");
    let roulette =
        z_ideal_runtime::VulkanPathRoulette::new(&roulette_pipeline_layout, &roulette_shader)
            .expect("create roulette compute pipeline");
    let mut roulette_command_buffer = command_pool
        .allocate_primary()
        .expect("allocate roulette command buffer");
    let mut roulette_recording = roulette_command_buffer
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin roulette recording");
    let roulette_plan = PathTraceDispatchPlan::new(
        rays.len() as u32,
        PathTraceConfig::new(2, Some(1)).expect("valid roulette plan config"),
    )
    .expect("build roulette dispatch plan");
    let roulette_dispatch = roulette_plan
        .dispatches()
        .iter()
        .position(|dispatch| dispatch.stage == PathTraceDispatchStage::RussianRoulette)
        .expect("roulette stage in plan");
    let roulette_parameters = z_ideal_runtime::PathRouletteParameters {
        ray_count: rays.len() as u32,
        reserved: [0; 3],
    };
    assert!(
        roulette
            .record_plan_dispatch(
                &roulette_plan,
                0,
                roulette_lease.as_ref(),
                roulette_parameters,
                &roulette_input_rays,
                &roulette_input_throughput,
                &roulette_sample_buffer,
                &roulette_input_radiance,
                &roulette_output_rays,
                &roulette_output_throughput,
                &roulette_output_radiance,
                &mut roulette_recording,
            )
            .is_err()
    );
    assert!(
        roulette
            .record_plan_dispatch(
                &roulette_plan,
                roulette_dispatch,
                roulette_lease.as_ref(),
                z_ideal_runtime::PathRouletteParameters {
                    ray_count: rays.len() as u32 - 1,
                    ..roulette_parameters
                },
                &roulette_input_rays,
                &roulette_input_throughput,
                &roulette_sample_buffer,
                &roulette_input_radiance,
                &roulette_output_rays,
                &roulette_output_throughput,
                &roulette_output_radiance,
                &mut roulette_recording,
            )
            .is_err()
    );
    roulette
        .record_plan_dispatch(
            &roulette_plan,
            roulette_dispatch,
            roulette_lease.as_ref(),
            roulette_parameters,
            &roulette_input_rays,
            &roulette_input_throughput,
            &roulette_sample_buffer,
            &roulette_input_radiance,
            &roulette_output_rays,
            &roulette_output_throughput,
            &roulette_output_radiance,
            &mut roulette_recording,
        )
        .expect("record planned roulette dispatch");
    let roulette_executable = roulette_recording.end().expect("finish roulette recording");
    let mut roulette_submission = queue
        .submit(roulette_executable, &[], &[], &[])
        .expect("submit roulette dispatch");
    assert_eq!(
        roulette_submission
            .wait(u64::MAX)
            .expect("wait for roulette dispatch"),
        FenceWaitResult::Signaled
    );
    drop(roulette_submission);
    drop(roulette_lease);
    let mut roulette_ray_results = vec![0_u8; rays.len() * 32];
    roulette_output_rays
        .read(0, &mut roulette_ray_results)
        .expect("read roulette rays");
    let mut roulette_throughput_results = vec![0_u8; rays.len() * 16];
    roulette_output_throughput
        .read(0, &mut roulette_throughput_results)
        .expect("read roulette throughput");
    let mut roulette_radiance_results = vec![0_u8; rays.len() * 16];
    roulette_output_radiance
        .read(0, &mut roulette_radiance_results)
        .expect("read roulette accumulated radiance");
    for (index, expected) in roulette_radiance_values.iter().enumerate() {
        for (component, expected_value) in expected.iter().copied().enumerate() {
            let offset = index * 16 + component * 4;
            let actual = f32::from_ne_bytes(
                roulette_radiance_results[offset..offset + 4]
                    .try_into()
                    .expect("radiance component bytes"),
            );
            assert_eq!(actual, expected_value);
        }
    }
    for (index, expected) in [Some([1.0_f32, 0.5, 0.25]), None, None]
        .into_iter()
        .enumerate()
    {
        let throughput_record = &roulette_throughput_results[index * 16..(index + 1) * 16];
        if let Some(expected) = expected {
            assert_eq!(
                &roulette_ray_results[index * 32..(index + 1) * 32],
                &roulette_ray_bytes[index * 32..(index + 1) * 32],
                "surviving path must retain its ray"
            );
            for channel in 0..3 {
                let actual = f32::from_ne_bytes(
                    throughput_record[channel * 4..channel * 4 + 4]
                        .try_into()
                        .expect("roulette throughput channel"),
                );
                assert!(
                    (actual - expected[channel]).abs() < 1.0e-6,
                    "roulette throughput mismatch at channel {channel}: {actual} vs {}",
                    expected[channel]
                );
            }
            assert_eq!(
                z_ideal_runtime::evaluate_path_russian_roulette(
                    [0.4, 0.2, 0.1],
                    roulette_samples[index][0],
                )
                .expect("CPU roulette reference"),
                Some(expected)
            );
        } else {
            // Terminated and already-inactive paths retain the finite +Z
            // sentinel so later fixed-index stages can safely validate them.
            let inactive_ray = &roulette_ray_results[index * 32..(index + 1) * 32];
            let one = 1.0_f32.to_ne_bytes();
            assert_eq!(&inactive_ray[..16], &[0_u8; 16]);
            assert_eq!(&inactive_ray[16..24], &[0_u8; 8]);
            assert_eq!(&inactive_ray[24..28], &one);
            assert_eq!(&inactive_ray[28..32], &one);
            assert_eq!(throughput_record, &[0_u8; 16]);
        }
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

#[test]
#[ignore = "requires a Vulkan ICD and Khronos validation layer; run with --ignored on a Vulkan host"]
fn emissive_triangle_nee_compute_matches_cpu_reference() {
    let instance = Arc::new(
        VulkanInstance::new(&VulkanConfig {
            application_name: "Z Ideal emissive-triangle NEE validation".to_owned(),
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
        a: [-1.0, -1.0, 0.0],
        b: [1.0, -1.0, 0.0],
        c: [0.0, 1.0, 0.0],
    };
    let emitter = Triangle {
        a: [-1.0, -1.0, 2.0],
        b: [0.0, 1.0, 2.0],
        c: [1.0, -1.0, 2.0],
    };
    let bvh = CpuBvh::build(&[floor, emitter]).expect("build floor and emitter BVH");
    let bvh_buffers = VulkanBvhBuffers::upload(&device, &bvh).expect("upload BVH");
    let rays = [
        Ray::new([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 0.0001, 10.0).expect("surface ray"),
        Ray::new([3.0, 0.0, 1.0], [0.0, 0.0, -1.0], 0.0001, 10.0).expect("miss ray"),
    ];
    let ray_bytes = encode_query_rays(&rays);
    let cpu_hit = bvh.trace(rays[0]).expect("surface hit");
    let mut hit_bytes = Vec::new();
    for hit in [Some(cpu_hit), None] {
        let record = match hit {
            Some(hit) => z_ideal_runtime::GpuRayHit {
                result: [hit.distance, hit.barycentric_u, hit.barycentric_v, 0.0],
                metadata: [hit.primitive_index, 1, 0, 0],
            },
            None => z_ideal_runtime::GpuRayHit {
                result: [0.0; 4],
                metadata: [0; 4],
            },
        };
        for value in record.result {
            hit_bytes.extend_from_slice(&value.to_ne_bytes());
        }
        for value in record.metadata {
            hit_bytes.extend_from_slice(&value.to_ne_bytes());
        }
    }
    let materials = [
        z_ideal_runtime::PathMaterial {
            base_color: [0.8, 0.6, 0.4],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [0.0; 3],
        },
        z_ideal_runtime::PathMaterial {
            base_color: [0.0; 3],
            metallic: 0.0,
            roughness: 0.5,
            emissive: [2.0, 1.0, 0.5],
        },
    ];
    let material_bytes =
        z_ideal_runtime::encode_path_materials(&materials).expect("encode materials");
    let sample = z_ideal_runtime::PathEmissiveTriangleSample::new(
        [0.0, 0.0, 2.0],
        [0.0, 0.0, -1.0],
        [2.0, 1.0, 0.5],
        0.5,
    )
    .expect("emitter sample");
    let samples =
        z_ideal_runtime::encode_path_emissive_samples(&[sample, sample]).expect("encode samples");
    let storage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let mut ray_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: ray_bytes.len() as u64,
            usage: storage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("ray buffer");
    ray_buffer.write(0, &ray_bytes).expect("upload rays");
    let mut hit_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: hit_bytes.len() as u64,
            usage: storage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("hit buffer");
    hit_buffer.write(0, &hit_bytes).expect("upload hits");
    let mut material_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: material_bytes.len() as u64,
            usage: storage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("material buffer");
    material_buffer
        .write(0, &material_bytes)
        .expect("upload materials");
    let mut sample_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: samples.len() as u64,
            usage: storage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("emitter sample buffer");
    sample_buffer
        .write(0, &samples)
        .expect("upload emitter samples");
    let mut output = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: 32,
            usage: storage,
            memory: BufferMemoryLocation::Readback,
        },
    )
    .expect("output buffer");

    let layout = VulkanDescriptorSetLayout::new(
        &device,
        DescriptorSetLayoutConfig {
            bindings: (0..8)
                .map(|binding| DescriptorBinding {
                    binding,
                    descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                    descriptor_count: 1,
                    stage_flags: vk::ShaderStageFlags::COMPUTE,
                })
                .collect(),
        },
    )
    .expect("descriptor layout");
    let pool = VulkanDescriptorPool::new(
        &device,
        DescriptorPoolConfig {
            max_sets: 1,
            pool_sizes: vec![DescriptorPoolSize {
                descriptor_type: vk::DescriptorType::STORAGE_BUFFER,
                descriptor_count: 8,
            }],
        },
    )
    .expect("descriptor pool");
    let mut set = pool.allocate_set(&layout).expect("descriptor set");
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
                buffer: bvh_buffers.nodes(),
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 5,
                array_element: 0,
                buffer: bvh_buffers.primitive_indices(),
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 6,
                array_element: 0,
                buffer: &sample_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 7,
                array_element: 0,
                buffer: &output,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
        ])
        .expect("write descriptors");
    let shader = VulkanShaderModule::new(
        &device,
        z_ideal_runtime::compile_path_emissive_nee_shader().expect("compile emitter NEE shader"),
    )
    .expect("shader module");
    let push = [vk::PushConstantRange::default()
        .stage_flags(vk::ShaderStageFlags::COMPUTE)
        .offset(0)
        .size(16)];
    let pipeline_layout =
        VulkanPipelineLayout::new(&device, &[&layout], &push).expect("pipeline layout");
    let renderer = z_ideal_runtime::VulkanPathEmissiveNee::new(&pipeline_layout, &shader)
        .expect("emissive NEE pipeline");
    let mut command = command_pool.allocate_primary().expect("command buffer");
    let mut recording = command
        .begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)
        .expect("begin recording");
    let nee_plan = z_ideal_runtime::PathTraceDispatchPlan::new(
        2,
        z_ideal_runtime::PathTraceConfig::new(0, None).expect("valid NEE plan config"),
    )
    .expect("build emissive NEE plan");
    let nee_dispatch = nee_plan
        .dispatches()
        .iter()
        .position(|dispatch| dispatch.stage == z_ideal_runtime::PathTraceDispatchStage::EmissiveNee)
        .expect("emissive NEE plan stage");
    let nee_parameters = z_ideal_runtime::PathEmissiveNeeParameters {
        ray_count: 2,
        triangle_count: 2,
        node_count: bvh_buffers.node_count(),
        primitive_count: bvh_buffers.primitive_count(),
    };
    assert!(
        renderer
            .record_plan_dispatch(
                &nee_plan,
                nee_dispatch + 1,
                lease.as_ref(),
                nee_parameters,
                bvh_buffers.triangles(),
                &ray_buffer,
                &hit_buffer,
                &material_buffer,
                bvh_buffers.nodes(),
                bvh_buffers.primitive_indices(),
                &sample_buffer,
                &output,
                &mut recording,
            )
            .is_err(),
        "non-emissive-NEE stages must be rejected"
    );
    let mut mismatched_nee_parameters = nee_parameters;
    mismatched_nee_parameters.ray_count += 1;
    assert!(
        renderer
            .record_plan_dispatch(
                &nee_plan,
                nee_dispatch,
                lease.as_ref(),
                mismatched_nee_parameters,
                bvh_buffers.triangles(),
                &ray_buffer,
                &hit_buffer,
                &material_buffer,
                bvh_buffers.nodes(),
                bvh_buffers.primitive_indices(),
                &sample_buffer,
                &output,
                &mut recording,
            )
            .is_err(),
        "path-count mismatch must be rejected"
    );
    renderer
        .record_plan_dispatch(
            &nee_plan,
            nee_dispatch,
            lease.as_ref(),
            nee_parameters,
            bvh_buffers.triangles(),
            &ray_buffer,
            &hit_buffer,
            &material_buffer,
            bvh_buffers.nodes(),
            bvh_buffers.primitive_indices(),
            &sample_buffer,
            &output,
            &mut recording,
        )
        .expect("record emissive NEE");
    let executable = recording.end().expect("end recording");
    let mut submission = queue
        .submit(executable, &[], &[], &[])
        .expect("submit emitter NEE");
    assert_eq!(
        submission.wait(u64::MAX).expect("wait emitter NEE"),
        FenceWaitResult::Signaled
    );
    drop(submission);
    drop(lease);
    let mut bytes = vec![0_u8; 32];
    output.read(0, &mut bytes).expect("read emitter NEE");
    let expected =
        z_ideal_runtime::evaluate_path_emissive_nee(z_ideal_runtime::PathEmissiveNeeInput {
            normal: [0.0, 0.0, 1.0],
            view_direction: [0.0, 0.0, 1.0],
            surface_position: [0.0, 0.0, 0.0],
            material: materials[0],
            emitter_sample: sample,
            visible: true,
        })
        .expect("CPU emitter NEE reference");
    for channel in 0..3 {
        let actual = f32::from_ne_bytes(
            bytes[channel * 4..channel * 4 + 4]
                .try_into()
                .expect("GPU channel"),
        );
        assert!(
            (actual - expected.radiance[channel]).abs() < 3.0e-4,
            "GPU/CPU emitter NEE mismatch: {actual} vs {}",
            expected.radiance[channel]
        );
    }
    assert_eq!(
        f32::from_ne_bytes(bytes[12..16].try_into().expect("GPU status")),
        1.0
    );
    assert_eq!(&bytes[16..32], &[0_u8; 16], "miss record must remain zero");
}
