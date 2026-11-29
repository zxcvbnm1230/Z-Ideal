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
    VulkanBvhRayQueryRenderer, compile_bvh_ray_query_shader, decode_ray_hit, encode_bvh_nodes,
    encode_bvh_primitive_indices, encode_bvh_triangles, encode_query_rays,
};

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

    let node_data = encode_bvh_nodes(&bvh);
    let triangle_data = encode_bvh_triangles(&bvh);
    let primitive_data = encode_bvh_primitive_indices(&bvh);
    let ray_data = encode_query_rays(&rays);

    let storage_usage = vk::BufferUsageFlags::STORAGE_BUFFER;
    let mut nodes = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: node_data.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create BVH node buffer");
    let mut triangle_buffer = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: triangle_data.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create triangle buffer");
    let mut primitive_indices = VulkanBuffer::new(
        &device,
        BufferConfig {
            size: primitive_data.len() as u64,
            usage: storage_usage,
            memory: BufferMemoryLocation::Upload,
        },
    )
    .expect("create primitive-index buffer");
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
    nodes.write(0, &node_data).expect("upload BVH nodes");
    triangle_buffer
        .write(0, &triangle_data)
        .expect("upload triangles");
    primitive_indices
        .write(0, &primitive_data)
        .expect("upload primitive indices");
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
                buffer: &nodes,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 1,
                array_element: 0,
                buffer: &triangle_buffer,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 2,
                array_element: 0,
                buffer: &primitive_indices,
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
    recording
        .pipeline_barrier(
            vk::PipelineStageFlags::HOST,
            vk::PipelineStageFlags::COMPUTE_SHADER,
            vk::DependencyFlags::empty(),
            &[
                BufferBarrier {
                    buffer: &nodes,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: &triangle_buffer,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: &primitive_indices,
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
            ],
            &[],
        )
        .expect("make uploaded data visible to compute");
    ray_query
        .record(
            descriptor_lease.as_ref(),
            bvh.nodes().len() as u32,
            bvh.triangles().len() as u32,
            rays.len() as u32,
            &hit_buffer,
            &mut recording,
        )
        .expect("record BVH ray-query compute pass");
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
                buffer: &triangle_buffer,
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
                buffer: &nodes,
                offset: 0,
                range: vk::WHOLE_SIZE,
            },
            z_ideal_renderer::BufferDescriptorWrite {
                binding: 5,
                array_element: 0,
                buffer: &primitive_indices,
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
                    buffer: &triangle_buffer,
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
                    buffer: &nodes,
                    source_access: vk::AccessFlags::HOST_WRITE,
                    destination_access: vk::AccessFlags::SHADER_READ,
                    offset: 0,
                    size: vk::WHOLE_SIZE,
                },
                BufferBarrier {
                    buffer: &primitive_indices,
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
                node_count: bvh.nodes().len() as u32,
                primitive_count: bvh.primitive_indices().len() as u32,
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
