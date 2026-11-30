//! Deterministic CPU-side dispatch planning for the available GPU path stages.
use thiserror::Error;

use crate::PathTraceConfig;
use z_ideal_renderer::{CompiledShader, ShaderStage};

/// One compute stage in a planned path-tracing bounce.
///
/// This is an ordering contract for callers, not a command recorder. Callers
/// still bind each stage's descriptors, resources, and random inputs explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PathTraceDispatchStage {
    /// Traverse the current ray queue against the scene BVH.
    BvhRayQuery,
    /// Apply complementary MIS to BSDF paths that hit emissive geometry.
    EmissiveHitMis,
    /// Evaluate the environment for paths that miss the scene.
    EnvironmentMiss,
    /// Apply the complementary BSDF-proposal weight to environment misses.
    EnvironmentMissMis,
    /// Generate environment proposals for the current surface queue.
    EnvironmentSample,
    /// Generate emissive-triangle proposals for the current surface queue.
    EmissiveSample,
    /// Evaluate visible environment next-event contributions.
    EnvironmentNee,
    /// Evaluate visible emissive-triangle next-event contributions.
    EmissiveNee,
    /// Add throughput-weighted emissive and NEE contributions; include environment misses on the terminal bounce.
    PathRadianceAccumulate,
    /// Generate one BSDF continuation record per active surface path.
    SecondaryBounce,
    /// Add throughput-weighted environment-miss radiance and advance the fixed-index path queue.
    PathQueueAdvance,
    /// Apply Russian roulette to the newly advanced queue.
    RussianRoulette,
    /// Add the completed per-path radiance sample to persistent pixel accumulation.
    ProgressiveRadianceAccumulation,
}

impl PathTraceDispatchStage {
    /// Every supported stage in the stable descriptor-layout and pipeline order.
    pub const ALL: [Self; 13] = [
        Self::BvhRayQuery,
        Self::EmissiveHitMis,
        Self::EnvironmentMiss,
        Self::EnvironmentMissMis,
        Self::EnvironmentSample,
        Self::EmissiveSample,
        Self::EnvironmentNee,
        Self::EmissiveNee,
        Self::PathRadianceAccumulate,
        Self::SecondaryBounce,
        Self::PathQueueAdvance,
        Self::RussianRoulette,
        Self::ProgressiveRadianceAccumulation,
    ];

    /// Stable index into the central stage-pipeline registry.
    #[must_use]
    pub(crate) const fn pipeline_index(self) -> usize {
        match self {
            Self::BvhRayQuery => 0,
            Self::EmissiveHitMis => 1,
            Self::EnvironmentMiss => 2,
            Self::EnvironmentMissMis => 3,
            Self::EnvironmentSample => 4,
            Self::EmissiveSample => 5,
            Self::EnvironmentNee => 6,
            Self::EmissiveNee => 7,
            Self::PathRadianceAccumulate => 8,
            Self::SecondaryBounce => 9,
            Self::PathQueueAdvance => 10,
            Self::RussianRoulette => 11,
            Self::ProgressiveRadianceAccumulation => 12,
        }
    }
}

/// A planned compute dispatch and the path-queue parity it consumes/produces.
///
/// The parity applies to the ray, throughput, and accumulated-radiance arrays
/// as one logical queue slot. Stages that read or write multiple arrays must
/// bind all of them from the indicated slot; they must not select parity per
/// buffer independently. The planner does not bind physical Vulkan resources.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathTraceDispatch {
    /// Zero-based surface-query/scattering iteration.
    pub bounce_index: u32,
    /// Stage to record at this point in the schedule.
    pub stage: PathTraceDispatchStage,
    /// Path-queue slot read by this stage (0 or 1), including its ray,
    /// throughput, and accumulated-radiance arrays.
    pub input_ray_buffer: u8,
    /// Path-queue slot written by this stage (0 or 1), including all three
    /// arrays. Stages that do not advance the queue use the input slot here.
    pub output_ray_buffer: u8,
}

/// Errors returned when constructing a GPU path-tracing dispatch plan.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum PathTracePlanError {
    /// A dispatch plan requires at least one fixed-index path slot.
    #[error("path-tracing dispatch plan requires a non-zero path count")]
    EmptyPathQueue,
    /// The bounded plan could not reserve its dispatch storage.
    #[error("path-tracing dispatch plan allocation failed")]
    AllocationFailed,
    /// A compute shader local workgroup dimension must be non-zero and one-dimensional.
    #[error("compute shader local workgroup size must be non-zero and one-dimensional")]
    InvalidLocalWorkgroupSize,
    /// Workgroup sizing requires a compute shader with reflected local dimensions.
    #[error("path-tracing workgroup sizing requires a reflected compute shader")]
    InvalidComputeShader,
}

/// A deterministic ordered plan for the separately-recorded GPU path stages.
///
/// `max_bounces` counts continuation/scattering events, so the plan contains
/// `max_bounces + 1` ray-query iterations: the final iteration still evaluates
/// surface emission and environment misses but does not generate another ray.
/// Russian roulette is inserted after queue advancement once its configured
/// one-based scattering-event threshold has been reached.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathTraceDispatchPlan {
    path_count: u32,
    max_bounces: u32,
    dispatches: Vec<PathTraceDispatch>,
}

impl PathTraceDispatchPlan {
    /// Builds the stage order for a non-empty fixed-index path queue.
    pub fn new(path_count: u32, config: PathTraceConfig) -> Result<Self, PathTracePlanError> {
        if path_count == 0 {
            return Err(PathTracePlanError::EmptyPathQueue);
        }
        // At most twelve dispatches per query iteration, with one iteration
        // beyond the number of scattering events for terminal-hit evaluation.
        let iteration_count = config.max_bounces() as usize + 1;
        let capacity = iteration_count
            .checked_mul(12)
            .and_then(|dispatches| dispatches.checked_add(1))
            .ok_or(PathTracePlanError::AllocationFailed)?;
        let mut dispatches = Vec::new();
        dispatches
            .try_reserve_exact(capacity)
            .map_err(|_| PathTracePlanError::AllocationFailed)?;

        let mut ray_buffer = 0_u8;
        for bounce_index in 0..=config.max_bounces() {
            let mut push = |stage| {
                dispatches.push(PathTraceDispatch {
                    bounce_index,
                    stage,
                    input_ray_buffer: ray_buffer,
                    output_ray_buffer: ray_buffer,
                });
            };

            push(PathTraceDispatchStage::BvhRayQuery);
            push(PathTraceDispatchStage::EmissiveHitMis);
            push(PathTraceDispatchStage::EnvironmentMiss);
            push(PathTraceDispatchStage::EnvironmentMissMis);
            push(PathTraceDispatchStage::EnvironmentSample);
            push(PathTraceDispatchStage::EmissiveSample);
            push(PathTraceDispatchStage::EnvironmentNee);
            push(PathTraceDispatchStage::EmissiveNee);
            push(PathTraceDispatchStage::PathRadianceAccumulate);

            if bounce_index == config.max_bounces() {
                continue;
            }

            push(PathTraceDispatchStage::SecondaryBounce);
            let next_ray_buffer = 1 - ray_buffer;
            dispatches.push(PathTraceDispatch {
                bounce_index,
                stage: PathTraceDispatchStage::PathQueueAdvance,
                input_ray_buffer: ray_buffer,
                output_ray_buffer: next_ray_buffer,
            });
            ray_buffer = next_ray_buffer;

            if config
                .russian_roulette_start_bounce()
                .is_some_and(|start| bounce_index + 1 >= start)
            {
                // Roulette consumes the queue-step output and writes into the
                // other slot. Queue-step input reads have completed by this
                // point in the ordered command stream, so the prior slot can
                // be safely reused as the roulette output.
                let roulette_output = 1 - ray_buffer;
                dispatches.push(PathTraceDispatch {
                    bounce_index,
                    stage: PathTraceDispatchStage::RussianRoulette,
                    input_ray_buffer: ray_buffer,
                    output_ray_buffer: roulette_output,
                });
                ray_buffer = roulette_output;
            }
        }

        // Resolve exactly one completed path sample per fixed-index pixel after
        // the terminal query. The caller binds the final radiance slot as input
        // and the persistent accumulation/resolved buffers for this stage.
        dispatches.push(PathTraceDispatch {
            bounce_index: config.max_bounces(),
            stage: PathTraceDispatchStage::ProgressiveRadianceAccumulation,
            input_ray_buffer: ray_buffer,
            output_ray_buffer: ray_buffer,
        });

        Ok(Self {
            path_count,
            max_bounces: config.max_bounces(),
            dispatches,
        })
    }

    /// Number of fixed-index paths represented by this plan.
    #[must_use]
    pub const fn path_count(&self) -> u32 {
        self.path_count
    }

    /// Maximum scattering depth; the matching bounce uses terminal accumulation.
    #[must_use]
    pub const fn max_bounces(&self) -> u32 {
        self.max_bounces
    }

    /// Whether a planned radiance-accumulation dispatch must also consume the
    /// environment-miss radiance buffer. Non-terminal bounces leave that buffer
    /// for PathQueueAdvance, which combines it with continuation throughput.
    #[must_use]
    pub fn includes_bounce_radiance(&self, dispatch_index: usize) -> Option<bool> {
        let dispatch = self.dispatches.get(dispatch_index)?;
        (dispatch.stage == PathTraceDispatchStage::PathRadianceAccumulate)
            .then_some(dispatch.bounce_index == self.max_bounces)
    }

    /// Ordered dispatches; the returned slice is stable for the plan's lifetime.
    #[must_use]
    pub fn dispatches(&self) -> &[PathTraceDispatch] {
        &self.dispatches
    }

    /// Counts how many descriptor sets are needed for one stage in this plan.
    #[must_use]
    pub fn stage_dispatch_count(&self, stage: PathTraceDispatchStage) -> usize {
        self.dispatches
            .iter()
            .filter(|dispatch| dispatch.stage == stage)
            .count()
    }

    /// Computes the dispatch dimensions from a shader's reflected local size.
    ///
    /// This path scheduler requires a one-dimensional shader invocation layout
    /// (`local_size_y = local_size_z = 1`) because path IDs are indexed on X.
    /// The local size is read from SPIR-V reflection rather than duplicated in
    /// caller metadata.
    pub fn workgroups_for_shader(
        &self,
        shader: &CompiledShader,
    ) -> Result<[u32; 3], PathTracePlanError> {
        let reflection = shader.reflection();
        if reflection.stage != ShaderStage::Compute {
            return Err(PathTracePlanError::InvalidComputeShader);
        }
        let [local_size_x, local_size_y, local_size_z] = reflection
            .local_workgroup_size
            .ok_or(PathTracePlanError::InvalidComputeShader)?;
        if local_size_y != 1 || local_size_z != 1 {
            return Err(PathTracePlanError::InvalidLocalWorkgroupSize);
        }
        self.workgroups_1d(local_size_x)
    }

    /// Computes the one-dimensional workgroup count for every planned stage.
    ///
    /// All current path-tracing compute shaders use a one-dimensional dispatch.
    /// Supplying the shader's reflected `local_size_x` avoids hand-calculating
    /// dispatch dimensions at each stage-binding site and rounds up for a final
    /// partially-filled workgroup. The shader must still bounds-check against
    /// `path_count`, as the final workgroup may contain inactive invocations.
    pub fn workgroups_1d(&self, local_size_x: u32) -> Result<[u32; 3], PathTracePlanError> {
        if local_size_x == 0 {
            return Err(PathTracePlanError::InvalidLocalWorkgroupSize);
        }
        Ok([self.path_count.div_ceil(local_size_x), 1, 1])
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use ash::vk;
    use z_ideal_renderer::{ShaderCompileConfig, compile_glsl};

    #[test]
    fn all_path_stage_descriptor_layouts_are_derived_from_shader_reflection() {
        let shaders = [
            crate::compile_bvh_ray_query_shader(),
            crate::compile_path_emissive_hit_mis_shader(),
            crate::compile_path_environment_miss_shader(),
            crate::compile_path_environment_miss_mis_shader(),
            crate::compile_path_environment_sample_shader(),
            crate::compile_path_emissive_sample_shader(),
            crate::compile_path_environment_nee_shader(),
            crate::compile_path_emissive_nee_shader(),
            crate::compile_path_radiance_accumulate_shader(),
            crate::compile_secondary_bounce_shader(),
            crate::compile_path_queue_step_shader(),
            crate::compile_path_roulette_shader(),
            crate::compile_progressive_radiance_shader(),
        ];
        for shader in shaders {
            let shader = shader.expect("compile path-tracing stage shader");
            let layout = z_ideal_renderer::DescriptorSetLayoutConfig::from_shader_reflections(
                [shader.reflection()],
                0,
            )
            .expect("derive stage descriptor layout");
            assert!(!layout.bindings.is_empty());
            for (index, binding) in layout.bindings.iter().enumerate() {
                assert_eq!(binding.binding, index as u32);
                assert_eq!(binding.descriptor_type, vk::DescriptorType::STORAGE_BUFFER);
                assert_eq!(binding.descriptor_count, 1);
                assert_eq!(binding.stage_flags, vk::ShaderStageFlags::COMPUTE);
            }
        }
    }

    #[test]
    fn stage_pipeline_indices_are_unique_and_cover_the_registry() {
        let stages = [
            PathTraceDispatchStage::BvhRayQuery,
            PathTraceDispatchStage::EmissiveHitMis,
            PathTraceDispatchStage::EnvironmentMiss,
            PathTraceDispatchStage::EnvironmentMissMis,
            PathTraceDispatchStage::EnvironmentSample,
            PathTraceDispatchStage::EmissiveSample,
            PathTraceDispatchStage::EnvironmentNee,
            PathTraceDispatchStage::EmissiveNee,
            PathTraceDispatchStage::PathRadianceAccumulate,
            PathTraceDispatchStage::SecondaryBounce,
            PathTraceDispatchStage::PathQueueAdvance,
            PathTraceDispatchStage::RussianRoulette,
            PathTraceDispatchStage::ProgressiveRadianceAccumulation,
        ];
        let indices: std::collections::BTreeSet<_> = stages
            .into_iter()
            .map(PathTraceDispatchStage::pipeline_index)
            .collect();
        assert_eq!(indices, (0..crate::PATH_TRACE_STAGE_COUNT).collect());
    }

    #[test]
    fn rejects_empty_queues_and_accepts_the_configured_maximum_depth() {
        let config = PathTraceConfig::new(2, None).expect("valid path config");
        assert_eq!(
            PathTraceDispatchPlan::new(0, config),
            Err(PathTracePlanError::EmptyPathQueue)
        );
        let maximum = PathTraceConfig::new(crate::MAX_PATH_BOUNCES, None)
            .expect("maximum supported path depth");
        let maximum_plan =
            PathTraceDispatchPlan::new(1, maximum).expect("maximum depth dispatch plan");
        assert_eq!(
            maximum_plan
                .dispatches()
                .iter()
                .filter(|dispatch| dispatch.stage == PathTraceDispatchStage::BvhRayQuery)
                .count(),
            crate::MAX_PATH_BOUNCES as usize + 1
        );
    }

    #[test]
    fn computes_rounded_up_one_dimensional_workgroups_for_the_fixed_path_count() {
        let config = PathTraceConfig::new(0, None).expect("valid path config");
        let plan = PathTraceDispatchPlan::new(65, config).expect("valid dispatch plan");
        assert_eq!(plan.workgroups_1d(64), Ok([2, 1, 1]));
        assert_eq!(plan.workgroups_1d(32), Ok([3, 1, 1]));
        assert_eq!(plan.workgroups_1d(128), Ok([1, 1, 1]));
        assert_eq!(
            plan.workgroups_1d(0),
            Err(PathTracePlanError::InvalidLocalWorkgroupSize)
        );
    }

    #[test]
    fn derives_workgroups_from_reflected_compute_shader_local_size() {
        let plan = PathTraceDispatchPlan::new(65, PathTraceConfig::new(0, None).unwrap())
            .expect("valid plan");
        let shader = compile_glsl(
            "#version 450\nlayout(local_size_x = 64) in;\nvoid main() {}",
            &ShaderCompileConfig::new(ShaderStage::Compute),
        )
        .expect("compute shader compiles");
        assert_eq!(plan.workgroups_for_shader(&shader), Ok([2, 1, 1]));

        let invalid_dimensions = compile_glsl(
            "#version 450\nlayout(local_size_x = 8, local_size_y = 2) in;\nvoid main() {}",
            &ShaderCompileConfig::new(ShaderStage::Compute),
        )
        .expect("compute shader compiles");
        assert_eq!(
            plan.workgroups_for_shader(&invalid_dimensions),
            Err(PathTracePlanError::InvalidLocalWorkgroupSize)
        );
    }

    #[test]
    fn zero_bounces_still_queries_and_shades_terminal_surface_without_continuation() {
        let config = PathTraceConfig::new(0, None).expect("valid path config");
        let plan = PathTraceDispatchPlan::new(4, config).expect("valid dispatch plan");
        assert_eq!(plan.path_count(), 4);
        assert_eq!(
            plan.dispatches()
                .iter()
                .map(|dispatch| dispatch.stage)
                .collect::<Vec<_>>(),
            [
                PathTraceDispatchStage::BvhRayQuery,
                PathTraceDispatchStage::EmissiveHitMis,
                PathTraceDispatchStage::EnvironmentMiss,
                PathTraceDispatchStage::EnvironmentMissMis,
                PathTraceDispatchStage::EnvironmentSample,
                PathTraceDispatchStage::EmissiveSample,
                PathTraceDispatchStage::EnvironmentNee,
                PathTraceDispatchStage::EmissiveNee,
                PathTraceDispatchStage::PathRadianceAccumulate,
                PathTraceDispatchStage::ProgressiveRadianceAccumulation,
            ]
        );
    }

    #[test]
    fn advances_ping_pong_parity_and_places_roulette_at_configured_event() {
        let config = PathTraceConfig::new(3, Some(2)).expect("valid path config");
        let plan = PathTraceDispatchPlan::new(16, config).expect("valid dispatch plan");
        let queue_steps: Vec<_> = plan
            .dispatches()
            .iter()
            .filter(|dispatch| dispatch.stage == PathTraceDispatchStage::PathQueueAdvance)
            .collect();
        assert_eq!(queue_steps.len(), 3);
        assert_eq!(
            queue_steps
                .iter()
                .map(|dispatch| (dispatch.input_ray_buffer, dispatch.output_ray_buffer))
                .collect::<Vec<_>>(),
            [(0, 1), (1, 0), (1, 0)]
        );
        let roulette: Vec<_> = plan
            .dispatches()
            .iter()
            .filter(|dispatch| dispatch.stage == PathTraceDispatchStage::RussianRoulette)
            .collect();
        assert_eq!(roulette.len(), 2);
        assert_eq!(roulette[0].bounce_index, 1);
        assert_eq!(roulette[1].bounce_index, 2);
        assert_eq!(
            (roulette[0].input_ray_buffer, roulette[0].output_ray_buffer),
            (0, 1)
        );
        assert_eq!(
            (roulette[1].input_ray_buffer, roulette[1].output_ray_buffer),
            (0, 1)
        );
    }

    #[test]
    fn every_supported_depth_and_roulette_threshold_preserves_schedule_invariants() {
        for max_bounces in 0..=crate::MAX_PATH_BOUNCES {
            let mut roulette_starts = vec![None];
            roulette_starts.extend((1..=max_bounces).map(Some));

            for roulette_start in roulette_starts {
                let config = PathTraceConfig::new(max_bounces, roulette_start)
                    .expect("supported depth and roulette threshold");
                let plan = PathTraceDispatchPlan::new(37, config)
                    .expect("non-empty queue has a dispatch plan");
                assert_eq!(plan.path_count(), 37);
                for (dispatch_index, dispatch) in plan.dispatches().iter().enumerate() {
                    if dispatch.stage == PathTraceDispatchStage::PathRadianceAccumulate {
                        assert_eq!(
                            plan.includes_bounce_radiance(dispatch_index),
                            Some(dispatch.bounce_index == max_bounces),
                        );
                    }
                }

                let accumulation: Vec<_> = plan
                    .dispatches()
                    .iter()
                    .enumerate()
                    .filter(|(_, dispatch)| {
                        dispatch.stage == PathTraceDispatchStage::ProgressiveRadianceAccumulation
                    })
                    .collect();
                assert_eq!(accumulation.len(), 1);
                assert_eq!(accumulation[0].0, plan.dispatches().len() - 1);
                assert_eq!(accumulation[0].1.bounce_index, max_bounces);

                let mut expected_ray_slot = 0_u8;
                for bounce_index in 0..=max_bounces {
                    let stages: Vec<_> = plan
                        .dispatches()
                        .iter()
                        .filter(|dispatch| dispatch.bounce_index == bounce_index)
                        .map(|dispatch| {
                            assert_eq!(dispatch.input_ray_buffer, expected_ray_slot);
                            match dispatch.stage {
                                PathTraceDispatchStage::PathQueueAdvance
                                | PathTraceDispatchStage::RussianRoulette => {
                                    assert_ne!(
                                        dispatch.input_ray_buffer,
                                        dispatch.output_ray_buffer
                                    );
                                    expected_ray_slot = dispatch.output_ray_buffer;
                                }
                                _ => assert_eq!(dispatch.output_ray_buffer, expected_ray_slot),
                            }
                            dispatch.stage
                        })
                        .collect();

                    let mut expected = vec![
                        PathTraceDispatchStage::BvhRayQuery,
                        PathTraceDispatchStage::EmissiveHitMis,
                        PathTraceDispatchStage::EnvironmentMiss,
                        PathTraceDispatchStage::EnvironmentMissMis,
                        PathTraceDispatchStage::EnvironmentSample,
                        PathTraceDispatchStage::EmissiveSample,
                        PathTraceDispatchStage::EnvironmentNee,
                        PathTraceDispatchStage::EmissiveNee,
                        PathTraceDispatchStage::PathRadianceAccumulate,
                    ];
                    if bounce_index < max_bounces {
                        expected.push(PathTraceDispatchStage::SecondaryBounce);
                        expected.push(PathTraceDispatchStage::PathQueueAdvance);
                        if roulette_start.is_some_and(|start| bounce_index + 1 >= start) {
                            expected.push(PathTraceDispatchStage::RussianRoulette);
                        }
                    } else {
                        expected.push(PathTraceDispatchStage::ProgressiveRadianceAccumulation);
                    }
                    assert_eq!(
                        stages, expected,
                        "depth={max_bounces}, roulette={roulette_start:?}, bounce={bounce_index}"
                    );
                }

                let final_dispatch = plan.dispatches().last().expect("non-empty plan");
                assert_eq!(final_dispatch.input_ray_buffer, expected_ray_slot);
                assert_eq!(final_dispatch.output_ray_buffer, expected_ray_slot);
            }
        }
    }

    #[test]
    fn terminal_iteration_does_not_advance_or_apply_roulette() {
        let config = PathTraceConfig::new(1, Some(1)).expect("valid path config");
        let plan = PathTraceDispatchPlan::new(2, config).expect("valid dispatch plan");
        assert!(!plan.dispatches().iter().any(|dispatch| {
            dispatch.bounce_index == 1
                && matches!(
                    dispatch.stage,
                    PathTraceDispatchStage::PathQueueAdvance
                        | PathTraceDispatchStage::RussianRoulette
                        | PathTraceDispatchStage::SecondaryBounce
                )
        }));
        let accumulation = plan
            .dispatches()
            .last()
            .expect("completed plan has accumulation stage");
        assert_eq!(
            accumulation.stage,
            PathTraceDispatchStage::ProgressiveRadianceAccumulation
        );
        assert_eq!(accumulation.input_ray_buffer, 0);
        assert_eq!(accumulation.output_ray_buffer, 0);
    }
}
