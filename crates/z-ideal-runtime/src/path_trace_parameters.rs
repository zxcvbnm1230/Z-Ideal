//! Centralized, plan-derived push constants for all path-tracing compute stages.
use thiserror::Error;

use crate::{PathTraceDispatchPlan, PathTraceDispatchStage, VulkanPathTraceSceneResources};

/// Per-invocation values that are not derivable from the scene or dispatch plan.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathTraceStageParameterConfig {
    max_ray_distance: f32,
    reset_accumulation: bool,
}

impl PathTraceStageParameterConfig {
    /// Creates stage parameters with a finite positive secondary-ray distance.
    pub fn new(
        max_ray_distance: f32,
        reset_accumulation: bool,
    ) -> Result<Self, PathTraceStageParameterError> {
        if !max_ray_distance.is_finite() || max_ray_distance <= 0.0 {
            return Err(PathTraceStageParameterError::InvalidMaxRayDistance);
        }
        Ok(Self {
            max_ray_distance,
            reset_accumulation,
        })
    }

    /// Maximum distance assigned to secondary rays.
    #[must_use]
    pub const fn max_ray_distance(self) -> f32 {
        self.max_ray_distance
    }

    /// Whether this invocation resets the persistent progressive accumulation.
    #[must_use]
    pub const fn resets_accumulation(self) -> bool {
        self.reset_accumulation
    }
}

/// Errors deriving stage push constants from a plan and retained scene.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum PathTraceStageParameterError {
    /// The requested dispatch index does not exist in the plan.
    #[error("path-tracing stage parameter dispatch index is invalid")]
    InvalidDispatch,
    /// Secondary ray distance must be finite and positive.
    #[error("secondary ray maximum distance must be finite and positive")]
    InvalidMaxRayDistance,
}

/// Exact 16-byte compute push-constant payload for one planned stage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathTraceStagePushConstants {
    stage: PathTraceDispatchStage,
    bytes: [u8; 16],
}

impl PathTraceStagePushConstants {
    /// Stage whose reflected shader ABI this payload satisfies.
    #[must_use]
    pub const fn stage(self) -> PathTraceDispatchStage {
        self.stage
    }

    /// Bytes to pass directly to the compute command recorder.
    #[must_use]
    pub const fn as_bytes(&self) -> &[u8; 16] {
        &self.bytes
    }
}

/// Derives the complete push-constant ABI for any dispatch in a path-tracing plan.
///
/// All thirteen current compute stages use a 16-byte push-constant range. Counts
/// come from the fixed path plan and uploaded scene; bounce-dependent flags come
/// from the plan itself. The only caller-supplied values are the secondary-ray
/// maximum distance and whether progressive accumulation should be reset.
pub fn path_trace_stage_push_constants(
    plan: &PathTraceDispatchPlan,
    dispatch_index: usize,
    scene: &VulkanPathTraceSceneResources<'_>,
    config: PathTraceStageParameterConfig,
) -> Result<PathTraceStagePushConstants, PathTraceStageParameterError> {
    let dispatch = plan
        .dispatches()
        .get(dispatch_index)
        .ok_or(PathTraceStageParameterError::InvalidDispatch)?;
    let path_count = plan.path_count();
    let triangle_count = scene.bvh().triangle_count();
    let node_count = scene.bvh().node_count();
    let primitive_count = scene.bvh().primitive_count();
    let emitter_count = scene.emitter_count();
    let [environment_width, environment_height] = scene.environment_dimensions();

    let bytes = match dispatch.stage {
        PathTraceDispatchStage::BvhRayQuery => {
            pack_u32([node_count, triangle_count, path_count, 0])
        }
        PathTraceDispatchStage::EmissiveHitMis => {
            pack_u32([path_count, triangle_count, emitter_count, 0])
        }
        PathTraceDispatchStage::EnvironmentMiss => {
            pack_u32([path_count, environment_width, environment_height, 0])
        }
        PathTraceDispatchStage::EnvironmentMissMis => {
            pack_u32([path_count, environment_width, environment_height, 0])
        }
        PathTraceDispatchStage::EnvironmentSample => {
            pack_u32([path_count, environment_width, environment_height, 0])
        }
        PathTraceDispatchStage::EmissiveSample => {
            pack_u32([path_count, triangle_count, emitter_count, 0])
        }
        PathTraceDispatchStage::EnvironmentNee | PathTraceDispatchStage::EmissiveNee => {
            pack_u32([path_count, triangle_count, node_count, primitive_count])
        }
        PathTraceDispatchStage::PathRadianceAccumulate => {
            let terminal = u32::from(
                plan.includes_bounce_radiance(dispatch_index)
                    .ok_or(PathTraceStageParameterError::InvalidDispatch)?,
            );
            pack_u32([path_count, terminal, 0, 0])
        }
        PathTraceDispatchStage::SecondaryBounce => pack_mixed(
            [path_count, triangle_count, 0, 0],
            [config.max_ray_distance, 0.0, 0.0, 0.0],
        ),
        PathTraceDispatchStage::PathQueueAdvance | PathTraceDispatchStage::RussianRoulette => {
            pack_u32([path_count, 0, 0, 0])
        }
        PathTraceDispatchStage::ProgressiveRadianceAccumulation => {
            pack_u32([path_count, u32::from(config.reset_accumulation), 0, 0])
        }
    };
    Ok(PathTraceStagePushConstants {
        stage: dispatch.stage,
        bytes,
    })
}

fn pack_u32(values: [u32; 4]) -> [u8; 16] {
    let mut bytes = [0_u8; 16];
    for (index, value) in values.into_iter().enumerate() {
        bytes[index * 4..index * 4 + 4].copy_from_slice(&value.to_ne_bytes());
    }
    bytes
}

fn pack_mixed(integers: [u32; 4], floats: [f32; 4]) -> [u8; 16] {
    let mut bytes = [0_u8; 16];
    for (index, value) in integers.into_iter().enumerate().take(2) {
        bytes[index * 4..index * 4 + 4].copy_from_slice(&value.to_ne_bytes());
    }
    for (index, value) in floats.into_iter().enumerate().take(2) {
        bytes[(index + 2) * 4..(index + 3) * 4].copy_from_slice(&value.to_ne_bytes());
    }
    bytes
}

#[cfg(test)]
mod tests {
    use super::*;

    fn read_u32(bytes: &[u8; 16], index: usize) -> u32 {
        u32::from_ne_bytes(
            bytes[index * 4..index * 4 + 4]
                .try_into()
                .expect("four bytes"),
        )
    }

    #[test]
    fn parameter_configuration_rejects_non_finite_and_non_positive_ray_distances() {
        for distance in [0.0, -1.0, f32::NAN, f32::INFINITY] {
            assert_eq!(
                PathTraceStageParameterConfig::new(distance, false),
                Err(PathTraceStageParameterError::InvalidMaxRayDistance)
            );
        }
    }

    #[test]
    fn stage_payload_packers_preserve_integer_and_float_abi_offsets() {
        let integers = pack_u32([3, 5, 7, 11]);
        assert_eq!(
            (0..4).map(|i| read_u32(&integers, i)).collect::<Vec<_>>(),
            [3, 5, 7, 11]
        );
        let mixed = pack_mixed([13, 17, 0, 0], [19.0, 23.0, 0.0, 0.0]);
        assert_eq!(read_u32(&mixed, 0), 13);
        assert_eq!(read_u32(&mixed, 1), 17);
        assert_eq!(
            f32::from_ne_bytes(mixed[8..12].try_into().expect("float bytes")),
            19.0
        );
        assert_eq!(
            f32::from_ne_bytes(mixed[12..16].try_into().expect("float bytes")),
            23.0
        );
    }
}
