//! Deterministic sampling primitives for secondary path rays.
use thiserror::Error;
use z_ideal_math::Vec3;
use z_ideal_renderer::{Ray, RayHit, Triangle};

/// Errors returned when constructing or evaluating path samples.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum PathSamplingError {
    /// The surface normal must be finite, non-zero, and normalized.
    #[error("sampling normal must be finite, non-zero, and normalized")]
    InvalidNormal,
    /// Sample coordinates must be finite and lie in the half-open unit square.
    #[error("sample coordinates must be finite and in [0, 1)")]
    InvalidSample,
    /// The parent ray, hit, or triangle does not describe a valid surface point.
    #[error("secondary-ray surface intersection is invalid")]
    InvalidHit,
    /// The secondary ray direction or distance interval is invalid.
    #[error("secondary-ray direction or distance interval is invalid")]
    InvalidRay,
    /// Host allocation for packed per-stage sample records failed.
    #[error("path bounce sample buffer allocation failed")]
    AllocationFailed,
    /// GPU sample generation requires at least one fixed-index path.
    #[error("path bounce sample generation requires a non-zero path count")]
    EmptyPathSet,
}

/// A cosine-weighted direction in the hemisphere around a surface normal.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HemisphereSample {
    /// Unit world-space direction.
    pub direction: [f32; 3],
    /// Probability density in inverse steradians.
    pub pdf: f32,
}

/// Deterministic PCG32 sampler for reproducible path-sampling sequences.
///
/// The seed and sequence fully determine the generated values. Separate sequence
/// values allow independent streams for pixels, samples, or worker partitions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathSampler {
    state: u64,
    increment: u64,
}

/// Fixed random-input packet consumed by one surface-scattering event.
///
/// The packet reserves independent values for environment NEE, emissive NEE,
/// BSDF continuation, and Russian roulette. All ten values are consumed for
/// every surface hit, including terminal hits and scenes without emitters, so
/// later bounces do not shift when a lighting branch is disabled. Environment
/// sampling uses all three values for HDR maps and the first two for a constant
/// environment; emitter sampling uses all three; BSDF uses all three.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathBounceSamples {
    /// Three values for environment importance sampling.
    pub environment: [f32; 3],
    /// Three values for emitter selection and area sampling.
    pub emissive: [f32; 3],
    /// Lobe selection and two directional coordinates for the BSDF.
    pub bsdf: [f32; 3],
    /// Independent roulette decision.
    pub roulette: f32,
}

/// Four packed std430 `vec4` arrays derived from one packet per path.
///
/// Each vector has exactly sixteen bytes per path. These buffers are independent
/// so the environment, emitter, secondary-bounce, and roulette descriptors can
/// bind only the stage-specific random stream they consume.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PathBounceSampleBuffers {
    /// Environment NEE random triplets, padded with zero in W.
    pub environment: Vec<u8>,
    /// Emissive NEE random triplets, padded with zero in W.
    pub emissive: Vec<u8>,
    /// BSDF random triplets, padded with zero in W.
    pub bsdf: Vec<u8>,
    /// Roulette random values in X, with YZW zeroed.
    pub roulette: Vec<u8>,
}

/// Generates the fixed random packet for one bounce of every fixed-index path.
///
/// The stream derivation matches the CPU reference image sampler: each path uses
/// `pixel_index * 0x9e37_79b9_7f4a_7c15 + sample_index` as its PCG seed and
/// `pixel_index + 1` as its sequence. Earlier ten-value packets are skipped so
/// bounce `n` receives exactly the values that `trace_path` consumes after its
/// first `n` surface events. This keeps packet generation independent of GPU
/// scheduling and deterministic across repeated renders.
pub fn generate_path_bounce_samples(
    path_count: u32,
    sample_index: u32,
    bounce_index: u32,
) -> Result<Vec<PathBounceSamples>, PathSamplingError> {
    if path_count == 0 {
        return Err(PathSamplingError::EmptyPathSet);
    }
    let capacity = usize::try_from(path_count).map_err(|_| PathSamplingError::AllocationFailed)?;
    let mut samples = Vec::new();
    samples
        .try_reserve_exact(capacity)
        .map_err(|_| PathSamplingError::AllocationFailed)?;
    for pixel_index in 0..u64::from(path_count) {
        let seed = pixel_index
            .wrapping_mul(0x9e37_79b9_7f4a_7c15)
            .wrapping_add(u64::from(sample_index));
        let mut sampler = PathSampler::new(seed, pixel_index.wrapping_add(1));
        for _ in 0..bounce_index {
            let _ = sampler.next_bounce_samples();
        }
        samples.push(sampler.next_bounce_samples());
    }
    Ok(samples)
}

/// Packs fixed per-path packets into the four stage-specific std430 input arrays.
///
/// The output ordering matches `PathBounceSamples` and the existing compute
/// shader ABIs: each array contains one 16-byte vec4 per input path. Publicly
/// constructed packets are validated before any output is returned.
pub fn encode_path_bounce_sample_buffers(
    samples: &[PathBounceSamples],
) -> Result<PathBounceSampleBuffers, PathSamplingError> {
    let byte_count = samples
        .len()
        .checked_mul(16)
        .ok_or(PathSamplingError::AllocationFailed)?;
    let mut buffers = PathBounceSampleBuffers {
        environment: Vec::new(),
        emissive: Vec::new(),
        bsdf: Vec::new(),
        roulette: Vec::new(),
    };
    for buffer in [
        &mut buffers.environment,
        &mut buffers.emissive,
        &mut buffers.bsdf,
        &mut buffers.roulette,
    ] {
        buffer
            .try_reserve_exact(byte_count)
            .map_err(|_| PathSamplingError::AllocationFailed)?;
    }
    for sample in samples {
        let values = [
            sample.environment,
            sample.emissive,
            sample.bsdf,
            [sample.roulette, 0.0, 0.0],
        ];
        if values
            .iter()
            .flatten()
            .any(|value| !value.is_finite() || !(0.0..1.0).contains(value))
        {
            return Err(PathSamplingError::InvalidSample);
        }
        for (buffer, triplet) in [
            &mut buffers.environment,
            &mut buffers.emissive,
            &mut buffers.bsdf,
            &mut buffers.roulette,
        ]
        .into_iter()
        .zip(values)
        {
            for value in [triplet[0], triplet[1], triplet[2], 0.0] {
                buffer.extend_from_slice(&value.to_ne_bytes());
            }
        }
    }
    Ok(buffers)
}

impl PathSampler {
    /// Reserves the fixed ten-value random packet for one surface event.
    ///
    /// This stable schedule is shared by the CPU reference and GPU stage input
    /// generation. Conditional stages may ignore their reserved values but must
    /// not consume values from another stage's slot.
    #[must_use]
    pub fn next_bounce_samples(&mut self) -> PathBounceSamples {
        PathBounceSamples {
            environment: [self.next_f32(), self.next_f32(), self.next_f32()],
            emissive: [self.next_f32(), self.next_f32(), self.next_f32()],
            bsdf: [self.next_f32(), self.next_f32(), self.next_f32()],
            roulette: self.next_f32(),
        }
    }
}

impl PathSampler {
    /// Creates an independently reproducible PCG32 stream.
    #[must_use]
    pub fn new(seed: u64, sequence: u64) -> Self {
        let mut sampler = Self {
            state: 0,
            increment: sequence.wrapping_shl(1) | 1,
        };
        let _ = sampler.next_u32();
        sampler.state = sampler.state.wrapping_add(seed);
        let _ = sampler.next_u32();
        sampler
    }

    /// Returns the next uniformly distributed 32-bit value.
    #[must_use]
    pub fn next_u32(&mut self) -> u32 {
        let previous = self.state;
        self.state = previous
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(self.increment);
        let shifted = (((previous >> 18) ^ previous) >> 27) as u32;
        let rotation = (previous >> 59) as u32;
        shifted.rotate_right(rotation)
    }

    /// Returns a floating-point value in the half-open interval [0, 1).
    #[must_use]
    pub fn next_f32(&mut self) -> f32 {
        ((self.next_u32() >> 8) as f32) * (1.0 / 16_777_216.0)
    }

    /// Returns two consecutive uniform values in the half-open unit square.
    #[must_use]
    pub fn next_2d(&mut self) -> [f32; 2] {
        [self.next_f32(), self.next_f32()]
    }

    /// Generates one cosine-weighted hemisphere sample from this stream.
    pub fn sample_cosine_weighted(
        &mut self,
        normal: [f32; 3],
    ) -> Result<HemisphereSample, PathSamplingError> {
        sample_cosine_weighted_hemisphere(normal, self.next_2d())
    }
}

/// Spawns a secondary ray from a validated surface hit with a scale-aware offset.
///
/// The offset follows the geometric-normal side selected by the outgoing direction,
/// reducing self-intersection without changing the requested ray direction. The
/// returned ray's minimum distance is the same offset magnitude; `max_distance` is
/// supplied by the caller and must be finite and larger than that minimum.
pub fn spawn_secondary_ray(
    parent_ray: Ray,
    hit: RayHit,
    triangle: Triangle,
    direction: [f32; 3],
    max_distance: f32,
) -> Result<Ray, PathSamplingError> {
    if !hit.distance.is_finite()
        || hit.distance < parent_ray.min_distance()
        || hit.distance > parent_ray.max_distance()
        || !hit.barycentric_u.is_finite()
        || !hit.barycentric_v.is_finite()
        || hit.barycentric_u < 0.0
        || hit.barycentric_v < 0.0
        || hit.barycentric_u + hit.barycentric_v > 1.0 + 1.0e-5
    {
        return Err(PathSamplingError::InvalidHit);
    }

    let a = Vec3::from_array(triangle.a);
    let b = Vec3::from_array(triangle.b);
    let c = Vec3::from_array(triangle.c);
    let cross = (b - a).cross(c - a);
    if !a.is_finite()
        || !b.is_finite()
        || !c.is_finite()
        || !cross.is_finite()
        || cross.length_squared() <= 1.0e-20
    {
        return Err(PathSamplingError::InvalidHit);
    }
    let normal = cross.normalize();
    let direction_vector = Vec3::from_array(direction);
    if !direction_vector.is_finite() || direction_vector.length_squared() <= f32::MIN_POSITIVE {
        return Err(PathSamplingError::InvalidRay);
    }
    let position = Vec3::from_array(parent_ray.origin())
        + Vec3::from_array(parent_ray.direction()) * hit.distance;
    if !position.is_finite() {
        return Err(PathSamplingError::InvalidHit);
    }
    let edge_scale = (b - a).length().max((c - a).length()).max((c - b).length());
    let coordinate_scale = position.abs().max_element().max(1.0);
    let epsilon = (coordinate_scale * 1.0e-5)
        .max(edge_scale * 1.0e-5)
        .max(1.0e-6);
    let offset_normal = if normal.dot(direction_vector) >= 0.0 {
        normal
    } else {
        -normal
    };
    let origin = position + offset_normal * epsilon;
    Ray::new(origin.to_array(), direction, epsilon, max_distance)
        .map_err(|_| PathSamplingError::InvalidRay)
}

/// Maps a uniform 2D sample to a cosine-weighted unit hemisphere around the normal.
///
/// The returned PDF is max(dot(normal, direction), 0) / PI. The normal must
/// already be normalized; the function does not silently normalize caller input.
pub fn sample_cosine_weighted_hemisphere(
    normal: [f32; 3],
    sample: [f32; 2],
) -> Result<HemisphereSample, PathSamplingError> {
    let normal = Vec3::from_array(normal);
    if !normal.is_finite() || (normal.length_squared() - 1.0).abs() > 1.0e-3 {
        return Err(PathSamplingError::InvalidNormal);
    }
    if !sample.into_iter().all(f32::is_finite)
        || sample.into_iter().any(|value| !(0.0..1.0).contains(&value))
    {
        return Err(PathSamplingError::InvalidSample);
    }

    let radius = sample[0].sqrt();
    let angle = std::f32::consts::TAU * sample[1];
    let local = Vec3::new(
        radius * angle.cos(),
        radius * angle.sin(),
        (1.0 - sample[0]).sqrt(),
    );

    let tangent = if normal.x.abs() > normal.z.abs() {
        Vec3::new(-normal.y, normal.x, 0.0).normalize()
    } else {
        Vec3::new(0.0, -normal.z, normal.y).normalize()
    };
    let bitangent = normal.cross(tangent);
    let direction = (tangent * local.x + bitangent * local.y + normal * local.z).normalize();
    let cosine = normal.dot(direction).max(0.0);
    let pdf = cosine / std::f32::consts::PI;
    if !direction.is_finite() || !pdf.is_finite() || pdf <= 0.0 {
        return Err(PathSamplingError::InvalidSample);
    }

    Ok(HemisphereSample {
        direction: direction.to_array(),
        pdf,
    })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn cosine_sample_is_unit_length_above_normal_with_matching_pdf() {
        let normal = [0.0, 0.0, 1.0];
        for sample in [[0.0, 0.0], [0.25, 0.5], [0.75, 0.125], [0.999, 0.999]] {
            let result = sample_cosine_weighted_hemisphere(normal, sample)
                .expect("valid cosine-weighted sample");
            let direction = Vec3::from_array(result.direction);
            let cosine = Vec3::from_array(normal).dot(direction);
            assert!((direction.length() - 1.0).abs() < 1.0e-5);
            assert!(cosine > 0.0);
            assert!((result.pdf - cosine / std::f32::consts::PI).abs() < 1.0e-6);
        }
    }

    #[test]
    fn secondary_ray_offsets_to_the_outgoing_geometric_normal_side() {
        let parent = Ray::new([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 0.0, 10.0).expect("parent ray");
        let hit = RayHit {
            distance: 1.0,
            primitive_index: 0,
            barycentric_u: 0.25,
            barycentric_v: 0.25,
        };
        let triangle = Triangle {
            a: [-1.0, -1.0, 0.0],
            b: [1.0, -1.0, 0.0],
            c: [0.0, 1.0, 0.0],
        };
        let above = spawn_secondary_ray(parent, hit, triangle, [0.0, 0.0, 1.0], 100.0)
            .expect("outgoing ray above surface");
        let below = spawn_secondary_ray(parent, hit, triangle, [0.0, 0.0, -1.0], 100.0)
            .expect("outgoing ray below surface");
        assert!(above.origin()[2] > 0.0);
        assert!(below.origin()[2] < 0.0);
        assert!((above.direction()[2] - 1.0).abs() < 1.0e-6);
        assert!((below.direction()[2] + 1.0).abs() < 1.0e-6);
        assert!(above.min_distance() > 0.0);
    }

    #[test]
    fn secondary_ray_rejects_invalid_hit_and_interval() {
        let parent = Ray::new([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 0.0, 10.0).expect("parent ray");
        let hit = RayHit {
            distance: 1.0,
            primitive_index: 0,
            barycentric_u: 0.25,
            barycentric_v: 0.25,
        };
        let triangle = Triangle {
            a: [-1.0, -1.0, 0.0],
            b: [1.0, -1.0, 0.0],
            c: [0.0, 1.0, 0.0],
        };
        assert_eq!(
            spawn_secondary_ray(
                parent,
                RayHit {
                    distance: 11.0,
                    ..hit
                },
                triangle,
                [0.0, 0.0, 1.0],
                100.0
            ),
            Err(PathSamplingError::InvalidHit)
        );
        assert_eq!(
            spawn_secondary_ray(parent, hit, triangle, [0.0; 3], 100.0),
            Err(PathSamplingError::InvalidRay)
        );
        assert_eq!(
            spawn_secondary_ray(parent, hit, triangle, [0.0, 0.0, 1.0], 1.0e-7),
            Err(PathSamplingError::InvalidRay)
        );
    }

    #[test]
    fn bounce_packet_reserves_ten_values_in_a_stable_stage_order() {
        let mut packet_sampler = PathSampler::new(0xfeed_beef, 23);
        let mut reference_sampler = PathSampler::new(0xfeed_beef, 23);
        let packet = packet_sampler.next_bounce_samples();
        let expected = [
            reference_sampler.next_f32(),
            reference_sampler.next_f32(),
            reference_sampler.next_f32(),
            reference_sampler.next_f32(),
            reference_sampler.next_f32(),
            reference_sampler.next_f32(),
            reference_sampler.next_f32(),
            reference_sampler.next_f32(),
            reference_sampler.next_f32(),
            reference_sampler.next_f32(),
        ];
        assert_eq!(packet.environment, expected[0..3]);
        assert_eq!(packet.emissive, expected[3..6]);
        assert_eq!(packet.bsdf, expected[6..9]);
        assert_eq!(packet.roulette, expected[9]);
        assert_eq!(packet_sampler.next_u32(), reference_sampler.next_u32());
    }

    #[test]
    fn bounce_packet_encoder_packs_independent_std430_stage_buffers() {
        let packet = PathBounceSamples {
            environment: [0.1, 0.2, 0.3],
            emissive: [0.4, 0.5, 0.6],
            bsdf: [0.7, 0.8, 0.9],
            roulette: 0.25,
        };
        let buffers = encode_path_bounce_sample_buffers(&[packet]).expect("valid packet");
        let decode = |bytes: &[u8]| -> [f32; 4] {
            std::array::from_fn(|index| {
                f32::from_ne_bytes(bytes[index * 4..index * 4 + 4].try_into().unwrap())
            })
        };
        assert_eq!(buffers.environment.len(), 16);
        assert_eq!(buffers.emissive.len(), 16);
        assert_eq!(buffers.bsdf.len(), 16);
        assert_eq!(buffers.roulette.len(), 16);
        assert_eq!(decode(&buffers.environment), [0.1, 0.2, 0.3, 0.0]);
        assert_eq!(decode(&buffers.emissive), [0.4, 0.5, 0.6, 0.0]);
        assert_eq!(decode(&buffers.bsdf), [0.7, 0.8, 0.9, 0.0]);
        assert_eq!(decode(&buffers.roulette), [0.25, 0.0, 0.0, 0.0]);
    }

    #[test]
    fn bounce_packet_encoder_rejects_invalid_public_packet_values() {
        let packet = PathBounceSamples {
            environment: [0.1, 0.2, 1.0],
            emissive: [0.4, 0.5, 0.6],
            bsdf: [0.7, 0.8, 0.9],
            roulette: 0.25,
        };
        assert_eq!(
            encode_path_bounce_sample_buffers(&[packet]),
            Err(PathSamplingError::InvalidSample)
        );
    }

    #[test]
    fn sampler_is_reproducible_and_streams_are_distinct() {
        let mut first = PathSampler::new(42, 7);
        let mut second = PathSampler::new(42, 7);
        let mut other_stream = PathSampler::new(42, 8);
        let first_values: Vec<_> = (0..16).map(|_| first.next_u32()).collect();
        let second_values: Vec<_> = (0..16).map(|_| second.next_u32()).collect();
        let other_values: Vec<_> = (0..16).map(|_| other_stream.next_u32()).collect();
        assert_eq!(first_values, second_values);
        assert_ne!(first_values, other_values);
    }

    #[test]
    fn generated_samples_stay_in_the_unit_interval_and_hemisphere() {
        let normal = Vec3::new(0.2, 0.7, 0.4).normalize();
        let mut sampler = PathSampler::new(0x1234_5678, 19);
        for _ in 0..4096 {
            let sample = sampler
                .sample_cosine_weighted(normal.to_array())
                .expect("valid generated sample");
            let direction = Vec3::from_array(sample.direction);
            assert!((direction.length() - 1.0).abs() < 2.0e-5);
            assert!(normal.dot(direction) >= 0.0);
            assert!(sample.pdf.is_finite() && sample.pdf > 0.0);
        }
    }

    #[test]
    fn rejects_invalid_normals_and_sample_coordinates() {
        assert_eq!(
            sample_cosine_weighted_hemisphere([0.0, 0.0, 2.0], [0.5, 0.5]),
            Err(PathSamplingError::InvalidNormal)
        );
        assert_eq!(
            sample_cosine_weighted_hemisphere([0.0; 3], [0.5, 0.5]),
            Err(PathSamplingError::InvalidNormal)
        );
        assert_eq!(
            sample_cosine_weighted_hemisphere([0.0, 0.0, 1.0], [1.0, 0.5]),
            Err(PathSamplingError::InvalidSample)
        );
        assert_eq!(
            sample_cosine_weighted_hemisphere([0.0, 0.0, 1.0], [f32::NAN, 0.5]),
            Err(PathSamplingError::InvalidSample)
        );
    }
}

#[cfg(test)]
mod generated_bounce_sample_tests {
    use super::{PathSampler, generate_path_bounce_samples};

    #[test]
    fn generated_packets_match_cpu_reference_stream_at_each_bounce() {
        let path_count = 7;
        let sample_index = 13;
        for bounce_index in 0..5 {
            let generated = generate_path_bounce_samples(path_count, sample_index, bounce_index)
                .expect("generate one packet per path");
            assert_eq!(generated.len(), path_count as usize);
            for (pixel_index, packet) in generated.iter().enumerate() {
                let pixel_index = pixel_index as u64;
                let seed = pixel_index
                    .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                    .wrapping_add(u64::from(sample_index));
                let mut reference = PathSampler::new(seed, pixel_index.wrapping_add(1));
                for _ in 0..bounce_index {
                    let _ = reference.next_bounce_samples();
                }
                assert_eq!(*packet, reference.next_bounce_samples());
            }
        }
    }

    #[test]
    fn generated_packets_are_repeatable_and_reject_empty_queues() {
        let first = generate_path_bounce_samples(3, 9, 2).expect("generate packets");
        let second = generate_path_bounce_samples(3, 9, 2).expect("repeat packets");
        assert_eq!(first, second);
        assert!(generate_path_bounce_samples(0, 9, 2).is_err());
    }
}
