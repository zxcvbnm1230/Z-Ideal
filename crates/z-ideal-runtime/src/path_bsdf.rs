//! CPU metallic-roughness BSDF evaluation and importance sampling.
use thiserror::Error;
use z_ideal_math::Vec3;

use crate::{PathMaterial, PathSampler};

const MIN_ROUGHNESS: f32 = 0.045;
const INV_PI: f32 = 1.0 / std::f32::consts::PI;

/// Errors returned by metallic-roughness BSDF evaluation or sampling.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum PathBsdfError {
    /// Material values must be finite and in their documented ranges.
    #[error("BSDF material parameters are invalid")]
    InvalidMaterial,
    /// Surface normal and view direction must be finite unit vectors.
    #[error("BSDF normal and view direction must be finite unit vectors")]
    InvalidFrame,
    /// A sampled or evaluated direction must be finite and non-zero.
    #[error("BSDF direction must be finite and non-zero")]
    InvalidDirection,
    /// The computed BSDF, PDF, or throughput was not finite.
    #[error("BSDF evaluation produced a non-finite result")]
    NonFiniteResult,
    /// Explicit random samples must be finite and lie in the half-open unit interval.
    #[error("BSDF random samples must be finite and in [0, 1)")]
    InvalidSample,
}

/// A BSDF value and its solid-angle probability density.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathBsdfEvaluation {
    /// Linear RGB BRDF value, in inverse steradians.
    pub value: [f32; 3],
    /// Mixture probability density in inverse steradians.
    pub pdf: f32,
}

/// A sampled outgoing direction and its Monte Carlo transport weight.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathBsdfSample {
    /// Unit outgoing world-space direction.
    pub direction: [f32; 3],
    /// Evaluated linear RGB BSDF value for this direction.
    pub value: [f32; 3],
    /// Mixture probability density in inverse steradians.
    pub pdf: f32,
    /// `value * max(dot(normal, direction), 0) / pdf`; zero for null samples.
    pub throughput: [f32; 3],
}

/// Evaluates the isotropic GGX metallic-roughness BRDF and its mixture PDF.
///
/// `normal` and `view_direction` point away from the surface and must be unit
/// vectors. The normal is expected to face the view direction. The sampling
/// distribution is a fixed mixture of cosine-weighted diffuse and GGX NDF
/// reflection; `pdf` is the full mixture density, not just the selected lobe.
pub fn evaluate_metallic_roughness_bsdf(
    normal: [f32; 3],
    view_direction: [f32; 3],
    light_direction: [f32; 3],
    material: PathMaterial,
) -> Result<PathBsdfEvaluation, PathBsdfError> {
    validate_material(material)?;
    let n = Vec3::from_array(normal);
    let view = Vec3::from_array(view_direction);
    let light = Vec3::from_array(light_direction);
    if !unit_vector(n) || !unit_vector(view) {
        return Err(PathBsdfError::InvalidFrame);
    }
    if !unit_vector(light) {
        return Err(PathBsdfError::InvalidDirection);
    }

    let n_dot_v = n.dot(view).max(0.0);
    let n_dot_l = n.dot(light).max(0.0);
    if n_dot_v <= 0.0 {
        return Err(PathBsdfError::InvalidFrame);
    }

    let specular_probability = specular_probability(material);
    if n_dot_l <= 0.0 {
        let pdf = specular_probability * ggx_reflection_pdf(n, view, light, material);
        return Ok(PathBsdfEvaluation {
            value: [0.0; 3],
            pdf,
        });
    }

    let half_sum = view + light;
    if half_sum.length_squared() <= 1.0e-20 {
        return Ok(PathBsdfEvaluation {
            value: [0.0; 3],
            pdf: 0.0,
        });
    }
    let half_vector = half_sum.normalize();
    let n_dot_h = n.dot(half_vector).max(0.0);
    let v_dot_h = view.dot(half_vector).max(0.0);
    if n_dot_h <= 0.0 || v_dot_h <= 0.0 {
        return Ok(PathBsdfEvaluation {
            value: [0.0; 3],
            pdf: 0.0,
        });
    }

    let alpha = material.roughness.max(MIN_ROUGHNESS).powi(2);
    let distribution = ggx_distribution(n_dot_h, alpha);
    let geometry = smith_ggx_g1(n_dot_v, alpha) * smith_ggx_g1(n_dot_l, alpha);
    let base = Vec3::from_array(material.base_color);
    let f0 = Vec3::splat(0.04).lerp(base, material.metallic);
    let fresnel = schlick_fresnel(f0, v_dot_h);
    let specular = fresnel * (distribution * geometry / (4.0 * n_dot_v * n_dot_l).max(1.0e-7));
    let diffuse = (Vec3::ONE - fresnel) * base * ((1.0 - material.metallic) * INV_PI);
    let value = diffuse + specular;
    let diffuse_pdf = n_dot_l * INV_PI;
    let specular_pdf = ggx_reflection_pdf(n, view, light, material);
    let pdf = (1.0 - specular_probability) * diffuse_pdf + specular_probability * specular_pdf;
    if !value.is_finite() || !pdf.is_finite() || pdf < 0.0 {
        return Err(PathBsdfError::NonFiniteResult);
    }
    Ok(PathBsdfEvaluation {
        value: value.to_array(),
        pdf,
    })
}

/// Draws one direction from a diffuse/GGX mixture and returns its unbiased weight.
///
/// The sampler consumes three uniform values: one to select a lobe and two for
/// the selected lobe's directional sample. GGX NDF samples that reflect below
/// the geometric hemisphere are retained as zero-throughput null samples; this
/// preserves the stated mixture PDF without renormalizing away their probability.
pub fn sample_metallic_roughness_bsdf(
    normal: [f32; 3],
    view_direction: [f32; 3],
    material: PathMaterial,
    sampler: &mut PathSampler,
) -> Result<PathBsdfSample, PathBsdfError> {
    sample_metallic_roughness_bsdf_with_sample(
        normal,
        view_direction,
        material,
        [sampler.next_f32(), sampler.next_f32(), sampler.next_f32()],
    )
}

/// Samples the metallic-roughness BSDF from explicit uniform random values.
///
/// This is the deterministic reference counterpart to GPU sampling kernels: X
/// selects the diffuse/GGX lobe and YZ select the direction within that lobe.
pub fn sample_metallic_roughness_bsdf_with_sample(
    normal: [f32; 3],
    view_direction: [f32; 3],
    material: PathMaterial,
    random: [f32; 3],
) -> Result<PathBsdfSample, PathBsdfError> {
    validate_material(material)?;
    if !random
        .into_iter()
        .all(|value| value.is_finite() && (0.0..1.0).contains(&value))
    {
        return Err(PathBsdfError::InvalidSample);
    }
    let n = Vec3::from_array(normal);
    let view = Vec3::from_array(view_direction);
    if !unit_vector(n) || !unit_vector(view) || n.dot(view) <= 0.0 {
        return Err(PathBsdfError::InvalidFrame);
    }

    let selection = random[0];
    let sample = [random[1], random[2]];
    let specular_probability = specular_probability(material);
    let direction = if selection < specular_probability {
        sample_ggx_reflection(n, view, sample, material)?
    } else {
        sample_cosine_hemisphere(n, sample)
    };
    let evaluation = evaluate_metallic_roughness_bsdf(
        n.to_array(),
        view.to_array(),
        direction.to_array(),
        material,
    )?;
    let cosine = n.dot(direction).max(0.0);
    let throughput = if cosine > 0.0 && evaluation.pdf > 0.0 {
        Vec3::from_array(evaluation.value) * (cosine / evaluation.pdf)
    } else {
        Vec3::ZERO
    };
    if !throughput.is_finite() {
        return Err(PathBsdfError::NonFiniteResult);
    }
    Ok(PathBsdfSample {
        direction: direction.to_array(),
        value: evaluation.value,
        pdf: evaluation.pdf,
        throughput: throughput.to_array(),
    })
}

fn validate_material(material: PathMaterial) -> Result<(), PathBsdfError> {
    if !material.base_color.into_iter().all(f32::is_finite)
        || material.base_color.into_iter().any(|v| v < 0.0)
        || !material.metallic.is_finite()
        || !(0.0..=1.0).contains(&material.metallic)
        || !material.roughness.is_finite()
        || !(0.0..=1.0).contains(&material.roughness)
    {
        return Err(PathBsdfError::InvalidMaterial);
    }
    Ok(())
}

fn unit_vector(value: Vec3) -> bool {
    value.is_finite() && (value.length_squared() - 1.0).abs() <= 1.0e-3
}

fn specular_probability(material: PathMaterial) -> f32 {
    (0.25 + 0.5 * material.metallic).clamp(0.05, 0.95)
}

fn ggx_distribution(n_dot_h: f32, alpha: f32) -> f32 {
    let alpha_squared = alpha * alpha;
    let denominator = n_dot_h * n_dot_h * (alpha_squared - 1.0) + 1.0;
    alpha_squared * INV_PI / (denominator * denominator).max(1.0e-12)
}

fn smith_ggx_g1(n_dot_direction: f32, alpha: f32) -> f32 {
    if n_dot_direction <= 0.0 {
        return 0.0;
    }
    let alpha_squared = alpha * alpha;
    let cosine_squared = n_dot_direction * n_dot_direction;
    (2.0 * n_dot_direction)
        / (n_dot_direction + (alpha_squared + (1.0 - alpha_squared) * cosine_squared).sqrt())
            .max(1.0e-7)
}

fn schlick_fresnel(f0: Vec3, cosine: f32) -> Vec3 {
    f0 + (Vec3::ONE - f0) * (1.0 - cosine.clamp(0.0, 1.0)).powi(5)
}

fn ggx_reflection_pdf(n: Vec3, view: Vec3, light: Vec3, material: PathMaterial) -> f32 {
    let half_sum = view + light;
    if half_sum.length_squared() <= 1.0e-20 {
        return 0.0;
    }
    let half_vector = half_sum.normalize();
    let n_dot_h = n.dot(half_vector).max(0.0);
    let v_dot_h = view.dot(half_vector).abs();
    if n_dot_h <= 0.0 || v_dot_h <= 1.0e-7 {
        return 0.0;
    }
    let alpha = material.roughness.max(MIN_ROUGHNESS).powi(2);
    ggx_distribution(n_dot_h, alpha) * n_dot_h / (4.0 * v_dot_h)
}

fn sample_cosine_hemisphere(normal: Vec3, sample: [f32; 2]) -> Vec3 {
    let radius = sample[0].sqrt();
    let angle = std::f32::consts::TAU * sample[1];
    let local = Vec3::new(
        radius * angle.cos(),
        radius * angle.sin(),
        (1.0 - sample[0]).sqrt(),
    );
    let (tangent, bitangent) = tangent_frame(normal);
    (tangent * local.x + bitangent * local.y + normal * local.z).normalize()
}

fn sample_ggx_reflection(
    normal: Vec3,
    view: Vec3,
    sample: [f32; 2],
    material: PathMaterial,
) -> Result<Vec3, PathBsdfError> {
    let alpha = material.roughness.max(MIN_ROUGHNESS).powi(2);
    let phi = std::f32::consts::TAU * sample[1];
    let alpha_squared = alpha * alpha;
    let cos_theta = ((1.0 - sample[0]) / (1.0 + (alpha_squared - 1.0) * sample[0])).sqrt();
    let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
    let local_half = Vec3::new(sin_theta * phi.cos(), sin_theta * phi.sin(), cos_theta);
    let (tangent, bitangent) = tangent_frame(normal);
    let half_vector =
        (tangent * local_half.x + bitangent * local_half.y + normal * local_half.z).normalize();
    let v_dot_h = view.dot(half_vector);
    // NDF samples with a non-positive view/half-vector dot product are valid
    // null events. Keep them instead of rejecting the entire path sample.
    let direction = (half_vector * (2.0 * v_dot_h) - view).normalize();
    if !unit_vector(direction) {
        return Err(PathBsdfError::NonFiniteResult);
    }
    Ok(direction)
}

fn tangent_frame(normal: Vec3) -> (Vec3, Vec3) {
    let tangent = if normal.x.abs() > normal.z.abs() {
        Vec3::new(-normal.y, normal.x, 0.0).normalize()
    } else {
        Vec3::new(0.0, -normal.z, normal.y).normalize()
    };
    (tangent, normal.cross(tangent))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn material(metallic: f32, roughness: f32) -> PathMaterial {
        PathMaterial {
            base_color: [0.8, 0.35, 0.12],
            metallic,
            roughness,
            emissive: [0.0; 3],
        }
    }

    #[test]
    fn diffuse_brdf_and_cosine_pdf_are_finite_and_positive() {
        let result = evaluate_metallic_roughness_bsdf(
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            material(0.0, 0.7),
        )
        .expect("valid diffuse evaluation");
        assert!(result.value.iter().all(|v| v.is_finite() && *v > 0.0));
        assert!(result.pdf.is_finite() && result.pdf > 0.0);
    }

    #[test]
    fn metallic_material_has_no_diffuse_component_at_normal_incidence() {
        let result = evaluate_metallic_roughness_bsdf(
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            [0.0, 0.0, 1.0],
            material(1.0, 0.3),
        )
        .expect("valid metallic evaluation");
        assert!(result.value.iter().all(|v| *v >= 0.0 && v.is_finite()));
        assert!(result.value[0] > result.value[1]);
    }

    #[test]
    fn sampled_weights_match_the_reported_full_mixture_pdf() {
        let mut sampler = PathSampler::new(1234, 9);
        let material = material(0.35, 0.42);
        for _ in 0..2048 {
            let sample = sample_metallic_roughness_bsdf(
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                material,
                &mut sampler,
            )
            .expect("valid BSDF sample");
            let direction = Vec3::from_array(sample.direction);
            assert!((direction.length() - 1.0).abs() < 2.0e-5);
            assert!(sample.pdf.is_finite() && sample.pdf >= 0.0);
            assert!(sample.throughput.iter().all(|v| v.is_finite() && *v >= 0.0));
            if direction.z > 0.0 {
                let evaluation = evaluate_metallic_roughness_bsdf(
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0],
                    sample.direction,
                    material,
                )
                .expect("sample evaluation");
                assert!((evaluation.pdf - sample.pdf).abs() < 1.0e-5);
                for channel in 0..3 {
                    let expected = evaluation.value[channel] * direction.z / evaluation.pdf;
                    assert!((expected - sample.throughput[channel]).abs() < 1.0e-5);
                }
            } else {
                assert_eq!(sample.throughput, [0.0; 3]);
                assert_eq!(sample.value, [0.0; 3]);
            }
        }
    }

    #[test]
    fn explicit_random_sample_matches_the_seeded_sampler_and_rejects_invalid_values() {
        let material = material(0.35, 0.42);
        let normal = [0.0, 0.0, 1.0];
        let view = [0.2, 0.0, 0.9797959];
        let mut sampler = PathSampler::new(0x1234, 9);
        let random = [sampler.next_f32(), sampler.next_f32(), sampler.next_f32()];
        let mut replay = PathSampler::new(0x1234, 9);
        let from_stream = sample_metallic_roughness_bsdf(normal, view, material, &mut replay)
            .expect("sample seeded stream");
        let from_values =
            sample_metallic_roughness_bsdf_with_sample(normal, view, material, random)
                .expect("sample explicit values");
        assert_eq!(from_stream, from_values);
        assert_eq!(
            sample_metallic_roughness_bsdf_with_sample(normal, view, material, [1.0, 0.0, 0.0]),
            Err(PathBsdfError::InvalidSample)
        );
    }

    #[test]
    fn grazing_ggx_null_samples_are_zero_weight_not_errors() {
        let mut sampler = PathSampler::new(0xfeed_beef, 3);
        let view = Vec3::new(0.995, 0.0, 0.1).normalize();
        let mut null_samples = 0;
        for _ in 0..4096 {
            let sample = sample_metallic_roughness_bsdf(
                [0.0, 0.0, 1.0],
                view.to_array(),
                material(0.8, 0.65),
                &mut sampler,
            )
            .expect("grazing-angle samples include valid null events");
            if Vec3::from_array(sample.direction).z <= 0.0 {
                null_samples += 1;
                assert_eq!(sample.throughput, [0.0; 3]);
            }
        }
        assert!(
            null_samples > 0,
            "test sequence should include below-hemisphere samples"
        );
    }

    #[test]
    fn rejects_invalid_frames_directions_and_materials() {
        assert_eq!(
            evaluate_metallic_roughness_bsdf(
                [0.0; 3],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                material(0.0, 0.5)
            ),
            Err(PathBsdfError::InvalidFrame)
        );
        assert_eq!(
            evaluate_metallic_roughness_bsdf(
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0; 3],
                material(0.0, 0.5)
            ),
            Err(PathBsdfError::InvalidDirection)
        );
        assert_eq!(
            evaluate_metallic_roughness_bsdf(
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                [0.0, 0.0, 1.0],
                material(1.2, 0.5)
            ),
            Err(PathBsdfError::InvalidMaterial)
        );
    }
}
