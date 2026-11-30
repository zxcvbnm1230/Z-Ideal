//! Deterministic CPU reference path transport over the renderer's CPU BVH.
use thiserror::Error;
use z_ideal_math::Vec3;
use z_ideal_renderer::{CpuBvh, Ray};

use crate::{
    PathBsdfError, PathEnvironmentError, PathEnvironmentMap, PathMaterial, PathSampler,
    PathSamplingError, evaluate_metallic_roughness_bsdf,
    sample_metallic_roughness_bsdf_with_sample, spawn_secondary_ray,
};

/// Hard upper bound for caller-configured scattering depth.
pub const MAX_PATH_BOUNCES: u32 = 64;

/// Controls path depth and optional Russian-roulette termination.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PathTraceConfig {
    max_bounces: u32,
    russian_roulette_start_bounce: Option<u32>,
}

impl PathTraceConfig {
    /// Creates a bounded configuration. `max_bounces` counts BSDF scattering
    /// events; the final surface reached after those events still contributes
    /// its emission, and a miss contributes the environment radiance.
    pub fn new(
        max_bounces: u32,
        russian_roulette_start_bounce: Option<u32>,
    ) -> Result<Self, PathIntegratorError> {
        if max_bounces > MAX_PATH_BOUNCES
            || russian_roulette_start_bounce.is_some_and(|start| start == 0 || start > max_bounces)
        {
            return Err(PathIntegratorError::InvalidConfiguration);
        }
        Ok(Self {
            max_bounces,
            russian_roulette_start_bounce,
        })
    }

    /// Maximum number of BSDF scattering events.
    #[must_use]
    pub const fn max_bounces(self) -> u32 {
        self.max_bounces
    }

    /// First scattering event at which Russian roulette is applied, if enabled.
    #[must_use]
    pub const fn russian_roulette_start_bounce(self) -> Option<u32> {
        self.russian_roulette_start_bounce
    }
}

/// Outcome and diagnostic counters for one path sample.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathTraceResult {
    /// Accumulated linear RGB radiance for this path sample.
    pub radiance: [f32; 3],
    /// Number of surface intersections processed, including the terminal surface.
    pub surface_bounces: u32,
    /// Whether Russian roulette terminated this path.
    pub terminated_by_russian_roulette: bool,
    /// Whether the path escaped to the configured environment.
    pub reached_environment: bool,
}

/// Errors returned by the CPU reference path integrator.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum PathIntegratorError {
    /// The path depth or roulette start is outside the supported range.
    #[error("path-tracing configuration is invalid")]
    InvalidConfiguration,
    /// Environment radiance must be finite and non-negative.
    #[error("environment radiance must be finite and non-negative")]
    InvalidEnvironment,
    /// Exactly one material record per original BVH triangle is required.
    #[error("path material count must match the BVH triangle count")]
    MaterialCountMismatch,
    /// A material contains invalid radiometric or scalar values.
    #[error("path material contains invalid values")]
    InvalidMaterial,
    /// A BVH hit references invalid or degenerate triangle geometry.
    #[error("path hit references invalid triangle geometry")]
    InvalidGeometry,
    /// BSDF evaluation or sampling failed.
    #[error(transparent)]
    Bsdf(#[from] PathBsdfError),
    /// Secondary ray construction failed.
    #[error(transparent)]
    Sampling(#[from] PathSamplingError),
    /// Environment-map sampling or evaluation failed.
    #[error(transparent)]
    EnvironmentMap(#[from] PathEnvironmentError),
    /// Accumulated radiance or path throughput became non-finite.
    #[error("path transport produced non-finite radiance or throughput")]
    NonFiniteTransport,
}

/// Traces one deterministic CPU path sample through a constant environment.
///
/// Materials are indexed by original triangle ID, matching `CpuBvh::triangles()`.
/// Triangles are treated as two-sided: the geometric normal is oriented toward
/// the incoming view direction at each hit. Emissive radiance is accumulated at
/// every hit; a miss accumulates the constant environment. Each continuation is
/// sampled from the CPU diffuse/GGX mixture and weighted by its full mixture PDF.
///
/// One emissive triangle is sampled uniformly per visited surface (uniform over
/// emissive triangle count, then uniform over its area). The direct-light sample
/// and BSDF-hit emission use balance-heuristic MIS. Emissive triangles are treated
/// as two-sided. The environment sampler is uniform over the sphere (not a
/// luminance-weighted HDR importance sampler). Textured/interpolated shading
/// normals and GPU execution are not part of this CPU reference yet.
pub fn trace_path(
    primary_ray: Ray,
    bvh: &CpuBvh,
    materials: &[PathMaterial],
    environment_radiance: [f32; 3],
    config: PathTraceConfig,
    sampler: &mut PathSampler,
) -> Result<PathTraceResult, PathIntegratorError> {
    if !environment_radiance.into_iter().all(f32::is_finite)
        || environment_radiance.into_iter().any(|value| value < 0.0)
    {
        return Err(PathIntegratorError::InvalidEnvironment);
    }
    trace_path_with_environment(
        primary_ray,
        bvh,
        materials,
        PathEnvironment::Constant(environment_radiance),
        config,
        sampler,
    )
}

/// Traces one CPU path sample using a luminance-weighted lat-long environment map.
pub fn trace_path_with_environment_map(
    primary_ray: Ray,
    bvh: &CpuBvh,
    materials: &[PathMaterial],
    environment: &PathEnvironmentMap,
    config: PathTraceConfig,
    sampler: &mut PathSampler,
) -> Result<PathTraceResult, PathIntegratorError> {
    trace_path_with_environment(
        primary_ray,
        bvh,
        materials,
        PathEnvironment::Map(environment),
        config,
        sampler,
    )
}

#[derive(Clone, Copy)]
enum PathEnvironment<'a> {
    Constant([f32; 3]),
    Map(&'a PathEnvironmentMap),
}

impl PathEnvironment<'_> {
    fn evaluate(self, direction: [f32; 3]) -> Result<[f32; 3], PathIntegratorError> {
        match self {
            Self::Constant(radiance) => Ok(radiance),
            Self::Map(map) => Ok(map.evaluate(direction)?),
        }
    }

    fn pdf(self, direction: [f32; 3]) -> Result<f32, PathIntegratorError> {
        match self {
            Self::Constant(_) => Ok(1.0 / (4.0 * std::f32::consts::PI)),
            Self::Map(map) => Ok(map.pdf(direction)?),
        }
    }

    fn sample(self, random: [f32; 3]) -> Result<([f32; 3], [f32; 3], f32), PathIntegratorError> {
        match self {
            Self::Constant(radiance) => {
                let direction = sample_uniform_sphere([random[0], random[1]]).to_array();
                Ok((direction, radiance, 1.0 / (4.0 * std::f32::consts::PI)))
            }
            Self::Map(map) => {
                let sample = map.sample(random)?;
                Ok((sample.direction, sample.radiance, sample.pdf))
            }
        }
    }
}

fn trace_path_with_environment(
    primary_ray: Ray,
    bvh: &CpuBvh,
    materials: &[PathMaterial],
    environment: PathEnvironment<'_>,
    config: PathTraceConfig,
    sampler: &mut PathSampler,
) -> Result<PathTraceResult, PathIntegratorError> {
    if materials.len() != bvh.triangles().len() {
        return Err(PathIntegratorError::MaterialCountMismatch);
    }
    for material in materials {
        validate_material(*material)?;
    }

    let mut ray = primary_ray;
    let mut throughput = Vec3::ONE;
    let mut radiance = Vec3::ZERO;
    let mut surface_bounces = 0;
    let mut terminated_by_russian_roulette = false;
    let mut reached_environment = false;
    let emitter_count = count_emitters(bvh, materials)?;
    let mut previous_surface_position = None;
    let mut previous_bsdf_pdf = 0.0_f32;

    for scattering_index in 0..=config.max_bounces {
        let Some(hit) = bvh.trace(ray) else {
            let environment_radiance = environment.evaluate(ray.direction())?;
            let environment_weight = if previous_surface_position.is_some() {
                balance_heuristic(previous_bsdf_pdf, environment.pdf(ray.direction())?)
            } else {
                1.0
            };
            radiance += throughput * Vec3::from_array(environment_radiance) * environment_weight;
            reached_environment = true;
            break;
        };
        surface_bounces += 1;
        let triangle = *bvh
            .triangles()
            .get(hit.primitive_index as usize)
            .ok_or(PathIntegratorError::InvalidGeometry)?;
        let material = *materials
            .get(hit.primitive_index as usize)
            .ok_or(PathIntegratorError::MaterialCountMismatch)?;
        let a = Vec3::from_array(triangle.a);
        let b = Vec3::from_array(triangle.b);
        let c = Vec3::from_array(triangle.c);
        let geometric_cross = (b - a).cross(c - a);
        if !a.is_finite()
            || !b.is_finite()
            || !c.is_finite()
            || !geometric_cross.is_finite()
            || geometric_cross.length_squared() <= 1.0e-20
        {
            return Err(PathIntegratorError::InvalidGeometry);
        }
        let mut normal = geometric_cross.normalize();
        let view = -Vec3::from_array(ray.direction());
        if normal.dot(view) < 0.0 {
            normal = -normal;
        }
        let surface_position =
            Vec3::from_array(ray.origin()) + Vec3::from_array(ray.direction()) * hit.distance;
        let emission_weight = if let Some(previous_position) = previous_surface_position {
            let light_pdf = emitter_solid_angle_pdf(
                previous_position,
                surface_position,
                normal,
                triangle_area(triangle),
                emitter_count,
            );
            balance_heuristic(previous_bsdf_pdf, light_pdf)
        } else {
            1.0
        };
        radiance += throughput * Vec3::from_array(material.emissive) * emission_weight;

        // Reserve every stage's random inputs together so optional lighting,
        // terminal depth, and roulette do not perturb later-bounce sequences.
        let bounce_samples = sampler.next_bounce_samples();
        let environment_direct = sample_environment_direct(
            ray,
            hit,
            triangle,
            normal,
            view,
            material,
            bvh,
            environment,
            scattering_index < config.max_bounces,
            bounce_samples.environment,
        )?;
        radiance += throughput * Vec3::from_array(environment_direct);

        if emitter_count > 0 {
            let direct = sample_emissive_direct(
                ray,
                hit,
                triangle,
                normal,
                view,
                material,
                surface_position,
                bvh,
                materials,
                emitter_count,
                scattering_index < config.max_bounces,
                bounce_samples.emissive,
            )?;
            radiance += throughput * Vec3::from_array(direct);
        }

        if scattering_index == config.max_bounces {
            break;
        }

        let sample = sample_metallic_roughness_bsdf_with_sample(
            normal.to_array(),
            view.to_array(),
            material,
            bounce_samples.bsdf,
        )?;
        if sample.pdf <= 0.0 || sample.throughput == [0.0; 3] {
            break;
        }
        previous_surface_position = Some(surface_position);
        previous_bsdf_pdf = sample.pdf;
        throughput *= Vec3::from_array(sample.throughput);
        if !throughput.is_finite() {
            return Err(PathIntegratorError::NonFiniteTransport);
        }

        let scattering_bounce = scattering_index + 1;
        if config
            .russian_roulette_start_bounce
            .is_some_and(|start| scattering_bounce >= start)
        {
            let survival_probability = throughput.max_element().clamp(0.05, 0.95);
            if bounce_samples.roulette >= survival_probability {
                terminated_by_russian_roulette = true;
                break;
            }
            throughput /= survival_probability;
            if !throughput.is_finite() {
                return Err(PathIntegratorError::NonFiniteTransport);
            }
        }

        ray = spawn_secondary_ray(ray, hit, triangle, sample.direction, f32::MAX)?;
    }

    if !radiance.is_finite() {
        return Err(PathIntegratorError::NonFiniteTransport);
    }
    Ok(PathTraceResult {
        radiance: radiance.to_array(),
        surface_bounces,
        terminated_by_russian_roulette,
        reached_environment,
    })
}

fn sample_uniform_sphere(sample: [f32; 2]) -> Vec3 {
    let z = 1.0 - 2.0 * sample[0];
    let radius = (1.0 - z * z).max(0.0).sqrt();
    let phi = std::f32::consts::TAU * sample[1];
    Vec3::new(radius * phi.cos(), radius * phi.sin(), z)
}

#[allow(clippy::too_many_arguments)]
fn sample_environment_direct(
    parent_ray: Ray,
    hit: z_ideal_renderer::RayHit,
    surface_triangle: z_ideal_renderer::Triangle,
    normal: Vec3,
    view: Vec3,
    surface_material: PathMaterial,
    bvh: &CpuBvh,
    environment: PathEnvironment<'_>,
    bsdf_sampling_available: bool,
    random: [f32; 3],
) -> Result<[f32; 3], PathIntegratorError> {
    let (direction_array, environment_radiance, light_pdf) = environment.sample(random)?;
    if environment_radiance == [0.0; 3] {
        return Ok([0.0; 3]);
    }
    let direction = Vec3::from_array(direction_array);
    let cosine = normal.dot(direction).max(0.0);
    if cosine <= 0.0 {
        return Ok([0.0; 3]);
    }
    let shadow_ray = spawn_secondary_ray(
        parent_ray,
        hit,
        surface_triangle,
        direction.to_array(),
        f32::MAX,
    )?;
    if bvh.trace(shadow_ray).is_some() {
        return Ok([0.0; 3]);
    }
    let evaluation = evaluate_metallic_roughness_bsdf(
        normal.to_array(),
        view.to_array(),
        direction.to_array(),
        surface_material,
    )?;
    let mis_weight = if bsdf_sampling_available {
        balance_heuristic(light_pdf, evaluation.pdf)
    } else {
        1.0
    };
    let contribution = Vec3::from_array(evaluation.value)
        * Vec3::from_array(environment_radiance)
        * (cosine * mis_weight / light_pdf);
    if !contribution.is_finite() {
        return Err(PathIntegratorError::NonFiniteTransport);
    }
    Ok(contribution.to_array())
}

fn triangle_area(triangle: z_ideal_renderer::Triangle) -> f32 {
    let a = Vec3::from_array(triangle.a);
    let b = Vec3::from_array(triangle.b);
    let c = Vec3::from_array(triangle.c);
    0.5 * (b - a).cross(c - a).length()
}

fn count_emitters(bvh: &CpuBvh, materials: &[PathMaterial]) -> Result<usize, PathIntegratorError> {
    let mut count = 0;
    for (triangle, material) in bvh.triangles().iter().zip(materials) {
        if material.emissive.iter().any(|value| *value > 0.0) {
            let area = triangle_area(*triangle);
            if !area.is_finite() || area <= 1.0e-12 {
                return Err(PathIntegratorError::InvalidGeometry);
            }
            count += 1;
        }
    }
    Ok(count)
}

#[allow(clippy::too_many_arguments)]
fn sample_emissive_direct(
    parent_ray: Ray,
    hit: z_ideal_renderer::RayHit,
    surface_triangle: z_ideal_renderer::Triangle,
    normal: Vec3,
    view: Vec3,
    surface_material: PathMaterial,
    surface_position: Vec3,
    bvh: &CpuBvh,
    materials: &[PathMaterial],
    emitter_count: usize,
    bsdf_sampling_available: bool,
    random: [f32; 3],
) -> Result<[f32; 3], PathIntegratorError> {
    if emitter_count == 0 {
        return Ok([0.0; 3]);
    }
    let selected = (random[0] * emitter_count as f32) as usize;
    let mut ordinal = 0;
    let mut emitter_id = None;
    for (index, material) in materials.iter().enumerate() {
        if material.emissive.iter().any(|value| *value > 0.0) {
            if ordinal == selected {
                emitter_id = Some(index);
                break;
            }
            ordinal += 1;
        }
    }
    let emitter_id = emitter_id.ok_or(PathIntegratorError::InvalidGeometry)?;
    let emitter = bvh.triangles()[emitter_id];
    let emitter_material = materials[emitter_id];
    let area = triangle_area(emitter);
    if !area.is_finite() || area <= 1.0e-12 {
        return Err(PathIntegratorError::InvalidGeometry);
    }
    let sample = [random[1], random[2]];
    let root = sample[0].sqrt();
    let bary_a = 1.0 - root;
    let bary_b = root * (1.0 - sample[1]);
    let bary_c = root * sample[1];
    let emitter_point = Vec3::from_array(emitter.a) * bary_a
        + Vec3::from_array(emitter.b) * bary_b
        + Vec3::from_array(emitter.c) * bary_c;
    let to_light = emitter_point - surface_position;
    let distance_squared = to_light.length_squared();
    if !distance_squared.is_finite() || distance_squared <= 1.0e-12 {
        return Ok([0.0; 3]);
    }
    let distance = distance_squared.sqrt();
    let direction = to_light / distance;
    let surface_cosine = normal.dot(direction).max(0.0);
    let emitter_normal = (Vec3::from_array(emitter.b) - Vec3::from_array(emitter.a))
        .cross(Vec3::from_array(emitter.c) - Vec3::from_array(emitter.a))
        .normalize();
    let emitter_cosine = emitter_normal.dot(-direction).abs();
    if surface_cosine <= 0.0 || emitter_cosine <= 1.0e-7 {
        return Ok([0.0; 3]);
    }

    let shadow_ray = match spawn_secondary_ray(
        parent_ray,
        hit,
        surface_triangle,
        direction.to_array(),
        distance,
    ) {
        Ok(ray) => ray,
        Err(PathSamplingError::InvalidRay) => return Ok([0.0; 3]),
        Err(error) => return Err(error.into()),
    };
    if bvh
        .trace(shadow_ray)
        .is_some_and(|shadow_hit| shadow_hit.primitive_index != emitter_id as u32)
    {
        return Ok([0.0; 3]);
    }

    let evaluation = evaluate_metallic_roughness_bsdf(
        normal.to_array(),
        view.to_array(),
        direction.to_array(),
        surface_material,
    )?;
    let light_pdf = distance_squared / (emitter_cosine * area * emitter_count as f32);
    if !light_pdf.is_finite() || light_pdf <= 0.0 {
        return Err(PathIntegratorError::NonFiniteTransport);
    }
    let mis_weight = if bsdf_sampling_available {
        balance_heuristic(light_pdf, evaluation.pdf)
    } else {
        1.0
    };
    let scale = surface_cosine * mis_weight / light_pdf;
    let contribution =
        Vec3::from_array(evaluation.value) * Vec3::from_array(emitter_material.emissive) * scale;
    if !contribution.is_finite() {
        return Err(PathIntegratorError::NonFiniteTransport);
    }
    Ok(contribution.to_array())
}

fn emitter_solid_angle_pdf(
    previous_position: Vec3,
    emitter_position: Vec3,
    emitter_normal: Vec3,
    emitter_area: f32,
    emitter_count: usize,
) -> f32 {
    if emitter_count == 0 || !emitter_area.is_finite() || emitter_area <= 0.0 {
        return 0.0;
    }
    let offset = emitter_position - previous_position;
    let distance_squared = offset.length_squared();
    if !distance_squared.is_finite() || distance_squared <= 1.0e-12 {
        return 0.0;
    }
    let direction = offset / distance_squared.sqrt();
    let cosine = emitter_normal.dot(-direction).abs();
    if cosine <= 1.0e-7 {
        return 0.0;
    }
    distance_squared / (cosine * emitter_area * emitter_count as f32)
}

fn balance_heuristic(first_pdf: f32, second_pdf: f32) -> f32 {
    let sum = first_pdf + second_pdf;
    if !sum.is_finite() || sum <= 0.0 {
        0.0
    } else {
        first_pdf / sum
    }
}

fn validate_material(material: PathMaterial) -> Result<(), PathIntegratorError> {
    if !material.base_color.into_iter().all(f32::is_finite)
        || material.base_color.into_iter().any(|value| value < 0.0)
        || !material.emissive.into_iter().all(f32::is_finite)
        || material.emissive.into_iter().any(|value| value < 0.0)
        || !material.metallic.is_finite()
        || !(0.0..=1.0).contains(&material.metallic)
        || !material.roughness.is_finite()
        || !(0.0..=1.0).contains(&material.roughness)
    {
        return Err(PathIntegratorError::InvalidMaterial);
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use z_ideal_renderer::{CpuBvh, Triangle};

    fn floor_bvh() -> CpuBvh {
        CpuBvh::build(&[Triangle {
            a: [-10.0, -10.0, 0.0],
            b: [10.0, -10.0, 0.0],
            c: [0.0, 10.0, 0.0],
        }])
        .expect("valid floor BVH")
    }

    fn diffuse_material(emissive: [f32; 3]) -> PathMaterial {
        PathMaterial {
            base_color: [0.7, 0.6, 0.5],
            metallic: 0.0,
            roughness: 0.7,
            emissive,
        }
    }

    fn render_test_image_mean(
        bvh: &CpuBvh,
        material: PathMaterial,
        environment: PathEnvironment<'_>,
        width: u32,
        height: u32,
        samples_per_pixel: u32,
    ) -> [f64; 3] {
        let config = PathTraceConfig::new(1, None).expect("one-scattering config");
        let mut image_sum = [0.0_f64; 3];
        for y in 0..height {
            for x in 0..width {
                let pixel_index = u64::from(y) * u64::from(width) + u64::from(x);
                let origin = [
                    (x as f32 - width as f32 * 0.5) * 0.5,
                    (y as f32 - height as f32 * 0.5) * 0.5,
                    1.0,
                ];
                let ray =
                    Ray::new(origin, [0.0, 0.0, -1.0], 0.0, 10.0).expect("valid image primary ray");
                for sample_index in 0..samples_per_pixel {
                    let seed = pixel_index
                        .wrapping_mul(0x9e37_79b9_7f4a_7c15)
                        .wrapping_add(u64::from(sample_index));
                    let mut sampler = PathSampler::new(seed, pixel_index.wrapping_add(1));
                    let result = trace_path_with_environment(
                        ray,
                        bvh,
                        &[material],
                        environment,
                        config,
                        &mut sampler,
                    )
                    .expect("finite image path sample");
                    for (channel, value) in image_sum.iter_mut().zip(result.radiance) {
                        *channel += f64::from(value);
                    }
                }
            }
        }
        let sample_count = f64::from(width) * f64::from(height) * f64::from(samples_per_pixel);
        image_sum.map(|value| value / sample_count)
    }

    fn integrate_bsdf_hemisphere(material: PathMaterial) -> [f64; 3] {
        const Z_SAMPLES: u32 = 128;
        const PHI_SAMPLES: u32 = 256;
        let solid_angle_per_sample =
            f64::from(std::f32::consts::TAU) / f64::from(Z_SAMPLES * PHI_SAMPLES);
        let mut integral = [0.0_f64; 3];
        for z_index in 0..Z_SAMPLES {
            let z = (z_index as f32 + 0.5) / Z_SAMPLES as f32;
            let radius = (1.0 - z * z).sqrt();
            for phi_index in 0..PHI_SAMPLES {
                let phi = std::f32::consts::TAU * (phi_index as f32 + 0.5) / PHI_SAMPLES as f32;
                let direction = [radius * phi.cos(), radius * phi.sin(), z];
                let evaluation = evaluate_metallic_roughness_bsdf(
                    [0.0, 0.0, 1.0],
                    [0.0, 0.0, 1.0],
                    direction,
                    material,
                )
                .expect("valid quadrature BSDF sample");
                for (channel, value) in integral.iter_mut().zip(evaluation.value) {
                    *channel += f64::from(value) * f64::from(z) * solid_angle_per_sample;
                }
            }
        }
        integral
    }

    #[test]
    fn constant_and_hdr_environments_converge_over_a_deterministic_image() {
        const WIDTH: u32 = 16;
        const HEIGHT: u32 = 16;
        const SAMPLES_PER_PIXEL: u32 = 128;
        let bvh = CpuBvh::build(&[Triangle {
            a: [-100.0, -100.0, 0.0],
            b: [100.0, -100.0, 0.0],
            c: [0.0, 100.0, 0.0],
        }])
        .expect("large image plane");
        let material = PathMaterial {
            base_color: [0.65, 0.4, 0.2],
            metallic: 0.0,
            roughness: 0.65,
            emissive: [0.0; 3],
        };
        let environment_radiance = [1.0, 0.7, 0.35];
        let reference_brdf = integrate_bsdf_hemisphere(material);
        let expected = [
            reference_brdf[0] * f64::from(environment_radiance[0]),
            reference_brdf[1] * f64::from(environment_radiance[1]),
            reference_brdf[2] * f64::from(environment_radiance[2]),
        ];
        let constant_mean = render_test_image_mean(
            &bvh,
            material,
            PathEnvironment::Constant(environment_radiance),
            WIDTH,
            HEIGHT,
            SAMPLES_PER_PIXEL,
        );

        let pixels = vec![environment_radiance; 32 * 16];
        let environment_map =
            PathEnvironmentMap::new(32, 16, pixels).expect("uniform HDR environment map");
        let hdr_mean = render_test_image_mean(
            &bvh,
            material,
            PathEnvironment::Map(&environment_map),
            WIDTH,
            HEIGHT,
            SAMPLES_PER_PIXEL,
        );

        for channel in 0..3 {
            let tolerance = (expected[channel] * 0.035).max(0.002);
            assert!(
                (constant_mean[channel] - expected[channel]).abs() <= tolerance,
                "constant environment channel {channel}: measured {}, reference {}, tolerance {}",
                constant_mean[channel],
                expected[channel],
                tolerance
            );
            assert!(
                (hdr_mean[channel] - expected[channel]).abs() <= tolerance,
                "HDR environment channel {channel}: measured {}, reference {}, tolerance {}",
                hdr_mean[channel],
                expected[channel],
                tolerance
            );
            assert!(
                (constant_mean[channel] - hdr_mean[channel]).abs() <= tolerance,
                "constant/HDR mismatch in channel {channel}: {} vs {}",
                constant_mean[channel],
                hdr_mean[channel]
            );
        }
    }

    #[test]
    fn miss_returns_constant_environment_radiance() {
        let bvh = CpuBvh::build(&[]).expect("empty BVH");
        let ray = Ray::new([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 0.0, 10.0).expect("ray");
        let config = PathTraceConfig::new(2, None).expect("valid config");
        let mut sampler = PathSampler::new(1, 2);
        let result = trace_path(ray, &bvh, &[], [0.2, 0.4, 0.8], config, &mut sampler)
            .expect("environment path");
        assert_eq!(result.radiance, [0.2, 0.4, 0.8]);
        assert_eq!(result.surface_bounces, 0);
        assert!(result.reached_environment);
        assert!(!result.terminated_by_russian_roulette);
    }

    #[test]
    fn zero_scattering_depth_accumulates_surface_emission_only() {
        let bvh = floor_bvh();
        let ray = Ray::new([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 0.0, 10.0).expect("ray");
        let config = PathTraceConfig::new(0, None).expect("zero-scatter config");
        let mut sampler = PathSampler::new(3, 4);
        let result = trace_path(
            ray,
            &bvh,
            &[diffuse_material([2.0, 1.0, 0.5])],
            [10.0; 3],
            config,
            &mut sampler,
        )
        .expect("emissive hit");
        assert_eq!(result.radiance, [2.0, 1.0, 0.5]);
        assert_eq!(result.surface_bounces, 1);
        assert!(!result.reached_environment);
    }

    #[test]
    fn one_scattering_event_reaches_environment_with_finite_weight() {
        let bvh = floor_bvh();
        let ray = Ray::new([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 0.0, 10.0).expect("ray");
        let config = PathTraceConfig::new(1, None).expect("one-bounce config");
        let mut sampler = PathSampler::new(55, 8);
        let result = trace_path(
            ray,
            &bvh,
            &[diffuse_material([0.0; 3])],
            [1.0, 0.5, 0.25],
            config,
            &mut sampler,
        )
        .expect("sampled environment path");
        assert_eq!(result.surface_bounces, 1);
        assert!(result.reached_environment);
        assert!(
            result
                .radiance
                .iter()
                .all(|value| value.is_finite() && *value >= 0.0)
        );
    }

    #[test]
    fn next_event_estimation_connects_surface_to_emissive_triangle() {
        let triangles = [
            Triangle {
                a: [-10.0, -10.0, 0.0],
                b: [10.0, -10.0, 0.0],
                c: [0.0, 10.0, 0.0],
            },
            Triangle {
                a: [-1.0, -1.0, 2.0],
                b: [0.0, 1.0, 2.0],
                c: [1.0, -1.0, 2.0],
            },
        ];
        let bvh = CpuBvh::build(&triangles).expect("floor and emitter BVH");
        let ray = Ray::new([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 0.0, 10.0).expect("ray");
        let materials = [
            diffuse_material([0.0; 3]),
            PathMaterial {
                base_color: [0.0; 3],
                metallic: 0.0,
                roughness: 0.5,
                emissive: [4.0, 2.0, 1.0],
            },
        ];
        let config = PathTraceConfig::new(0, None).expect("zero-scatter config");
        let mut sampler = PathSampler::new(0x1234, 7);
        let result = trace_path(ray, &bvh, &materials, [0.0; 3], config, &mut sampler)
            .expect("direct emitter connection");
        assert_eq!(result.surface_bounces, 1);
        assert!(result.radiance[0] > 0.0);
        assert!(result.radiance[1] > 0.0);
        assert!(result.radiance[2] > 0.0);
        assert!(result.radiance.iter().all(|value| value.is_finite()));
    }

    #[test]
    fn next_event_estimation_respects_bvh_occlusion() {
        let emitter = Triangle {
            a: [-1.0, -1.0, 2.0],
            b: [0.0, 1.0, 2.0],
            c: [1.0, -1.0, 2.0],
        };
        let blocker = Triangle {
            a: [-1.0, -1.0, 1.0],
            b: [0.0, 1.0, 1.0],
            c: [1.0, -1.0, 1.0],
        };
        let floor = Triangle {
            a: [-10.0, -10.0, 0.0],
            b: [10.0, -10.0, 0.0],
            c: [0.0, 10.0, 0.0],
        };
        let bvh = CpuBvh::build(&[floor, blocker, emitter]).expect("occluded emitter BVH");
        let ray = Ray::new([0.0, 0.0, 0.5], [0.0, 0.0, -1.0], 0.0, 10.0).expect("ray");
        let materials = [
            diffuse_material([0.0; 3]),
            diffuse_material([0.0; 3]),
            PathMaterial {
                base_color: [0.0; 3],
                metallic: 0.0,
                roughness: 0.5,
                emissive: [4.0; 3],
            },
        ];
        let config = PathTraceConfig::new(0, None).expect("zero-scatter config");
        let mut sampler = PathSampler::new(0x1234, 7);
        let result = trace_path(ray, &bvh, &materials, [0.0; 3], config, &mut sampler)
            .expect("occluded direct sample");
        assert_eq!(result.surface_bounces, 1);
        assert_eq!(result.radiance, [0.0; 3]);
    }

    #[test]
    fn next_event_estimation_samples_constant_environment() {
        let bvh = floor_bvh();
        let ray = Ray::new([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 0.0, 10.0).expect("ray");
        let config = PathTraceConfig::new(0, None).expect("zero-scatter config");
        let material = [diffuse_material([0.0; 3])];
        let mut found_contribution = false;
        for seed in 0..32 {
            let mut sampler = PathSampler::new(seed, 19);
            let result = trace_path(ray, &bvh, &material, [1.0, 0.5, 0.25], config, &mut sampler)
                .expect("environment direct sample");
            assert!(result.radiance.iter().all(|value| value.is_finite()));
            if result.radiance[0] > 0.0 {
                found_contribution = true;
                assert!(result.radiance[1] > 0.0);
                assert!(result.radiance[2] > 0.0);
            }
        }
        assert!(
            found_contribution,
            "the deterministic seed set should sample the visible hemisphere"
        );
    }

    #[test]
    fn hdr_environment_path_uses_importance_sampled_radiance() {
        let bvh = floor_bvh();
        let ray = Ray::new([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 0.0, 10.0).expect("ray");
        let config = PathTraceConfig::new(0, None).expect("zero-scatter config");
        let materials = [diffuse_material([0.0; 3])];
        let mut pixels = vec![[0.0; 3]; 8 * 4];
        pixels[13] = [12.0, 8.0, 4.0];
        let environment = PathEnvironmentMap::new(8, 4, pixels).expect("HDR environment");
        let mut found = false;
        for seed in 0..64 {
            let mut sampler = PathSampler::new(seed, 37);
            let result = trace_path_with_environment_map(
                ray,
                &bvh,
                &materials,
                &environment,
                config,
                &mut sampler,
            )
            .expect("HDR environment trace");
            assert!(result.radiance.iter().all(|value| value.is_finite()));
            if result.radiance[0] > 0.0 {
                found = true;
                assert!(result.radiance[1] > 0.0);
                assert!(result.radiance[2] > 0.0);
            }
        }
        assert!(found, "seed set should select the bright environment texel");
    }

    #[test]
    fn next_event_environment_sample_respects_occlusion() {
        let floor = Triangle {
            a: [-10.0, -10.0, 0.0],
            b: [10.0, -10.0, 0.0],
            c: [0.0, 10.0, 0.0],
        };
        let ceiling = Triangle {
            a: [-10.0, -10.0, 1.0],
            b: [0.0, 10.0, 1.0],
            c: [10.0, -10.0, 1.0],
        };
        let bvh = CpuBvh::build(&[floor, ceiling]).expect("enclosed BVH");
        let ray = Ray::new([0.0, 0.0, 0.5], [0.0, 0.0, -1.0], 0.0, 10.0).expect("ray");
        let materials = [diffuse_material([0.0; 3]), diffuse_material([0.0; 3])];
        let config = PathTraceConfig::new(0, None).expect("zero-scatter config");
        let mut sampler = PathSampler::new(0xface, 19);
        let result = trace_path(ray, &bvh, &materials, [1.0; 3], config, &mut sampler)
            .expect("occluded environment samples");
        assert_eq!(result.radiance, [0.0; 3]);
    }

    #[test]
    fn roulette_is_reproducible_for_identical_sampler_streams() {
        let bvh = floor_bvh();
        let ray = Ray::new([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 0.0, 10.0).expect("ray");
        let config = PathTraceConfig::new(1, Some(1)).expect("roulette config");
        let material = [diffuse_material([0.0; 3])];
        let mut first_sampler = PathSampler::new(987, 5);
        let mut second_sampler = PathSampler::new(987, 5);
        let first = trace_path(ray, &bvh, &material, [1.0; 3], config, &mut first_sampler)
            .expect("first path");
        let second = trace_path(ray, &bvh, &material, [1.0; 3], config, &mut second_sampler)
            .expect("second path");
        assert_eq!(first, second);
    }

    #[test]
    fn rejects_invalid_config_material_count_and_environment() {
        assert_eq!(
            PathTraceConfig::new(MAX_PATH_BOUNCES + 1, None),
            Err(PathIntegratorError::InvalidConfiguration)
        );
        assert_eq!(
            PathTraceConfig::new(2, Some(0)),
            Err(PathIntegratorError::InvalidConfiguration)
        );
        let bvh = floor_bvh();
        let ray = Ray::new([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 0.0, 10.0).expect("ray");
        let config = PathTraceConfig::new(1, None).expect("config");
        let mut sampler = PathSampler::new(1, 1);
        assert_eq!(
            trace_path(ray, &bvh, &[], [0.0; 3], config, &mut sampler),
            Err(PathIntegratorError::MaterialCountMismatch)
        );
        assert_eq!(
            trace_path(
                ray,
                &bvh,
                &[diffuse_material([0.0; 3])],
                [f32::NAN, 0.0, 0.0],
                config,
                &mut sampler
            ),
            Err(PathIntegratorError::InvalidEnvironment)
        );
    }
}
