//! CPU reference for first-hit metallic-roughness surface evaluation.
use thiserror::Error;
use z_ideal_math::Vec3;
use z_ideal_renderer::{CpuBvh, Ray, RayHit, Triangle};

/// Linear-space metallic-roughness material used by the path-tracing reference integrator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathMaterial {
    /// Linear base color.
    pub base_color: [f32; 3],
    /// Metallic factor in the inclusive range 0..=1.
    pub metallic: f32,
    /// Perceptual roughness in the inclusive range 0..=1.
    pub roughness: f32,
    /// Linear emissive radiance.
    pub emissive: [f32; 3],
}

/// Directional light for the reference first-bounce evaluator.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PathDirectionalLight {
    /// Unit direction from the surface toward the light.
    pub direction_to_light: [f32; 3],
    /// Linear incident radiance.
    pub radiance: [f32; 3],
}

/// Errors returned by first-bounce surface evaluation.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum FirstBounceError {
    /// Material or lighting values must be finite and physically bounded.
    #[error("first-bounce material and light parameters must be finite and in range")]
    InvalidParameters,
    /// Hit data must describe a finite positive-distance intersection.
    #[error("first-bounce hit data is invalid")]
    InvalidHit,
    /// Triangle geometry must have a finite non-degenerate geometric normal.
    #[error("first-bounce triangle is degenerate or non-finite")]
    InvalidTriangle,
}

/// Evaluates emissive, ambient diffuse, and one directional GGX direct-light term.
///
/// All colors are linear radiometric values. The triangle supplies a flat geometric
/// normal; interpolated vertex normals, textures, multiple lights, visibility, and
/// secondary-bounce transport are deliberately outside this reference contract.
pub fn evaluate_first_bounce(
    ray: Ray,
    hit: RayHit,
    triangle: Triangle,
    material: PathMaterial,
    light: PathDirectionalLight,
    ambient_radiance: [f32; 3],
) -> Result<[f32; 3], FirstBounceError> {
    if !finite3(material.base_color)
        || !finite3(material.emissive)
        || !finite3(light.direction_to_light)
        || !finite3(light.radiance)
        || !finite3(ambient_radiance)
        || material.base_color.iter().any(|v| *v < 0.0)
        || material.emissive.iter().any(|v| *v < 0.0)
        || light.radiance.iter().any(|v| *v < 0.0)
        || ambient_radiance.iter().any(|v| *v < 0.0)
        || !material.metallic.is_finite()
        || !(0.0..=1.0).contains(&material.metallic)
        || !material.roughness.is_finite()
        || !(0.0..=1.0).contains(&material.roughness)
        || !hit.distance.is_finite()
        || hit.distance < ray.min_distance()
        || hit.distance > ray.max_distance()
        || !hit.barycentric_u.is_finite()
        || !hit.barycentric_v.is_finite()
        || hit.barycentric_u < 0.0
        || hit.barycentric_v < 0.0
        || hit.barycentric_u + hit.barycentric_v > 1.0 + 1.0e-5
    {
        return Err(FirstBounceError::InvalidParameters);
    }

    let a = Vec3::from_array(triangle.a);
    let b = Vec3::from_array(triangle.b);
    let c = Vec3::from_array(triangle.c);
    let cross = (b - a).cross(c - a);
    if !cross.is_finite() || cross.length_squared() <= 1.0e-20 {
        return Err(FirstBounceError::InvalidTriangle);
    }
    let normal = cross.normalize();
    let view = -Vec3::from_array(ray.direction());
    let light_dir = Vec3::from_array(light.direction_to_light);
    if !light_dir.is_finite() || (light_dir.length_squared() - 1.0).abs() > 1.0e-3 {
        return Err(FirstBounceError::InvalidParameters);
    }
    let n_dot_v = normal.dot(view).max(0.0);
    let n_dot_l = normal.dot(light_dir).max(0.0);
    let mut result = Vec3::from_array(material.emissive);
    let base = Vec3::from_array(material.base_color);
    let ambient = Vec3::from_array(ambient_radiance);
    result += base * ambient * ((1.0 - material.metallic) / std::f32::consts::PI);

    if n_dot_v > 0.0 && n_dot_l > 0.0 {
        let half_vector = (view + light_dir).normalize();
        let n_dot_h = normal.dot(half_vector).max(0.0);
        let v_dot_h = view.dot(half_vector).max(0.0);
        let alpha = material.roughness.max(0.045).powi(2);
        let alpha_squared = alpha * alpha;
        let denominator = n_dot_h * n_dot_h * (alpha_squared - 1.0) + 1.0;
        let distribution =
            alpha_squared / (std::f32::consts::PI * denominator * denominator).max(1.0e-7);
        let k = (alpha + 1.0).powi(2) / 8.0;
        let geometry_v = n_dot_v / (n_dot_v * (1.0 - k) + k).max(1.0e-7);
        let geometry_l = n_dot_l / (n_dot_l * (1.0 - k) + k).max(1.0e-7);
        let f0 = Vec3::splat(0.04).lerp(base, material.metallic);
        let fresnel = f0 + (Vec3::ONE - f0) * (1.0 - v_dot_h).powi(5);
        let specular = fresnel
            * (distribution * geometry_v * geometry_l / (4.0 * n_dot_v * n_dot_l).max(1.0e-6));
        let diffuse =
            (Vec3::ONE - fresnel) * base * ((1.0 - material.metallic) / std::f32::consts::PI);
        result += (diffuse + specular) * Vec3::from_array(light.radiance) * n_dot_l;
    }
    if !result.is_finite() {
        return Err(FirstBounceError::InvalidParameters);
    }
    Ok(result.to_array())
}

/// Evaluates first-hit PBR lighting from multiple directional lights.
///
/// Emissive and ambient terms are included once; each directional light contributes
/// an independent Cook-Torrance GGX term. Colors are linear radiometric values.
pub fn evaluate_first_bounce_with_lights(
    ray: Ray,
    hit: RayHit,
    triangle: Triangle,
    material: PathMaterial,
    lights: &[PathDirectionalLight],
    ambient_radiance: [f32; 3],
) -> Result<[f32; 3], FirstBounceError> {
    let zero_light = PathDirectionalLight {
        direction_to_light: [0.0, 0.0, 1.0],
        radiance: [0.0; 3],
    };
    let baseline = Vec3::from_array(evaluate_first_bounce(
        ray,
        hit,
        triangle,
        material,
        zero_light,
        ambient_radiance,
    )?);
    let mut result = baseline;
    for light in lights {
        let contribution = Vec3::from_array(evaluate_first_bounce(
            ray, hit, triangle, material, *light, [0.0; 3],
        )?);
        result += contribution - Vec3::from_array(material.emissive);
    }
    if !result.is_finite() {
        return Err(FirstBounceError::InvalidParameters);
    }
    Ok(result.to_array())
}

/// Evaluates first-hit lighting with directional-light visibility from the CPU BVH.
///
/// The shadow ray starts at the hit point offset along the geometric normal by a
/// scale-aware epsilon. Directional light rays use a finite maximum distance of
/// `f32::MAX`; the BVH therefore tests every representable scene intersection.
/// Ambient and emissive contributions remain present when the direct light is blocked.
pub fn evaluate_first_bounce_with_bvh(
    ray: Ray,
    hit: RayHit,
    bvh: &CpuBvh,
    material: PathMaterial,
    light: PathDirectionalLight,
    ambient_radiance: [f32; 3],
) -> Result<[f32; 3], FirstBounceError> {
    let triangle = *bvh
        .triangles()
        .get(hit.primitive_index as usize)
        .ok_or(FirstBounceError::InvalidHit)?;
    let a = Vec3::from_array(triangle.a);
    let b = Vec3::from_array(triangle.b);
    let c = Vec3::from_array(triangle.c);
    let cross = (b - a).cross(c - a);
    if !cross.is_finite() || cross.length_squared() <= 1.0e-20 {
        return Err(FirstBounceError::InvalidTriangle);
    }
    let normal = cross.normalize();
    let light_direction = Vec3::from_array(light.direction_to_light);
    if !light_direction.is_finite() || (light_direction.length_squared() - 1.0).abs() > 1.0e-3 {
        return Err(FirstBounceError::InvalidParameters);
    }
    let mut visible_light = light;
    if normal.dot(light_direction) > 0.0 {
        let position =
            Vec3::from_array(ray.origin()) + Vec3::from_array(ray.direction()) * hit.distance;
        let edge_scale = (b - a).length().max((c - a).length()).max((c - b).length());
        let coordinate_scale = position.abs().max_element().max(1.0);
        let epsilon = (coordinate_scale * 1.0e-5)
            .max(edge_scale * 1.0e-5)
            .max(1.0e-6);
        let shadow_origin = position + normal * epsilon;
        let shadow_ray = Ray::new(
            shadow_origin.to_array(),
            light_direction.to_array(),
            epsilon,
            f32::MAX,
        )
        .map_err(|_| FirstBounceError::InvalidParameters)?;
        if bvh.trace(shadow_ray).is_some() {
            visible_light.radiance = [0.0; 3];
        }
    }
    evaluate_first_bounce(
        ray,
        hit,
        triangle,
        material,
        visible_light,
        ambient_radiance,
    )
}

/// Evaluates multiple directional lights with an independent BVH visibility query per light.
pub fn evaluate_first_bounce_with_bvh_and_lights(
    ray: Ray,
    hit: RayHit,
    bvh: &CpuBvh,
    material: PathMaterial,
    lights: &[PathDirectionalLight],
    ambient_radiance: [f32; 3],
) -> Result<[f32; 3], FirstBounceError> {
    let triangle = *bvh
        .triangles()
        .get(hit.primitive_index as usize)
        .ok_or(FirstBounceError::InvalidHit)?;
    let zero_light = PathDirectionalLight {
        direction_to_light: [0.0, 0.0, 1.0],
        radiance: [0.0; 3],
    };
    let baseline = Vec3::from_array(evaluate_first_bounce(
        ray,
        hit,
        triangle,
        material,
        zero_light,
        ambient_radiance,
    )?);
    let mut result = baseline;
    for light in lights {
        let contribution = Vec3::from_array(evaluate_first_bounce_with_bvh(
            ray, hit, bvh, material, *light, [0.0; 3],
        )?);
        result += contribution - Vec3::from_array(material.emissive);
    }
    if !result.is_finite() {
        return Err(FirstBounceError::InvalidParameters);
    }
    Ok(result.to_array())
}

fn finite3(value: [f32; 3]) -> bool {
    value.into_iter().all(f32::is_finite)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn setup() -> (Ray, RayHit, Triangle, PathMaterial, PathDirectionalLight) {
        (
            Ray::new([0.0, 0.0, 1.0], [0.0, 0.0, -1.0], 0.0, 10.0).expect("ray"),
            RayHit {
                distance: 1.0,
                primitive_index: 0,
                barycentric_u: 0.25,
                barycentric_v: 0.25,
            },
            Triangle {
                a: [-1.0, -1.0, 0.0],
                b: [1.0, -1.0, 0.0],
                c: [0.0, 1.0, 0.0],
            },
            PathMaterial {
                base_color: [0.8, 0.4, 0.2],
                metallic: 0.0,
                roughness: 0.5,
                emissive: [0.0; 3],
            },
            PathDirectionalLight {
                direction_to_light: [0.0, 0.0, 1.0],
                radiance: [2.0; 3],
            },
        )
    }

    #[test]
    fn evaluates_finite_positive_diffuse_and_specular_radiance() {
        let (ray, hit, triangle, material, light) = setup();
        let color = evaluate_first_bounce(ray, hit, triangle, material, light, [0.1; 3])
            .expect("evaluate first bounce");
        assert!(
            color
                .into_iter()
                .all(|value| value.is_finite() && value > 0.0)
        );
    }

    #[test]
    fn emissive_material_emits_without_direct_or_ambient_light() {
        let (ray, hit, triangle, mut material, mut light) = setup();
        material.emissive = [1.0, 0.5, 0.25];
        light.radiance = [0.0; 3];
        let color = evaluate_first_bounce(ray, hit, triangle, material, light, [0.0; 3])
            .expect("evaluate emissive surface");
        assert_eq!(color, material.emissive);
    }

    #[test]
    fn bvh_shadow_visibility_suppresses_only_direct_light() {
        let (ray, hit, surface, material, light) = setup();
        let blocker = Triangle {
            a: [-1.0, -1.0, 1.0],
            b: [1.0, -1.0, 1.0],
            c: [0.0, 1.0, 1.0],
        };
        let clear_bvh = CpuBvh::build(&[surface]).expect("clear BVH");
        let blocked_bvh = CpuBvh::build(&[surface, blocker]).expect("blocked BVH");
        let clear = evaluate_first_bounce_with_bvh(ray, hit, &clear_bvh, material, light, [0.1; 3])
            .expect("visible direct light");
        let blocked =
            evaluate_first_bounce_with_bvh(ray, hit, &blocked_bvh, material, light, [0.1; 3])
                .expect("occluded direct light");
        let ambient_only = evaluate_first_bounce(
            ray,
            hit,
            surface,
            material,
            PathDirectionalLight {
                radiance: [0.0; 3],
                ..light
            },
            [0.1; 3],
        )
        .expect("ambient reference");
        assert!(
            clear
                .iter()
                .zip(blocked)
                .any(|(a, b)| (a - b).abs() > 1.0e-4)
        );
        for channel in 0..3 {
            assert!((blocked[channel] - ambient_only[channel]).abs() < 1.0e-6);
        }
    }

    #[test]
    fn bvh_shadow_ray_does_not_self_occlude_and_rejects_missing_primitive() {
        let (ray, hit, surface, material, light) = setup();
        let bvh = CpuBvh::build(&[surface]).expect("surface BVH");
        let visible = evaluate_first_bounce_with_bvh(ray, hit, &bvh, material, light, [0.0; 3])
            .expect("surface must not shadow itself");
        assert!(visible.iter().all(|value| *value > 0.0));
        let invalid_hit = RayHit {
            primitive_index: 7,
            ..hit
        };
        assert_eq!(
            evaluate_first_bounce_with_bvh(ray, invalid_hit, &bvh, material, light, [0.0; 3]),
            Err(FirstBounceError::InvalidHit)
        );
    }

    #[test]
    fn multiple_directional_lights_add_independent_direct_terms() {
        let (ray, hit, triangle, material, light) = setup();
        let single =
            evaluate_first_bounce_with_lights(ray, hit, triangle, material, &[light], [0.1; 3])
                .expect("single light");
        let doubled = evaluate_first_bounce_with_lights(
            ray,
            hit,
            triangle,
            material,
            &[light, light],
            [0.1; 3],
        )
        .expect("two lights");
        let ambient = evaluate_first_bounce(
            ray,
            hit,
            triangle,
            material,
            PathDirectionalLight {
                radiance: [0.0; 3],
                ..light
            },
            [0.1; 3],
        )
        .expect("ambient baseline");
        for channel in 0..3 {
            assert!((doubled[channel] - (2.0 * single[channel] - ambient[channel])).abs() < 1.0e-5);
        }
        let bvh = CpuBvh::build(&[triangle]).expect("BVH");
        let visible = evaluate_first_bounce_with_bvh_and_lights(
            ray,
            hit,
            &bvh,
            material,
            &[light, light],
            [0.1; 3],
        )
        .expect("multi-light BVH shading");
        for channel in 0..3 {
            assert!((visible[channel] - doubled[channel]).abs() < 1.0e-5);
        }
    }

    #[test]
    fn rejects_invalid_material_and_degenerate_geometry() {
        let (ray, hit, triangle, mut material, light) = setup();
        material.roughness = f32::NAN;
        assert_eq!(
            evaluate_first_bounce(ray, hit, triangle, material, light, [0.0; 3]),
            Err(FirstBounceError::InvalidParameters)
        );
        let (ray, hit, _, material, light) = setup();
        let degenerate = Triangle {
            a: [0.0; 3],
            b: [0.0; 3],
            c: [0.0; 3],
        };
        assert_eq!(
            evaluate_first_bounce(ray, hit, degenerate, material, light, [0.0; 3]),
            Err(FirstBounceError::InvalidTriangle)
        );
    }
}
