//! Deterministic CPU generation of primary perspective-camera rays.
use thiserror::Error;
use z_ideal_math::{Mat4, Vec3, Vec4};
use z_ideal_renderer::Ray;

/// Errors while constructing a perspective camera ray grid.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum CameraRayGenerationError {
    /// The target extent must be non-zero and representable as a usize pixel count.
    #[error("camera ray target extent must be non-zero and its pixel count must fit usize")]
    InvalidExtent,
    /// View and projection matrices must be finite and invertible.
    #[error("camera view and projection matrices must be finite and invertible")]
    InvalidCameraMatrices,
    /// The ray distance interval must be finite, non-negative, and ordered.
    #[error("camera ray distance interval must be finite, non-negative, and ordered")]
    InvalidDistanceInterval,
    /// A required pixel-ray allocation could not be reserved.
    #[error("could not reserve memory for camera rays")]
    AllocationFailed,
    /// A generated ray was invalid or non-finite.
    #[error("camera matrices produced an invalid primary ray")]
    InvalidGeneratedRay,
}

/// Generates one normalized world-space primary ray for each pixel center.
///
/// Pixel coordinates increase rightward and downward. The projection uses Vulkan's
/// zero-to-one depth convention; rays are unprojected from the far clip plane.
/// The returned vector is row-major (y * width + x). The caller supplies the
/// finite ray interval explicitly so scene clipping policy remains application-owned.
pub fn generate_perspective_camera_rays(
    view: Mat4,
    projection: Mat4,
    width: u32,
    height: u32,
    min_distance: f32,
    max_distance: f32,
) -> Result<Vec<Ray>, CameraRayGenerationError> {
    if width == 0 || height == 0 {
        return Err(CameraRayGenerationError::InvalidExtent);
    }
    let pixel_count = (width as usize)
        .checked_mul(height as usize)
        .ok_or(CameraRayGenerationError::InvalidExtent)?;
    if !min_distance.is_finite()
        || !max_distance.is_finite()
        || min_distance < 0.0
        || max_distance <= min_distance
    {
        return Err(CameraRayGenerationError::InvalidDistanceInterval);
    }
    if !view.is_finite()
        || !projection.is_finite()
        || !view.determinant().is_finite()
        || !projection.determinant().is_finite()
        || view.determinant().abs() <= f32::EPSILON
        || projection.determinant().abs() <= f32::EPSILON
    {
        return Err(CameraRayGenerationError::InvalidCameraMatrices);
    }

    let inverse_view = view.inverse();
    let inverse_projection = projection.inverse();
    if !inverse_view.is_finite() || !inverse_projection.is_finite() {
        return Err(CameraRayGenerationError::InvalidCameraMatrices);
    }
    let camera_origin = inverse_view.transform_point3(Vec3::ZERO);
    if !camera_origin.is_finite() {
        return Err(CameraRayGenerationError::InvalidCameraMatrices);
    }

    let mut rays = Vec::new();
    rays.try_reserve_exact(pixel_count)
        .map_err(|_| CameraRayGenerationError::AllocationFailed)?;
    for y in 0..height {
        for x in 0..width {
            let ndc_x = 2.0 * ((x as f32 + 0.5) / width as f32) - 1.0;
            let ndc_y = 2.0 * ((y as f32 + 0.5) / height as f32) - 1.0;
            let view_far = inverse_projection * Vec4::new(ndc_x, ndc_y, 1.0, 1.0);
            if !view_far.is_finite() || view_far.w.abs() <= f32::EPSILON {
                return Err(CameraRayGenerationError::InvalidCameraMatrices);
            }
            let view_position = view_far.truncate() / view_far.w;
            let world_direction = inverse_view.transform_vector3(view_position);
            if !world_direction.is_finite() {
                return Err(CameraRayGenerationError::InvalidCameraMatrices);
            }
            let ray = Ray::new(
                camera_origin.to_array(),
                world_direction.to_array(),
                min_distance,
                max_distance,
            )
            .map_err(|_| CameraRayGenerationError::InvalidGeneratedRay)?;
            rays.push(ray);
        }
    }
    Ok(rays)
}

#[cfg(test)]
mod tests {
    use super::*;
    use z_ideal_math::PerspectiveCamera;
    use z_ideal_renderer::{CpuBvh, Triangle};

    #[test]
    fn center_primary_ray_intersects_cpu_bvh_at_expected_distance() {
        let projection = PerspectiveCamera::new(1.0, 1.0, 0.1, 100.0)
            .expect("camera")
            .projection_matrix()
            .expect("projection");
        let rays = generate_perspective_camera_rays(Mat4::IDENTITY, projection, 3, 3, 0.001, 100.0)
            .expect("primary rays");
        let bvh = CpuBvh::build(&[Triangle {
            a: [-1.0, -1.0, -3.0],
            b: [1.0, -1.0, -3.0],
            c: [0.0, 1.0, -3.0],
        }])
        .expect("scene BVH");
        let hit = bvh.trace(rays[4]).expect("center pixel hits triangle");
        assert_eq!(hit.primitive_index, 0);
        assert!((hit.distance - 3.0).abs() < 1.0e-5);
    }

    #[test]
    fn generates_row_major_pixel_center_rays_with_camera_origin() {
        let projection = PerspectiveCamera::new(1.0, 1.0, 0.1, 100.0)
            .expect("valid perspective camera")
            .projection_matrix()
            .expect("projection");
        let rays = generate_perspective_camera_rays(Mat4::IDENTITY, projection, 3, 3, 0.001, 100.0)
            .expect("generate primary rays");
        assert_eq!(rays.len(), 9);
        assert_eq!(rays[4].origin(), [0.0; 3]);
        assert_eq!(rays[4].direction(), [0.0, 0.0, -1.0]);
        assert!(rays[0].direction()[0] < 0.0);
        assert!(rays[0].direction()[1] < 0.0);
        assert!(rays[8].direction()[0] > 0.0);
        assert!(rays[8].direction()[1] > 0.0);
        assert_eq!(rays[0].min_distance(), 0.001);
        assert_eq!(rays[0].max_distance(), 100.0);
    }

    #[test]
    fn transforms_camera_origin_and_directions_to_world_space() {
        let projection = PerspectiveCamera::new(1.0, 1.0, 0.1, 100.0)
            .expect("camera")
            .projection_matrix()
            .expect("projection");
        let camera_world = Mat4::from_translation(Vec3::new(3.0, 2.0, 5.0));
        let rays =
            generate_perspective_camera_rays(camera_world.inverse(), projection, 1, 1, 0.0, 10.0)
                .expect("translated camera rays");
        assert_eq!(rays[0].origin(), [3.0, 2.0, 5.0]);
        assert_eq!(rays[0].direction(), [0.0, 0.0, -1.0]);
    }

    #[test]
    fn rejects_invalid_extent_matrices_and_distance_intervals() {
        assert_eq!(
            generate_perspective_camera_rays(Mat4::IDENTITY, Mat4::IDENTITY, 0, 1, 0.0, 1.0),
            Err(CameraRayGenerationError::InvalidExtent)
        );
        assert_eq!(
            generate_perspective_camera_rays(Mat4::ZERO, Mat4::IDENTITY, 1, 1, 0.0, 1.0),
            Err(CameraRayGenerationError::InvalidCameraMatrices)
        );
        assert_eq!(
            generate_perspective_camera_rays(Mat4::IDENTITY, Mat4::IDENTITY, 1, 1, 1.0, 1.0),
            Err(CameraRayGenerationError::InvalidDistanceInterval)
        );
    }
}
