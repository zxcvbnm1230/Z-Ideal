//! Deterministic CPU BVH construction and reference ray traversal.
//! Flattened nodes and primitive indices are suitable for future GPU storage buffers.
use thiserror::Error;

/// Triangle vertices in renderer-local coordinates.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Triangle {
    /// First vertex.
    pub a: [f32; 3],
    /// Second vertex.
    pub b: [f32; 3],
    /// Third vertex.
    pub c: [f32; 3],
}

/// Validated ray with a finite distance interval.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Ray {
    origin: [f32; 3],
    direction: [f32; 3],
    min_distance: f32,
    max_distance: f32,
}

impl Ray {
    /// Creates a ray and normalizes its direction.
    pub fn new(
        origin: [f32; 3],
        direction: [f32; 3],
        min_distance: f32,
        max_distance: f32,
    ) -> Result<Self, BvhError> {
        if !origin.into_iter().all(f32::is_finite)
            || !direction.into_iter().all(f32::is_finite)
            || !min_distance.is_finite()
            || !max_distance.is_finite()
            || min_distance < 0.0
            || max_distance <= min_distance
        {
            return Err(BvhError::InvalidRay);
        }
        let length_squared = dot(direction, direction);
        if !length_squared.is_finite() || length_squared <= f32::MIN_POSITIVE {
            return Err(BvhError::InvalidRay);
        }
        Ok(Self {
            origin,
            direction: scale(direction, length_squared.sqrt().recip()),
            min_distance,
            max_distance,
        })
    }

    /// Returns the ray origin.
    #[must_use]
    pub const fn origin(self) -> [f32; 3] {
        self.origin
    }

    /// Returns the normalized ray direction.
    #[must_use]
    pub const fn direction(self) -> [f32; 3] {
        self.direction
    }

    /// Returns the minimum accepted hit distance.
    #[must_use]
    pub const fn min_distance(self) -> f32 {
        self.min_distance
    }

    /// Returns the maximum accepted hit distance.
    #[must_use]
    pub const fn max_distance(self) -> f32 {
        self.max_distance
    }
}

/// 48-byte repr(C) node compatible with a std430 storage-buffer array.
/// Leaves have `metadata[3] > 0` and use `metadata[2..4]` as an index range.
/// Internal nodes have `metadata[3] == 0` and store child indices in `metadata[0..2]`.
#[derive(Debug, Clone, Copy, PartialEq)]
#[repr(C, align(16))]
pub struct BvhNode {
    /// XYZ minimum bounds; W is padding.
    pub bounds_min: [f32; 4],
    /// XYZ maximum bounds; W is padding.
    pub bounds_max: [f32; 4],
    /// Left child, right child, first primitive index, primitive count.
    pub metadata: [u32; 4],
}

/// Nearest ray/triangle intersection.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RayHit {
    /// World-space distance from the ray origin.
    pub distance: f32,
    /// Original triangle index.
    pub primitive_index: u32,
    /// Barycentric coordinate for vertex B.
    pub barycentric_u: f32,
    /// Barycentric coordinate for vertex C.
    pub barycentric_v: f32,
}

/// Deterministic median-split BVH and original triangle array.
#[derive(Debug, Clone, PartialEq)]
pub struct CpuBvh {
    triangles: Vec<Triangle>,
    nodes: Vec<BvhNode>,
    primitive_indices: Vec<u32>,
}

/// BVH construction and query errors.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum BvhError {
    /// A triangle contains a non-finite coordinate.
    #[error("triangle vertices must contain only finite coordinates")]
    InvalidTriangle,
    /// A ray has invalid coordinates, direction, or distance interval.
    #[error("ray origin, direction and distance interval must be finite and valid")]
    InvalidRay,
    /// Primitive or node indices exceed the u32 representation.
    #[error("BVH exceeds the u32 index format")]
    TooManyPrimitives,
    /// A required allocation could not be reserved.
    #[error("could not reserve memory for BVH construction")]
    AllocationFailed,
}

impl CpuBvh {
    /// Builds a deterministic BVH with at most four triangles per leaf.
    /// Original triangle order and primitive IDs are preserved.
    pub fn build(triangles: &[Triangle]) -> Result<Self, BvhError> {
        if triangles.len() > u32::MAX as usize {
            return Err(BvhError::TooManyPrimitives);
        }
        for triangle in triangles {
            if !triangle
                .a
                .into_iter()
                .chain(triangle.b)
                .chain(triangle.c)
                .all(f32::is_finite)
            {
                return Err(BvhError::InvalidTriangle);
            }
        }
        let mut bvh = Self {
            triangles: triangles.to_vec(),
            nodes: Vec::new(),
            primitive_indices: Vec::new(),
        };
        if triangles.is_empty() {
            return Ok(bvh);
        }
        bvh.primitive_indices
            .try_reserve_exact(triangles.len())
            .map_err(|_| BvhError::AllocationFailed)?;
        bvh.nodes
            .try_reserve_exact(triangles.len().saturating_mul(2).saturating_sub(1))
            .map_err(|_| BvhError::AllocationFailed)?;
        bvh.primitive_indices.extend(0..triangles.len() as u32);
        let end = bvh.primitive_indices.len();
        bvh.build_range(0, end)?;
        Ok(bvh)
    }

    /// Original triangles in input order.
    #[must_use]
    pub fn triangles(&self) -> &[Triangle] {
        &self.triangles
    }

    /// Flattened preorder node array.
    #[must_use]
    pub fn nodes(&self) -> &[BvhNode] {
        &self.nodes
    }

    /// Original primitive IDs referenced by leaf nodes.
    #[must_use]
    pub fn primitive_indices(&self) -> &[u32] {
        &self.primitive_indices
    }

    /// Returns the nearest intersection, or None for a miss.
    #[must_use]
    pub fn trace(&self, ray: Ray) -> Option<RayHit> {
        let root = self.nodes.first()?;
        if !intersects_bounds(ray, root.bounds_min, root.bounds_max, ray.max_distance) {
            return None;
        }
        let mut stack = vec![0_u32];
        let mut nearest = ray.max_distance;
        let mut result = None;
        while let Some(index) = stack.pop() {
            let node = &self.nodes[index as usize];
            if node.metadata[3] > 0 {
                let start = node.metadata[2] as usize;
                let end = start + node.metadata[3] as usize;
                for &primitive in &self.primitive_indices[start..end] {
                    if let Some((distance, u, v)) =
                        intersect_triangle(ray, self.triangles[primitive as usize], nearest)
                    {
                        nearest = distance;
                        result = Some(RayHit {
                            distance,
                            primitive_index: primitive,
                            barycentric_u: u,
                            barycentric_v: v,
                        });
                    }
                }
            } else {
                let left = node.metadata[0];
                let right = node.metadata[1];
                let left_node = &self.nodes[left as usize];
                let right_node = &self.nodes[right as usize];
                let left_hit =
                    intersects_bounds(ray, left_node.bounds_min, left_node.bounds_max, nearest);
                let right_hit =
                    intersects_bounds(ray, right_node.bounds_min, right_node.bounds_max, nearest);
                match (left_hit, right_hit) {
                    (true, true) => {
                        stack.push(right);
                        stack.push(left);
                    }
                    (true, false) => stack.push(left),
                    (false, true) => stack.push(right),
                    (false, false) => {}
                }
            }
        }
        result
    }

    fn build_range(&mut self, start: usize, end: usize) -> Result<u32, BvhError> {
        let node_index =
            u32::try_from(self.nodes.len()).map_err(|_| BvhError::TooManyPrimitives)?;
        self.nodes.push(BvhNode {
            bounds_min: [0.0; 4],
            bounds_max: [0.0; 4],
            metadata: [0; 4],
        });
        let (minimum, maximum) = self.range_bounds(start, end);
        let count = end - start;
        if count <= 4 {
            self.nodes[node_index as usize] = BvhNode {
                bounds_min: padded(minimum),
                bounds_max: padded(maximum),
                metadata: [0, 0, start as u32, count as u32],
            };
            return Ok(node_index);
        }
        let (centroid_min, centroid_max) = self.centroid_bounds(start, end);
        let extent = subtract(centroid_max, centroid_min);
        let axis = if extent[0] >= extent[1] && extent[0] >= extent[2] {
            0
        } else if extent[1] >= extent[2] {
            1
        } else {
            2
        };
        let triangles = &self.triangles;
        self.primitive_indices[start..end].sort_unstable_by(|left, right| {
            centroid(triangles[*left as usize])[axis]
                .total_cmp(&centroid(triangles[*right as usize])[axis])
                .then_with(|| left.cmp(right))
        });
        let middle = start + count / 2;
        let left = self.build_range(start, middle)?;
        let right = self.build_range(middle, end)?;
        self.nodes[node_index as usize] = BvhNode {
            bounds_min: padded(minimum),
            bounds_max: padded(maximum),
            metadata: [left, right, 0, 0],
        };
        Ok(node_index)
    }

    fn range_bounds(&self, start: usize, end: usize) -> ([f32; 3], [f32; 3]) {
        let first = triangle_bounds(self.triangles[self.primitive_indices[start] as usize]);
        let mut minimum = first.0;
        let mut maximum = first.1;
        for &index in &self.primitive_indices[start + 1..end] {
            let bounds = triangle_bounds(self.triangles[index as usize]);
            minimum = component_min(minimum, bounds.0);
            maximum = component_max(maximum, bounds.1);
        }
        (minimum, maximum)
    }

    fn centroid_bounds(&self, start: usize, end: usize) -> ([f32; 3], [f32; 3]) {
        let first = centroid(self.triangles[self.primitive_indices[start] as usize]);
        let mut minimum = first;
        let mut maximum = first;
        for &index in &self.primitive_indices[start + 1..end] {
            let center = centroid(self.triangles[index as usize]);
            minimum = component_min(minimum, center);
            maximum = component_max(maximum, center);
        }
        (minimum, maximum)
    }
}

fn intersect_triangle(ray: Ray, triangle: Triangle, maximum: f32) -> Option<(f32, f32, f32)> {
    let edge_one = subtract(triangle.b, triangle.a);
    let edge_two = subtract(triangle.c, triangle.a);
    let p = cross(ray.direction, edge_two);
    let determinant = dot(edge_one, p);
    if determinant.abs() <= 1.0e-8 {
        return None;
    }
    let inverse = determinant.recip();
    let from_vertex = subtract(ray.origin, triangle.a);
    let u = dot(from_vertex, p) * inverse;
    if !(0.0..=1.0).contains(&u) {
        return None;
    }
    let q = cross(from_vertex, edge_one);
    let v = dot(ray.direction, q) * inverse;
    if v < 0.0 || u + v > 1.0 {
        return None;
    }
    let distance = dot(edge_two, q) * inverse;
    (distance >= ray.min_distance && distance <= maximum).then_some((distance, u, v))
}

fn intersects_bounds(ray: Ray, minimum: [f32; 4], maximum: [f32; 4], limit: f32) -> bool {
    let mut near = ray.min_distance;
    let mut far = limit.min(ray.max_distance);
    for axis in 0..3 {
        let origin = ray.origin[axis];
        let direction = ray.direction[axis];
        if direction.abs() <= f32::MIN_POSITIVE {
            if origin < minimum[axis] || origin > maximum[axis] {
                return false;
            }
            continue;
        }
        let inverse = direction.recip();
        let first = (minimum[axis] - origin) * inverse;
        let second = (maximum[axis] - origin) * inverse;
        near = near.max(first.min(second));
        far = far.min(first.max(second));
        if far < near {
            return false;
        }
    }
    far >= near
}

fn triangle_bounds(triangle: Triangle) -> ([f32; 3], [f32; 3]) {
    (
        component_min(component_min(triangle.a, triangle.b), triangle.c),
        component_max(component_max(triangle.a, triangle.b), triangle.c),
    )
}
fn centroid(triangle: Triangle) -> [f32; 3] {
    let bounds = triangle_bounds(triangle);
    [
        bounds.0[0] * 0.5 + bounds.1[0] * 0.5,
        bounds.0[1] * 0.5 + bounds.1[1] * 0.5,
        bounds.0[2] * 0.5 + bounds.1[2] * 0.5,
    ]
}
fn padded(v: [f32; 3]) -> [f32; 4] {
    [v[0], v[1], v[2], 0.0]
}
fn component_min(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].min(b[0]), a[1].min(b[1]), a[2].min(b[2])]
}
fn component_max(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0].max(b[0]), a[1].max(b[1]), a[2].max(b[2])]
}
fn subtract(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [a[0] - b[0], a[1] - b[1], a[2] - b[2]]
}
fn scale(v: [f32; 3], s: f32) -> [f32; 3] {
    [v[0] * s, v[1] * s, v[2] * s]
}
fn dot(a: [f32; 3], b: [f32; 3]) -> f32 {
    a[0] * b[0] + a[1] * b[1] + a[2] * b[2]
}
fn cross(a: [f32; 3], b: [f32; 3]) -> [f32; 3] {
    [
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    ]
}

#[cfg(test)]
mod tests {
    use super::*;
    fn triangle(z: f32, x: f32) -> Triangle {
        Triangle {
            a: [x - 0.5, -0.5, z],
            b: [x + 0.5, -0.5, z],
            c: [x, 0.5, z],
        }
    }
    fn ray() -> Ray {
        Ray::new([0.0; 3], [0.0, 0.0, 4.0], 0.0, 100.0).expect("valid test ray")
    }

    #[test]
    fn gpu_node_layout_is_16_byte_aligned_with_48_byte_stride() {
        assert_eq!(std::mem::size_of::<BvhNode>(), 48);
        assert_eq!(std::mem::align_of::<BvhNode>(), 16);
    }

    #[test]
    fn empty_bvh_has_no_nodes_or_hits() {
        let bvh = CpuBvh::build(&[]).expect("empty BVH");
        assert!(bvh.nodes().is_empty());
        assert!(bvh.trace(ray()).is_none());
    }
    #[test]
    fn build_is_deterministic_and_preserves_primitive_identity() {
        let triangles = [triangle(8.0, 0.0), triangle(3.0, 2.0), triangle(5.0, -2.0)];
        let first = CpuBvh::build(&triangles).expect("BVH");
        assert_eq!(first, CpuBvh::build(&triangles).expect("same BVH"));
        assert_eq!(first.triangles(), &triangles);
        assert_eq!(first.primitive_indices().len(), triangles.len());
    }
    #[test]
    fn trace_returns_nearest_hit_and_barycentrics() {
        let bvh = CpuBvh::build(&[triangle(8.0, 0.0), triangle(3.0, 0.0)]).expect("BVH");
        let hit = bvh.trace(ray()).expect("nearest hit");
        assert_eq!(hit.primitive_index, 1);
        assert!((hit.distance - 3.0).abs() < 1.0e-5);
        assert!((hit.barycentric_u - 0.25).abs() < 1.0e-5);
        assert!((hit.barycentric_v - 0.5).abs() < 1.0e-5);
    }
    #[test]
    fn traversal_handles_parallel_axes_and_misses() {
        let bvh = CpuBvh::build(&[triangle(3.0, 0.0)]).expect("BVH");
        assert!(bvh.trace(ray()).is_some());
        let miss = Ray::new([2.0, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0, 10.0).expect("miss ray");
        assert!(bvh.trace(miss).is_none());
    }
    #[test]
    fn ray_and_triangle_inputs_reject_non_finite_values() {
        assert_eq!(
            Ray::new([0.0; 3], [f32::NAN, 0.0, 1.0], 0.0, 1.0),
            Err(BvhError::InvalidRay)
        );
        let invalid = Triangle {
            a: [f32::INFINITY, 0.0, 0.0],
            b: [0.0; 3],
            c: [1.0; 3],
        };
        assert_eq!(CpuBvh::build(&[invalid]), Err(BvhError::InvalidTriangle));
    }
    #[test]
    fn large_leaf_sets_split_and_reference_each_primitive_once() {
        let triangles: Vec<_> = (0..17)
            .map(|i| triangle(i as f32 + 1.0, i as f32))
            .collect();
        let bvh = CpuBvh::build(&triangles).expect("larger BVH");
        assert!(bvh.nodes().len() > 1);
        let mut referenced = bvh.primitive_indices().to_vec();
        referenced.sort_unstable();
        assert_eq!(referenced, (0..17).collect::<Vec<_>>());
        assert!(bvh.nodes().iter().any(|node| node.metadata[3] == 0));
    }

    #[test]
    fn branch_traversal_matches_brute_force_for_a_grid_of_rays() {
        let triangles: Vec<_> = (0..33)
            .map(|index| triangle(2.0 + (index % 3) as f32, index as f32 - 16.0))
            .collect();
        let bvh = CpuBvh::build(&triangles).expect("grid BVH");
        for index in 0..33 {
            let x = index as f32 - 16.0;
            let test_ray = Ray::new([x, 0.0, 0.0], [0.0, 0.0, 1.0], 0.0, 20.0).expect("grid ray");
            let expected = triangles
                .iter()
                .enumerate()
                .filter_map(|(primitive, &item)| {
                    intersect_triangle(test_ray, item, test_ray.max_distance)
                        .map(|(distance, _, _)| (primitive as u32, distance))
                })
                .min_by(|left, right| left.1.total_cmp(&right.1));
            let actual = bvh
                .trace(test_ray)
                .map(|hit| (hit.primitive_index, hit.distance));
            assert_eq!(actual.map(|hit| hit.0), expected.map(|hit| hit.0));
            if let (Some(actual), Some(expected)) = (actual, expected) {
                assert!((actual.1 - expected.1).abs() < 1.0e-5);
            }
        }
    }
}
