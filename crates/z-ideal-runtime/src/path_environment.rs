//! CPU lat-long environment maps and luminance-weighted direction sampling.
use std::path::{Path, PathBuf};

use thiserror::Error;
use z_ideal_assets::HdrEnvironmentMap;
use z_ideal_math::Vec3;

/// A sampled environment direction, radiance, and solid-angle PDF.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EnvironmentDirectionSample {
    /// Unit direction in the engine's Y-up world convention.
    pub direction: [f32; 3],
    /// Linearly encoded RGB radiance sampled from the environment.
    pub radiance: [f32; 3],
    /// Probability density in inverse steradians.
    pub pdf: f32,
}

/// Validated lat-long environment radiance with a luminance-weighted sampling CDF.
///
/// Pixels are row-major, with +Y at the top, -Y at the bottom, and +X at
/// u=0.5. Input radiance must be linear, finite, and non-negative.
#[derive(Debug, Clone, PartialEq)]
pub struct PathEnvironmentMap {
    width: u32,
    height: u32,
    pixels: Vec<[f32; 3]>,
    source_path: Option<PathBuf>,
    cdf: Vec<f64>,
    total_weight: f64,
    uniform_fallback: bool,
}

/// Environment-map construction or sampling validation failed.
#[derive(Debug, Error, Clone, Copy, PartialEq, Eq)]
pub enum PathEnvironmentError {
    /// Width or height is zero or the pixel count overflows addressable memory.
    #[error("environment map dimensions are invalid")]
    InvalidDimensions,
    /// Pixel count does not equal width multiplied by height.
    #[error("environment pixel count does not match its dimensions")]
    PixelCountMismatch,
    /// A pixel contains non-finite or negative radiance.
    #[error("environment pixels must contain finite non-negative radiance")]
    InvalidRadiance,
    /// Allocation for the map or its sampling distribution failed.
    #[error("environment map allocation failed")]
    AllocationFailed,
    /// A direction or sample coordinate is invalid.
    #[error("environment direction or sample is invalid")]
    InvalidSample,
}

impl PathEnvironmentMap {
    /// Builds a lat-long map and its luminance-times-solid-angle CDF.
    pub fn new(
        width: u32,
        height: u32,
        pixels: Vec<[f32; 3]>,
    ) -> Result<Self, PathEnvironmentError> {
        if width == 0 || height == 0 || width > i32::MAX as u32 || height > i32::MAX as u32 {
            return Err(PathEnvironmentError::InvalidDimensions);
        }
        let pixel_count = (width as usize)
            .checked_mul(height as usize)
            .ok_or(PathEnvironmentError::InvalidDimensions)?;
        if pixels.len() != pixel_count {
            return Err(PathEnvironmentError::PixelCountMismatch);
        }
        if pixels
            .iter()
            .flatten()
            .any(|value| !value.is_finite() || *value < 0.0)
        {
            return Err(PathEnvironmentError::InvalidRadiance);
        }

        let mut weights = Vec::new();
        weights
            .try_reserve_exact(pixel_count)
            .map_err(|_| PathEnvironmentError::AllocationFailed)?;
        let delta_phi = std::f64::consts::TAU / f64::from(width);
        let mut total_weight = 0.0_f64;
        for y in 0..height {
            let theta0 = std::f64::consts::PI * f64::from(y) / f64::from(height);
            let theta1 = std::f64::consts::PI * f64::from(y + 1) / f64::from(height);
            let solid_angle = delta_phi * (theta0.cos() - theta1.cos());
            for x in 0..width {
                let pixel = pixels[y as usize * width as usize + x as usize];
                let luminance = f64::from(pixel[0]) * 0.2126
                    + f64::from(pixel[1]) * 0.7152
                    + f64::from(pixel[2]) * 0.0722;
                let weight = luminance * solid_angle;
                weights.push(weight);
                total_weight += weight;
            }
        }
        if !total_weight.is_finite() {
            return Err(PathEnvironmentError::InvalidRadiance);
        }
        let uniform_fallback = total_weight <= f64::MIN_POSITIVE;
        if uniform_fallback {
            weights.clear();
            for y in 0..height {
                let theta0 = std::f64::consts::PI * f64::from(y) / f64::from(height);
                let theta1 = std::f64::consts::PI * f64::from(y + 1) / f64::from(height);
                let solid_angle = delta_phi * (theta0.cos() - theta1.cos());
                for _ in 0..width {
                    weights.push(solid_angle);
                }
            }
            total_weight = 4.0 * std::f64::consts::PI;
        }

        let mut cdf = Vec::new();
        cdf.try_reserve_exact(pixel_count)
            .map_err(|_| PathEnvironmentError::AllocationFailed)?;
        let mut cumulative = 0.0_f64;
        for weight in weights {
            cumulative += weight;
            cdf.push(cumulative);
        }
        if let Some(last) = cdf.last_mut() {
            *last = total_weight;
        }
        Ok(Self {
            width,
            height,
            pixels,
            source_path: None,
            cdf,
            total_weight,
            uniform_fallback,
        })
    }

    /// Takes ownership of a decoded Radiance HDR asset without copying its pixel storage.
    pub fn from_import(import: HdrEnvironmentMap) -> Result<Self, PathEnvironmentError> {
        let mut environment = Self::new(import.width, import.height, import.pixels)?;
        environment.source_path = Some(import.source_path);
        Ok(environment)
    }

    /// Returns the original imported file path, if this map came from an HDR asset.
    #[must_use]
    pub fn source_path(&self) -> Option<&Path> {
        self.source_path.as_deref()
    }

    /// Returns the map width in texels.
    #[must_use]
    pub const fn width(&self) -> u32 {
        self.width
    }

    /// Returns the map height in texels.
    #[must_use]
    pub const fn height(&self) -> u32 {
        self.height
    }

    /// Returns the row-major linear RGB texels.
    #[must_use]
    pub fn pixels(&self) -> &[[f32; 3]] {
        &self.pixels
    }

    /// Returns the cumulative luminance-times-solid-angle weights used by sampling.
    ///
    /// Values are `f64` to preserve the CPU reference distribution. The final
    /// entry equals the total weight; an all-black map stores cumulative solid
    /// angle instead, yielding a uniform-solid-angle fallback.
    #[must_use]
    pub fn sampling_cdf(&self) -> &[f64] {
        &self.cdf
    }

    /// Returns the total weight represented by [`Self::sampling_cdf`].
    #[must_use]
    pub const fn total_sampling_weight(&self) -> f64 {
        self.total_weight
    }

    /// Samples a direction using the map's luminance-weighted distribution.
    pub fn sample(
        &self,
        sample: [f32; 3],
    ) -> Result<EnvironmentDirectionSample, PathEnvironmentError> {
        if sample
            .iter()
            .any(|value| !value.is_finite() || !(0.0..1.0).contains(value))
        {
            return Err(PathEnvironmentError::InvalidSample);
        }
        let target = (f64::from(sample[0]) * self.total_weight)
            .min(self.total_weight * (1.0 - f64::EPSILON));
        let index = self
            .cdf
            .partition_point(|value| *value <= target)
            .min(self.cdf.len() - 1);
        let x = index as u32 % self.width;
        let y = index as u32 / self.width;
        let previous = if index == 0 { 0.0 } else { self.cdf[index - 1] };
        let texel_weight = self.cdf[index] - previous;
        if texel_weight <= 0.0 {
            return Err(PathEnvironmentError::InvalidSample);
        }
        let phi = std::f64::consts::TAU
            * ((f64::from(x) + f64::from(sample[1])) / f64::from(self.width) - 0.5);
        let cos_theta0 = (std::f64::consts::PI * f64::from(y) / f64::from(self.height)).cos();
        let cos_theta1 = (std::f64::consts::PI * f64::from(y + 1) / f64::from(self.height)).cos();
        let cos_theta = cos_theta0 + f64::from(sample[2]) * (cos_theta1 - cos_theta0);
        let sin_theta = (1.0 - cos_theta * cos_theta).max(0.0).sqrt();
        let direction = Vec3::new(
            (sin_theta * phi.cos()) as f32,
            cos_theta as f32,
            (sin_theta * phi.sin()) as f32,
        );
        let pdf = ((texel_weight / self.total_weight)
            / texel_solid_angle(self.width, self.height, y)) as f32;
        if !direction.is_finite() || !pdf.is_finite() || pdf <= 0.0 {
            return Err(PathEnvironmentError::InvalidSample);
        }
        Ok(EnvironmentDirectionSample {
            direction: direction.to_array(),
            radiance: self.evaluate(direction.to_array())?,
            pdf,
        })
    }

    /// Evaluates bilinearly filtered environment radiance for a unit direction.
    pub fn evaluate(&self, direction: [f32; 3]) -> Result<[f32; 3], PathEnvironmentError> {
        let direction = Vec3::from_array(direction);
        if !direction.is_finite() || (direction.length_squared() - 1.0).abs() > 1.0e-3 {
            return Err(PathEnvironmentError::InvalidSample);
        }
        let u = (direction.z.atan2(direction.x) / std::f32::consts::TAU + 0.5).rem_euclid(1.0);
        let v = (direction.y.clamp(-1.0, 1.0).acos() / std::f32::consts::PI).clamp(0.0, 1.0);
        let fx = u * self.width as f32 - 0.5;
        let fy = v * self.height as f32 - 0.5;
        let x0 = fx.floor() as i32;
        let y0 = fy.floor() as i32;
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let fetch = |x: i32, y: i32| -> [f32; 3] {
            let wrapped_x = x.rem_euclid(self.width as i32) as u32;
            let clamped_y = y.clamp(0, self.height as i32 - 1) as u32;
            self.pixels[clamped_y as usize * self.width as usize + wrapped_x as usize]
        };
        let p00 = fetch(x0, y0);
        let p10 = fetch(x0 + 1, y0);
        let p01 = fetch(x0, y0 + 1);
        let p11 = fetch(x0 + 1, y0 + 1);
        let mut result = [0.0; 3];
        for channel in 0..3 {
            let top = p00[channel] * (1.0 - tx) + p10[channel] * tx;
            let bottom = p01[channel] * (1.0 - tx) + p11[channel] * tx;
            result[channel] = top * (1.0 - ty) + bottom * ty;
        }
        Ok(result)
    }

    /// Returns the distribution PDF in inverse steradians for a unit direction.
    pub fn pdf(&self, direction: [f32; 3]) -> Result<f32, PathEnvironmentError> {
        let direction_vector = Vec3::from_array(direction);
        if !direction_vector.is_finite() || (direction_vector.length_squared() - 1.0).abs() > 1.0e-3
        {
            return Err(PathEnvironmentError::InvalidSample);
        }
        let u = (direction_vector.z.atan2(direction_vector.x) / std::f32::consts::TAU + 0.5)
            .rem_euclid(1.0);
        let v = (direction_vector.y.clamp(-1.0, 1.0).acos() / std::f32::consts::PI).clamp(0.0, 1.0);
        let x = ((u * self.width as f32).floor() as u32).min(self.width - 1);
        let y = ((v * self.height as f32).floor() as u32).min(self.height - 1);
        let index = (y * self.width + x) as usize;
        let previous = if index == 0 { 0.0 } else { self.cdf[index - 1] };
        let probability = (self.cdf[index] - previous) / self.total_weight;
        let pdf = (probability / texel_solid_angle(self.width, self.height, y)) as f32;
        if !pdf.is_finite() || pdf < 0.0 {
            return Err(PathEnvironmentError::InvalidSample);
        }
        Ok(pdf)
    }

    /// Whether the map used a uniform-solid-angle distribution because all texels were black.
    #[must_use]
    pub const fn uses_uniform_fallback(&self) -> bool {
        self.uniform_fallback
    }
}

fn texel_solid_angle(width: u32, height: u32, y: u32) -> f64 {
    let theta0 = std::f64::consts::PI * f64::from(y) / f64::from(height);
    let theta1 = std::f64::consts::PI * f64::from(y + 1) / f64::from(height);
    (std::f64::consts::TAU / f64::from(width)) * (theta0.cos() - theta1.cos())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn importance_sampling_concentrates_on_bright_texels_and_pdf_matches() {
        let map = PathEnvironmentMap::new(
            4,
            2,
            vec![
                [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], [0.0; 3], [10.0; 3], [0.0; 3], [0.0; 3],
            ],
        )
        .expect("valid environment");
        let sample = map.sample([0.3, 0.5, 0.5]).expect("importance sample");
        assert!(sample.radiance[0] > 0.0);
        assert!(sample.pdf.is_finite() && sample.pdf > 0.0);
        let queried_pdf = map.pdf(sample.direction).expect("direction PDF");
        assert!((sample.pdf - queried_pdf).abs() < 1.0e-5);
    }

    #[test]
    fn black_environment_uses_uniform_solid_angle_distribution() {
        let map = PathEnvironmentMap::new(8, 4, vec![[0.0; 3]; 32]).expect("black map");
        assert!(map.uses_uniform_fallback());
        let sample = map
            .sample([0.25, 0.4, 0.6])
            .expect("uniform fallback sample");
        assert!((sample.pdf - 1.0 / (4.0 * std::f32::consts::PI)).abs() < 1.0e-5);
        assert_eq!(sample.radiance, [0.0; 3]);
    }

    #[test]
    fn takes_hdr_import_pixel_storage_and_preserves_source_provenance() {
        let import = HdrEnvironmentMap {
            source_path: PathBuf::from("assets/studio.hdr"),
            width: 2,
            height: 1,
            pixels: vec![[2.0, 1.0, 0.5], [0.1, 0.2, 0.3]],
        };
        let map = PathEnvironmentMap::from_import(import).expect("valid imported HDR");
        assert_eq!(map.width(), 2);
        assert_eq!(map.height(), 1);
        assert_eq!(map.source_path(), Some(Path::new("assets/studio.hdr")));
        assert_eq!(map.pixels()[0], [2.0, 1.0, 0.5]);
    }

    #[test]
    fn rejects_bad_dimensions_pixels_and_directions() {
        assert_eq!(
            PathEnvironmentMap::new(0, 1, vec![]),
            Err(PathEnvironmentError::InvalidDimensions)
        );
        assert_eq!(
            PathEnvironmentMap::new(2, 2, vec![[0.0; 3]]),
            Err(PathEnvironmentError::PixelCountMismatch)
        );
        assert_eq!(
            PathEnvironmentMap::new(1, 1, vec![[-1.0, 0.0, 0.0]]),
            Err(PathEnvironmentError::InvalidRadiance)
        );
        let map = PathEnvironmentMap::new(1, 1, vec![[1.0; 3]]).expect("valid map");
        assert_eq!(
            map.evaluate([0.0; 3]),
            Err(PathEnvironmentError::InvalidSample)
        );
    }
}
