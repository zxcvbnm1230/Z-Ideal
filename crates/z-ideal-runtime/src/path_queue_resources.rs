//! Persistent device-local storage for fixed-index GPU path queues.
use ash::vk;
use thiserror::Error;
use z_ideal_renderer::{
    BufferBarrier, BufferConfig, BufferMemoryLocation, CommandPoolConfig, FenceWaitResult, Ray,
    VulkanBuffer, VulkanCommandPool, VulkanDevice, VulkanError, VulkanQueue,
};

const RAY_STRIDE: u64 = 32;
const THROUGHPUT_STRIDE: u64 = 16;
const RADIANCE_STRIDE: u64 = 16;
const SECONDARY_RAY_STRIDE: u64 = 64;
const PREVIOUS_VERTEX_STRIDE: u64 = 32;
const BOUNCE_SAMPLE_STRIDE: u64 = 16;

/// Errors returned while creating or initializing persistent path-queue storage.
#[derive(Debug, Error)]
pub enum PathQueueResourcesError {
    /// A path queue must have at least one fixed-index slot.
    #[error("path queue resources require a non-zero path count")]
    EmptyQueue,
    /// A planned queue must retain at least one bounce-local sample set.
    #[error("path queue resources require a non-zero bounce sample count")]
    EmptyBounceCount,
    /// A path-count/record-stride product cannot be represented by Vulkan's size type.
    #[error("path queue buffer size overflow")]
    SizeOverflow,
    /// Host allocation for deterministic staging initialization failed.
    #[error("path queue staging allocation failed")]
    AllocationFailed,
    /// Initial ray data must contain exactly one 32-byte record per path.
    #[error("initial ray data does not match the configured path count")]
    InvalidInitialRays,
    /// Primary path initialization must contain exactly one valid ray per queue slot.
    #[error("initial primary paths do not match the configured path count")]
    InvalidPrimaryPaths,
    /// Bounce random input must contain exactly one packet per queue slot.
    #[error("bounce samples do not match the configured path count")]
    InvalidBounceSamples,
    /// A bounce packet contained invalid random values or could not be encoded.
    #[error(transparent)]
    Sampling(#[from] crate::PathSamplingError),
    /// The selected device does not expose a compute-capable queue for upload ordering.
    #[error("path queue staging upload requires a compute-capable queue")]
    NoComputeQueue,
    /// A synchronous upload did not complete before its wait deadline.
    #[error("path queue upload did not complete before the wait deadline")]
    UploadTimeout,
    /// Vulkan resource creation, command recording, or upload failed.
    #[error(transparent)]
    Vulkan(#[from] VulkanError),
}

/// Owns persistent device-local ping-pong ray, throughput, and radiance buffers.
///
/// Construction zero-initializes all storage through one host-visible staging
/// allocation, transfer submission, and transfer-to-compute dependency. The
/// temporary staging allocation and command resources remain alive until the
/// upload fence signals. `write_initial_rays` performs the same explicit,
/// synchronous staging upload for parity slot zero. The caller must ensure that
/// no previously submitted work is still using slot zero before replacing it.
///
/// The bundle does not own descriptors or coordinate later path-tracing
/// submissions. Callers retain the bundle and descriptor leases through every
/// consuming submission and must establish dependencies for later writes.
pub struct VulkanPathQueueResources<'device> {
    device: &'device VulkanDevice,
    path_count: u32,
    ray_buffers: [VulkanBuffer<'device>; 2],
    throughput_buffers: [VulkanBuffer<'device>; 2],
    radiance_buffers: [VulkanBuffer<'device>; 2],
    secondary_rays: VulkanBuffer<'device>,
    bounce_radiance: VulkanBuffer<'device>,
    previous_vertices: VulkanBuffer<'device>,
    bounce_samples: Vec<PathBounceSampleBuffers<'device>>,
}

/// A coherent borrowed view of one ray/throughput/radiance ping-pong slot.
///
/// Keeping these three buffers together makes the parity relationship explicit:
/// a stage must not combine rays from one slot with throughput or accumulated
/// radiance from the other. The view does not own or extend the buffers' GPU
/// execution lifetime; retain the parent [`VulkanPathQueueResources`] through
/// command submission completion.
struct PathBounceSampleBuffers<'device> {
    environment: VulkanBuffer<'device>,
    emissive: VulkanBuffer<'device>,
    bsdf: VulkanBuffer<'device>,
    roulette: VulkanBuffer<'device>,
}

/// Allocates and zero-initializes persistent path storage with one independent
/// random-input buffer set for every planned bounce.
///
/// Use [`VulkanPathQueueResources::new_for_plan`] when recording a complete
/// multi-bounce command stream. Every dispatch then binds immutable samples for
/// its own bounce, avoiding host writes that would race earlier GPU reads.
pub struct PathQueueSlot<'resources, 'device> {
    index: u8,
    rays: &'resources VulkanBuffer<'device>,
    throughput: &'resources VulkanBuffer<'device>,
    radiance: &'resources VulkanBuffer<'device>,
}

impl<'resources, 'device> PathQueueSlot<'resources, 'device> {
    /// Returns this slot's stable ping-pong index (zero or one).
    #[must_use]
    pub const fn index(&self) -> u8 {
        self.index
    }

    /// Ray records for this slot.
    #[must_use]
    pub const fn rays(&self) -> &'resources VulkanBuffer<'device> {
        self.rays
    }

    /// Throughput records for this slot.
    #[must_use]
    pub const fn throughput(&self) -> &'resources VulkanBuffer<'device> {
        self.throughput
    }

    /// Accumulated radiance records for this slot.
    #[must_use]
    pub const fn radiance(&self) -> &'resources VulkanBuffer<'device> {
        self.radiance
    }
}

impl<'device> VulkanPathQueueResources<'device> {
    /// Allocates and zero-initializes fixed-index device-local storage for `path_count` paths.
    pub fn new(
        device: &'device VulkanDevice,
        path_count: u32,
    ) -> Result<Self, PathQueueResourcesError> {
        Self::new_with_bounce_count(device, path_count, 1)
    }

    /// Allocates queue resources with enough independent sample storage for a plan.
    pub fn new_for_plan(
        device: &'device VulkanDevice,
        plan: &crate::PathTraceDispatchPlan,
    ) -> Result<Self, PathQueueResourcesError> {
        let bounce_count = plan
            .max_bounces()
            .checked_add(1)
            .ok_or(PathQueueResourcesError::SizeOverflow)?;
        Self::new_with_bounce_count(device, plan.path_count(), bounce_count)
    }

    /// Allocates `bounce_count` independent sets of deterministic sample inputs.
    pub fn new_with_bounce_count(
        device: &'device VulkanDevice,
        path_count: u32,
        bounce_count: u32,
    ) -> Result<Self, PathQueueResourcesError> {
        if path_count == 0 {
            return Err(PathQueueResourcesError::EmptyQueue);
        }

        if bounce_count == 0 {
            return Err(PathQueueResourcesError::EmptyBounceCount);
        }
        let ray_size = checked_size(path_count, RAY_STRIDE)?;
        let throughput_size = checked_size(path_count, THROUGHPUT_STRIDE)?;
        let radiance_size = checked_size(path_count, RADIANCE_STRIDE)?;
        let secondary_ray_size = checked_size(path_count, SECONDARY_RAY_STRIDE)?;
        let previous_vertex_size = checked_size(path_count, PREVIOUS_VERTEX_STRIDE)?;
        let bounce_sample_size = checked_size(path_count, BOUNCE_SAMPLE_STRIDE)?;
        let base_sizes = [
            ray_size,
            ray_size,
            throughput_size,
            throughput_size,
            radiance_size,
            radiance_size,
            secondary_ray_size,
            radiance_size,
            previous_vertex_size,
        ];
        let sample_size_count = usize::try_from(bounce_count)
            .ok()
            .and_then(|count| count.checked_mul(4))
            .ok_or(PathQueueResourcesError::SizeOverflow)?;
        let total_count = base_sizes
            .len()
            .checked_add(sample_size_count)
            .ok_or(PathQueueResourcesError::SizeOverflow)?;
        let mut sizes = Vec::new();
        sizes
            .try_reserve_exact(total_count)
            .map_err(|_| PathQueueResourcesError::AllocationFailed)?;
        sizes.extend_from_slice(&base_sizes);
        sizes.resize(total_count, bounce_sample_size);
        let mut offsets = Vec::new();
        offsets
            .try_reserve_exact(total_count)
            .map_err(|_| PathQueueResourcesError::AllocationFailed)?;
        let mut staging_size = 0_u64;
        for size in &sizes {
            offsets.push(staging_size);
            staging_size = staging_size
                .checked_add(*size)
                .ok_or(PathQueueResourcesError::SizeOverflow)?;
        }
        let zero_data = zero_bytes(staging_size)?;
        let mut staging = VulkanBuffer::new(
            device,
            BufferConfig {
                size: staging_size,
                usage: vk::BufferUsageFlags::TRANSFER_SRC,
                memory: BufferMemoryLocation::Upload,
            },
        )?;
        staging.write(0, &zero_data)?;

        let ray_buffers = [
            create_device_buffer(device, ray_size)?,
            create_device_buffer(device, ray_size)?,
        ];
        let throughput_buffers = [
            create_device_buffer(device, throughput_size)?,
            create_device_buffer(device, throughput_size)?,
        ];
        let radiance_buffers = [
            create_device_buffer(device, radiance_size)?,
            create_device_buffer(device, radiance_size)?,
        ];
        let secondary_rays = create_device_buffer(device, secondary_ray_size)?;
        let bounce_radiance = create_device_buffer(device, radiance_size)?;
        let previous_vertices = create_device_buffer(device, previous_vertex_size)?;
        let mut bounce_samples = Vec::new();
        bounce_samples
            .try_reserve_exact(bounce_count as usize)
            .map_err(|_| PathQueueResourcesError::AllocationFailed)?;
        for _ in 0..bounce_count {
            bounce_samples.push(PathBounceSampleBuffers {
                environment: create_device_buffer(device, bounce_sample_size)?,
                emissive: create_device_buffer(device, bounce_sample_size)?,
                bsdf: create_device_buffer(device, bounce_sample_size)?,
                roulette: create_device_buffer(device, bounce_sample_size)?,
            });
        }
        let mut destinations = Vec::new();
        destinations
            .try_reserve_exact(total_count)
            .map_err(|_| PathQueueResourcesError::AllocationFailed)?;
        destinations.extend([
            &ray_buffers[0],
            &ray_buffers[1],
            &throughput_buffers[0],
            &throughput_buffers[1],
            &radiance_buffers[0],
            &radiance_buffers[1],
            &secondary_rays,
            &bounce_radiance,
            &previous_vertices,
        ]);
        for samples in &bounce_samples {
            destinations.extend([
                &samples.environment,
                &samples.emissive,
                &samples.bsdf,
                &samples.roulette,
            ]);
        }
        submit_buffer_upload(device, &staging, &destinations, &offsets, &sizes)?;

        Ok(Self {
            device,
            path_count,
            ray_buffers,
            throughput_buffers,
            radiance_buffers,
            secondary_rays,
            bounce_radiance,
            previous_vertices,
            bounce_samples,
        })
    }

    /// Number of stable path slots in every owned buffer.
    #[must_use]
    pub const fn path_count(&self) -> u32 {
        self.path_count
    }

    /// Returns rays, throughput, and accumulated radiance as one parity-checked view.
    ///
    /// Prefer this method when binding a stage that consumes multiple members of
    /// the active path queue. An invalid slot returns `None` rather than allowing
    /// the three resources to be selected independently.
    #[must_use]
    pub fn slot(&self, index: u8) -> Option<PathQueueSlot<'_, 'device>> {
        let index_usize = usize::from(index);
        Some(PathQueueSlot {
            index,
            rays: self.ray_buffers.get(index_usize)?,
            throughput: self.throughput_buffers.get(index_usize)?,
            radiance: self.radiance_buffers.get(index_usize)?,
        })
    }

    /// Ray buffer for planner parity slot zero or one.
    #[must_use]
    pub fn ray_buffer(&self, slot: u8) -> Option<&VulkanBuffer<'device>> {
        self.ray_buffers.get(usize::from(slot))
    }

    /// Throughput buffer for planner parity slot zero or one.
    #[must_use]
    pub fn throughput_buffer(&self, slot: u8) -> Option<&VulkanBuffer<'device>> {
        self.throughput_buffers.get(usize::from(slot))
    }

    /// Accumulated path-radiance buffer for planner parity slot zero or one.
    #[must_use]
    pub fn radiance_buffer(&self, slot: u8) -> Option<&VulkanBuffer<'device>> {
        self.radiance_buffers.get(usize::from(slot))
    }

    /// Per-path secondary-ray records written by the BSDF continuation stage.
    #[must_use]
    pub const fn secondary_rays(&self) -> &VulkanBuffer<'device> {
        &self.secondary_rays
    }

    /// Previous surface positions and BSDF proposal PDFs for the active path rays.
    /// Primary-ray records begin at zero; each secondary-bounce dispatch writes
    /// the state consumed by MIS stages on the next iteration.
    #[must_use]
    pub const fn previous_vertices(&self) -> &VulkanBuffer<'device> {
        &self.previous_vertices
    }

    /// Number of independently retained bounce sample sets.
    #[must_use]
    pub fn bounce_sample_count(&self) -> u32 {
        self.bounce_samples.len() as u32
    }

    /// Environment proposal random inputs for a zero-based bounce.
    #[must_use]
    pub fn environment_samples_for_bounce(&self, bounce: u32) -> Option<&VulkanBuffer<'device>> {
        self.bounce_samples
            .get(bounce as usize)
            .map(|samples| &samples.environment)
    }

    /// Emissive proposal random inputs for a zero-based bounce.
    #[must_use]
    pub fn emissive_samples_for_bounce(&self, bounce: u32) -> Option<&VulkanBuffer<'device>> {
        self.bounce_samples
            .get(bounce as usize)
            .map(|samples| &samples.emissive)
    }

    /// BSDF continuation random inputs for a zero-based bounce.
    #[must_use]
    pub fn bsdf_samples_for_bounce(&self, bounce: u32) -> Option<&VulkanBuffer<'device>> {
        self.bounce_samples
            .get(bounce as usize)
            .map(|samples| &samples.bsdf)
    }

    /// Russian-roulette random inputs for a zero-based bounce.
    #[must_use]
    pub fn roulette_samples_for_bounce(&self, bounce: u32) -> Option<&VulkanBuffer<'device>> {
        self.bounce_samples
            .get(bounce as usize)
            .map(|samples| &samples.roulette)
    }

    /// Compatibility accessor for the first bounce's environment random inputs.
    #[must_use]
    pub fn environment_samples(&self) -> &VulkanBuffer<'device> {
        &self.bounce_samples[0].environment
    }

    /// Compatibility accessor for the first bounce's emissive random inputs.
    #[must_use]
    pub fn emissive_samples(&self) -> &VulkanBuffer<'device> {
        &self.bounce_samples[0].emissive
    }

    /// Compatibility accessor for the first bounce's BSDF random inputs.
    #[must_use]
    pub fn bsdf_samples(&self) -> &VulkanBuffer<'device> {
        &self.bounce_samples[0].bsdf
    }

    /// Compatibility accessor for the first bounce's roulette random inputs.
    #[must_use]
    pub fn roulette_samples(&self) -> &VulkanBuffer<'device> {
        &self.bounce_samples[0].roulette
    }

    /// Uploads the fixed random packet for every path slot into bounce zero.
    ///
    /// Four independently bindable device-local vec4 arrays are populated by
    /// one staging allocation and one ordered transfer submission. Prefer
    /// [`Self::write_bounce_samples_for_bounce`] for multi-bounce plans.
    pub fn write_bounce_samples(
        &mut self,
        samples: &[crate::PathBounceSamples],
    ) -> Result<(), PathQueueResourcesError> {
        self.write_bounce_samples_for_bounce(0, samples)
    }

    /// Uploads samples into the independently owned buffers for `bounce_index`.
    pub fn write_bounce_samples_for_bounce(
        &mut self,
        bounce_index: u32,
        samples: &[crate::PathBounceSamples],
    ) -> Result<(), PathQueueResourcesError> {
        if u32::try_from(samples.len()).ok() != Some(self.path_count) {
            return Err(PathQueueResourcesError::InvalidBounceSamples);
        }
        let destinations_for_bounce = self
            .bounce_samples
            .get(bounce_index as usize)
            .ok_or(PathQueueResourcesError::InvalidBounceSamples)?;
        let encoded = crate::encode_path_bounce_sample_buffers(samples)?;
        let size = checked_size(self.path_count, BOUNCE_SAMPLE_STRIDE)?;
        let total_size = size
            .checked_mul(4)
            .ok_or(PathQueueResourcesError::SizeOverflow)?;
        let total_length =
            usize::try_from(total_size).map_err(|_| PathQueueResourcesError::SizeOverflow)?;
        let mut staging_bytes = Vec::new();
        staging_bytes
            .try_reserve_exact(total_length)
            .map_err(|_| PathQueueResourcesError::AllocationFailed)?;
        for bytes in [
            &encoded.environment,
            &encoded.emissive,
            &encoded.bsdf,
            &encoded.roulette,
        ] {
            staging_bytes.extend_from_slice(bytes);
        }
        let mut staging = VulkanBuffer::new(
            self.device,
            BufferConfig {
                size: total_size,
                usage: vk::BufferUsageFlags::TRANSFER_SRC,
                memory: BufferMemoryLocation::Upload,
            },
        )?;
        staging.write(0, &staging_bytes)?;
        let destinations = [
            &destinations_for_bounce.environment,
            &destinations_for_bounce.emissive,
            &destinations_for_bounce.bsdf,
            &destinations_for_bounce.roulette,
        ];
        submit_buffer_upload(
            self.device,
            &staging,
            &destinations,
            &[0, size, size * 2, size * 3],
            &[size; 4],
        )
    }

    /// Generates and uploads the deterministic random packet into its bounce-owned buffers.
    ///
    /// `sample_index` identifies the progressive sample for each fixed path slot;
    /// `bounce_index` is zero-based and follows the CPU reference sampler stream.
    /// Each bounce has distinct buffers, so all uploads may finish before one
    /// complete multi-bounce command buffer is submitted.
    pub fn generate_and_write_bounce_samples(
        &mut self,
        sample_index: u32,
        bounce_index: u32,
    ) -> Result<(), PathQueueResourcesError> {
        let samples =
            crate::generate_path_bounce_samples(self.path_count, sample_index, bounce_index)?;
        self.write_bounce_samples_for_bounce(bounce_index, &samples)
    }

    /// Per-path current-bounce radiance consumed by the queue-advance stage.
    #[must_use]
    pub const fn bounce_radiance(&self) -> &VulkanBuffer<'device> {
        &self.bounce_radiance
    }

    /// Uploads the initial 32-byte ray records into parity slot zero using staging memory.
    ///
    /// This method submits a transfer and waits for its fence before returning,
    /// so the temporary staging buffer and command pool cannot be destroyed while
    /// the copy is in flight. It must be called before recording work that reads
    /// slot zero, and not while earlier work can still access that slot.
    pub fn write_initial_rays(&mut self, records: &[u8]) -> Result<(), PathQueueResourcesError> {
        let expected = checked_size(self.path_count, RAY_STRIDE)?;
        if u64::try_from(records.len()).ok() != Some(expected) {
            return Err(PathQueueResourcesError::InvalidInitialRays);
        }
        let mut staging = VulkanBuffer::new(
            self.device,
            BufferConfig {
                size: expected,
                usage: vk::BufferUsageFlags::TRANSFER_SRC,
                memory: BufferMemoryLocation::Upload,
            },
        )?;
        staging.write(0, records)?;
        let destination = [&self.ray_buffers[0]];
        submit_buffer_upload(self.device, &staging, &destination, &[0], &[expected])
    }

    /// Initializes the first path queue with camera rays, unit throughput, and
    /// zero accumulated radiance in one ordered upload.
    ///
    /// Initializing only the ray buffer is insufficient: every contribution is
    /// multiplied by path throughput, which must begin at one. The upload waits
    /// for its fence and must not overlap work referencing parity slot zero.
    pub fn write_primary_paths(&mut self, rays: &[Ray]) -> Result<(), PathQueueResourcesError> {
        let records = encode_primary_path_records(self.path_count, rays)?;
        let ray_size = checked_size(self.path_count, RAY_STRIDE)?;
        let throughput_size = checked_size(self.path_count, THROUGHPUT_STRIDE)?;
        let radiance_size = checked_size(self.path_count, RADIANCE_STRIDE)?;
        let previous_vertex_size = checked_size(self.path_count, PREVIOUS_VERTEX_STRIDE)?;
        let throughput_offset = ray_size;
        let radiance_offset = throughput_offset
            .checked_add(throughput_size)
            .ok_or(PathQueueResourcesError::SizeOverflow)?;
        let previous_vertex_offset = radiance_offset
            .checked_add(radiance_size)
            .ok_or(PathQueueResourcesError::SizeOverflow)?;
        let staging_size = previous_vertex_offset
            .checked_add(previous_vertex_size)
            .ok_or(PathQueueResourcesError::SizeOverflow)?;

        let mut staging = VulkanBuffer::new(
            self.device,
            BufferConfig {
                size: staging_size,
                usage: vk::BufferUsageFlags::TRANSFER_SRC,
                memory: BufferMemoryLocation::Upload,
            },
        )?;
        staging.write(0, &records)?;
        let destinations = [
            &self.ray_buffers[0],
            &self.throughput_buffers[0],
            &self.radiance_buffers[0],
            &self.previous_vertices,
        ];
        submit_buffer_upload(
            self.device,
            &staging,
            &destinations,
            &[
                0,
                throughput_offset,
                radiance_offset,
                previous_vertex_offset,
            ],
            &[
                ray_size,
                throughput_size,
                radiance_size,
                previous_vertex_size,
            ],
        )
    }
}

fn encode_primary_path_records(
    path_count: u32,
    rays: &[Ray],
) -> Result<Vec<u8>, PathQueueResourcesError> {
    if u32::try_from(rays.len()).ok() != Some(path_count) {
        return Err(PathQueueResourcesError::InvalidPrimaryPaths);
    }
    let ray_size = checked_size(path_count, RAY_STRIDE)?;
    let throughput_size = checked_size(path_count, THROUGHPUT_STRIDE)?;
    let radiance_size = checked_size(path_count, RADIANCE_STRIDE)?;
    let previous_vertex_size = checked_size(path_count, PREVIOUS_VERTEX_STRIDE)?;
    let total_size = ray_size
        .checked_add(throughput_size)
        .and_then(|size| size.checked_add(radiance_size))
        .and_then(|size| size.checked_add(previous_vertex_size))
        .ok_or(PathQueueResourcesError::SizeOverflow)?;
    let total_length =
        usize::try_from(total_size).map_err(|_| PathQueueResourcesError::SizeOverflow)?;
    let mut records = Vec::new();
    records
        .try_reserve_exact(total_length)
        .map_err(|_| PathQueueResourcesError::AllocationFailed)?;

    for ray in rays {
        let ray = crate::GpuRay::from(*ray);
        for value in ray.origin_min.into_iter().chain(ray.direction_max) {
            records.extend_from_slice(&value.to_ne_bytes());
        }
    }
    for _ in 0..path_count {
        for value in [1.0_f32, 1.0, 1.0, 0.0] {
            records.extend_from_slice(&value.to_ne_bytes());
        }
    }
    records.resize(total_length, 0);
    Ok(records)
}

fn checked_size(path_count: u32, stride: u64) -> Result<u64, PathQueueResourcesError> {
    u64::from(path_count)
        .checked_mul(stride)
        .ok_or(PathQueueResourcesError::SizeOverflow)
}

fn zero_bytes(size: u64) -> Result<Vec<u8>, PathQueueResourcesError> {
    let length = usize::try_from(size).map_err(|_| PathQueueResourcesError::SizeOverflow)?;
    let mut bytes = Vec::new();
    bytes
        .try_reserve_exact(length)
        .map_err(|_| PathQueueResourcesError::AllocationFailed)?;
    bytes.resize(length, 0);
    Ok(bytes)
}

fn create_device_buffer<'device>(
    device: &'device VulkanDevice,
    size: u64,
) -> Result<VulkanBuffer<'device>, PathQueueResourcesError> {
    Ok(VulkanBuffer::new(
        device,
        BufferConfig {
            size,
            usage: vk::BufferUsageFlags::STORAGE_BUFFER | vk::BufferUsageFlags::TRANSFER_DST,
            memory: BufferMemoryLocation::DeviceLocal,
        },
    )?)
}

fn submit_buffer_upload<'device>(
    device: &'device VulkanDevice,
    staging: &VulkanBuffer<'device>,
    destinations: &[&VulkanBuffer<'device>],
    offsets: &[u64],
    sizes: &[u64],
) -> Result<(), PathQueueResourcesError> {
    if destinations.is_empty()
        || destinations.len() != offsets.len()
        || destinations.len() != sizes.len()
    {
        return Err(PathQueueResourcesError::SizeOverflow);
    }
    let queue = VulkanQueue::compute(device).ok_or(PathQueueResourcesError::NoComputeQueue)?;
    let pool = VulkanCommandPool::new_for_queue(device, &queue, CommandPoolConfig::default())?;
    let mut command_buffer = pool.allocate_primary()?;
    let mut recording = command_buffer.begin(vk::CommandBufferUsageFlags::ONE_TIME_SUBMIT)?;
    let mut barriers = Vec::new();
    barriers
        .try_reserve_exact(destinations.len())
        .map_err(|_| PathQueueResourcesError::AllocationFailed)?;
    for ((destination, offset), size) in destinations.iter().zip(offsets).zip(sizes) {
        recording.copy_buffer(
            staging,
            destination,
            &[vk::BufferCopy {
                src_offset: *offset,
                dst_offset: 0,
                size: *size,
            }],
        )?;
        barriers.push(BufferBarrier {
            buffer: destination,
            source_access: vk::AccessFlags::TRANSFER_WRITE,
            destination_access: vk::AccessFlags::SHADER_READ | vk::AccessFlags::SHADER_WRITE,
            offset: 0,
            size: vk::WHOLE_SIZE,
        });
    }
    recording.pipeline_barrier(
        vk::PipelineStageFlags::TRANSFER,
        vk::PipelineStageFlags::COMPUTE_SHADER,
        vk::DependencyFlags::empty(),
        &barriers,
        &[],
    )?;
    let executable = recording.end()?;
    let mut submission = queue.submit(executable, &[], &[], &[])?;
    if submission.wait(u64::MAX)? != FenceWaitResult::Signaled {
        return Err(PathQueueResourcesError::UploadTimeout);
    }
    drop(submission);
    drop(pool);
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn primary_path_upload_encodes_rays_unit_throughput_and_zero_radiance() {
        let first =
            Ray::new([1.0, 2.0, 3.0], [0.0, 0.0, -1.0], 0.01, 50.0).expect("valid primary ray");
        let second =
            Ray::new([-1.0, 0.0, 2.0], [0.0, 1.0, 0.0], 0.02, 25.0).expect("valid primary ray");
        let records = encode_primary_path_records(2, &[first, second])
            .expect("encode complete primary path state");

        assert_eq!(
            records.len(),
            2 * (RAY_STRIDE + THROUGHPUT_STRIDE + RADIANCE_STRIDE + PREVIOUS_VERTEX_STRIDE)
                as usize
        );
        let read_f32 = |offset: usize| {
            f32::from_ne_bytes(records[offset..offset + 4].try_into().expect("f32 bytes"))
        };
        assert_eq!(
            &records[0..16],
            &[0, 0, 128, 63, 0, 0, 0, 64, 0, 0, 64, 64, 10, 215, 35, 60,]
        );
        assert_eq!(read_f32(32), -1.0);
        assert_eq!(read_f32(36), 0.0);
        assert_eq!(read_f32(40), 2.0);
        assert_eq!(read_f32(44), 0.02);
        for offset in [64, 80] {
            assert_eq!(
                &records[offset..offset + 16],
                &[0, 0, 128, 63, 0, 0, 128, 63, 0, 0, 128, 63, 0, 0, 0, 0,]
            );
        }
        assert_eq!(&records[96..160], &[0; 64]);
        assert_eq!(read_f32(12), 0.01);
    }

    #[test]
    fn primary_path_upload_rejects_a_ray_count_mismatch() {
        let ray = Ray::new([0.0; 3], [0.0, 0.0, -1.0], 0.0, 10.0).expect("valid primary ray");
        assert!(matches!(
            encode_primary_path_records(2, &[ray]),
            Err(PathQueueResourcesError::InvalidPrimaryPaths)
        ));
    }

    #[test]
    fn computes_each_record_array_size_with_checked_arithmetic() {
        assert_eq!(checked_size(7, RAY_STRIDE).expect("ray size"), 224);
        assert_eq!(
            checked_size(7, SECONDARY_RAY_STRIDE).expect("secondary ray size"),
            448
        );
        assert_eq!(
            checked_size(7, THROUGHPUT_STRIDE).expect("throughput size"),
            112
        );
        assert_eq!(
            checked_size(7, RADIANCE_STRIDE).expect("radiance size"),
            112
        );
        assert_eq!(
            checked_size(u32::MAX, SECONDARY_RAY_STRIDE).expect("maximum path size"),
            274_877_906_880
        );
    }

    #[test]
    fn zero_initialization_has_exact_requested_length() {
        assert_eq!(zero_bytes(5).expect("small allocation"), [0; 5]);
    }
}
