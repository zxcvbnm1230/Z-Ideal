//! Z Ideal packaged-game process entry point.
#![forbid(unsafe_code)]

use std::{
    collections::{BTreeMap, BTreeSet},
    env, fs,
    io::Read,
    path::{Path, PathBuf},
    process::ExitCode,
    time::{Duration, Instant},
};

use winit::{
    event::WindowEvent,
    event_loop::{ActiveEventLoop, ControlFlow},
    window::{Window, WindowId},
};
use z_ideal_assets::{
    AssetCache, AssetId, AssetKind, AssetUri, GltfImport, GltfImportOptions, GltfImporter,
    ImportedMaterial, MaterialAlphaMode,
};
use z_ideal_math::PerspectiveCamera;
use z_ideal_platform::{
    PlatformApplication, PlatformError, PlatformEventLoop, WindowConfig, create_window,
};
use z_ideal_renderer::{
    SwapchainConfig, VulkanConfig, VulkanDevice, VulkanWindowRenderer, WindowFrameResult,
};
use z_ideal_runtime::{
    GltfMaterialTextureCache, GltfMaterialTextureSet, PbrEnvironment, RenderSceneSnapshot,
    RuntimeScriptPackage, RuntimeSimulation, RuntimeSimulationConfig, VulkanSceneMeshes,
    extract_render_scene, render_pbr_window_frame, render_vulkan_material_texture_upload_frame,
};
use z_ideal_scene::Entity;

const MAX_RUNTIME_SCENE_BYTES: usize = 64 * 1024 * 1024;
const MAX_RUNTIME_SCENE_ASSETS: usize = 256;
const MAX_RUNTIME_IMPORTED_PAYLOAD_BYTES: usize = 512 * 1024 * 1024;

fn runtime_gltf_import_options() -> GltfImportOptions {
    GltfImportOptions {
        max_external_resource_bytes: 64 * 1024 * 1024,
        max_total_external_resource_bytes: 128 * 1024 * 1024,
        max_decoded_image_bytes: 128 * 1024 * 1024,
        max_total_decoded_image_bytes: 128 * 1024 * 1024,
        ..GltfImportOptions::default()
    }
}

fn add_runtime_payload_bytes(current: usize, additional: usize) -> Result<usize, String> {
    let total = current
        .checked_add(additional)
        .ok_or_else(|| "runtime scene imported payload byte count overflowed usize".to_owned())?;
    if total > MAX_RUNTIME_IMPORTED_PAYLOAD_BYTES {
        return Err(format!(
            "runtime scene imported payload exceeds the {}-byte aggregate limit",
            MAX_RUNTIME_IMPORTED_PAYLOAD_BYTES
        ));
    }
    Ok(total)
}

fn imported_payload_bytes(import: &GltfImport) -> Result<usize, String> {
    let mut total = 0_usize;
    let mut add = |bytes: usize| -> Result<(), String> {
        total = total
            .checked_add(bytes)
            .ok_or_else(|| "imported glTF payload byte count overflowed usize".to_owned())?;
        Ok(())
    };
    for image in &import.images {
        add(image.pixels.len())?;
    }
    for mesh in &import.meshes {
        for primitive in &mesh.primitives {
            add(primitive
                .positions
                .len()
                .saturating_mul(std::mem::size_of::<[f32; 3]>()))?;
            add(primitive.normals.as_ref().map_or(0, |values| {
                values.len().saturating_mul(std::mem::size_of::<[f32; 3]>())
            }))?;
            add(primitive.tangents.as_ref().map_or(0, |values| {
                values.len().saturating_mul(std::mem::size_of::<[f32; 4]>())
            }))?;
            add(primitive.tex_coords_0.as_ref().map_or(0, |values| {
                values.len().saturating_mul(std::mem::size_of::<[f32; 2]>())
            }))?;
            add(primitive.tex_coords_1.as_ref().map_or(0, |values| {
                values.len().saturating_mul(std::mem::size_of::<[f32; 2]>())
            }))?;
            add(primitive
                .indices
                .len()
                .saturating_mul(std::mem::size_of::<u32>()))?;
        }
    }
    Ok(total)
}

fn read_scene_source(path: &Path) -> Result<String, String> {
    let file = fs::File::open(path)
        .map_err(|error| format!("could not open scene {}: {error}", path.display()))?;
    read_scene_bytes(file, MAX_RUNTIME_SCENE_BYTES)
        .map_err(|error| format!("scene {}: {error}", path.display()))
}

fn read_scene_bytes<R: Read>(reader: R, max_bytes: usize) -> Result<String, String> {
    let mut bytes = Vec::new();
    reader
        .take((max_bytes as u64).saturating_add(1))
        .read_to_end(&mut bytes)
        .map_err(|error| format!("could not read scene bytes: {error}"))?;
    if bytes.len() > max_bytes {
        return Err(format!("scene exceeds the {max_bytes}-byte runtime limit"));
    }
    String::from_utf8(bytes).map_err(|error| format!("scene is not valid UTF-8: {error}"))
}

#[derive(Debug, Default, PartialEq, Eq)]
struct LaunchConfig {
    scene: Option<PathBuf>,
    scripts: Option<PathBuf>,
    audio: Option<PathBuf>,
    package: Option<PathBuf>,
    validate_package: Option<PathBuf>,
    profile_frames: bool,
}

impl LaunchConfig {
    fn parse(args: impl IntoIterator<Item = std::ffi::OsString>) -> Result<Self, String> {
        let mut config = Self::default();
        let mut args = args.into_iter();
        while let Some(option) = args.next() {
            let name = option
                .to_str()
                .ok_or_else(|| "runtime options must be valid UTF-8".to_owned())?;
            if name == "--profile-frames" {
                if config.profile_frames {
                    return Err("duplicate runtime option: --profile-frames".to_owned());
                }
                config.profile_frames = true;
                continue;
            }
            let value = args
                .next()
                .ok_or_else(|| format!("missing value for {name}"))?;
            let target = match name {
                "--scene" => &mut config.scene,
                "--scripts" => &mut config.scripts,
                "--audio" => &mut config.audio,
                "--package" => &mut config.package,
                "--validate-package" => &mut config.validate_package,
                _ => return Err(format!("unknown runtime option: {name}")),
            };
            if target.replace(PathBuf::from(value)).is_some() {
                return Err(format!("duplicate runtime option: {name}"));
            }
        }
        if config.package.is_some()
            && (config.scene.is_some() || config.scripts.is_some() || config.audio.is_some())
        {
            return Err(
                "--package cannot be combined with --scene, --scripts, or --audio".to_owned(),
            );
        }
        if config.validate_package.is_some()
            && (config.scene.is_some()
                || config.scripts.is_some()
                || config.audio.is_some()
                || config.package.is_some()
                || config.profile_frames)
        {
            return Err(
                "--validate-package cannot be combined with --package, --scene, --scripts, --audio, or --profile-frames"
                    .to_owned(),
            );
        }
        Ok(config)
    }
}

#[derive(Debug)]
struct ResolvedGamePackage {
    scene_path: PathBuf,
    scripts_path: Option<PathBuf>,
    audio_path: Option<PathBuf>,
    game_name: String,
    file_count: usize,
}

fn validate_game_package_target(target_os: &str, target_arch: &str) -> Result<(), String> {
    let current_os = std::env::consts::OS;
    let current_arch = std::env::consts::ARCH;
    if target_os != current_os || target_arch != current_arch {
        return Err(format!(
            "game package targets {target_os}/{target_arch}, but this runtime is {current_os}/{current_arch}"
        ));
    }
    Ok(())
}

fn resolve_game_package(package_directory: &Path) -> Result<ResolvedGamePackage, String> {
    let manifest = z_ideal_assets::GamePackageManifest::load(package_directory)
        .map_err(|error| format!("game package verification failed: {error}"))?;
    validate_game_package_target(&manifest.target_os, &manifest.target_arch)?;
    let package_root = package_directory.canonicalize().map_err(|error| {
        format!(
            "could not resolve verified game package {}: {error}",
            package_directory.display()
        )
    })?;
    Ok(ResolvedGamePackage {
        scene_path: package_root.join(&manifest.entry_scene),
        scripts_path: manifest
            .scripts_package
            .as_ref()
            .map(|scripts| package_root.join(scripts)),
        audio_path: manifest
            .audio_package
            .as_ref()
            .map(|audio| package_root.join(audio)),
        game_name: manifest.game_name,
        file_count: manifest.files.len(),
    })
}

fn load_scene_assets(
    project_root: &Path,
    world: &z_ideal_scene::World,
) -> Result<AssetCache<GltfImport>, String> {
    let project_root = project_root.canonicalize().map_err(|error| {
        format!(
            "could not resolve project asset root {}: {error}",
            project_root.display()
        )
    })?;
    let mut cache = AssetCache::new();
    let mut total_payload_bytes = 0_usize;
    let mut uris = std::collections::BTreeSet::new();
    for entity in world.entities() {
        if let Some(instance) = world.get::<z_ideal_runtime::GltfMeshInstance>(entity) {
            uris.insert(instance.source_uri.clone());
        }
    }
    if uris.len() > MAX_RUNTIME_SCENE_ASSETS {
        return Err(format!(
            "runtime scene references {} unique glTF assets; limit is {MAX_RUNTIME_SCENE_ASSETS}",
            uris.len()
        ));
    }
    for uri in uris {
        let source_path = project_root.join(uri.as_str());
        let canonical_source = source_path.canonicalize().map_err(|error| {
            format!(
                "could not resolve scene asset {}: {error}",
                source_path.display()
            )
        })?;
        if !canonical_source.starts_with(&project_root) {
            return Err(format!(
                "scene asset {} resolves outside project root {}",
                canonical_source.display(),
                project_root.display()
            ));
        }
        let import =
            GltfImporter::import_with_options(&canonical_source, runtime_gltf_import_options())
                .map_err(|error| format!("could not import scene asset {}: {error}", uri))?;
        let payload_bytes = imported_payload_bytes(&import)?;
        total_payload_bytes = add_runtime_payload_bytes(total_payload_bytes, payload_bytes)?;
        let id = AssetId::from_uri(AssetKind::Mesh, &uri);
        cache
            .insert(id, import)
            .map_err(|error| format!("could not cache scene asset {uri}: {error}"))?;
        tracing::info!(
            asset = %uri,
            payload_bytes,
            total_payload_bytes,
            "imported scene glTF asset"
        );
    }
    Ok(cache)
}

fn scene_project_root(scene_path: &Path) -> &Path {
    scene_path
        .parent()
        .filter(|parent| !parent.as_os_str().is_empty())
        .unwrap_or_else(|| Path::new("."))
}

fn default_gltf_material() -> ImportedMaterial {
    ImportedMaterial {
        name: Some("runtime-default".to_owned()),
        base_color_factor: [1.0, 1.0, 1.0, 1.0],
        metallic_factor: 0.0,
        roughness_factor: 1.0,
        base_color_texture: None,
        base_color_tex_coord: 0,
        metallic_roughness_texture: None,
        metallic_roughness_tex_coord: 0,
        normal_texture: None,
        normal_tex_coord: 0,
        normal_scale: 1.0,
        occlusion_texture: None,
        occlusion_tex_coord: 0,
        occlusion_strength: 1.0,
        emissive_texture: None,
        emissive_tex_coord: 0,
        emissive_factor: [0.0, 0.0, 0.0],
        alpha_mode: MaterialAlphaMode::Opaque,
        alpha_cutoff: 0.5,
        double_sided: false,
    }
}

fn select_render_camera(world: &z_ideal_scene::World) -> Option<Entity> {
    world
        .entities_with::<PerspectiveCamera>()
        .into_iter()
        .next()
}

#[derive(Clone, Copy, Debug, Default)]
struct FrameTimingSample {
    frame_interval: Duration,
    simulation_elapsed: Duration,
    render_elapsed: Duration,
    frame_work_elapsed: Duration,
    gpu_render_elapsed: Option<Duration>,
}

#[derive(Debug, Default)]
struct FrameTimingWindow {
    samples: Vec<FrameTimingSample>,
}

#[derive(Clone, Copy, Debug, Default, PartialEq)]
struct DurationDistribution {
    p50_ms: f64,
    p95_ms: f64,
    max_ms: f64,
    mean_ms: f64,
}

impl FrameTimingWindow {
    const CAPACITY: usize = 300;

    fn record(&mut self, sample: FrameTimingSample) -> bool {
        self.samples.push(sample);
        self.samples.len() >= Self::CAPACITY
    }

    fn report_and_clear(&mut self) {
        if self.samples.is_empty() {
            return;
        }
        let frame_interval =
            duration_distribution(self.samples.iter().map(|sample| sample.frame_interval));
        let simulation_elapsed =
            duration_distribution(self.samples.iter().map(|sample| sample.simulation_elapsed));
        let render_elapsed =
            duration_distribution(self.samples.iter().map(|sample| sample.render_elapsed));
        let frame_work_elapsed =
            duration_distribution(self.samples.iter().map(|sample| sample.frame_work_elapsed));
        let gpu_samples: Vec<_> = self
            .samples
            .iter()
            .filter_map(|sample| sample.gpu_render_elapsed)
            .collect();
        let gpu_render_elapsed =
            (!gpu_samples.is_empty()).then(|| duration_distribution(gpu_samples.iter().copied()));
        tracing::info!(
            samples = self.samples.len(),
            frame_interval_p50_ms = frame_interval.p50_ms,
            frame_interval_p95_ms = frame_interval.p95_ms,
            frame_interval_max_ms = frame_interval.max_ms,
            frame_interval_mean_ms = frame_interval.mean_ms,
            simulation_elapsed_p50_ms = simulation_elapsed.p50_ms,
            simulation_elapsed_p95_ms = simulation_elapsed.p95_ms,
            simulation_elapsed_max_ms = simulation_elapsed.max_ms,
            simulation_elapsed_mean_ms = simulation_elapsed.mean_ms,
            render_elapsed_p50_ms = render_elapsed.p50_ms,
            render_elapsed_p95_ms = render_elapsed.p95_ms,
            render_elapsed_max_ms = render_elapsed.max_ms,
            render_elapsed_mean_ms = render_elapsed.mean_ms,
            frame_work_elapsed_p50_ms = frame_work_elapsed.p50_ms,
            frame_work_elapsed_p95_ms = frame_work_elapsed.p95_ms,
            frame_work_elapsed_max_ms = frame_work_elapsed.max_ms,
            frame_work_elapsed_mean_ms = frame_work_elapsed.mean_ms,
            gpu_timestamp_samples = gpu_samples.len(),
            gpu_render_elapsed_p50_ms = gpu_render_elapsed.map(|value| value.p50_ms),
            gpu_render_elapsed_p95_ms = gpu_render_elapsed.map(|value| value.p95_ms),
            gpu_render_elapsed_max_ms = gpu_render_elapsed.map(|value| value.max_ms),
            gpu_render_elapsed_mean_ms = gpu_render_elapsed.map(|value| value.mean_ms),
            "runtime frame profile window (host elapsed time; optional GPU timestamp; host may include presentation wait)"
        );
        self.samples.clear();
    }
}

fn duration_distribution(values: impl Iterator<Item = Duration>) -> DurationDistribution {
    let mut values: Vec<_> = values.collect();
    if values.is_empty() {
        return DurationDistribution::default();
    }
    values.sort_unstable();
    let total: Duration = values.iter().copied().sum();
    let percentile_index = |percentile: usize| {
        values
            .len()
            .saturating_mul(percentile)
            .div_ceil(100)
            .saturating_sub(1)
    };
    let milliseconds = |duration: Duration| duration.as_secs_f64() * 1_000.0;
    DurationDistribution {
        p50_ms: milliseconds(values[percentile_index(50)]),
        p95_ms: milliseconds(values[percentile_index(95)]),
        max_ms: milliseconds(*values.last().expect("non-empty duration samples")),
        mean_ms: milliseconds(total) / values.len() as f64,
    }
}

struct GameRuntime {
    simulation: RuntimeSimulation,
    window: Option<Window>,
    renderer: Option<VulkanWindowRenderer>,
    last_frame: Instant,
    frame_count: u64,
    presented_frame_count: u64,
    minimized: bool,
    profile_frames: bool,
    frame_timing: FrameTimingWindow,
    asset_cache: AssetCache<GltfImport>,
    scene_meshes: Option<VulkanSceneMeshes>,
    pbr_environment: Option<PbrEnvironment>,
    material_texture_cache: GltfMaterialTextureCache,
    material_texture_sets: BTreeMap<(AssetUri, usize), GltfMaterialTextureSet<'static>>,
    material_textures_uploaded: bool,
    render_camera: Option<Entity>,
}

impl GameRuntime {
    fn new(mut config: LaunchConfig) -> Result<Self, String> {
        let profile_frames = config.profile_frames;
        if let Some(package_directory) = config.package.take() {
            let package = resolve_game_package(&package_directory)?;
            tracing::info!(
                game = %package.game_name,
                files = package.file_count,
                scene = %package.scene_path.display(),
                "verified game package before runtime startup"
            );
            config.scene = Some(package.scene_path);
            config.scripts = package.scripts_path;
            config.audio = package.audio_path;
        }

        let mut simulation = RuntimeSimulation::new(RuntimeSimulationConfig::default())
            .map_err(|error| format!("could not initialize runtime simulation: {error}"))?;
        let mut asset_cache = AssetCache::new();
        let mut render_camera = None;

        if let Some(package_directory) = config.audio {
            let package = z_ideal_runtime::RuntimeAudioPackage::open_cooked(&package_directory)
                .map_err(|error| {
                    format!(
                        "could not open cooked audio package {}: {error}",
                        package_directory.display()
                    )
                })?;
            let engine = z_ideal_audio::AudioEngine::open_default()
                .map_err(|error| format!("could not initialize runtime audio device: {error}"))?;
            let clips = simulation
                .mount_audio_package(&package, engine)
                .map_err(|error| format!("could not mount runtime audio package: {error}"))?;
            tracing::info!(
                package = %package.directory().display(),
                clips,
                "mounted verified audio package"
            );
        }

        if let Some(package_directory) = config.scripts {
            let package = RuntimeScriptPackage::open(&package_directory).map_err(|error| {
                format!(
                    "could not open script package {}: {error}",
                    package_directory.display()
                )
            })?;
            tracing::info!(
                package = %package.directory().display(),
                scripts = package.len(),
                "mounted verified script package"
            );
            simulation
                .mount_script_package(package)
                .map_err(|error| format!("could not mount script package: {error}"))?;
        }

        if let Some(scene_path) = config.scene {
            let source = read_scene_source(&scene_path)?;
            simulation
                .world_mut()
                .load_scene_json(&source)
                .map_err(|error| {
                    format!("could not load scene {}: {error}", scene_path.display())
                })?;
            asset_cache = load_scene_assets(scene_project_root(&scene_path), simulation.world())?;
            render_camera = select_render_camera(simulation.world());
            if !simulation
                .world()
                .entities_with::<z_ideal_runtime::GltfMeshInstance>()
                .is_empty()
                && render_camera.is_none()
            {
                return Err(
                    "runtime scene contains glTF mesh instances but no perspective camera"
                        .to_owned(),
                );
            }
            tracing::info!(
                scene = %scene_path.display(),
                entities = simulation.world().entities().len(),
                assets = asset_cache.len(),
                camera = ?render_camera,
                "loaded runtime scene and referenced glTF assets"
            );
        }

        Ok(Self {
            simulation,
            window: None,
            renderer: None,
            last_frame: Instant::now(),
            frame_count: 0,
            presented_frame_count: 0,
            minimized: false,
            profile_frames,
            frame_timing: FrameTimingWindow::default(),
            asset_cache,
            scene_meshes: None,
            pbr_environment: None,
            material_texture_cache: GltfMaterialTextureCache::default(),
            material_texture_sets: BTreeMap::new(),
            material_textures_uploaded: false,
            render_camera,
        })
    }

    fn report_error(error: impl std::fmt::Display) -> PlatformError {
        PlatformError::Application(error.to_string())
    }

    fn prepare_material_textures(&mut self, device: &VulkanDevice) -> Result<(), String> {
        let source_uris: BTreeSet<_> = self
            .simulation
            .world()
            .entities()
            .into_iter()
            .filter_map(|entity| {
                self.simulation
                    .world()
                    .get::<z_ideal_runtime::GltfMeshInstance>(entity)
                    .map(|instance| instance.source_uri.clone())
            })
            .collect();

        for uri in source_uris {
            let asset_id = AssetId::from_uri(AssetKind::Mesh, &uri);
            let handle = self
                .asset_cache
                .get(asset_id)
                .ok_or_else(|| format!("material texture source asset {uri} is not cached"))?;
            let import = handle.get();
            for (material_index, material) in import.materials.iter().enumerate() {
                let texture_set = self
                    .material_texture_cache
                    .material_set(device, &uri, import, material)
                    .map_err(|error| {
                        format!(
                            "could not prepare material {material_index} textures for {uri}: {error}"
                        )
                    })?;
                self.material_texture_sets
                    .insert((uri.clone(), material_index), texture_set);
            }
            let fallback_material = default_gltf_material();
            let fallback_textures = self
                .material_texture_cache
                .material_set(device, &uri, import, &fallback_material)
                .map_err(|error| {
                    format!("could not prepare default material textures for {uri}: {error}")
                })?;
            self.material_texture_sets
                .insert((uri.clone(), usize::MAX), fallback_textures);
        }
        tracing::info!(
            materials = self.material_texture_sets.len(),
            unique_textures = self.material_texture_cache.texture_count(),
            "prepared persistent glTF material texture cache"
        );
        Ok(())
    }
}

impl PlatformApplication for GameRuntime {
    fn resumed(&mut self, event_loop: &ActiveEventLoop) -> Result<(), PlatformError> {
        if self.window.is_none() {
            let window = create_window(event_loop, &WindowConfig::default())?;
            let initial_size = window.inner_size();
            self.minimized = initial_size.width == 0 || initial_size.height == 0;
            tracing::info!(
                title = %window.title(),
                size = ?initial_size,
                minimized = self.minimized,
                "runtime window created"
            );
            let renderer_config = VulkanConfig {
                application_name: "Z Ideal Runtime".to_owned(),
                enable_validation: env::var_os("Z_IDEAL_VULKAN_VALIDATION").is_some(),
            };
            let renderer = if self.profile_frames {
                VulkanWindowRenderer::new_with_gpu_timestamps(
                    &window,
                    &renderer_config,
                    SwapchainConfig::default(),
                )
            } else {
                VulkanWindowRenderer::new(&window, &renderer_config, SwapchainConfig::default())
            }
            .map_err(|error| {
                PlatformError::Application(format!(
                    "could not initialize Vulkan window renderer: {error}"
                ))
            })?;
            tracing::info!(
                device = %renderer.device_info().name,
                gpu_timestamps = renderer.gpu_timestamps_enabled(),
                "Vulkan window renderer initialized"
            );
            if self.profile_frames && !renderer.gpu_timestamps_enabled() {
                tracing::warn!(
                    "GPU timestamp queries are unavailable on the selected graphics queue; only host timings will be reported"
                );
            }
            if let Some(camera_entity) = self.render_camera {
                let snapshot: RenderSceneSnapshot =
                    extract_render_scene(self.simulation.world(), camera_entity).map_err(
                        |error| {
                            PlatformError::Application(format!(
                                "could not extract runtime render scene: {error}"
                            ))
                        },
                    )?;
                let device = renderer.device_owner();
                self.prepare_material_textures(device.as_ref())
                    .map_err(PlatformError::Application)?;
                let meshes =
                    VulkanSceneMeshes::upload(device.as_ref(), &self.asset_cache, &snapshot)
                        .map_err(|error| {
                            PlatformError::Application(format!(
                                "could not upload runtime scene meshes: {error}"
                            ))
                        })?;
                tracing::info!(
                    mesh_instances = snapshot.meshes.len(),
                    assets = self.asset_cache.len(),
                    "uploaded persistent runtime scene meshes"
                );
                self.scene_meshes = Some(meshes);
            }
            if self.render_camera.is_some() {
                self.pbr_environment = Some(
                    PbrEnvironment::new(renderer.device_owner())
                        .map_err(PlatformError::Application)?,
                );
            }
            self.renderer = Some(renderer);
            self.window = Some(window);
            self.last_frame = Instant::now();
        }
        event_loop.set_control_flow(ControlFlow::WaitUntil(
            Instant::now() + Duration::from_millis(16),
        ));
        Ok(())
    }

    fn window_event(
        &mut self,
        event_loop: &ActiveEventLoop,
        window_id: WindowId,
        event: WindowEvent,
    ) -> Result<(), PlatformError> {
        let Some(window) = self.window.as_ref() else {
            return Ok(());
        };
        if window.id() != window_id {
            return Ok(());
        }

        match event {
            WindowEvent::CloseRequested => event_loop.exit(),
            WindowEvent::RedrawRequested => {
                let frame_started = Instant::now();
                let now = frame_started;
                let elapsed = now.saturating_duration_since(self.last_frame);
                self.last_frame = now;
                let simulation_started = Instant::now();
                let report = self
                    .simulation
                    .advance(elapsed)
                    .map_err(Self::report_error)?;
                let simulation_time = simulation_started.elapsed();
                self.frame_count = self.frame_count.saturating_add(1);
                if !report.script_diagnostics.is_empty() {
                    tracing::warn!(
                        diagnostics = report.script_diagnostics.len(),
                        frame = self.frame_count,
                        "runtime scripts reported diagnostics"
                    );
                }
                let render_started = Instant::now();
                if let Some(renderer) = self.renderer.as_mut() {
                    let (frame_result, draw_count) = if self.material_textures_uploaded {
                        if let (Some(camera), Some(meshes)) =
                            (self.render_camera, self.scene_meshes.as_ref())
                        {
                            let environment = self.pbr_environment.as_ref().ok_or_else(|| {
                                PlatformError::Application(
                                    "PBR environment was not initialized for the runtime device"
                                        .to_owned(),
                                )
                            })?;
                            render_pbr_window_frame(
                                self.simulation.world(),
                                camera,
                                meshes,
                                environment,
                                &self.asset_cache,
                                &self.material_texture_sets,
                                renderer,
                            )
                            .map_err(Self::report_error)?
                        } else {
                            (
                                renderer
                                    .render_clear_frame([0.035, 0.055, 0.085, 1.0])
                                    .map_err(Self::report_error)?,
                                None,
                            )
                        }
                    } else {
                        let (result, uploads_submitted) =
                            render_vulkan_material_texture_upload_frame(
                                renderer,
                                &self.material_texture_cache,
                            )
                            .map_err(Self::report_error)?;
                        self.material_textures_uploaded |= uploads_submitted;
                        (result, None)
                    };
                    if let Some(draws) = draw_count {
                        if self.presented_frame_count == 1 {
                            tracing::info!(
                                draws,
                                frame = self.frame_count,
                                "first packaged-runtime PBR scene frame recorded"
                            );
                        } else {
                            tracing::trace!(
                                draws,
                                frame = self.frame_count,
                                "submitted PBR scene draws"
                            );
                        }
                    }
                    if self.presented_frame_count == 1
                        && env::var_os("Z_IDEAL_VULKAN_VALIDATION").is_some()
                    {
                        let messages =
                            renderer.validation_messages().map_err(Self::report_error)?;
                        if messages.is_empty() {
                            tracing::info!(
                                "Vulkan validation reported no messages during the first PBR frame"
                            );
                        } else {
                            for message in messages {
                                tracing::error!(
                                    severity = ?message.severity,
                                    message = %message.message,
                                    "Vulkan validation message during packaged PBR rendering"
                                );
                            }
                        }
                    }
                    match frame_result {
                        WindowFrameResult::Presented => {
                            self.presented_frame_count =
                                self.presented_frame_count.saturating_add(1);
                            if self.presented_frame_count == 1 {
                                tracing::info!("first Vulkan frame submitted and presented");
                            }
                        }
                        WindowFrameResult::Recreated => {
                            tracing::debug!("Vulkan swapchain recreated");
                        }
                        WindowFrameResult::Suspended | WindowFrameResult::Skipped => {}
                    }
                }
                let gpu_render_elapsed = self
                    .renderer
                    .as_ref()
                    .and_then(VulkanWindowRenderer::last_gpu_frame_elapsed);
                let render_elapsed_time = render_started.elapsed();
                let frame_work_elapsed_time = frame_started.elapsed();
                if self.profile_frames
                    && self.frame_timing.record(FrameTimingSample {
                        frame_interval: elapsed,
                        simulation_elapsed: simulation_time,
                        render_elapsed: render_elapsed_time,
                        frame_work_elapsed: frame_work_elapsed_time,
                        gpu_render_elapsed,
                    })
                {
                    self.frame_timing.report_and_clear();
                }
                tracing::trace!(
                    frame = self.frame_count,
                    frame_interval_ms = elapsed.as_secs_f64() * 1_000.0,
                    simulation_elapsed_ms = simulation_time.as_secs_f64() * 1_000.0,
                    render_elapsed_ms = render_elapsed_time.as_secs_f64() * 1_000.0,
                    frame_work_elapsed_ms = frame_work_elapsed_time.as_secs_f64() * 1_000.0,
                    gpu_render_elapsed_ms =
                        gpu_render_elapsed.map(|duration| duration.as_secs_f64() * 1_000.0),
                    "runtime frame timing"
                );
            }
            WindowEvent::Resized(size) => {
                self.minimized = size.width == 0 || size.height == 0;
                if let Some(renderer) = self.renderer.as_mut() {
                    renderer
                        .resize([size.width, size.height])
                        .map_err(Self::report_error)?;
                }
                tracing::debug!(
                    width = size.width,
                    height = size.height,
                    minimized = self.minimized,
                    "runtime window resized"
                );
            }
            WindowEvent::ScaleFactorChanged { .. } => {
                if let (Some(window), Some(renderer)) =
                    (self.window.as_ref(), self.renderer.as_mut())
                {
                    let size = window.inner_size();
                    self.minimized = size.width == 0 || size.height == 0;
                    renderer
                        .resize([size.width, size.height])
                        .map_err(Self::report_error)?;
                }
                tracing::debug!("runtime window scale factor changed");
            }
            _ => {}
        }
        Ok(())
    }

    fn about_to_wait(&mut self, event_loop: &ActiveEventLoop) -> Result<(), PlatformError> {
        if self.minimized {
            event_loop.set_control_flow(ControlFlow::Wait);
        } else if let Some(window) = self.window.as_ref() {
            window.request_redraw();
            event_loop.set_control_flow(ControlFlow::WaitUntil(
                Instant::now() + Duration::from_millis(16),
            ));
        }
        Ok(())
    }

    fn exiting(&mut self, _event_loop: &ActiveEventLoop) {
        if self.profile_frames {
            self.frame_timing.report_and_clear();
        }
        let diagnostics = self.simulation.shutdown();
        tracing::info!(
            simulation_frames = self.frame_count,
            presented_frames = self.presented_frame_count,
            shutdown_diagnostics = diagnostics.len(),
            "runtime simulation shut down"
        );
        self.material_texture_sets.clear();
        self.material_texture_cache = GltfMaterialTextureCache::default();
        self.scene_meshes.take();
        self.renderer.take();
        self.window.take();
    }
}

fn print_help() {
    println!(
        "Z Ideal Runtime
         Usage:
           z-ideal-runtime-app [--scene <scene.zscene>] [--scripts <cooked-package-directory>] [--audio <cooked-audio-directory>]
           z-ideal-runtime-app --package <game-package-directory>
           z-ideal-runtime-app --validate-package <game-package-directory>
           z-ideal-runtime-app [launch options] --profile-frames
           z-ideal-runtime-app --help

         Options:
           --scene    Load a versioned ECS scene document (development workflow).
           --scripts  Mount a verified cooked Lua script package (development workflow).
           --audio    Mount a verified cooked audio package (development workflow).
           --package  Verify a game manifest and all inventoried files, then load its entry scene,
                      optional Lua package, and optional audio package. Cannot be combined with
                      --scene, --scripts, or --audio.
           --validate-package  Verify package files and target compatibility, then exit without
                               opening a window, Vulkan device, or audio device.
           --profile-frames    Report host-side elapsed-time distributions every 300 frames and on exit.
                               Process CPU consumption and GPU execution time are not measured.
"
    );
}

fn install_panic_diagnostics() {
    let default_hook = std::panic::take_hook();
    std::panic::set_hook(Box::new(move |panic| {
        let location = panic
            .location()
            .map(|location| {
                format!(
                    "{}:{}:{}",
                    location.file(),
                    location.line(),
                    location.column()
                )
            })
            .unwrap_or_else(|| "unknown location".to_owned());
        let message = panic
            .payload()
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| panic.payload().downcast_ref::<String>().map(String::as_str))
            .unwrap_or("non-string panic payload");
        tracing::error!(%location, %message, "runtime panic; capture stderr and RUST_BACKTRACE=1 output when reporting this failure");
        default_hook(panic);
    }));
}

fn main() -> ExitCode {
    if let Err(error) = z_ideal_core::logging::initialize_logging(None) {
        eprintln!("failed to initialize logging: {error}");
        return ExitCode::FAILURE;
    }

    install_panic_diagnostics();
    tracing::info!(
        version = env!("CARGO_PKG_VERSION"),
        target_os = std::env::consts::OS,
        target_arch = std::env::consts::ARCH,
        profile = if cfg!(debug_assertions) {
            "debug"
        } else {
            "release"
        },
        "starting Z Ideal runtime"
    );

    let args: Vec<_> = env::args_os().skip(1).collect();
    if args.len() == 1 && args[0] == "--help" {
        print_help();
        return ExitCode::SUCCESS;
    }

    let result = LaunchConfig::parse(args)
        .map_err(PlatformError::Application)
        .and_then(|mut config| -> Result<(), PlatformError> {
            if let Some(package_directory) = config.validate_package.take() {
                let package =
                    resolve_game_package(&package_directory).map_err(PlatformError::Application)?;
                tracing::info!(
                    game = %package.game_name,
                    files = package.file_count,
                    scene = %package.scene_path.display(),
                    "game package validation succeeded without starting graphics"
                );
                Ok(())
            } else {
                let runtime = GameRuntime::new(config).map_err(PlatformError::Application)?;
                PlatformEventLoop::run(runtime)
            }
        });
    match result {
        Ok(()) => {
            tracing::info!("Z Ideal runtime exited cleanly");
            ExitCode::SUCCESS
        }
        Err(error) => {
            tracing::error!(%error, "Z Ideal runtime failed");
            eprintln!("Z Ideal runtime failed: {error}");
            ExitCode::FAILURE
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{
        FrameTimingSample, FrameTimingWindow, GameRuntime, LaunchConfig,
        MAX_RUNTIME_IMPORTED_PAYLOAD_BYTES, MAX_RUNTIME_SCENE_ASSETS, MAX_RUNTIME_SCENE_BYTES,
        add_runtime_payload_bytes, duration_distribution, imported_payload_bytes,
        load_scene_assets, read_scene_bytes, resolve_game_package, runtime_gltf_import_options,
        scene_project_root, validate_game_package_target,
    };
    use std::{ffi::OsString, io::Cursor, path::Path, time::Duration};

    fn args(values: &[&str]) -> Vec<OsString> {
        values.iter().map(OsString::from).collect()
    }

    #[test]
    fn runtime_asset_loader_imports_unique_scene_references_into_stable_cache() {
        use std::{
            fs,
            path::PathBuf,
            sync::atomic::{AtomicU64, Ordering},
            time::{SystemTime, UNIX_EPOCH},
        };
        use z_ideal_assets::{AssetId, AssetKind, AssetUri};
        use z_ideal_runtime::GltfMeshInstance;
        use z_ideal_scene::World;

        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos();
        let root: PathBuf = std::env::temp_dir().join(format!(
            "z-ideal-runtime-assets-{}-{timestamp}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed),
        ));
        fs::create_dir_all(root.join("fixtures")).expect("create project fixture");
        let source = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/z-ideal-runtime/tests/fixtures/sample_scene.gltf");
        fs::copy(source, root.join("fixtures/sample_scene.gltf"))
            .expect("copy self-contained glTF fixture");

        let uri = AssetUri::new("fixtures/sample_scene.gltf").expect("valid asset URI");
        let mut world = World::new();
        world
            .register_component::<GltfMeshInstance>()
            .expect("register mesh component");
        let first = world.spawn().expect("spawn first mesh entity");
        let second = world.spawn().expect("spawn second mesh entity");
        for entity in [first, second] {
            world
                .insert(
                    entity,
                    GltfMeshInstance {
                        source_uri: uri.clone(),
                        mesh_index: 0,
                        source_node_index: 0,
                    },
                )
                .expect("insert mesh reference");
        }

        let cache = load_scene_assets(&root, &world).expect("load scene assets");
        assert_eq!(cache.len(), 1, "duplicate URIs import only once");
        let imported = cache
            .get(AssetId::from_uri(AssetKind::Mesh, &uri))
            .expect("stable mesh asset ID is cached");
        assert_eq!(imported.get().meshes.len(), 1);
        assert_eq!(imported.get().materials.len(), 1);
        fs::remove_dir_all(root).expect("remove project fixture");
    }

    #[cfg(unix)]
    #[test]
    fn runtime_asset_loader_rejects_symlinks_that_escape_project_root() {
        use std::{
            fs,
            os::unix::fs::symlink,
            path::PathBuf,
            time::{SystemTime, UNIX_EPOCH},
        };
        use z_ideal_assets::AssetUri;
        use z_ideal_runtime::GltfMeshInstance;
        use z_ideal_scene::World;

        let timestamp = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("system clock after epoch")
            .as_nanos();
        let root: PathBuf = std::env::temp_dir().join(format!(
            "z-ideal-runtime-asset-escape-{}-{timestamp}",
            std::process::id(),
        ));
        let outside = root.with_extension("outside.gltf");
        fs::create_dir_all(root.join("models")).expect("create project fixture");
        fs::write(&outside, "not a valid glTF document").expect("write outside target");
        symlink(&outside, root.join("models/escape.gltf")).expect("create escaping symlink");

        let uri = AssetUri::new("models/escape.gltf").expect("valid logical URI");
        let mut world = World::new();
        world
            .register_component::<GltfMeshInstance>()
            .expect("register mesh component");
        let entity = world.spawn().expect("spawn mesh entity");
        world
            .insert(
                entity,
                GltfMeshInstance {
                    source_uri: uri,
                    mesh_index: 0,
                    source_node_index: 0,
                },
            )
            .expect("insert mesh reference");

        let error = match load_scene_assets(&root, &world) {
            Ok(_) => panic!("escaping symlink must fail"),
            Err(error) => error,
        };
        assert!(error.contains("outside project root"));
        fs::remove_dir_all(&root).expect("remove project fixture");
        fs::remove_file(outside).expect("remove outside target");
    }

    #[test]
    fn aggregate_runtime_payload_budget_rejects_limit_excess_and_arithmetic_overflow() {
        assert_eq!(
            add_runtime_payload_bytes(MAX_RUNTIME_IMPORTED_PAYLOAD_BYTES - 1, 1)
                .expect("exactly reaching the payload limit is allowed"),
            MAX_RUNTIME_IMPORTED_PAYLOAD_BYTES
        );
        assert!(
            add_runtime_payload_bytes(MAX_RUNTIME_IMPORTED_PAYLOAD_BYTES, 1)
                .expect_err("payload over the limit must fail")
                .contains("aggregate limit")
        );
        assert!(
            add_runtime_payload_bytes(usize::MAX, 1)
                .expect_err("payload arithmetic overflow must fail")
                .contains("overflowed usize")
        );
    }

    #[test]
    fn runtime_gltf_import_policy_bounds_external_and_decoded_resources() {
        let options = runtime_gltf_import_options();
        assert_eq!(options.max_source_file_bytes, 64 * 1024 * 1024);
        assert_eq!(options.max_external_resource_bytes, 64 * 1024 * 1024);
        assert_eq!(options.max_total_external_resource_bytes, 128 * 1024 * 1024);
        assert_eq!(options.max_decoded_image_bytes, 128 * 1024 * 1024);
        assert_eq!(options.max_total_decoded_image_bytes, 128 * 1024 * 1024);
        assert_eq!(MAX_RUNTIME_SCENE_ASSETS, 256);
        assert_eq!(MAX_RUNTIME_IMPORTED_PAYLOAD_BYTES, 512 * 1024 * 1024);
    }

    #[test]
    fn runtime_imported_payload_accounting_covers_mesh_and_image_storage() {
        use z_ideal_assets::GltfImporter;

        let root = Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/z-ideal-runtime/tests/fixtures/sample_scene.gltf");
        let import = GltfImporter::import(root).expect("import runtime fixture");
        let bytes = imported_payload_bytes(&import).expect("count imported payload");
        let mesh_bytes: usize = import
            .meshes
            .iter()
            .flat_map(|mesh| &mesh.primitives)
            .map(|primitive| {
                primitive.positions.len() * std::mem::size_of::<[f32; 3]>()
                    + primitive.indices.len() * std::mem::size_of::<u32>()
            })
            .sum();
        let image_bytes: usize = import.images.iter().map(|image| image.pixels.len()).sum();
        assert!(bytes >= mesh_bytes + image_bytes);
        assert!(bytes > 0);
    }

    #[test]
    fn bare_scene_filename_uses_current_directory_as_project_root() {
        assert_eq!(
            scene_project_root(Path::new("scene.zscene")),
            Path::new(".")
        );
        assert_eq!(
            scene_project_root(Path::new("projects/demo/scene.zscene")),
            Path::new("projects/demo")
        );
        assert_eq!(
            scene_project_root(Path::new("/projects/demo/scene.zscene")),
            Path::new("/projects/demo")
        );
    }

    #[test]
    fn scene_reader_enforces_size_limit_and_utf8() {
        assert_eq!(
            read_scene_bytes(Cursor::new(b"{\"version\":1}"), 32).expect("valid scene"),
            "{\"version\":1}"
        );
        assert!(
            read_scene_bytes(Cursor::new(b"123456789"), 8)
                .expect_err("oversized scene must be rejected")
                .contains("exceeds")
        );
        assert!(
            read_scene_bytes(Cursor::new([0xff, 0xfe]), 8)
                .expect_err("invalid UTF-8 must be rejected")
                .contains("UTF-8")
        );
        assert_eq!(MAX_RUNTIME_SCENE_BYTES, 64 * 1024 * 1024);
    }

    #[test]
    fn parses_optional_scene_and_script_package_paths() {
        assert_eq!(
            LaunchConfig::parse(args(&[
                "--scene",
                "build/scene.json",
                "--scripts",
                "build/scripts",
                "--audio",
                "build/audio"
            ]))
            .expect("parse launch config"),
            LaunchConfig {
                scene: Some("build/scene.json".into()),
                scripts: Some("build/scripts".into()),
                audio: Some("build/audio".into()),
                package: None,
                validate_package: None,
                profile_frames: false,
            }
        );
    }

    #[test]
    fn resolves_only_verified_game_packages() {
        use std::{
            fs,
            path::PathBuf,
            sync::atomic::{AtomicU64, Ordering},
        };
        use z_ideal_assets::GamePackageManifest;

        static SEQUENCE: AtomicU64 = AtomicU64::new(0);
        let root: PathBuf = std::env::temp_dir().join(format!(
            "z-ideal-runtime-package-{}-{}",
            std::process::id(),
            SEQUENCE.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(root.join("scenes")).expect("create package");
        fs::create_dir_all(root.join("scripts")).expect("create scripts");
        fs::create_dir_all(root.join("audio")).expect("create audio package");
        fs::write(root.join("scenes/main.zscene"), b"scene").expect("write scene");
        fs::write(root.join("scripts/manifest.json"), b"{}").expect("write script package marker");
        fs::write(root.join("audio/audio-manifest.json"), b"{}")
            .expect("write audio package marker");
        let manifest = GamePackageManifest::build(
            &root,
            "Package test",
            "scenes/main.zscene",
            Some("scripts".to_owned()),
            Some("audio".to_owned()),
        )
        .expect("build manifest");
        manifest.write(&root).expect("write manifest");
        let resolved = resolve_game_package(&root).expect("verify package");
        assert_eq!(
            resolved.scene_path,
            root.canonicalize().unwrap().join("scenes/main.zscene")
        );
        assert_eq!(resolved.game_name, "Package test");
        assert_eq!(resolved.file_count, 3);
        assert_eq!(
            resolved.scripts_path.as_deref(),
            Some(root.canonicalize().unwrap().join("scripts").as_path())
        );
        assert_eq!(
            resolved.audio_path.as_deref(),
            Some(root.canonicalize().unwrap().join("audio").as_path())
        );
        fs::write(root.join("scenes/main.zscene"), b"tampered").expect("tamper scene");
        assert!(
            resolve_game_package(&root)
                .expect_err("tampered package must fail")
                .contains("game package verification failed")
        );
        fs::remove_dir_all(&root).expect("remove package");
    }

    #[test]
    fn rejects_game_packages_for_another_target() {
        let other_os = if std::env::consts::OS == "windows" {
            "linux"
        } else {
            "windows"
        };
        assert!(
            validate_game_package_target(other_os, std::env::consts::ARCH)
                .expect_err("different operating system must fail")
                .contains("targets")
        );
        assert!(validate_game_package_target(std::env::consts::OS, "unsupported-arch").is_err());
        assert!(validate_game_package_target(std::env::consts::OS, std::env::consts::ARCH).is_ok());
    }

    #[test]
    fn parses_package_launch_path() {
        assert_eq!(
            LaunchConfig::parse(args(&["--package", "release/game"])).expect("package option"),
            LaunchConfig {
                scene: None,
                scripts: None,
                audio: None,
                package: Some("release/game".into()),
                validate_package: None,
                profile_frames: false,
            }
        );
    }

    #[test]
    fn parses_headless_package_validation_path() {
        assert_eq!(
            LaunchConfig::parse(args(&["--validate-package", "release/game"]))
                .expect("parse validation option"),
            LaunchConfig {
                scene: None,
                scripts: None,
                audio: None,
                package: None,
                validate_package: Some("release/game".into()),
                profile_frames: false,
            }
        );
    }

    #[test]
    fn parses_frame_profiling_flag_and_rejects_duplicates() {
        let config = LaunchConfig::parse(args(&["--package", "release/game", "--profile-frames"]))
            .expect("parse package profiling option");
        assert!(config.profile_frames);
        assert_eq!(config.package.as_deref(), Some(Path::new("release/game")));
        assert!(
            LaunchConfig::parse(args(&["--profile-frames", "--profile-frames"]))
                .expect_err("duplicate profiling flags must fail")
                .contains("duplicate")
        );
    }

    #[test]
    fn frame_timing_distribution_reports_percentiles_and_mean() {
        let distribution = duration_distribution((1..=100).map(Duration::from_millis));
        assert_eq!(distribution.p50_ms, 50.0);
        assert_eq!(distribution.p95_ms, 95.0);
        assert_eq!(distribution.max_ms, 100.0);
        assert_eq!(distribution.mean_ms, 50.5);
    }

    #[test]
    fn frame_profile_window_is_bounded_to_300_samples() {
        let mut window = FrameTimingWindow::default();
        for _ in 0..FrameTimingWindow::CAPACITY - 1 {
            assert!(!window.record(FrameTimingSample::default()));
        }
        assert!(window.record(FrameTimingSample::default()));
        assert_eq!(window.samples.len(), FrameTimingWindow::CAPACITY);
        window.report_and_clear();
        assert!(window.samples.is_empty());
    }

    #[test]
    fn rejects_validation_mode_combined_with_other_launch_modes() {
        assert!(
            LaunchConfig::parse(args(&["--validate-package", "game", "--package", "game"]))
                .is_err()
        );
        assert!(
            LaunchConfig::parse(args(&[
                "--validate-package",
                "game",
                "--scene",
                "scene.zscene"
            ]))
            .is_err()
        );
        assert!(
            LaunchConfig::parse(args(&["--validate-package", "game", "--profile-frames"])).is_err()
        );
    }

    #[test]
    fn rejects_package_combined_with_development_options() {
        assert!(
            LaunchConfig::parse(args(&[
                "--package",
                "release/game",
                "--scene",
                "scene.zscene"
            ]))
            .is_err()
        );
        assert!(
            LaunchConfig::parse(args(&["--package", "release/game", "--scripts", "scripts"]))
                .is_err()
        );
        assert!(
            LaunchConfig::parse(args(&["--package", "release/game", "--audio", "audio"])).is_err()
        );
    }

    #[test]
    fn rejects_missing_duplicate_and_unknown_options() {
        assert!(LaunchConfig::parse(args(&["--scene"])).is_err());
        assert!(LaunchConfig::parse(args(&["--scene", "a.json", "--scene", "b.json"])).is_err());
        assert!(LaunchConfig::parse(args(&["--unknown", "value"])).is_err());
        assert!(LaunchConfig::parse(args(&["--package", "a", "--package", "b"])).is_err());
    }

    #[test]
    fn runtime_starts_with_owned_simulation_and_no_native_window() {
        let mut runtime =
            GameRuntime::new(LaunchConfig::default()).expect("initialize game runtime");
        assert!(runtime.window.is_none());
        assert!(runtime.renderer.is_none());
        assert_eq!(runtime.frame_count, 0);
        assert_eq!(runtime.presented_frame_count, 0);
        assert!(!runtime.minimized);
        let report = runtime
            .simulation
            .advance(Duration::ZERO)
            .expect("advance initial simulation");
        assert!(report.script_diagnostics.is_empty());
        assert_eq!(runtime.simulation.shutdown().len(), 0);
    }
}
