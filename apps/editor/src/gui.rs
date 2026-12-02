//! Native graphical editor shell for play-mode control and script diagnostics.

use std::{
    collections::{BTreeMap, BTreeSet},
    fs::{self, File, OpenOptions},
    io::{Read, Write},
    path::{Path, PathBuf},
    sync::{
        Arc,
        atomic::AtomicU64,
        atomic::{AtomicBool, Ordering},
        mpsc::{Receiver, channel},
    },
    thread::{self, JoinHandle},
    time::{Duration, Instant},
};

use eframe::egui;
use z_ideal_assets::{
    AssetCache, AssetCatalog, AssetChange, AssetChangeKind, AssetChangeLimits, AssetChangeTracker,
    AssetId, AssetKind, AssetUri, AudioImporter, GamePackageBuildOptions, GamePackageBuilder,
    GltfImport, GltfImporter, ImportedMaterial, MAX_ASSET_CATALOG_BYTES, MAX_AUDIO_SOURCE_BYTES,
    MaterialAlphaMode,
};
use z_ideal_audio::AudioEngine;
use z_ideal_editor::{
    EditorPlaySession, RuntimeSimulationConfig, SceneHistory, SceneSnapshot,
    ScriptDiagnosticsPanel, TransformGizmoSpace, entity_world_rotation, rotate_entity,
    scale_entity, translate_entity,
};
use z_ideal_math::{EulerRot, PerspectiveCamera, Quat, Transform, Vec3};
use z_ideal_renderer::{
    MAX_VIEWPORT_READBACK_BYTES, ViewportPixels, VulkanConfig, VulkanContext, VulkanOffscreenTarget,
};
use z_ideal_runtime::{
    GltfMaterialTextureCache, GltfMaterialTextureSet, GltfMeshInstance, GltfNodeName,
    MAX_SCRIPT_REFERENCES_PER_ENTITY, PbrEnvironment, RenderSceneSnapshot, RuntimeAudioPackage,
    ScriptReference, ScriptSet, VulkanSceneMeshes, extract_render_scene,
    instantiate_default_gltf_scene, render_pbr_offscreen_frame,
    render_vulkan_material_texture_upload_offscreen_frame,
};
use z_ideal_scene::{
    AudioEmitter, AudioListener, Collider, ColliderShape, Entity, RigidBody, RigidBodyType, World,
};
use z_ideal_scripting::{MAX_SCRIPT_SOURCE_BYTES, ScriptConfig, ScriptInstance};

const MAX_SCENE_DOCUMENT_BYTES: usize = 16 * 1024 * 1024;
const MAX_ASSET_BROWSER_ENTRIES: usize = 4_096;
const MAX_ASSET_BROWSER_DEPTH: usize = 32;
static NEXT_SCENE_TEMP_ID: AtomicU64 = AtomicU64::new(1);
static NEXT_ASSET_CATALOG_TEMP_ID: AtomicU64 = AtomicU64::new(1);

fn projected_gizmo_axis(axis: Vec3, camera_right: Vec3, camera_up: Vec3) -> Option<egui::Vec2> {
    let projected = egui::vec2(axis.dot(camera_right), -axis.dot(camera_up));
    (projected.length_sq() > 1.0e-4).then(|| projected.normalized())
}

fn gizmo_screen_axes(
    axis: Vec3,
    camera_right: Vec3,
    camera_up: Vec3,
    mode: GizmoMode,
) -> Option<(egui::Vec2, egui::Vec2)> {
    let projected = projected_gizmo_axis(axis, camera_right, camera_up);
    match mode {
        GizmoMode::Translate => projected.map(|direction| (direction, direction)),
        GizmoMode::Scale => {
            let direction = projected.unwrap_or(egui::vec2(0.707_106_77, -0.707_106_77));
            Some((direction, direction))
        }
        GizmoMode::Rotate => {
            let radial = projected.unwrap_or(egui::vec2(0.707_106_77, -0.707_106_77));
            let tangent = egui::vec2(-radial.y, radial.x);
            Some((radial, tangent))
        }
    }
}

fn project_world_to_viewport(
    world_position: Vec3,
    view: z_ideal_math::Mat4,
    projection: z_ideal_math::Mat4,
    rect: egui::Rect,
) -> Option<egui::Pos2> {
    let clip = projection * view * world_position.extend(1.0);
    if !clip.is_finite() || clip.w <= f32::EPSILON {
        return None;
    }
    let ndc = clip.truncate() / clip.w;
    ndc.is_finite().then(|| {
        rect.center() + egui::vec2(ndc.x * rect.width() * 0.5, -ndc.y * rect.height() * 0.5)
    })
}

fn rotation_ring_points(
    rect: egui::Rect,
    center: Vec3,
    axis: Vec3,
    radius: f32,
    snapshot: &RenderSceneSnapshot,
) -> Vec<egui::Pos2> {
    if !center.is_finite() || !axis.is_finite() || !radius.is_finite() || radius <= 0.0 {
        return Vec::new();
    }
    let axis = axis.normalize_or_zero();
    if axis == Vec3::ZERO {
        return Vec::new();
    }
    let reference = if axis.x.abs() <= axis.y.abs() && axis.x.abs() <= axis.z.abs() {
        Vec3::X
    } else if axis.y.abs() <= axis.z.abs() {
        Vec3::Y
    } else {
        Vec3::Z
    };
    let first = axis.cross(reference).normalize_or_zero();
    let second = axis.cross(first).normalize_or_zero();
    if first == Vec3::ZERO || second == Vec3::ZERO {
        return Vec::new();
    }

    (0..=96)
        .filter_map(|sample| {
            let angle = std::f32::consts::TAU * sample as f32 / 96.0;
            let point = center + radius * (first * angle.cos() + second * angle.sin());
            project_world_to_viewport(point, snapshot.view, snapshot.projection, rect)
        })
        .collect()
}

fn draw_rotation_ring(painter: &egui::Painter, points: &[egui::Pos2], color: egui::Color32) {
    for segment in points.windows(2) {
        painter.line_segment([segment[0], segment[1]], egui::Stroke::new(1.8_f32, color));
    }
}

fn closest_rotation_ring_segment(
    points: &[egui::Pos2],
    pointer: egui::Pos2,
) -> Option<(usize, f32, egui::Vec2)> {
    points
        .windows(2)
        .enumerate()
        .filter_map(|(index, segment)| {
            let start = segment[0];
            let delta = segment[1] - start;
            let length_squared = delta.length_sq();
            if !length_squared.is_finite() || length_squared <= f32::EPSILON {
                return None;
            }
            let amount = ((pointer - start).dot(delta) / length_squared).clamp(0.0, 1.0);
            let closest = start + delta * amount;
            let tangent = delta.normalized();
            let distance = pointer.distance(closest);
            (distance.is_finite() && tangent.is_finite()).then_some((index, distance, tangent))
        })
        .min_by(|left, right| left.1.total_cmp(&right.1))
}

const AUDIO_PACKAGE_DIRECTORY_PREFIX: &str = "audio-package-";
const RETAINED_AUDIO_PACKAGE_GENERATIONS: usize = 3;

fn prune_audio_package_generations(
    output: &Path,
    protected: &[PathBuf],
    retain: usize,
) -> Result<usize, String> {
    let output_metadata = match fs::symlink_metadata(output) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(0),
        Err(error) => {
            return Err(format!(
                "could not inspect audio package output {}: {error}",
                output.display()
            ));
        }
    };
    if !output_metadata.is_dir() || output_metadata.file_type().is_symlink() {
        return Err(format!(
            "audio package output is not a real directory: {}",
            output.display()
        ));
    }
    let root = fs::canonicalize(output).map_err(|error| {
        format!(
            "could not resolve audio package output {}: {error}",
            output.display()
        )
    })?;
    let mut protected_paths = BTreeSet::new();
    for path in protected {
        if let Ok(path) = fs::canonicalize(path)
            && path.parent() == Some(root.as_path())
        {
            protected_paths.insert(path);
        }
    }

    let entries = fs::read_dir(&root).map_err(|error| {
        format!(
            "could not list audio package output {}: {error}",
            root.display()
        )
    })?;
    let mut generations = Vec::new();
    for entry in entries {
        let entry = entry
            .map_err(|error| format!("could not read an audio package output entry: {error}"))?;
        let file_type = entry.file_type().map_err(|error| {
            format!(
                "could not inspect audio package entry {}: {error}",
                entry.path().display()
            )
        })?;
        if !file_type.is_dir() || file_type.is_symlink() {
            continue;
        }
        let name = entry.file_name();
        if !name
            .to_string_lossy()
            .starts_with(AUDIO_PACKAGE_DIRECTORY_PREFIX)
        {
            continue;
        }
        let manifest = entry.path().join(z_ideal_assets::AUDIO_BUILD_MANIFEST_FILE);
        let manifest_metadata = match fs::symlink_metadata(&manifest) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(format!(
                    "could not inspect audio package manifest {}: {error}",
                    manifest.display()
                ));
            }
        };
        if !manifest_metadata.is_file() || manifest_metadata.file_type().is_symlink() {
            continue;
        }
        let path = fs::canonicalize(entry.path()).map_err(|error| {
            format!(
                "could not resolve audio package generation {}: {error}",
                entry.path().display()
            )
        })?;
        if path.parent() != Some(root.as_path()) {
            continue;
        }
        let modified = entry
            .metadata()
            .and_then(|metadata| metadata.modified())
            .unwrap_or(std::time::UNIX_EPOCH);
        generations.push((path, modified));
    }
    generations.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| right.0.cmp(&left.0)));

    let mut keep = protected_paths;
    keep.extend(
        generations
            .iter()
            .take(retain)
            .map(|(path, _)| path.clone()),
    );
    let mut removed = 0;
    for (path, _) in generations {
        if keep.contains(&path) {
            continue;
        }
        fs::remove_dir_all(&path).map_err(|error| {
            format!(
                "could not prune old audio package generation {}: {error}",
                path.display()
            )
        })?;
        removed += 1;
    }
    Ok(removed)
}

fn latest_verified_package_directory(
    output: &Path,
    directory_prefix: &str,
    manifest_name: &str,
    validate: impl Fn(&Path) -> Result<(), String>,
) -> Result<Option<PathBuf>, String> {
    let metadata = match fs::symlink_metadata(output) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => return Ok(None),
        Err(error) => {
            return Err(format!(
                "could not inspect package output {}: {error}",
                output.display()
            ));
        }
    };
    if !metadata.is_dir() || metadata.file_type().is_symlink() {
        return Err(format!(
            "package output is not a real directory: {}",
            output.display()
        ));
    }
    let root = output.canonicalize().map_err(|error| {
        format!(
            "could not resolve package output {}: {error}",
            output.display()
        )
    })?;
    let entries = fs::read_dir(&root)
        .map_err(|error| format!("could not list package output {}: {error}", root.display()))?;
    let mut candidates = Vec::new();
    for entry in entries {
        let entry =
            entry.map_err(|error| format!("could not read package output entry: {error}"))?;
        let file_type = entry.file_type().map_err(|error| {
            format!(
                "could not inspect package output entry {}: {error}",
                entry.path().display()
            )
        })?;
        if !file_type.is_dir() || file_type.is_symlink() {
            continue;
        }
        if !entry
            .file_name()
            .to_string_lossy()
            .starts_with(directory_prefix)
        {
            continue;
        }
        let manifest = entry.path().join(manifest_name);
        let manifest_metadata = match fs::symlink_metadata(&manifest) {
            Ok(metadata) => metadata,
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => continue,
            Err(error) => {
                return Err(format!(
                    "could not inspect package manifest {}: {error}",
                    manifest.display()
                ));
            }
        };
        if !manifest_metadata.is_file() || manifest_metadata.file_type().is_symlink() {
            return Err(format!(
                "package manifest is not a regular file: {}",
                manifest.display()
            ));
        }
        let path = entry.path().canonicalize().map_err(|error| {
            format!(
                "could not resolve package directory {}: {error}",
                entry.path().display()
            )
        })?;
        if path.parent() != Some(root.as_path()) {
            return Err(format!(
                "package directory escapes its output root: {}",
                path.display()
            ));
        }
        let modified = fs::metadata(&path)
            .and_then(|metadata| metadata.modified())
            .map_err(|error| {
                format!(
                    "could not read package modification time {}: {error}",
                    path.display()
                )
            })?;
        candidates.push((path, modified));
    }
    candidates.sort_by(|left, right| right.1.cmp(&left.1).then_with(|| right.0.cmp(&left.0)));
    let Some((path, _)) = candidates.into_iter().next() else {
        return Ok(None);
    };
    validate(&path).map_err(|error| {
        format!(
            "latest package {} failed verification: {error}",
            path.display()
        )
    })?;
    Ok(Some(path))
}

fn gizmo_world_units_per_pixel(depth: f32, vertical_fov: f32, viewport_height: f32) -> Option<f32> {
    let scale = (2.0 * depth * (vertical_fov * 0.5).tan()) / viewport_height;
    (depth.is_finite()
        && depth > 0.0
        && vertical_fov.is_finite()
        && vertical_fov > 0.0
        && vertical_fov < std::f32::consts::PI
        && viewport_height.is_finite()
        && viewport_height > 0.0
        && scale.is_finite()
        && scale > 0.0)
        .then_some(scale)
}

#[derive(Debug)]
enum ScriptBuildEvent {
    Published { generation: u64, directory: PathBuf },
    Failed(String),
}

struct ScriptBuildWorker {
    stop: Arc<AtomicBool>,
    receiver: Receiver<ScriptBuildEvent>,
    _thread: JoinHandle<()>,
}

impl ScriptBuildWorker {
    fn start(source: PathBuf, output: PathBuf, debounce: Duration) -> Result<Self, String> {
        if !source.is_dir() {
            return Err(format!(
                "script source directory does not exist: {}",
                source.display()
            ));
        }
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let (sender, receiver) = channel();
        let worker = thread::Builder::new()
            .name("z-ideal-script-build".to_owned())
            .spawn(move || {
                let mut scheduler =
                    z_ideal_editor::ScriptPackageBuildScheduler::new(source, output, debounce);
                let mut last_error: Option<String> = None;
                while !worker_stop.load(Ordering::Acquire) {
                    match scheduler.poll(Instant::now()) {
                        Ok(Some(build)) => {
                            let generation = build.generation();
                            let directory = build.package().directory().to_path_buf();
                            drop(build);
                            if sender
                                .send(ScriptBuildEvent::Published {
                                    generation,
                                    directory,
                                })
                                .is_err()
                            {
                                break;
                            }
                            last_error = None;
                        }
                        Ok(None) => {}
                        Err(error) => {
                            let message = error.to_string();
                            if last_error.as_ref() != Some(&message) {
                                if sender
                                    .send(ScriptBuildEvent::Failed(message.clone()))
                                    .is_err()
                                {
                                    break;
                                }
                                last_error = Some(message);
                            }
                            thread::sleep(Duration::from_millis(500));
                        }
                    }
                    thread::sleep(Duration::from_millis(100));
                }
            })
            .map_err(|error| format!("could not start script build worker: {error}"))?;
        Ok(Self {
            stop,
            receiver,
            _thread: worker,
        })
    }

    fn try_recv(&self) -> Option<ScriptBuildEvent> {
        self.receiver.try_recv().ok()
    }
}

impl Drop for ScriptBuildWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
    }
}

#[derive(Debug)]
enum AudioBuildEvent {
    Published { generation: u64, directory: PathBuf },
    Failed(String),
}

struct AudioBuildWorker {
    stop: Arc<AtomicBool>,
    receiver: Receiver<AudioBuildEvent>,
    _thread: JoinHandle<()>,
}

static NEXT_AUDIO_WORKER_ID: AtomicU64 = AtomicU64::new(1);

impl AudioBuildWorker {
    fn start(source: PathBuf, output: PathBuf, debounce: Duration) -> Result<Self, String> {
        if !source.is_dir() {
            return Err(format!(
                "audio source directory does not exist: {}",
                source.display()
            ));
        }
        let worker_id = loop {
            let current = NEXT_AUDIO_WORKER_ID.load(Ordering::Relaxed);
            let Some(next) = current.checked_add(1) else {
                return Err("audio worker identifier space is exhausted".to_owned());
            };
            if NEXT_AUDIO_WORKER_ID
                .compare_exchange_weak(current, next, Ordering::Relaxed, Ordering::Relaxed)
                .is_ok()
            {
                break current;
            }
        };
        let stop = Arc::new(AtomicBool::new(false));
        let worker_stop = Arc::clone(&stop);
        let (sender, receiver) = channel();
        let worker = thread::Builder::new()
            .name("z-ideal-audio-build".to_owned())
            .spawn(move || {
                let pipeline = z_ideal_assets::AudioBuildPipeline;
                let fingerprint = |pipeline: &z_ideal_assets::AudioBuildPipeline| {
                    pipeline.discover(&source).map(|assets| {
                        assets.into_iter().map(|asset| {
                            (asset.metadata().uri.clone(), (asset.metadata().content_hash, asset.encoded().len()))
                        }).collect::<BTreeMap<_, _>>()
                    })
                };
                let mut observed = match fingerprint(&pipeline) {
                    Ok(snapshot) => snapshot,
                    Err(error) => {
                        let _ = sender.send(AudioBuildEvent::Failed(error.to_string()));
                        return;
                    }
                };
                let mut pending_since = (!observed.is_empty()).then(Instant::now);
                let mut generation = 1_u64;
                let mut last_error: Option<String> = None;
                while !worker_stop.load(Ordering::Acquire) {
                    match fingerprint(&pipeline) {
                        Ok(next) if next != observed => {
                            observed = next;
                            pending_since = Some(Instant::now());
                        }
                        Ok(_) => {}
                        Err(error) => {
                            let message = error.to_string();
                            if last_error.as_ref() != Some(&message) {
                                if sender.send(AudioBuildEvent::Failed(message.clone())).is_err() { break; }
                                last_error = Some(message);
                            }
                        }
                    }
                    if pending_since.is_some_and(|since| {
                        Instant::now()
                            .checked_duration_since(since)
                            .is_some_and(|elapsed| elapsed >= debounce)
                    }) {
                        let directory = output.join(format!(
                            "audio-package-{}-{}-{}",
                            std::process::id(), worker_id, generation
                        ));
                        let build = (|| -> Result<(), String> {
                            pipeline.cook(&source, &directory).map_err(|error| error.to_string())?;
                            let current = fingerprint(&pipeline).map_err(|error| error.to_string())?;
                            if current != observed {
                                std::fs::remove_dir_all(&directory).map_err(|error| format!("could not remove stale audio package {}: {error}", directory.display()))?;
                                observed = current;
                                pending_since = Some(Instant::now());
                                return Ok(());
                            }
                            if let Err(error) = z_ideal_runtime::RuntimeAudioPackage::open_cooked(&directory) {
                                std::fs::remove_dir_all(&directory).map_err(|cleanup| format!("package verification failed ({error}) and stale package cleanup failed: {cleanup}"))?;
                                return Err(error.to_string());
                            }
                            Ok(())
                        })();
                        match build {
                            Ok(()) if directory.is_dir() => {
                                if sender.send(AudioBuildEvent::Published { generation, directory }).is_err() { break; }
                                generation = match generation.checked_add(1) {
                                    Some(next) => next,
                                    None => {
                                        let _ = sender.send(AudioBuildEvent::Failed("audio package generation counter exhausted".to_owned()));
                                        break;
                                    }
                                };
                                pending_since = None;
                                last_error = None;
                            }
                            Ok(()) => {}
                            Err(error) => {
                                if last_error.as_ref() != Some(&error) {
                                    if sender.send(AudioBuildEvent::Failed(error.clone())).is_err() { break; }
                                    last_error = Some(error);
                                }
                                pending_since = Some(Instant::now() + debounce.max(Duration::from_secs(1)));
                            }
                        }
                    }
                    thread::sleep(Duration::from_millis(150));
                }
            })
            .map_err(|error| format!("could not start audio build worker: {error}"))?;
        Ok(Self {
            stop,
            receiver,
            _thread: worker,
        })
    }

    fn try_recv(&self) -> Option<AudioBuildEvent> {
        self.receiver.try_recv().ok()
    }
}

impl Drop for AudioBuildWorker {
    fn drop(&mut self) {
        self.stop.store(true, Ordering::Release);
    }
}

pub fn run() -> eframe::Result<()> {
    let app = EditorApp::new().map_err(|error| {
        eprintln!("failed to initialize editor: {error}");
        eframe::Error::AppCreation(Box::new(std::io::Error::other(error)))
    })?;
    let options = eframe::NativeOptions {
        viewport: egui::ViewportBuilder::default()
            .with_title("Z Ideal Editor")
            .with_inner_size([1280.0, 800.0])
            .with_min_inner_size([900.0, 600.0]),
        ..Default::default()
    };
    eframe::run_native("Z Ideal Editor", options, Box::new(|_| Ok(Box::new(app))))
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum GizmoMode {
    Translate,
    Rotate,
    Scale,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
enum AssetBrowserFilter {
    #[default]
    All,
    Scenes,
    Models,
    Audio,
}

fn asset_browser_matches(path: &Path, query: &str, filter: AssetBrowserFilter) -> bool {
    let matches_kind = match filter {
        AssetBrowserFilter::All => true,
        AssetBrowserFilter::Scenes => is_scene_path(path),
        AssetBrowserFilter::Models => is_gltf_path(path),
        AssetBrowserFilter::Audio => is_audio_path(path),
    };
    if !matches_kind {
        return false;
    }
    let query = query.trim().to_lowercase();
    query.is_empty()
        || path
            .file_name()
            .is_some_and(|name| name.to_string_lossy().to_lowercase().contains(&query))
}

struct GizmoDrag {
    entity: Entity,
    axis: Vec3,
    mode: GizmoMode,
    space: TransformGizmoSpace,
    screen_axis: egui::Vec2,
    handle_segment: usize,
    units_per_pixel: f32,
    last_pointer: egui::Pos2,
    last_error: Option<String>,
    history: SceneSnapshot,
}

fn viewport_hint_anchor(rect: egui::Rect) -> egui::Pos2 {
    rect.left_bottom() + egui::vec2(8.0, -8.0)
}

fn viewport_color_image(pixels: &ViewportPixels) -> Result<egui::ColorImage, String> {
    let width = usize::try_from(pixels.width)
        .map_err(|_| "viewport image width exceeds the host address space".to_owned())?;
    let height = usize::try_from(pixels.height)
        .map_err(|_| "viewport image height exceeds the host address space".to_owned())?;
    if width == 0 || height == 0 {
        return Err("viewport image dimensions must be nonzero".to_owned());
    }
    let expected_bytes = width
        .checked_mul(height)
        .and_then(|pixel_count| pixel_count.checked_mul(4))
        .ok_or_else(|| "viewport image byte count overflowed".to_owned())?;
    let expected_bytes_u64 = u64::try_from(expected_bytes)
        .map_err(|_| "viewport image byte count exceeds the supported range".to_owned())?;
    if expected_bytes_u64 > MAX_VIEWPORT_READBACK_BYTES {
        return Err(format!(
            "viewport image exceeds the {} MiB presentation limit",
            MAX_VIEWPORT_READBACK_BYTES / (1024 * 1024)
        ));
    }
    if pixels.rgba8.len() != expected_bytes {
        return Err(format!(
            "viewport image has {} RGBA8 bytes; expected {expected_bytes}",
            pixels.rgba8.len()
        ));
    }
    Ok(egui::ColorImage::from_rgba_unmultiplied(
        [width, height],
        &pixels.rgba8,
    ))
}

pub(crate) struct ViewportPresentation {
    texture: Option<egui::TextureHandle>,
    extent: Option<[usize; 2]>,
}

impl ViewportPresentation {
    pub(crate) fn update(
        &mut self,
        context: &egui::Context,
        pixels: &ViewportPixels,
    ) -> Result<(), String> {
        let image = viewport_color_image(pixels)?;
        let size = image.size;
        match (&mut self.texture, self.extent) {
            (Some(texture), Some(previous_size)) if previous_size == size => {
                texture.set(image, egui::TextureOptions::LINEAR);
            }
            _ => {
                self.texture = Some(context.load_texture(
                    "z-ideal-vulkan-viewport",
                    image,
                    egui::TextureOptions::LINEAR,
                ));
            }
        }
        self.extent = Some(size);
        Ok(())
    }

    pub(crate) fn clear(&mut self) {
        self.texture = None;
        self.extent = None;
    }

    pub(crate) fn paint(&self, painter: &egui::Painter, rect: egui::Rect) -> bool {
        let (Some(texture), Some([width, height])) = (&self.texture, self.extent) else {
            return false;
        };
        let available = rect.size();
        if available.x <= 0.0 || available.y <= 0.0 {
            return false;
        }
        let source_size = egui::vec2(width as f32, height as f32);
        let scale = (available.x / source_size.x).min(available.y / source_size.y);
        if !scale.is_finite() || scale <= 0.0 {
            return false;
        }
        let image_rect = egui::Rect::from_center_size(rect.center(), source_size * scale);
        painter.image(
            texture.id(),
            image_rect,
            egui::Rect::from_min_max(egui::Pos2::ZERO, egui::pos2(1.0, 1.0)),
            egui::Color32::WHITE,
        );
        true
    }
}

/// Owns the editor's headless Vulkan PBR device and CPU-presentable viewport target.
struct EditorViewportGpu {
    context: VulkanContext,
    environment: PbrEnvironment,
    target: Option<VulkanOffscreenTarget>,
    asset_revision: u64,
    asset_cache: AssetCache<GltfImport>,
    texture_cache: GltfMaterialTextureCache,
    texture_sets: BTreeMap<(AssetUri, usize), GltfMaterialTextureSet<'static>>,
    textures_uploaded: bool,
    meshes: Option<VulkanSceneMeshes>,
    mesh_signature: BTreeSet<(AssetUri, usize)>,
    last_render: Option<Instant>,
}

impl EditorViewportGpu {
    fn new() -> Result<Self, String> {
        let context = VulkanContext::new(&VulkanConfig {
            application_name: "Z Ideal editor offscreen viewport".to_owned(),
            enable_validation: std::env::var_os("Z_IDEAL_VULKAN_VALIDATION").is_some(),
        })
        .map_err(|error| format!("could not initialize editor Vulkan device: {error}"))?;
        let environment = PbrEnvironment::new(context.device_owner())?;
        Ok(Self {
            context,
            environment,
            target: None,
            asset_revision: u64::MAX,
            asset_cache: AssetCache::new(),
            texture_cache: GltfMaterialTextureCache::default(),
            texture_sets: BTreeMap::new(),
            textures_uploaded: false,
            meshes: None,
            mesh_signature: BTreeSet::new(),
            last_render: None,
        })
    }

    fn sync_assets(
        &mut self,
        imports: &BTreeMap<AssetUri, GltfImport>,
        revision: u64,
    ) -> Result<(), String> {
        if self.asset_revision == revision {
            return Ok(());
        }
        let mut asset_cache = AssetCache::new();
        let mut texture_cache = GltfMaterialTextureCache::default();
        let mut texture_sets = BTreeMap::new();
        let fallback_material = ImportedMaterial {
            name: Some("editor-default".to_owned()),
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
        };
        for (uri, import) in imports {
            asset_cache
                .insert(AssetId::from_uri(AssetKind::Mesh, uri), import.clone())
                .map_err(|error| format!("could not cache editor mesh asset {uri}: {error}"))?;
            for (index, material) in import.materials.iter().enumerate() {
                let textures = texture_cache
                    .material_set(self.context.device(), uri, import, material)
                    .map_err(|error| {
                        format!("could not upload material {index} from {uri}: {error}")
                    })?;
                texture_sets.insert((uri.clone(), index), textures);
            }
            let fallback = texture_cache
                .material_set(self.context.device(), uri, import, &fallback_material)
                .map_err(|error| {
                    format!("could not upload fallback material for {uri}: {error}")
                })?;
            texture_sets.insert((uri.clone(), usize::MAX), fallback);
        }
        self.asset_cache = asset_cache;
        self.texture_cache = texture_cache;
        self.texture_sets = texture_sets;
        self.textures_uploaded = false;
        self.meshes = None;
        self.mesh_signature.clear();
        self.last_render = None;
        self.asset_revision = revision;
        Ok(())
    }

    fn render(
        &mut self,
        imports: &BTreeMap<AssetUri, GltfImport>,
        asset_revision: u64,
        snapshot: &RenderSceneSnapshot,
        extent: [u32; 2],
    ) -> Result<Option<ViewportPixels>, String> {
        if extent[0] == 0 || extent[1] == 0 {
            return Err("viewport target extent must be nonzero".to_owned());
        }
        self.sync_assets(imports, asset_revision)?;
        if self
            .target
            .as_ref()
            .is_none_or(|target| target.extent() != extent)
        {
            self.target = Some(
                VulkanOffscreenTarget::new(self.context.device(), extent[0], extent[1])
                    .map_err(|error| format!("could not resize Vulkan viewport target: {error}"))?,
            );
            self.last_render = None;
        }
        let now = Instant::now();
        if self
            .last_render
            .is_some_and(|last| now.saturating_duration_since(last) < Duration::from_millis(33))
        {
            return Ok(None);
        }

        let required_meshes = snapshot
            .meshes
            .iter()
            .map(|instance| {
                (
                    instance.source.source_uri.clone(),
                    instance.source.mesh_index,
                )
            })
            .collect::<BTreeSet<_>>();
        if self.mesh_signature != required_meshes {
            self.meshes = Some(
                VulkanSceneMeshes::upload(self.context.device(), &self.asset_cache, snapshot)
                    .map_err(|error| format!("could not upload editor scene meshes: {error}"))?,
            );
            self.mesh_signature = required_meshes;
        }

        let target = self
            .target
            .as_mut()
            .ok_or_else(|| "editor viewport target was not initialized".to_owned())?;
        if !self.textures_uploaded && !self.texture_sets.is_empty() {
            render_vulkan_material_texture_upload_offscreen_frame(target, &self.texture_cache)
                .map_err(|error| format!("could not upload editor material textures: {error}"))?;
            self.textures_uploaded = true;
        }
        if snapshot.meshes.is_empty() {
            let pixels = target
                .render_clear_and_readback([0.025, 0.03, 0.04, 1.0])
                .map_err(|error| format!("could not clear editor viewport: {error}"))?;
            self.last_render = Some(now);
            return Ok(Some(pixels));
        }
        let meshes = self
            .meshes
            .as_ref()
            .ok_or_else(|| "editor scene mesh upload was not initialized".to_owned())?;
        let (_, pixels) = render_pbr_offscreen_frame(
            snapshot,
            meshes,
            &self.environment,
            &self.asset_cache,
            &self.texture_sets,
            target,
        )?;
        self.last_render = Some(now);
        Ok(Some(pixels))
    }
}

struct EditorApp {
    project_root: PathBuf,
    authoring_world: World,
    scene_history: SceneHistory,
    play_session: Option<EditorPlaySession>,
    script_build_worker: Option<ScriptBuildWorker>,
    audio_build_worker: Option<AudioBuildWorker>,
    audio_build_retry: Option<(PathBuf, u64, Instant)>,
    audio_mounted_generation: Option<PathBuf>,
    audio_build_start_retry_at: Option<Instant>,
    script_build_retry_at: Option<Instant>,
    script_build_start_retry_at: Option<Instant>,
    diagnostics: ScriptDiagnosticsPanel,
    script_package_path: String,
    script_source_path: String,
    script_reference_input: String,
    audio_clip_input: String,
    audio_package_path: String,
    export_game_name: String,
    export_runtime_path: String,
    export_output_path: String,
    export_scripts_path: String,
    export_audio_path: String,
    scene_path: String,
    current_scene_path: Option<PathBuf>,
    selected_entity: Option<Entity>,
    viewport_camera: Option<Entity>,
    viewport_presentation: ViewportPresentation,
    viewport_gpu: Option<EditorViewportGpu>,
    viewport_gpu_error: Option<String>,
    asset_revision: u64,
    gizmo_drag: Option<GizmoDrag>,
    gizmo_mode: GizmoMode,
    gizmo_space: TransformGizmoSpace,
    asset_entries: Vec<PathBuf>,
    asset_search: String,
    asset_filter: AssetBrowserFilter,
    imported_assets: BTreeMap<AssetUri, GltfImport>,
    asset_catalog: AssetCatalog,
    asset_change_tracker: AssetChangeTracker,
    asset_changes: Vec<AssetChange>,
    next_asset_scan: Instant,
    status: Option<String>,
    last_frame: Instant,
}

impl EditorApp {
    fn new() -> Result<Self, String> {
        let project_root = std::env::current_dir().map_err(|error| error.to_string())?;
        let mut authoring_world = World::new();
        authoring_world
            .register_component::<Transform>()
            .map_err(|error| error.to_string())?;
        register_scene_components(&mut authoring_world).map_err(|error| error.to_string())?;
        let camera = authoring_world.spawn().map_err(|error| error.to_string())?;
        authoring_world
            .insert(
                camera,
                Transform::new(Vec3::new(0.0, 0.0, 5.0), Quat::IDENTITY, Vec3::ONE)
                    .map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?;
        authoring_world
            .insert(
                camera,
                PerspectiveCamera::new(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 1_000.0)
                    .map_err(|error| error.to_string())?,
            )
            .map_err(|error| error.to_string())?;

        let asset_entries = scan_project_assets(&project_root)?;
        let asset_catalog = load_asset_catalog(&project_root)?;
        let mut asset_change_tracker = AssetChangeTracker::new(AssetChangeLimits::default())
            .map_err(|error| format!("could not initialize asset change tracker: {error}"))?;
        asset_change_tracker
            .scan(&project_root, asset_uris(&project_root, &asset_entries)?)
            .map_err(|error| format!("could not initialize asset change snapshot: {error}"))?;
        Ok(Self {
            project_root: project_root.clone(),
            authoring_world,
            scene_history: SceneHistory::default(),
            play_session: None,
            script_build_worker: None,
            audio_build_worker: None,
            audio_build_retry: None,
            audio_mounted_generation: None,
            audio_build_start_retry_at: None,
            script_build_retry_at: None,
            script_build_start_retry_at: None,
            diagnostics: ScriptDiagnosticsPanel::default(),
            script_package_path: String::new(),
            script_source_path: String::new(),
            script_reference_input: String::new(),
            audio_clip_input: "audio/clip.wav".to_owned(),
            audio_package_path: "build/audio/generation-00000001".to_owned(),
            export_game_name: project_root
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or("My Game")
                .to_owned(),
            export_runtime_path: "target/release/z-ideal-runtime-app".to_owned(),
            export_output_path: "build/releases/game".to_owned(),
            export_scripts_path: String::new(),
            export_audio_path: String::new(),
            scene_path: String::new(),
            current_scene_path: None,
            selected_entity: None,
            viewport_camera: None,
            viewport_presentation: ViewportPresentation {
                texture: None,
                extent: None,
            },
            viewport_gpu: None,
            viewport_gpu_error: None,
            asset_revision: 0,
            gizmo_drag: None,
            gizmo_mode: GizmoMode::Translate,
            gizmo_space: TransformGizmoSpace::World,
            asset_entries,
            asset_search: String::new(),
            asset_filter: AssetBrowserFilter::All,
            imported_assets: BTreeMap::new(),
            asset_catalog,
            asset_change_tracker,
            asset_changes: Vec::new(),
            next_asset_scan: Instant::now() + Duration::from_secs(2),
            status: Some("Ready. The authoring scene is isolated from play mode.".to_owned()),
            last_frame: Instant::now(),
        })
    }

    fn capture_scene_change(&self) -> Result<SceneSnapshot, String> {
        SceneHistory::capture(&self.authoring_world)
            .map_err(|error| format!("Could not capture authoring history: {error}"))
    }

    fn commit_scene_change(&mut self, snapshot: SceneSnapshot) {
        if let Err(error) = self.scene_history.commit(snapshot) {
            self.status = Some(format!(
                "Scene edit succeeded but history could not retain it: {error}"
            ));
        }
    }

    fn finish_active_gizmo_drag(&mut self) {
        if let Some(drag) = self.gizmo_drag.take() {
            self.commit_scene_change(drag.history);
            if let Some(error) = drag.last_error {
                self.status = Some(error);
            }
        }
    }

    fn undo_authoring_change(&mut self) {
        self.finish_active_gizmo_drag();
        if self.play_session.is_some() {
            self.status = Some("Stop play mode before undoing authoring changes.".to_owned());
            return;
        }
        match self.scene_history.undo(&mut self.authoring_world) {
            Ok(true) => {
                self.selected_entity = None;
                self.viewport_camera = None;
                self.status = Some("Undid the last scene change.".to_owned());
            }
            Ok(false) => self.status = Some("Nothing to undo.".to_owned()),
            Err(error) => self.status = Some(format!("Undo failed: {error}")),
        }
    }

    fn redo_authoring_change(&mut self) {
        self.finish_active_gizmo_drag();
        if self.play_session.is_some() {
            self.status = Some("Stop play mode before redoing authoring changes.".to_owned());
            return;
        }
        match self.scene_history.redo(&mut self.authoring_world) {
            Ok(true) => {
                self.selected_entity = None;
                self.viewport_camera = None;
                self.status = Some("Redid the last scene change.".to_owned());
            }
            Ok(false) => self.status = Some("Nothing to redo.".to_owned()),
            Err(error) => self.status = Some(format!("Redo failed: {error}")),
        }
    }

    fn load_scene_file(&mut self) {
        self.finish_active_gizmo_drag();
        if self.play_session.is_some() {
            self.status = Some("Stop play mode before loading an authoring scene.".to_owned());
            return;
        }
        let requested = PathBuf::from(self.scene_path.trim());
        if requested.as_os_str().is_empty() {
            self.status = Some("Enter a project scene path first.".to_owned());
            return;
        }
        let resolved = if requested.is_absolute() {
            requested
        } else {
            self.project_root.join(requested)
        };
        let result = (|| -> Result<(), Box<dyn std::error::Error>> {
            let canonical_root = self.project_root.canonicalize()?;
            let canonical_scene = resolved.canonicalize()?;
            if !canonical_scene.starts_with(&canonical_root) {
                return Err("scene path resolves outside the project root".into());
            }
            let file = File::open(&canonical_scene)?;
            let mut bytes = Vec::new();
            file.take((MAX_SCENE_DOCUMENT_BYTES + 1) as u64)
                .read_to_end(&mut bytes)?;
            if bytes.len() > MAX_SCENE_DOCUMENT_BYTES {
                return Err(format!(
                    "scene document exceeds the {MAX_SCENE_DOCUMENT_BYTES} byte limit"
                )
                .into());
            }
            let source = String::from_utf8(bytes)?;
            let mut staging = World::new();
            register_scene_components(&mut staging)?;
            staging.load_scene_json(&source)?;
            let mut loaded_assets = BTreeMap::new();
            for entity in staging.entities_with::<GltfMeshInstance>() {
                let mesh = staging
                    .get::<GltfMeshInstance>(entity)
                    .ok_or("scene mesh entity became unavailable during asset resolution")?;
                let uri = mesh.source_uri.clone();
                if loaded_assets.contains_key(&uri) {
                    continue;
                }
                let asset_path = canonical_root.join(uri.as_str());
                let canonical_asset = asset_path.canonicalize()?;
                if !canonical_asset.starts_with(&canonical_root) {
                    return Err(
                        format!("scene asset URI {uri} resolves outside the project root").into(),
                    );
                }
                let imported = GltfImporter::import(&canonical_asset)?;
                loaded_assets.insert(uri, imported);
            }
            self.authoring_world = staging;
            self.scene_history.clear();
            self.selected_entity = None;
            self.imported_assets = loaded_assets;
            self.current_scene_path = Some(canonical_scene);
            Ok(())
        })();
        match result {
            Ok(()) => self.status = Some(format!("Loaded scene: {}", resolved.display())),
            Err(error) => self.status = Some(format!("Could not load scene: {error}")),
        }
    }

    fn save_scene_file(&mut self, save_as: bool) {
        self.finish_active_gizmo_drag();
        if self.play_session.is_some() {
            self.status = Some("Stop play mode before saving the authoring scene.".to_owned());
            return;
        }
        let requested = if save_as || self.current_scene_path.is_none() {
            let entered = self.scene_path.trim();
            if entered.is_empty() {
                self.status = Some("Enter a project-relative .zscene path first.".to_owned());
                return;
            }
            PathBuf::from(entered)
        } else if let Some(path) = self.current_scene_path.as_ref() {
            path.clone()
        } else {
            self.status = Some("Choose a scene path before saving.".to_owned());
            return;
        };
        match write_scene_document(&self.project_root, &requested, &self.authoring_world) {
            Ok(saved_path) => {
                self.current_scene_path = Some(saved_path.clone());
                self.scene_path = saved_path
                    .strip_prefix(&self.project_root)
                    .unwrap_or(&saved_path)
                    .to_string_lossy()
                    .into_owned();
                let saved_message = format!("Saved scene: {}", saved_path.display());
                if let Ok(entries) = scan_project_assets(&self.project_root) {
                    self.asset_entries = entries;
                }
                self.status = Some(saved_message);
            }
            Err(error) => self.status = Some(format!("Could not save scene: {error}")),
        }
    }

    fn refresh_asset_browser(&mut self) {
        match scan_project_assets(&self.project_root) {
            Ok(entries) => {
                let uris = match asset_uris(&self.project_root, &entries) {
                    Ok(uris) => uris,
                    Err(error) => {
                        self.status = Some(format!("Could not identify project assets: {error}"));
                        return;
                    }
                };
                match self.asset_change_tracker.scan(&self.project_root, uris) {
                    Ok(changes) => self.asset_changes = changes,
                    Err(error) => {
                        self.status =
                            Some(format!("Could not fingerprint project assets: {error}"));
                        return;
                    }
                }
                let count = entries.len();
                self.asset_entries = entries;
                self.status = Some(format!(
                    "Asset browser refreshed: {count} supported file(s)."
                ));
            }
            Err(error) => self.status = Some(format!("Could not scan project assets: {error}")),
        }
    }

    fn poll_asset_changes(&mut self, now: Instant) {
        if now < self.next_asset_scan {
            return;
        }
        self.next_asset_scan = now + Duration::from_secs(2);
        let result = scan_project_assets(&self.project_root).and_then(|entries| {
            let uris = asset_uris(&self.project_root, &entries)?;
            self.asset_change_tracker
                .scan(&self.project_root, uris)
                .map(|changes| (entries, changes))
                .map_err(|error| format!("asset fingerprint scan failed: {error}"))
        });
        match result {
            Ok((entries, changes)) => {
                self.asset_entries = entries;
                if !changes.is_empty() {
                    let changed_count = changes.len();
                    self.asset_changes = changes;
                    self.status = Some(format!(
                        "{changed_count} project asset change(s) detected. Review the Assets panel; imported scene instances have not been reloaded."
                    ));
                }
            }
            Err(error) => self.status = Some(format!("Asset change scan failed: {error}")),
        }
    }

    fn import_audio_file(&mut self, path: &Path) {
        let result = (|| -> Result<AssetUri, Box<dyn std::error::Error>> {
            let assets_root = self.project_root.join("assets").canonicalize()?;
            let source = path.canonicalize()?;
            if !source.starts_with(&assets_root) {
                return Err("audio asset path resolves outside assets/".into());
            }
            let relative = source.strip_prefix(&assets_root)?;
            let uri_text = relative.to_string_lossy().replace('\\', "/");
            let uri = AssetUri::new(uri_text)?;
            let mut bytes = Vec::new();
            File::open(&source)?
                .take((MAX_AUDIO_SOURCE_BYTES as u64).saturating_add(1))
                .read_to_end(&mut bytes)?;
            if bytes.len() > MAX_AUDIO_SOURCE_BYTES {
                return Err(format!("audio source exceeds {MAX_AUDIO_SOURCE_BYTES} bytes").into());
            }
            let imported = AudioImporter.import(uri.clone(), &bytes)?;
            let mut updated_catalog = self.asset_catalog.clone();
            updated_catalog.upsert(imported.metadata().clone())?;
            persist_asset_catalog(&self.project_root, &updated_catalog)?;
            self.asset_catalog = updated_catalog;
            Ok(uri)
        })();
        match result {
            Ok(uri) => {
                self.status = Some(format!(
                    "Registered or refreshed audio asset {uri} in the project catalog."
                ))
            }
            Err(error) => {
                self.status = Some(format!(
                    "Could not import audio {}: {error}",
                    path.display()
                ))
            }
        }
    }

    fn open_scene_asset(&mut self, path: &Path) {
        if self.play_session.is_some() {
            self.status = Some("Stop play mode before opening an authoring scene.".to_owned());
            return;
        }
        let result = (|| -> Result<PathBuf, Box<dyn std::error::Error>> {
            let root = self.project_root.canonicalize()?;
            let source = path.canonicalize()?;
            if !source.starts_with(&root) {
                return Err("scene asset path resolves outside the project root".into());
            }
            let relative = source.strip_prefix(&root)?;
            Ok(relative.to_path_buf())
        })();
        match result {
            Ok(relative) => {
                self.scene_path = relative.to_string_lossy().replace('\\', "/");
                self.load_scene_file();
            }
            Err(error) => self.status = Some(format!("Could not open scene asset: {error}")),
        }
    }

    fn import_gltf_file(&mut self, path: &Path) {
        if self.play_session.is_some() {
            self.status =
                Some("Stop play mode before importing into the authoring scene.".to_owned());
            return;
        }
        let result = (|| -> Result<AssetUri, Box<dyn std::error::Error>> {
            let root = self.project_root.canonicalize()?;
            let source = path.canonicalize()?;
            if !source.starts_with(&root) {
                return Err("asset path resolves outside the project root".into());
            }
            let relative = source.strip_prefix(&root)?;
            let uri_text = relative.to_string_lossy().replace('\\', "/");
            let uri = AssetUri::new(uri_text)?;
            let import = GltfImporter::import(&source)?;
            instantiate_default_gltf_scene(&mut self.authoring_world, &import, uri.clone())?;
            self.imported_assets.insert(uri.clone(), import);
            self.asset_revision = self.asset_revision.saturating_add(1);
            self.viewport_gpu_error = None;
            Ok(uri)
        })();
        match result {
            Ok(uri) => self.status = Some(format!("Imported {uri} into the authoring scene.")),
            Err(error) => {
                self.status = Some(format!("Could not import {}: {error}", path.display()))
            }
        }
    }

    fn active_viewport_world(&self) -> &World {
        self.play_session
            .as_ref()
            .map_or(&self.authoring_world, |session| {
                session.simulation().world()
            })
    }

    #[allow(dead_code)]
    fn update_viewport_pixels(
        &mut self,
        context: &egui::Context,
        pixels: &ViewportPixels,
    ) -> Result<(), String> {
        self.viewport_presentation.update(context, pixels)
    }

    fn prepare_viewport_snapshot(&mut self) -> Result<RenderSceneSnapshot, String> {
        let camera = {
            let world = self.active_viewport_world();
            let cameras = world.entities_with::<PerspectiveCamera>();
            self.viewport_camera
                .filter(|candidate| cameras.contains(candidate))
                .or_else(|| cameras.first().copied())
        };
        self.viewport_camera = camera;
        let camera =
            camera.ok_or_else(|| "The active scene has no perspective camera.".to_owned())?;
        let snapshot = extract_render_scene(self.active_viewport_world(), camera)
            .map_err(|error| format!("Could not extract viewport scene: {error}"))?;
        let required_assets = snapshot
            .meshes
            .iter()
            .map(|mesh| mesh.source.source_uri.clone())
            .collect::<BTreeSet<_>>();
        for uri in required_assets {
            if self.imported_assets.contains_key(&uri) {
                continue;
            }
            let root = self
                .project_root
                .canonicalize()
                .map_err(|error| format!("Could not resolve project root: {error}"))?;
            let source = self.project_root.join(uri.to_string());
            let source = source
                .canonicalize()
                .map_err(|error| format!("Could not resolve scene mesh asset {uri}: {error}"))?;
            if !source.starts_with(&root) {
                return Err(format!(
                    "Scene mesh asset {uri} resolves outside the project root."
                ));
            }
            let import = GltfImporter::import(&source)
                .map_err(|error| format!("Could not import scene mesh asset {uri}: {error}"))?;
            self.imported_assets.insert(uri, import);
            self.asset_revision = self.asset_revision.saturating_add(1);
            self.viewport_gpu_error = None;
        }
        Ok(snapshot)
    }

    fn render_viewport_frame(
        &mut self,
        context: &egui::Context,
        snapshot: &RenderSceneSnapshot,
        extent: [u32; 2],
    ) -> Result<(), String> {
        if snapshot.meshes.is_empty() {
            return Ok(());
        }
        if let Some(error) = &self.viewport_gpu_error {
            return Err(error.clone());
        }
        if self.viewport_gpu.is_none() {
            match EditorViewportGpu::new() {
                Ok(gpu) => self.viewport_gpu = Some(gpu),
                Err(error) => {
                    self.viewport_gpu_error = Some(error.clone());
                    return Err(error);
                }
            }
        }
        let imports = &self.imported_assets;
        let revision = self.asset_revision;
        let gpu = self
            .viewport_gpu
            .as_mut()
            .ok_or_else(|| "editor Vulkan viewport was not initialized".to_owned())?;
        let pixels = match gpu.render(imports, revision, snapshot, extent) {
            Ok(pixels) => pixels,
            Err(error) => {
                self.viewport_gpu_error = Some(error.clone());
                return Err(error);
            }
        };
        if let Some(pixels) = pixels {
            self.viewport_presentation.update(context, &pixels)?;
        }
        Ok(())
    }

    fn draw_viewport_panel(&mut self, ui: &mut egui::Ui) {
        ui.heading("Vulkan scene viewport");
        let camera_entities = self
            .active_viewport_world()
            .entities_with::<PerspectiveCamera>();
        let snapshot = self.prepare_viewport_snapshot();
        ui.horizontal(|ui| {
            ui.label("Camera");
            let selected = self.viewport_camera;
            egui::ComboBox::from_id_salt("viewport_camera")
                .selected_text(
                    selected.map_or_else(|| "None".to_owned(), |entity| format!("{entity:?}")),
                )
                .show_ui(ui, |ui| {
                    for camera in &camera_entities {
                        ui.selectable_value(
                            &mut self.viewport_camera,
                            Some(*camera),
                            format!("{camera:?}"),
                        );
                    }
                });
        });
        match snapshot {
            Ok(snapshot) => {
                ui.label(format!(
                    "Scene extraction ready · {} mesh instance(s) · {} imported asset(s)",
                    snapshot.meshes.len(),
                    self.imported_assets.len()
                ));
                ui.group(|ui| {
                    self.draw_transform_gizmo(ui, &snapshot);
                });
            }
            Err(error) => {
                ui.group(|ui| {
                    ui.set_min_height(220.0);
                    ui.centered_and_justified(|ui| ui.label(error));
                });
            }
        }
    }

    fn draw_transform_gizmo(&mut self, ui: &mut egui::Ui, snapshot: &RenderSceneSnapshot) {
        let mut snapshot = snapshot.clone();
        ui.add_enabled_ui(self.gizmo_drag.is_none(), |ui| {
            ui.horizontal(|ui| {
                ui.selectable_value(&mut self.gizmo_mode, GizmoMode::Translate, "Move");
                ui.selectable_value(&mut self.gizmo_mode, GizmoMode::Rotate, "Rotate");
                ui.selectable_value(&mut self.gizmo_mode, GizmoMode::Scale, "Scale");
                ui.separator();
                ui.add_enabled_ui(self.gizmo_mode != GizmoMode::Scale, |ui| {
                    ui.selectable_value(&mut self.gizmo_space, TransformGizmoSpace::World, "World");
                    ui.selectable_value(&mut self.gizmo_space, TransformGizmoSpace::Local, "Local");
                });
            });
        });
        let (rect, _) = ui.allocate_exact_size(
            egui::vec2(ui.available_width().max(180.0), 230.0),
            egui::Sense::hover(),
        );
        if snapshot.meshes.is_empty() {
            self.viewport_presentation.clear();
        } else if let Some(mut camera) = self
            .active_viewport_world()
            .get::<PerspectiveCamera>(snapshot.camera_entity)
            .copied()
        {
            let aspect = rect.width() / rect.height();
            if let Err(error) = camera.set_aspect_ratio(aspect) {
                self.viewport_gpu_error = Some(format!("Invalid viewport camera aspect: {error}"));
            } else if let Ok(projection) = camera.projection_matrix() {
                snapshot.projection = projection;
            }
        }
        if !snapshot.meshes.is_empty() && self.viewport_gpu_error.is_none() {
            let pixels_per_point = ui.ctx().pixels_per_point();
            let extent = [
                (rect.width() * pixels_per_point).ceil().clamp(1.0, 4_096.0) as u32,
                (rect.height() * pixels_per_point)
                    .ceil()
                    .clamp(1.0, 4_096.0) as u32,
            ];
            if let Err(error) = self.render_viewport_frame(ui.ctx(), &snapshot, extent) {
                self.status = Some(format!("Vulkan viewport rendering failed: {error}"));
            }
        }
        let painter = ui.painter_at(rect);
        painter.rect_filled(rect, 3.0, egui::Color32::from_rgb(24, 28, 34));
        if !self.viewport_presentation.paint(&painter, rect) {
            let message = self.viewport_gpu_error.as_deref().unwrap_or({
                if snapshot.meshes.is_empty() {
                    "Import a glTF model to render the scene"
                } else {
                    "Waiting for a Vulkan PBR frame"
                }
            });
            painter.text(
                rect.center(),
                egui::Align2::CENTER_CENTER,
                message,
                egui::FontId::proportional(13.0),
                egui::Color32::LIGHT_GRAY,
            );
        }
        painter.rect_stroke(
            rect,
            3.0,
            egui::Stroke::new(1.0_f32, egui::Color32::from_gray(70)),
            egui::StrokeKind::Inside,
        );

        if self.play_session.is_some() {
            painter.text(
                viewport_hint_anchor(rect),
                egui::Align2::LEFT_BOTTOM,
                "Stop Play to manipulate authoring transforms",
                egui::FontId::proportional(13.0),
                egui::Color32::LIGHT_GRAY,
            );
            return;
        }
        let Some(entity) = self.selected_entity else {
            painter.text(
                viewport_hint_anchor(rect),
                egui::Align2::LEFT_BOTTOM,
                "Select an entity to show transform handles",
                egui::FontId::proportional(13.0),
                egui::Color32::LIGHT_GRAY,
            );
            return;
        };
        if !self.authoring_world.is_alive(entity) {
            self.selected_entity = None;
            self.gizmo_drag = None;
            return;
        }
        let Some(_) = self.authoring_world.get::<Transform>(entity) else {
            painter.text(
                viewport_hint_anchor(rect),
                egui::Align2::LEFT_BOTTOM,
                "Selected entity has no Transform component",
                egui::FontId::proportional(13.0),
                egui::Color32::LIGHT_GRAY,
            );
            return;
        };
        let Some(camera) = self
            .authoring_world
            .get::<PerspectiveCamera>(snapshot.camera_entity)
        else {
            return;
        };
        let Ok(entity_world) = self.authoring_world.world_transform(entity) else {
            return;
        };
        let camera_world = snapshot.view.inverse();
        if !camera_world.is_finite() {
            return;
        }
        let world_position = entity_world.transform_point3(Vec3::ZERO);
        let camera_position = snapshot.view.transform_point3(world_position);
        let depth = -camera_position.z;
        if !world_position.is_finite() || !depth.is_finite() || depth <= camera.near_plane() {
            painter.text(
                viewport_hint_anchor(rect),
                egui::Align2::LEFT_BOTTOM,
                "Selected entity is behind or too close to the viewport camera",
                egui::FontId::proportional(13.0),
                egui::Color32::LIGHT_GRAY,
            );
            return;
        }
        let clip = snapshot.projection * snapshot.view * world_position.extend(1.0);
        if !clip.is_finite() || clip.w <= f32::EPSILON {
            return;
        }
        let ndc = clip.truncate() / clip.w;
        if !ndc.is_finite() || ndc.x.abs() > 1.0 || ndc.y.abs() > 1.0 {
            painter.text(
                viewport_hint_anchor(rect),
                egui::Align2::LEFT_BOTTOM,
                "Selected entity is outside the viewport camera",
                egui::FontId::proportional(13.0),
                egui::Color32::LIGHT_GRAY,
            );
            return;
        }
        let origin =
            rect.center() + egui::vec2(ndc.x * rect.width() * 0.5, -ndc.y * rect.height() * 0.5);
        let camera_right = camera_world.transform_vector3(Vec3::X).normalize_or_zero();
        let camera_up = camera_world.transform_vector3(Vec3::Y).normalize_or_zero();
        let Some(units_per_pixel) =
            gizmo_world_units_per_pixel(depth, camera.vertical_fov_radians(), rect.height())
        else {
            return;
        };
        painter.circle_filled(origin, 5.0, egui::Color32::WHITE);
        painter.text(
            rect.left_top() + egui::vec2(8.0, 8.0),
            egui::Align2::LEFT_TOP,
            format!("Entity {} · {:?}", entity.index(), self.gizmo_mode),
            egui::FontId::proportional(12.0),
            egui::Color32::LIGHT_GRAY,
        );

        let Ok(entity_world_rotation) = entity_world_rotation(&self.authoring_world, entity) else {
            return;
        };
        let mut rotation_interactions = Vec::new();
        for (index, (local_axis, label, color)) in [
            (Vec3::X, "X", egui::Color32::from_rgb(235, 82, 82)),
            (Vec3::Y, "Y", egui::Color32::from_rgb(90, 210, 115)),
            (Vec3::Z, "Z", egui::Color32::from_rgb(90, 145, 245)),
        ]
        .into_iter()
        .enumerate()
        {
            let uses_local_axes = self.gizmo_mode == GizmoMode::Scale
                || self.gizmo_space == TransformGizmoSpace::Local;
            let world_axis = if uses_local_axes {
                entity_world_rotation * local_axis
            } else {
                local_axis
            };
            let operation_axis = if uses_local_axes {
                local_axis
            } else {
                world_axis
            };
            let Some((handle_axis, drag_axis)) =
                gizmo_screen_axes(world_axis, camera_right, camera_up, self.gizmo_mode)
            else {
                continue;
            };
            let ring_points = if self.gizmo_mode == GizmoMode::Rotate {
                rotation_ring_points(
                    rect,
                    world_position,
                    world_axis,
                    units_per_pixel * 68.0,
                    &snapshot,
                )
            } else {
                Vec::new()
            };
            if self.gizmo_mode == GizmoMode::Rotate && ring_points.len() < 2 {
                continue;
            }
            let endpoint = if self.gizmo_mode == GizmoMode::Rotate {
                ring_points[0]
            } else {
                origin + handle_axis * 68.0
            };
            let hovered_color = if self.gizmo_drag.as_ref().is_some_and(|drag| {
                drag.entity == entity && drag.axis == operation_axis && drag.mode == self.gizmo_mode
            }) {
                egui::Color32::WHITE
            } else {
                color
            };
            match self.gizmo_mode {
                GizmoMode::Translate => {
                    painter.line_segment(
                        [origin, endpoint],
                        egui::Stroke::new(3.0_f32, hovered_color),
                    );
                    painter.circle_filled(endpoint, 6.0, hovered_color);
                }
                GizmoMode::Rotate => {
                    draw_rotation_ring(&painter, &ring_points, hovered_color.gamma_multiply(0.72));
                }
                GizmoMode::Scale => {
                    painter.line_segment(
                        [origin, endpoint],
                        egui::Stroke::new(3.0_f32, hovered_color),
                    );
                    painter.rect_filled(
                        egui::Rect::from_center_size(endpoint, egui::vec2(11.0, 11.0)),
                        1.0,
                        hovered_color,
                    );
                }
            }
            let label_position = if self.gizmo_mode == GizmoMode::Rotate {
                endpoint + egui::vec2(8.0, -8.0)
            } else {
                endpoint + handle_axis * 10.0
            };
            painter.text(
                label_position,
                egui::Align2::CENTER_CENTER,
                label,
                egui::FontId::proportional(12.0),
                hovered_color,
            );
            if self.gizmo_mode == GizmoMode::Rotate {
                rotation_interactions.push((operation_axis, index, label, ring_points));
                continue;
            }

            let segment_count = 1;
            for handle_segment in 0..segment_count {
                let (hit_center, segment_axis) = if self.gizmo_mode == GizmoMode::Rotate {
                    let segment = &ring_points[handle_segment..=handle_segment + 1];
                    (
                        segment[0] + (segment[1] - segment[0]) * 0.5,
                        (segment[1] - segment[0]).normalized(),
                    )
                } else {
                    (endpoint, drag_axis)
                };
                let hit_rect = egui::Rect::from_center_size(hit_center, egui::vec2(20.0, 20.0));
                let response = ui.interact(
                    hit_rect,
                    ui.id().with((
                        "transform-gizmo",
                        entity.index(),
                        index,
                        handle_segment,
                        self.gizmo_mode as u8,
                    )),
                    egui::Sense::drag(),
                );
                if response.drag_started()
                    && let Some(pointer) = response.interact_pointer_pos()
                {
                    let press_origin = ui.input(|input| input.pointer.press_origin());
                    let ring_pointer = press_origin.unwrap_or(pointer);
                    let screen_axis = if self.gizmo_mode == GizmoMode::Rotate {
                        closest_rotation_ring_segment(&ring_points, ring_pointer)
                            .filter(|(segment, distance, _)| {
                                *segment == handle_segment && *distance <= 14.0
                            })
                            .map(|(_, _, tangent)| tangent)
                    } else {
                        Some(segment_axis)
                    };
                    if let Some(screen_axis) = screen_axis {
                        match self.capture_scene_change() {
                            Ok(history) => {
                                self.gizmo_drag = Some(GizmoDrag {
                                    entity,
                                    axis: operation_axis,
                                    mode: self.gizmo_mode,
                                    space: self.gizmo_space,
                                    screen_axis,
                                    handle_segment,
                                    units_per_pixel,
                                    last_pointer: if self.gizmo_mode == GizmoMode::Rotate {
                                        ring_pointer
                                    } else {
                                        pointer
                                    },
                                    last_error: None,
                                    history,
                                });
                            }
                            Err(error) => self.status = Some(error),
                        }
                    }
                }

                let mut finish_drag = false;
                if let Some(drag) = self.gizmo_drag.as_mut()
                    && drag.entity == entity
                    && drag.axis == operation_axis
                    && drag.mode == self.gizmo_mode
                    && drag.handle_segment == handle_segment
                {
                    if let Some(pointer) = response.interact_pointer_pos() {
                        let pointer_delta = pointer - drag.last_pointer;
                        drag.last_pointer = pointer;
                        let distance = pointer_delta.dot(drag.screen_axis);
                        let result = match drag.mode {
                            GizmoMode::Translate => {
                                let world_distance = distance * drag.units_per_pixel;
                                (world_distance.is_finite() && world_distance.abs() > f32::EPSILON)
                                    .then(|| {
                                        translate_entity(
                                            &mut self.authoring_world,
                                            drag.entity,
                                            drag.axis * world_distance,
                                            drag.space,
                                        )
                                    })
                            }
                            GizmoMode::Rotate => {
                                let angle = distance * 0.01;
                                (angle.is_finite() && angle.abs() > f32::EPSILON).then(|| {
                                    rotate_entity(
                                        &mut self.authoring_world,
                                        drag.entity,
                                        Quat::from_axis_angle(drag.axis, angle),
                                        drag.space,
                                    )
                                })
                            }
                            GizmoMode::Scale => {
                                let factor = (distance * 0.01).exp();
                                let factors = match drag.axis {
                                    Vec3::X => Vec3::new(factor, 1.0, 1.0),
                                    Vec3::Y => Vec3::new(1.0, factor, 1.0),
                                    _ => Vec3::new(1.0, 1.0, factor),
                                };
                                (factor.is_finite()
                                    && factor > 0.0
                                    && (factor - 1.0).abs() > f32::EPSILON)
                                    .then(|| {
                                        scale_entity(
                                            &mut self.authoring_world,
                                            drag.entity,
                                            factors,
                                        )
                                    })
                            }
                        };
                        if let Some(Err(error)) = result {
                            let message = format!("Gizmo operation rejected: {error}");
                            drag.last_error = Some(message.clone());
                            self.status = Some(message);
                        }
                    }
                    finish_drag = response.drag_stopped();
                }
                if finish_drag && let Some(drag) = self.gizmo_drag.take() {
                    self.commit_scene_change(drag.history);
                    self.status = Some(drag.last_error.unwrap_or_else(|| {
                        format!("{:?} entity {} along {}.", drag.mode, entity.index(), label)
                    }));
                }
            }
        }

        if self.gizmo_mode == GizmoMode::Rotate {
            let response = ui.interact(
                rect,
                ui.id().with(("transform-gizmo-rotation", entity.index())),
                egui::Sense::drag(),
            );
            if response.drag_started()
                && let Some(pointer) = response.interact_pointer_pos()
            {
                let ring_pointer = ui
                    .input(|input| input.pointer.press_origin())
                    .unwrap_or(pointer);
                let nearest = rotation_interactions
                    .iter()
                    .filter_map(|(axis, axis_index, label, points)| {
                        closest_rotation_ring_segment(points, ring_pointer)
                            .filter(|(_, distance, _)| *distance <= 14.0)
                            .map(|(segment, distance, tangent)| {
                                (distance, *axis, *axis_index, *label, segment, tangent)
                            })
                    })
                    .min_by(|left, right| left.0.total_cmp(&right.0));
                if let Some((_, axis, _, _, handle_segment, screen_axis)) = nearest {
                    match self.capture_scene_change() {
                        Ok(history) => {
                            self.gizmo_drag = Some(GizmoDrag {
                                entity,
                                axis,
                                mode: GizmoMode::Rotate,
                                space: self.gizmo_space,
                                screen_axis,
                                handle_segment,
                                units_per_pixel,
                                last_pointer: ring_pointer,
                                last_error: None,
                                history,
                            });
                        }
                        Err(error) => self.status = Some(error),
                    }
                }
            }

            let mut finish_drag = false;
            if let Some(drag) = self.gizmo_drag.as_mut()
                && drag.entity == entity
                && drag.mode == GizmoMode::Rotate
            {
                if let Some(pointer) = response.interact_pointer_pos() {
                    let pointer_delta = pointer - drag.last_pointer;
                    drag.last_pointer = pointer;
                    let angle = pointer_delta.dot(drag.screen_axis) * 0.01;
                    if angle.is_finite()
                        && angle.abs() > f32::EPSILON
                        && let Err(error) = rotate_entity(
                            &mut self.authoring_world,
                            drag.entity,
                            Quat::from_axis_angle(drag.axis, angle),
                            drag.space,
                        )
                    {
                        let message = format!("Gizmo operation rejected: {error}");
                        drag.last_error = Some(message.clone());
                        self.status = Some(message);
                    }
                }
                finish_drag = response.drag_stopped();
            }
            if finish_drag && let Some(drag) = self.gizmo_drag.take() {
                let label = rotation_interactions
                    .iter()
                    .find(|(axis, _, _, _)| *axis == drag.axis)
                    .map_or("axis", |(_, _, label, _)| *label);
                self.commit_scene_change(drag.history);
                self.status = Some(drag.last_error.unwrap_or_else(|| {
                    format!("Rotate entity {} around {label}.", entity.index())
                }));
            }
        }
    }

    fn export_game_package(&mut self) {
        if self.play_session.is_some() {
            self.status = Some("Stop play mode before exporting a game package.".to_owned());
            return;
        }
        let Some(scene_path) = self.current_scene_path.as_ref() else {
            self.status = Some("Save or load a scene before exporting a game package.".to_owned());
            return;
        };
        // Compare canonical paths: on macOS, for example, the temporary
        // directory may be addressed through /var while canonicalize returns
        // /private/var. A lexical prefix check incorrectly treats those paths
        // as unrelated even though they refer to the same project.
        let canonical_project_root = match self.project_root.canonicalize() {
            Ok(path) => path,
            Err(error) => {
                self.status = Some(format!("Could not resolve the project directory: {error}"));
                return;
            }
        };
        let canonical_scene_path = match scene_path.canonicalize() {
            Ok(path) => path,
            Err(error) => {
                self.status = Some(format!("Could not resolve the current scene: {error}"));
                return;
            }
        };
        let relative_scene = match canonical_scene_path.strip_prefix(&canonical_project_root) {
            Ok(path) => path.to_string_lossy().replace('\\', "/"),
            Err(_) => {
                self.status =
                    Some("The current scene is outside the project directory.".to_owned());
                return;
            }
        };
        let optional_path = |value: &str| {
            let value = value.trim();
            (!value.is_empty()).then(|| {
                let path = PathBuf::from(value);
                if path.is_absolute() {
                    path
                } else {
                    self.project_root.join(path)
                }
            })
        };
        let resolve_path = |value: &str| {
            let path = PathBuf::from(value.trim());
            if path.is_absolute() {
                path
            } else {
                self.project_root.join(path)
            }
        };
        let options = GamePackageBuildOptions {
            game_name: self.export_game_name.trim().to_owned(),
            project_root: canonical_project_root,
            entry_scene: relative_scene,
            runtime_executable: resolve_path(&self.export_runtime_path),
            target_os: std::env::consts::OS.to_owned(),
            target_arch: std::env::consts::ARCH.to_owned(),
            scripts_package: optional_path(&self.export_scripts_path),
            audio_package: optional_path(&self.export_audio_path),
            destination: resolve_path(&self.export_output_path),
        };
        self.status = Some("Building and verifying standalone game package…".to_owned());
        match GamePackageBuilder.build(&options) {
            Ok(build) => {
                self.status = Some(format!(
                    "Exported {} file(s) to {}. Launch with ./{} --package .",
                    build.manifest.files.len(),
                    build.directory.display(),
                    build.executable
                ));
            }
            Err(error) => self.status = Some(format!("Game export failed: {error}")),
        }
    }

    fn draw_scene_controls(&mut self, ui: &mut egui::Ui) {
        ui.heading("Project scene");
        ui.horizontal(|ui| {
            ui.add_enabled(
                self.play_session.is_none(),
                egui::TextEdit::singleline(&mut self.scene_path)
                    .hint_text("assets/scenes/main.zscene"),
            );
            if ui
                .add_enabled(self.play_session.is_none(), egui::Button::new("Load"))
                .clicked()
            {
                self.load_scene_file();
            }
            if ui
                .add_enabled(
                    self.play_session.is_none() && self.current_scene_path.is_some(),
                    egui::Button::new("Save"),
                )
                .clicked()
            {
                self.save_scene_file(false);
            }
            if ui
                .add_enabled(self.play_session.is_none(), egui::Button::new("Save As"))
                .clicked()
            {
                self.save_scene_file(true);
            }
        });
        ui.weak(
            self.current_scene_path
                .as_ref()
                .map_or("Unsaved scene".to_owned(), |path| {
                    path.display().to_string()
                }),
        );
        ui.separator();
    }

    fn draw_asset_browser(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("Assets");
            if ui
                .button("↻")
                .on_hover_text("Rescan project assets")
                .clicked()
            {
                self.refresh_asset_browser();
            }
        });
        ui.weak("Project-relative files under assets/. Symbolic links are not followed.");
        ui.add(
            egui::TextEdit::singleline(&mut self.asset_search)
                .hint_text("Search by filename")
                .desired_width(f32::INFINITY),
        );
        ui.horizontal_wrapped(|ui| {
            for (filter, label) in [
                (AssetBrowserFilter::All, "All"),
                (AssetBrowserFilter::Scenes, "Scenes"),
                (AssetBrowserFilter::Models, "Models"),
                (AssetBrowserFilter::Audio, "Audio"),
            ] {
                ui.selectable_value(&mut self.asset_filter, filter, label);
            }
        });
        if !self.asset_changes.is_empty() {
            ui.separator();
            ui.horizontal(|ui| {
                ui.strong(format!("{} detected change(s)", self.asset_changes.len()));
                if ui.small_button("Clear").clicked() {
                    self.asset_changes.clear();
                }
            });
            for change in &self.asset_changes {
                let kind = match change.kind {
                    AssetChangeKind::Added => "Added",
                    AssetChangeKind::Modified => "Modified",
                    AssetChangeKind::Removed => "Removed",
                };
                ui.label(format!("{kind}: {}", change.uri));
            }
            ui.weak("Changes are detected by content hash. Automatic reimport and scene-instance reconciliation are not enabled yet.");
        }
        ui.separator();
        egui::ScrollArea::vertical().show(ui, |ui| {
            if self.asset_entries.is_empty() {
                ui.weak(
                    "No supported assets found. Add .gltf, .glb, .zscene, .wav, .mp3, .flac, or .ogg files under assets/.",
                );
            }
            let entries = self
                .asset_entries
                .iter()
                .filter(|path| asset_browser_matches(path, &self.asset_search, self.asset_filter))
                .cloned()
                .collect::<Vec<_>>();
            if entries.is_empty() && !self.asset_entries.is_empty() {
                ui.weak("No assets match the current search and type filter.");
            }
            for path in entries {
                let relative = path.strip_prefix(&self.project_root).unwrap_or(&path);
                ui.horizontal(|ui| {
                    ui.label(if is_gltf_path(&path) { "◇" } else if is_scene_path(&path) { "▧" } else { "▤" });
                    ui.label(relative.to_string_lossy());
                    if is_scene_path(&path)
                        && ui
                            .add_enabled(self.play_session.is_none(), egui::Button::new("Open"))
                            .clicked()
                    {
                        self.open_scene_asset(&path);
                    } else if is_gltf_path(&path)
                        && ui
                            .add_enabled(self.play_session.is_none(), egui::Button::new("Import"))
                            .clicked()
                    {
                        self.import_gltf_file(&path);
                    } else if is_audio_path(&path)
                        && ui.button("Register").clicked()
                    {
                        self.import_audio_file(&path);
                    }
                });
            }
        });
        ui.separator();
        let audio_entries = self
            .asset_catalog
            .entries()
            .filter(|entry| entry.kind == AssetKind::Audio)
            .collect::<Vec<_>>();
        ui.label(format!(
            "{} imported glTF asset(s) cached · {} audio asset(s) cataloged",
            self.imported_assets.len(),
            audio_entries.len()
        ));
        if !audio_entries.is_empty() {
            ui.collapsing("Audio catalog", |ui| {
                for entry in audio_entries {
                    ui.label(format!(
                        "{} · FNV-1a {:016x}",
                        entry.uri, entry.content_hash
                    ));
                }
            });
        }
    }

    fn start_play(&mut self) {
        self.finish_active_gizmo_drag();
        if self.play_session.is_some() {
            return;
        }
        let source = self.project_root.join("assets/scripts");
        let output = self.project_root.join("build/editor-script-packages");
        match EditorPlaySession::new_from_world(
            &self.authoring_world,
            RuntimeSimulationConfig::default(),
            source.clone(),
            output.clone(),
            Duration::from_millis(250),
        ) {
            Ok(session) => {
                self.diagnostics = session.diagnostics().clone();
                self.play_session = Some(session);
                if source.is_dir() {
                    match ScriptBuildWorker::start(source, output, Duration::from_millis(250)) {
                        Ok(worker) => {
                            self.script_build_worker = Some(worker);
                            self.status = Some(
                                "Play mode started. Lua changes are watched and cooked in the background.".to_owned(),
                            );
                        }
                        Err(error) => {
                            self.status = Some(format!(
                                "Play mode started, but script auto-build could not start: {error}"
                            ));
                        }
                    }
                } else {
                    self.script_build_start_retry_at =
                        Some(Instant::now() + Duration::from_millis(500));
                    self.status = Some(format!(
                        "Play mode started. Waiting for the script source directory to be created: {}",
                        source.display()
                    ));
                }
                self.audio_build_start_retry_at = Some(Instant::now());
            }
            Err(error) => self.status = Some(format!("Could not start play mode: {error}")),
        }
    }

    fn poll_audio_build_worker(&mut self) {
        if self.play_session.is_some()
            && self.audio_build_worker.is_none()
            && self
                .audio_build_start_retry_at
                .is_some_and(|retry_at| Instant::now() >= retry_at)
        {
            let source = self.project_root.join("assets/audio");
            let output = self.project_root.join("build/editor-audio-packages");
            self.audio_build_start_retry_at = Some(Instant::now() + Duration::from_millis(500));
            if source.is_dir() {
                match AudioBuildWorker::start(source, output, Duration::from_millis(250)) {
                    Ok(worker) => {
                        self.audio_build_worker = Some(worker);
                        self.audio_build_start_retry_at = None;
                        self.status = Some(
                            "Audio source directory detected. Cooked package generations will mount automatically.".to_owned(),
                        );
                    }
                    Err(error) => {
                        self.status = Some(format!(
                            "Audio auto-build could not start; retrying: {error}"
                        ));
                    }
                }
            }
        }

        let mut should_prune_generations = false;
        while let Some(event) = self
            .audio_build_worker
            .as_ref()
            .and_then(AudioBuildWorker::try_recv)
        {
            match event {
                AudioBuildEvent::Published {
                    generation,
                    directory,
                } => match self.mount_audio_generation(&directory, generation) {
                    Ok(()) => {
                        self.audio_build_retry = None;
                        self.status = Some(format!(
                            "Built and mounted audio package generation {generation}."
                        ));
                        should_prune_generations = true;
                    }
                    Err(error) => {
                        self.audio_build_retry = Some((
                            directory,
                            generation,
                            Instant::now() + Duration::from_secs(1),
                        ));
                        self.status = Some(format!(
                            "Audio package generation {generation} is ready but could not mount; it will be retried: {error}"
                        ));
                    }
                },
                AudioBuildEvent::Failed(error) => {
                    self.status = Some(format!(
                        "Audio package rebuild failed; the active package remains mounted: {error}"
                    ));
                }
            }
        }

        if let Some((directory, generation, retry_at)) = self.audio_build_retry.clone()
            && Instant::now() >= retry_at
        {
            match self.mount_audio_generation(&directory, generation) {
                Ok(()) => {
                    self.audio_build_retry = None;
                    self.status = Some(format!(
                        "Mounted audio package generation {generation} after retry."
                    ));
                    should_prune_generations = true;
                }
                Err(error) => {
                    self.audio_build_retry = Some((
                        directory,
                        generation,
                        Instant::now() + Duration::from_secs(2),
                    ));
                    self.status = Some(format!("Audio package mount retry failed: {error}"));
                }
            }
        }
        if should_prune_generations {
            self.prune_audio_generations();
        }
    }

    fn mount_audio_generation(&mut self, directory: &Path, generation: u64) -> Result<(), String> {
        let package =
            RuntimeAudioPackage::open_cooked(directory).map_err(|error| error.to_string())?;
        let engine = AudioEngine::open_default().map_err(|error| error.to_string())?;
        let session = self
            .play_session
            .as_mut()
            .ok_or_else(|| "play mode is no longer active".to_owned())?;
        let count = session
            .mount_audio_package(&package, engine)
            .map_err(|error| error.to_string())?;
        self.audio_package_path = directory.display().to_string();
        self.audio_mounted_generation = Some(directory.to_path_buf());
        self.status = Some(format!(
            "Mounted audio package generation {generation} with {count} clip(s)."
        ));
        Ok(())
    }

    fn prune_audio_generations(&mut self) {
        let mut protected = Vec::with_capacity(2);
        if let Some(active) = &self.audio_mounted_generation {
            protected.push(active.clone());
        }
        if let Some((pending, _, _)) = &self.audio_build_retry {
            protected.push(pending.clone());
        }
        let output = self.project_root.join("build/editor-audio-packages");
        match prune_audio_package_generations(
            &output,
            &protected,
            RETAINED_AUDIO_PACKAGE_GENERATIONS,
        ) {
            Ok(removed) if removed > 0 => {
                if let Some(status) = &mut self.status {
                    status.push_str(&format!(
                        " Pruned {removed} old audio package generation(s)."
                    ));
                }
            }
            Ok(_) => {}
            Err(error) => {
                if let Some(status) = &mut self.status {
                    status.push_str(&format!(" Audio package retention warning: {error}"));
                } else {
                    self.status = Some(format!("Audio package retention warning: {error}"));
                }
            }
        }
    }

    fn poll_script_build_worker(&mut self) {
        if self.play_session.is_some()
            && self.script_build_worker.is_none()
            && self
                .script_build_start_retry_at
                .is_some_and(|retry_at| Instant::now() >= retry_at)
        {
            let source = self.project_root.join("assets/scripts");
            let output = self.project_root.join("build/editor-script-packages");
            self.script_build_start_retry_at = Some(Instant::now() + Duration::from_millis(500));
            if source.is_dir() {
                match ScriptBuildWorker::start(source, output, Duration::from_millis(250)) {
                    Ok(worker) => {
                        self.script_build_worker = Some(worker);
                        self.script_build_start_retry_at = None;
                        self.status = Some(
                            "Lua script source directory detected. Background rebuild is active."
                                .to_owned(),
                        );
                    }
                    Err(error) => {
                        self.status = Some(format!(
                            "Script source directory exists, but background rebuild could not start; retrying: {error}"
                        ));
                    }
                }
            }
        }

        while let Some(event) = self
            .script_build_worker
            .as_ref()
            .and_then(ScriptBuildWorker::try_recv)
        {
            match event {
                ScriptBuildEvent::Published {
                    generation,
                    directory,
                } => {
                    let result = self.play_session.as_mut().map(|session| {
                        session.mount_script_package_generation_from_path(&directory, generation)
                    });
                    if let Some(result) = result {
                        match result {
                            Ok(()) => {
                                if let Some(session) = self.play_session.as_ref() {
                                    self.diagnostics = session.diagnostics().clone();
                                }
                                self.script_build_retry_at = None;
                                self.status = Some(format!(
                                    "Mounted Lua script package generation {generation}."
                                ));
                            }
                            Err(error) => {
                                self.script_build_retry_at =
                                    Some(Instant::now() + Duration::from_secs(1));
                                self.status = Some(format!(
                                    "Could not mount script package generation {generation}; it will be retried: {error}"
                                ));
                            }
                        }
                    }
                }
                ScriptBuildEvent::Failed(error) => {
                    self.status = Some(format!("Lua script package rebuild failed: {error}"));
                }
            }
        }

        if self
            .script_build_retry_at
            .is_some_and(|retry_at| Instant::now() >= retry_at)
        {
            let result = self
                .play_session
                .as_mut()
                .map(EditorPlaySession::retry_pending_package);
            match result {
                Some(Ok(Some(generation))) => {
                    if let Some(session) = self.play_session.as_ref() {
                        self.diagnostics = session.diagnostics().clone();
                    }
                    self.script_build_retry_at = None;
                    self.status = Some(format!(
                        "Mounted Lua script package generation {generation} after retry."
                    ));
                }
                Some(Err(error)) => {
                    self.script_build_retry_at = Some(Instant::now() + Duration::from_secs(1));
                    self.status = Some(format!("Script package mount retry failed: {error}"));
                }
                _ => self.script_build_retry_at = None,
            }
        }
    }

    fn stop_play(&mut self) {
        self.script_build_worker.take();
        self.audio_build_worker.take();
        self.audio_build_retry = None;
        self.audio_mounted_generation = None;
        self.audio_build_start_retry_at = None;
        self.script_build_retry_at = None;
        self.script_build_start_retry_at = None;
        let Some(mut session) = self.play_session.take() else {
            return;
        };
        let shutdown_diagnostics = session.shutdown();
        self.diagnostics = session.diagnostics().clone();
        self.status = Some(if shutdown_diagnostics.is_empty() {
            "Play mode stopped. The authoring scene was not modified.".to_owned()
        } else {
            format!(
                "Play mode stopped with {} shutdown diagnostic(s).",
                shutdown_diagnostics.len()
            )
        });
    }

    fn attach_script_file(&mut self) {
        let Some(session) = self.play_session.as_mut() else {
            return;
        };
        let path = PathBuf::from(self.script_source_path.trim());
        if path.as_os_str().is_empty() {
            self.status = Some("Enter a trusted Lua source file first.".to_owned());
            return;
        }
        let resolved = if path.is_absolute() {
            path
        } else {
            self.project_root.join(path)
        };
        let result = (|| -> Result<(), Box<dyn std::error::Error>> {
            let file = File::open(&resolved)?;
            let mut bytes = Vec::new();
            file.take((MAX_SCRIPT_SOURCE_BYTES + 1) as u64)
                .read_to_end(&mut bytes)?;
            if bytes.len() > MAX_SCRIPT_SOURCE_BYTES {
                return Err(format!(
                    "script source exceeds the {} byte limit",
                    MAX_SCRIPT_SOURCE_BYTES
                )
                .into());
            }
            let source = String::from_utf8(bytes)?;
            let mut instance = ScriptInstance::load(
                resolved.display().to_string(),
                &source,
                ScriptConfig::default(),
            )?;
            instance.register_component::<Transform>()?;
            instance.register_component::<RigidBody>()?;
            instance.register_component::<Collider>()?;
            let entity = session
                .simulation()
                .world()
                .entities()
                .first()
                .copied()
                .ok_or("the play scene has no entity to attach the script to")?;
            session
                .simulation_mut()
                .attach_script_instance(entity, instance)?;
            Ok(())
        })();
        match result {
            Ok(()) => {
                self.status = Some(format!("Attached trusted script: {}", resolved.display()))
            }
            Err(error) => self.status = Some(format!("Could not attach script: {error}")),
        }
    }

    fn mount_latest_audio_package(&mut self) {
        if self.play_session.is_none() {
            return;
        }
        let output = self.project_root.join("build/editor-audio-packages");
        let latest = latest_verified_package_directory(
            &output,
            AUDIO_PACKAGE_DIRECTORY_PREFIX,
            z_ideal_assets::AUDIO_BUILD_MANIFEST_FILE,
            |path| {
                RuntimeAudioPackage::open_cooked(path)
                    .map(drop)
                    .map_err(|error| error.to_string())
            },
        );
        match latest {
            Ok(Some(path)) => {
                self.audio_package_path = path.to_string_lossy().into_owned();
                self.mount_audio_package();
            }
            Ok(None) => {
                self.status =
                    Some("No verified editor audio package generation was found.".to_owned());
            }
            Err(error) => {
                self.status = Some(format!("Could not discover latest audio package: {error}"))
            }
        }
    }

    fn mount_latest_script_package(&mut self) {
        if self.play_session.is_none() {
            return;
        }
        let output = self.project_root.join("build/editor-script-packages");
        let latest = latest_verified_package_directory(
            &output,
            "script-package-",
            z_ideal_assets::SCRIPT_BUILD_MANIFEST_FILE,
            |path| {
                z_ideal_runtime::RuntimeScriptPackage::open(path)
                    .map(drop)
                    .map_err(|error| error.to_string())
            },
        );
        match latest {
            Ok(Some(path)) => {
                self.script_package_path = path.to_string_lossy().into_owned();
                self.mount_package();
            }
            Ok(None) => {
                self.status =
                    Some("No verified editor script package generation was found.".to_owned());
            }
            Err(error) => {
                self.status = Some(format!("Could not discover latest script package: {error}"))
            }
        }
    }

    fn mount_audio_package(&mut self) {
        let Some(session) = self.play_session.as_mut() else {
            return;
        };
        let input = PathBuf::from(self.audio_package_path.trim());
        if input.as_os_str().is_empty() {
            self.status = Some("Enter a cooked audio package directory first.".to_owned());
            return;
        }
        let directory = if input.is_absolute() {
            input
        } else {
            self.project_root.join(input)
        };
        let package = match RuntimeAudioPackage::open_cooked(&directory) {
            Ok(package) => package,
            Err(error) => {
                self.status = Some(format!("Could not verify audio package: {error}"));
                return;
            }
        };
        let engine = match AudioEngine::open_default() {
            Ok(engine) => engine,
            Err(error) => {
                self.status = Some(format!("Could not open the default audio device: {error}"));
                return;
            }
        };
        match session.mount_audio_package(&package, engine) {
            Ok(count) => {
                self.status = Some(format!(
                    "Mounted verified audio package with {count} clip(s): {}",
                    directory.display()
                ));
            }
            Err(error) => {
                self.status = Some(format!("Could not mount audio package: {error}"));
            }
        }
    }

    fn mount_package(&mut self) {
        let Some(session) = self.play_session.as_mut() else {
            return;
        };
        let path = PathBuf::from(self.script_package_path.trim());
        if path.as_os_str().is_empty() {
            self.status = Some("Enter a cooked script package directory first.".to_owned());
            return;
        }
        let resolved = if path.is_absolute() {
            path
        } else {
            self.project_root.join(path)
        };
        match session.mount_script_package_from_path(&resolved) {
            Ok(()) => {
                self.diagnostics = session.diagnostics().clone();
                self.status = Some(format!(
                    "Mounted verified script package: {}",
                    resolved.display()
                ));
            }
            Err(error) => self.status = Some(format!("Could not mount script package: {error}")),
        }
    }

    fn draw_toolbar(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            if self.play_session.is_none() {
                if ui.button("▶ Play").clicked() {
                    self.start_play();
                }
            } else if ui.button("■ Stop").clicked() {
                self.stop_play();
            }
            ui.separator();
            let editing = self.play_session.is_none();
            if ui
                .add_enabled(
                    editing && self.scene_history.can_undo(),
                    egui::Button::new("Undo"),
                )
                .clicked()
            {
                self.undo_authoring_change();
            }
            if ui
                .add_enabled(
                    editing && self.scene_history.can_redo(),
                    egui::Button::new("Redo"),
                )
                .clicked()
            {
                self.redo_authoring_change();
            }
            ui.separator();
            ui.label(if self.play_session.is_some() {
                "PLAYING"
            } else {
                "EDITING"
            });
            ui.separator();
            ui.label(format!("Project: {}", self.project_root.display()));
        });
    }

    fn create_entity(&mut self) {
        if self.play_session.is_some() {
            self.status = Some("Stop play mode before editing the authoring scene.".to_owned());
            return;
        }
        let checkpoint = match self.capture_scene_change() {
            Ok(snapshot) => snapshot,
            Err(error) => {
                self.status = Some(error);
                return;
            }
        };
        match self.authoring_world.spawn() {
            Ok(entity) => match self.authoring_world.insert(entity, Transform::default()) {
                Ok(_) => {
                    self.commit_scene_change(checkpoint);
                    self.selected_entity = Some(entity);
                    self.status = Some(format!("Created entity {}.", entity.index()));
                }
                Err(error) => {
                    self.status = Some(match self.authoring_world.despawn(entity) {
                        Ok(()) => format!("Could not add Transform: {error}"),
                        Err(rollback) => format!(
                            "Could not add Transform: {error}; entity rollback also failed: {rollback}"
                        ),
                    });
                }
            },
            Err(error) => self.status = Some(format!("Could not create entity: {error}")),
        }
    }

    fn delete_selected_entity(&mut self) {
        if self.play_session.is_some() {
            self.status = Some("Stop play mode before editing the authoring scene.".to_owned());
            return;
        }
        let Some(entity) = self.selected_entity else {
            return;
        };
        let checkpoint = match self.capture_scene_change() {
            Ok(snapshot) => snapshot,
            Err(error) => {
                self.status = Some(error);
                return;
            }
        };
        match self.authoring_world.despawn(entity) {
            Ok(()) => {
                self.commit_scene_change(checkpoint);
                self.selected_entity = None;
                self.status = Some(format!("Deleted entity {}.", entity.index()));
            }
            Err(error) => self.status = Some(format!("Could not delete entity: {error}")),
        }
    }

    fn set_selected_parent(&mut self, parent: Option<Entity>) -> Result<(), String> {
        if self.play_session.is_some() {
            return Err("Stop play mode before editing the authoring hierarchy.".to_owned());
        }
        let entity = self
            .selected_entity
            .ok_or_else(|| "Select an entity before changing its parent.".to_owned())?;
        let checkpoint = self.capture_scene_change()?;
        self.authoring_world
            .set_parent(entity, parent)
            .map_err(|error| format!("Could not change entity parent: {error}"))?;
        self.commit_scene_change(checkpoint);
        Ok(())
    }

    fn can_parent_entity(&self, child: Entity, candidate: Entity) -> bool {
        if child == candidate {
            return false;
        }
        let mut cursor = Some(candidate);
        while let Some(ancestor) = cursor {
            if ancestor == child {
                return false;
            }
            cursor = self.authoring_world.parent_of(ancestor);
        }
        true
    }

    fn draw_hierarchy_row(&mut self, ui: &mut egui::Ui, entity: Entity, depth: usize) {
        let selected = self.selected_entity == Some(entity);
        let siblings = self.authoring_world.siblings_of(entity);
        let sibling_index = siblings.iter().position(|sibling| *sibling == entity);
        let mut requested_index = None;
        ui.horizontal(|ui| {
            ui.add_space(depth as f32 * 14.0);
            if ui
                .selectable_label(
                    selected,
                    format!("Entity {}:{}", entity.index(), entity.generation()),
                )
                .clicked()
            {
                self.selected_entity = Some(entity);
            }
            if let Some(index) = sibling_index {
                if ui
                    .add_enabled(
                        self.play_session.is_none() && index > 0,
                        egui::Button::new("↑"),
                    )
                    .on_hover_text("Move entity earlier among siblings")
                    .clicked()
                {
                    requested_index = Some(index - 1);
                }
                if ui
                    .add_enabled(
                        self.play_session.is_none() && index + 1 < siblings.len(),
                        egui::Button::new("↓"),
                    )
                    .on_hover_text("Move entity later among siblings")
                    .clicked()
                {
                    requested_index = Some(index + 1);
                }
            }
        });
        if let Some(index) = requested_index {
            let checkpoint = self.capture_scene_change();
            match checkpoint.and_then(|snapshot| {
                self.authoring_world
                    .set_sibling_index(entity, index)
                    .map_err(|error| format!("Could not reorder entity: {error}"))?;
                self.commit_scene_change(snapshot);
                Ok(())
            }) {
                Ok(()) => {
                    self.status = Some(format!(
                        "Reordered entity {} among its siblings.",
                        entity.index()
                    ));
                }
                Err(error) => self.status = Some(format!("Could not reorder entity: {error}")),
            }
        }
    }

    fn draw_hierarchy(&mut self, ui: &mut egui::Ui) {
        let entities = self.authoring_world.entities();
        ui.horizontal(|ui| {
            ui.heading("Scene");
            if ui
                .add_enabled(self.play_session.is_none(), egui::Button::new("+"))
                .on_hover_text("Create entity")
                .clicked()
            {
                self.create_entity();
            }
        });
        ui.label(format!("{} entities", entities.len()));
        ui.separator();
        if self.play_session.is_some() {
            ui.weak("Hierarchy editing is disabled during Play.");
            if let Some(entity) = self.selected_entity {
                ui.label(format!(
                    "Selected entity {}:{}",
                    entity.index(),
                    entity.generation()
                ));
            }
        }
        let roots = self.authoring_world.root_entities();
        egui::ScrollArea::vertical().show(ui, |ui| {
            let mut pending: Vec<_> = roots
                .into_iter()
                .rev()
                .map(|entity| (entity, 0_usize))
                .collect();
            while let Some((entity, depth)) = pending.pop() {
                self.draw_hierarchy_row(ui, entity, depth);
                let children = self.authoring_world.children_of(entity);
                pending.extend(
                    children
                        .into_iter()
                        .rev()
                        .map(|child| (child, depth.saturating_add(1))),
                );
            }
        });
        if self.selected_entity.is_some()
            && self.play_session.is_none()
            && ui.button("Delete selected entity").clicked()
        {
            self.delete_selected_entity();
        }
    }

    fn draw_scene_inspector(&mut self, ui: &mut egui::Ui) {
        ui.heading("Inspector");
        if self.play_session.is_some() {
            ui.weak("Stop Play to edit authoring components.");
            return;
        }
        let Some(entity) = self.selected_entity else {
            ui.weak("Select an entity in the hierarchy.");
            return;
        };
        if !self.authoring_world.is_alive(entity) {
            self.selected_entity = None;
            ui.weak("The selected entity is no longer available.");
            return;
        }
        ui.label(format!("Entity {}:{}", entity.index(), entity.generation()));

        let current_parent = self.authoring_world.parent_of(entity);
        let parent_label = current_parent.map_or_else(
            || "None (root)".to_owned(),
            |parent| format!("Entity {}:{}", parent.index(), parent.generation()),
        );
        let mut requested_parent = None;
        ui.collapsing("Hierarchy", |ui| {
            egui::ComboBox::from_id_salt(("entity-parent", entity.index(), entity.generation()))
                .selected_text(parent_label)
                .show_ui(ui, |ui| {
                    if ui
                        .selectable_label(current_parent.is_none(), "None (root)")
                        .clicked()
                    {
                        requested_parent = Some(None);
                    }
                    for candidate in self.authoring_world.entities() {
                        if !self.can_parent_entity(entity, candidate) {
                            continue;
                        }
                        let label =
                            format!("Entity {}:{}", candidate.index(), candidate.generation());
                        if ui
                            .selectable_label(current_parent == Some(candidate), label)
                            .clicked()
                        {
                            requested_parent = Some(Some(candidate));
                        }
                    }
                });
        });
        if let Some(parent) = requested_parent {
            match self.set_selected_parent(parent) {
                Ok(()) => {
                    self.status = Some(match parent {
                        Some(parent) => format!(
                            "Parent of entity {} set to entity {}.",
                            entity.index(),
                            parent.index()
                        ),
                        None => format!("Entity {} is now a root.", entity.index()),
                    });
                }
                Err(error) => self.status = Some(error),
            }
        }

        if self.authoring_world.get::<Transform>(entity).is_none()
            && ui.button("Add Transform").clicked()
        {
            match self.capture_scene_change() {
                Ok(snapshot) => match self.authoring_world.insert(entity, Transform::default()) {
                    Ok(_) => {
                        self.commit_scene_change(snapshot);
                        self.status = Some("Added Transform component.".to_owned());
                    }
                    Err(error) => self.status = Some(format!("Could not add Transform: {error}")),
                },
                Err(error) => self.status = Some(error),
            }
        }

        let transform = self.authoring_world.get::<Transform>(entity).copied();
        if let Some(transform) = transform {
            let mut translation = transform.translation().to_array();
            let (mut rotation_x, mut rotation_y, mut rotation_z) =
                transform.rotation().to_euler(EulerRot::XYZ);
            let mut rotation = [
                rotation_x.to_degrees(),
                rotation_y.to_degrees(),
                rotation_z.to_degrees(),
            ];
            let mut scale = transform.scale().to_array();
            let mut translation_changed = false;
            let mut rotation_changed = false;
            let mut scale_changed = false;
            ui.collapsing("Transform", |ui| {
                ui.label("Translation");
                for (axis, value) in ["X", "Y", "Z"].into_iter().zip(translation.iter_mut()) {
                    ui.horizontal(|ui| {
                        ui.label(axis);
                        translation_changed |=
                            ui.add(egui::DragValue::new(value).speed(0.1)).changed();
                    });
                }
                ui.label("Rotation (XYZ Euler, degrees)");
                for (axis, value) in ["X", "Y", "Z"].into_iter().zip(rotation.iter_mut()) {
                    ui.horizontal(|ui| {
                        ui.label(axis);
                        rotation_changed |=
                            ui.add(egui::DragValue::new(value).speed(0.5)).changed();
                    });
                }
                ui.label("Scale");
                for (axis, value) in ["X", "Y", "Z"].into_iter().zip(scale.iter_mut()) {
                    ui.horizontal(|ui| {
                        ui.label(axis);
                        scale_changed |= ui.add(egui::DragValue::new(value).speed(0.1)).changed();
                    });
                }
            });
            if translation_changed || rotation_changed || scale_changed {
                let rotation_value = if rotation_changed {
                    rotation_x = rotation[0].to_radians();
                    rotation_y = rotation[1].to_radians();
                    rotation_z = rotation[2].to_radians();
                    Quat::from_euler(EulerRot::XYZ, rotation_x, rotation_y, rotation_z)
                } else {
                    transform.rotation()
                };
                let updated = Transform::new(
                    if translation_changed {
                        Vec3::from_array(translation)
                    } else {
                        transform.translation()
                    },
                    rotation_value,
                    if scale_changed {
                        Vec3::from_array(scale)
                    } else {
                        transform.scale()
                    },
                );
                match updated {
                    Ok(updated) => match self.capture_scene_change() {
                        Ok(snapshot) => {
                            if let Some(component) =
                                self.authoring_world.get_mut::<Transform>(entity)
                            {
                                *component = updated;
                                self.commit_scene_change(snapshot);
                            } else {
                                self.status = Some(
                                    "Selected entity lost its Transform component.".to_owned(),
                                );
                            }
                        }
                        Err(error) => self.status = Some(error),
                    },
                    Err(error) => self.status = Some(format!("Transform edit rejected: {error}")),
                }
            }
        }
        self.draw_gltf_inspector(ui, entity);
        self.draw_physics_inspector(ui, entity);
        self.draw_camera_inspector(ui, entity);
        self.draw_script_set_inspector(ui, entity);
        self.draw_audio_inspector(ui, entity);
    }

    fn update_audio_emitter(
        &mut self,
        entity: Entity,
        emitter: Option<AudioEmitter>,
    ) -> Result<(), String> {
        let checkpoint = self.capture_scene_change()?;
        match emitter {
            Some(emitter) => self.authoring_world.insert(entity, emitter).map(|_| ()),
            None => self
                .authoring_world
                .remove::<AudioEmitter>(entity)
                .map(|_| ()),
        }
        .map_err(|error| format!("Audio Emitter edit rejected: {error}"))?;
        self.commit_scene_change(checkpoint);
        Ok(())
    }

    fn update_audio_listener(
        &mut self,
        entity: Entity,
        listener: Option<AudioListener>,
    ) -> Result<(), String> {
        let checkpoint = self.capture_scene_change()?;
        match listener {
            Some(listener) => self.authoring_world.insert(entity, listener).map(|_| ()),
            None => self
                .authoring_world
                .remove::<AudioListener>(entity)
                .map(|_| ()),
        }
        .map_err(|error| format!("Audio Listener edit rejected: {error}"))?;
        self.commit_scene_change(checkpoint);
        Ok(())
    }

    fn draw_audio_inspector(&mut self, ui: &mut egui::Ui, entity: Entity) {
        let existing_listener = self.authoring_world.get::<AudioListener>(entity).copied();
        let mut listener_update = None;
        ui.collapsing("Audio Listener", |ui| {
            if let Some(mut listener) = existing_listener {
                if ui.checkbox(&mut listener.active, "Active").changed() {
                    listener_update = Some(Some(listener));
                }
                if ui.button("Remove Audio Listener").clicked() {
                    listener_update = Some(None);
                }
            } else if ui.button("Add Audio Listener").clicked() {
                listener_update = Some(Some(AudioListener::default()));
            }
        });
        if let Some(update) = listener_update {
            self.status = Some(match self.update_audio_listener(entity, update) {
                Ok(()) => "Audio Listener component updated.".to_owned(),
                Err(error) => error,
            });
        }

        let existing_emitter = self.authoring_world.get::<AudioEmitter>(entity).cloned();
        let mut emitter_update = None;
        ui.collapsing("Audio Emitter", |ui| {
            if let Some(mut emitter) = existing_emitter {
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Clip URI");
                    changed |= ui.text_edit_singleline(&mut emitter.clip_uri).changed();
                });
                changed |= ui
                    .add(egui::Slider::new(&mut emitter.gain, 0.0..=4.0).text("Gain"))
                    .changed();
                changed |= ui
                    .add(egui::Slider::new(&mut emitter.pitch, 0.25..=4.0).text("Pitch"))
                    .changed();
                changed |= ui.checkbox(&mut emitter.looping, "Looping").changed();
                changed |= ui.checkbox(&mut emitter.spatial, "Spatial").changed();
                if emitter.spatial {
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut emitter.min_distance).prefix("Min distance "),
                        )
                        .changed();
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut emitter.max_distance).prefix("Max distance "),
                        )
                        .changed();
                }
                if ui.button("Remove Audio Emitter").clicked() {
                    emitter_update = Some(None);
                } else if changed {
                    if let Err(error) = emitter.validate() {
                        self.status = Some(format!("Audio Emitter edit rejected: {error}"));
                    } else {
                        emitter_update = Some(Some(emitter));
                    }
                }
            } else {
                ui.horizontal(|ui| {
                    ui.label("Clip URI");
                    ui.text_edit_singleline(&mut self.audio_clip_input);
                });
                if ui.button("Add Audio Emitter").clicked() {
                    match AudioEmitter::new(self.audio_clip_input.trim()) {
                        Ok(emitter) => emitter_update = Some(Some(emitter)),
                        Err(error) => {
                            self.status = Some(format!("Audio Emitter creation rejected: {error}"))
                        }
                    }
                }
            }
        });
        if let Some(update) = emitter_update {
            self.status = Some(match self.update_audio_emitter(entity, update) {
                Ok(()) => "Audio Emitter component updated.".to_owned(),
                Err(error) => error,
            });
        }
    }

    fn update_gltf_node_name(
        &mut self,
        entity: Entity,
        name: Option<GltfNodeName>,
    ) -> Result<(), String> {
        let name = match name {
            Some(name) => {
                let value = name.value.trim();
                if value.is_empty() {
                    return Err(
                        "glTF node names must not be empty; remove the name instead.".to_owned(),
                    );
                }
                if value.len() > 1_024 {
                    return Err("glTF node names may not exceed 1,024 UTF-8 bytes.".to_owned());
                }
                if value.chars().any(char::is_control) {
                    return Err("glTF node names may not contain control characters.".to_owned());
                }
                Some(GltfNodeName {
                    value: value.to_owned(),
                })
            }
            None => None,
        };
        let checkpoint = self.capture_scene_change()?;
        match name {
            Some(name) => self.authoring_world.insert(entity, name).map(|_| ()),
            None => self
                .authoring_world
                .remove::<GltfNodeName>(entity)
                .map(|_| ()),
        }
        .map_err(|error| format!("glTF node-name edit rejected: {error}"))?;
        self.commit_scene_change(checkpoint);
        Ok(())
    }

    fn update_gltf_mesh_instance(
        &mut self,
        entity: Entity,
        mesh: Option<GltfMeshInstance>,
    ) -> Result<(), String> {
        if let Some(mesh) = &mesh {
            let import = self.imported_assets.get(&mesh.source_uri).ok_or_else(|| {
                format!(
                    "glTF source asset is not currently imported: {}",
                    mesh.source_uri
                )
            })?;
            if !import
                .meshes
                .iter()
                .any(|source| source.source_index == mesh.mesh_index)
            {
                return Err(format!(
                    "mesh index {} does not exist in glTF asset {}",
                    mesh.mesh_index, mesh.source_uri
                ));
            }
        }
        let checkpoint = self.capture_scene_change()?;
        match mesh {
            Some(mesh) => self.authoring_world.insert(entity, mesh).map(|_| ()),
            None => self
                .authoring_world
                .remove::<GltfMeshInstance>(entity)
                .map(|_| ()),
        }
        .map_err(|error| format!("glTF mesh-instance edit rejected: {error}"))?;
        self.commit_scene_change(checkpoint);
        Ok(())
    }

    fn draw_gltf_inspector(&mut self, ui: &mut egui::Ui, entity: Entity) {
        let mesh = self
            .authoring_world
            .get::<GltfMeshInstance>(entity)
            .cloned();
        let existing_name = self.authoring_world.get::<GltfNodeName>(entity).cloned();
        if mesh.is_none() && existing_name.is_none() {
            return;
        }

        let available_meshes = mesh
            .as_ref()
            .and_then(|instance| {
                self.imported_assets
                    .get(&instance.source_uri)
                    .map(|import| {
                        import
                            .meshes
                            .iter()
                            .map(|source| source.source_index)
                            .collect::<Vec<_>>()
                    })
            })
            .unwrap_or_default();
        let mut selected_mesh_index = mesh.as_ref().map(|instance| instance.mesh_index);
        let mut remove_mesh = false;
        let mut name = existing_name
            .as_ref()
            .map_or_else(String::new, |component| component.value.clone());
        let mut name_update = false;
        ui.collapsing("glTF Node", |ui| {
            if let Some(mesh) = &mesh {
                ui.label(format!("Source: {}", mesh.source_uri));
                ui.label(format!("Source node: {}", mesh.source_node_index));
                if available_meshes.is_empty() {
                    ui.weak("Source mesh is not currently loaded; mesh assignment is read-only.");
                } else {
                    egui::ComboBox::from_id_salt((
                        "gltf-mesh-index",
                        entity.index(),
                        entity.generation(),
                    ))
                    .selected_text(format!(
                        "Mesh {}",
                        selected_mesh_index.unwrap_or(mesh.mesh_index)
                    ))
                    .show_ui(ui, |ui| {
                        for index in &available_meshes {
                            ui.selectable_value(
                                &mut selected_mesh_index,
                                Some(*index),
                                format!("Mesh {index}"),
                            );
                        }
                    });
                }
                remove_mesh = ui.button("Remove Mesh Instance").clicked();
            }
            ui.horizontal(|ui| {
                ui.label("Node name");
                ui.add(egui::TextEdit::singleline(&mut name).desired_width(180.0));
            });
            ui.horizontal(|ui| {
                name_update = ui.button("Apply name").clicked();
                if existing_name.is_some() && ui.button("Remove name").clicked() {
                    self.status = Some(match self.update_gltf_node_name(entity, None) {
                        Ok(()) => "glTF node name removed.".to_owned(),
                        Err(error) => error,
                    });
                }
            });
        });
        if remove_mesh {
            self.status = Some(match self.update_gltf_mesh_instance(entity, None) {
                Ok(()) => "glTF mesh instance removed.".to_owned(),
                Err(error) => error,
            });
        } else if let (Some(mut instance), Some(index)) = (mesh, selected_mesh_index)
            && index != instance.mesh_index
        {
            instance.mesh_index = index;
            self.status = Some(
                match self.update_gltf_mesh_instance(entity, Some(instance)) {
                    Ok(()) => format!("glTF mesh changed to mesh {index}."),
                    Err(error) => error,
                },
            );
        }
        if name_update {
            let next = (!name.trim().is_empty()).then_some(GltfNodeName { value: name });
            self.status = Some(match self.update_gltf_node_name(entity, next) {
                Ok(()) => "glTF node name updated.".to_owned(),
                Err(error) => error,
            });
        }
    }

    fn update_camera(
        &mut self,
        entity: Entity,
        camera: Option<PerspectiveCamera>,
    ) -> Result<(), String> {
        let checkpoint = self.capture_scene_change()?;
        match camera {
            Some(camera) => self.authoring_world.insert(entity, camera).map(|_| ()),
            None => self
                .authoring_world
                .remove::<PerspectiveCamera>(entity)
                .map(|_| ()),
        }
        .map_err(|error| format!("Camera edit rejected: {error}"))?;
        self.commit_scene_change(checkpoint);
        Ok(())
    }

    fn draw_camera_inspector(&mut self, ui: &mut egui::Ui, entity: Entity) {
        let mut camera_update: Option<Option<PerspectiveCamera>> = None;
        let existing_camera = self
            .authoring_world
            .get::<PerspectiveCamera>(entity)
            .copied();
        ui.collapsing("Perspective Camera", |ui| {
            if let Some(camera) = existing_camera {
                let mut vertical_fov_degrees = camera.vertical_fov_radians().to_degrees();
                let mut aspect_ratio = camera.aspect_ratio();
                let mut near_plane = camera.near_plane();
                let mut far_plane = camera.far_plane();
                let mut changed = false;
                ui.horizontal(|ui| {
                    ui.label("Vertical FOV (degrees)");
                    changed |= ui
                        .add(egui::DragValue::new(&mut vertical_fov_degrees).speed(0.25))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Aspect ratio");
                    changed |= ui
                        .add(egui::DragValue::new(&mut aspect_ratio).speed(0.01))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Near plane");
                    changed |= ui
                        .add(egui::DragValue::new(&mut near_plane).speed(0.01))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Far plane");
                    changed |= ui
                        .add(egui::DragValue::new(&mut far_plane).speed(1.0))
                        .changed();
                });
                if ui.button("Remove Camera").clicked() {
                    camera_update = Some(None);
                } else if changed {
                    match PerspectiveCamera::new(
                        vertical_fov_degrees.to_radians(),
                        aspect_ratio,
                        near_plane,
                        far_plane,
                    ) {
                        Ok(camera) => camera_update = Some(Some(camera)),
                        Err(error) => {
                            self.status = Some(format!("Camera edit rejected: {error}"));
                        }
                    }
                }
            } else if ui.button("Add Perspective Camera").clicked() {
                match PerspectiveCamera::new(60.0_f32.to_radians(), 16.0 / 9.0, 0.1, 1_000.0) {
                    Ok(camera) => camera_update = Some(Some(camera)),
                    Err(error) => {
                        self.status = Some(format!("Could not create default camera: {error}"));
                    }
                }
            }
        });
        if let Some(update) = camera_update {
            self.status = Some(match self.update_camera(entity, update) {
                Ok(()) => "Perspective Camera component updated.".to_owned(),
                Err(error) => error,
            });
        }
    }

    fn update_script_set(
        &mut self,
        entity: Entity,
        scripts: Option<ScriptSet>,
    ) -> Result<(), String> {
        let checkpoint = self.capture_scene_change()?;
        match scripts {
            Some(scripts) => self.authoring_world.insert(entity, scripts).map(|_| ()),
            None => self.authoring_world.remove::<ScriptSet>(entity).map(|_| ()),
        }
        .map_err(|error| format!("Script Set edit rejected: {error}"))?;
        self.commit_scene_change(checkpoint);
        Ok(())
    }

    fn draw_script_set_inspector(&mut self, ui: &mut egui::Ui, entity: Entity) {
        let existing = self.authoring_world.get::<ScriptSet>(entity).cloned();
        let mut updated = existing.clone().unwrap_or_default();
        let mut changed = false;
        let mut remove_index = None;
        let mut move_script: Option<(usize, bool)> = None;
        let mut add_requested = false;

        ui.collapsing("Lua Scripts", |ui| {
            ui.weak(
                "Script URIs relative to assets/scripts/. Use arrows to change attachment order.",
            );
            let script_count = updated.scripts.len();
            for (index, reference) in updated.scripts.iter_mut().enumerate() {
                ui.horizontal(|ui| {
                    changed |= ui
                        .checkbox(&mut reference.enabled, reference.uri.to_string())
                        .changed();
                    if ui.add_enabled(index > 0, egui::Button::new("↑")).clicked() {
                        move_script = Some((index, true));
                    }
                    if ui
                        .add_enabled(index + 1 < script_count, egui::Button::new("↓"))
                        .clicked()
                    {
                        move_script = Some((index, false));
                    }
                    if ui.small_button("Remove").clicked() {
                        remove_index = Some(index);
                    }
                });
            }
            if let Some(index) = remove_index {
                updated.scripts.remove(index);
                changed = true;
            } else if let Some((index, move_up)) = move_script {
                changed |= move_script_reference(&mut updated, index, move_up);
            }
            ui.horizontal(|ui| {
                ui.add(
                    egui::TextEdit::singleline(&mut self.script_reference_input)
                        .hint_text("player.lua"),
                );
                add_requested = ui.button("Add script").clicked();
            });
            if updated.scripts.len() >= MAX_SCRIPT_REFERENCES_PER_ENTITY {
                ui.weak(format!(
                    "Maximum of {MAX_SCRIPT_REFERENCES_PER_ENTITY} scripts per entity reached."
                ));
            }
        });

        if add_requested {
            let entered = self.script_reference_input.trim();
            if entered.is_empty() {
                self.status = Some("Enter a script URI relative to assets/scripts/.".to_owned());
                return;
            }
            match AssetUri::new(entered) {
                Ok(uri) => {
                    if updated.scripts.len() >= MAX_SCRIPT_REFERENCES_PER_ENTITY {
                        self.status = Some(format!(
                            "An entity may reference at most {MAX_SCRIPT_REFERENCES_PER_ENTITY} scripts."
                        ));
                        return;
                    }
                    updated.scripts.push(ScriptReference::new(uri));
                    changed = true;
                    self.script_reference_input.clear();
                }
                Err(error) => {
                    self.status = Some(format!("Script asset URI rejected: {error}"));
                    return;
                }
            }
        }

        if changed {
            let next = if updated.scripts.is_empty() {
                None
            } else {
                match ScriptSet::new(updated.scripts) {
                    Ok(scripts) => Some(scripts),
                    Err(error) => {
                        self.status = Some(format!("Script Set edit rejected: {error}"));
                        return;
                    }
                }
            };
            self.status = Some(match self.update_script_set(entity, next) {
                Ok(()) => "Lua Script Set component updated.".to_owned(),
                Err(error) => error,
            });
        }
    }

    fn update_rigid_body(&mut self, entity: Entity, body: Option<RigidBody>) -> Result<(), String> {
        let checkpoint = self.capture_scene_change()?;
        match body {
            Some(body) => self.authoring_world.insert(entity, body).map(|_| ()),
            None => self.authoring_world.remove::<RigidBody>(entity).map(|_| ()),
        }
        .map_err(|error| format!("Rigid Body edit rejected: {error}"))?;
        self.commit_scene_change(checkpoint);
        Ok(())
    }

    fn update_collider(
        &mut self,
        entity: Entity,
        collider: Option<Collider>,
    ) -> Result<(), String> {
        let checkpoint = self.capture_scene_change()?;
        match collider {
            Some(collider) => self.authoring_world.insert(entity, collider).map(|_| ()),
            None => self.authoring_world.remove::<Collider>(entity).map(|_| ()),
        }
        .map_err(|error| format!("Collider edit rejected: {error}"))?;
        self.commit_scene_change(checkpoint);
        Ok(())
    }

    fn draw_physics_inspector(&mut self, ui: &mut egui::Ui, entity: Entity) {
        let mut rigid_body_update: Option<Option<RigidBody>> = None;
        let existing_body = self.authoring_world.get::<RigidBody>(entity).copied();
        ui.collapsing("Rigid Body", |ui| {
            if let Some(mut body) = existing_body {
                let mut changed = false;
                egui::ComboBox::from_id_salt((
                    "rigid-body-type",
                    entity.index(),
                    entity.generation(),
                ))
                .selected_text(format!("{:?}", body.body_type))
                .show_ui(ui, |ui| {
                    for body_type in [
                        RigidBodyType::Static,
                        RigidBodyType::Kinematic,
                        RigidBodyType::Dynamic,
                    ] {
                        if ui
                            .selectable_label(body.body_type == body_type, format!("{body_type:?}"))
                            .clicked()
                        {
                            body.body_type = body_type;
                            changed = true;
                        }
                    }
                });
                ui.horizontal(|ui| {
                    ui.label("Gravity scale");
                    changed |= ui
                        .add(egui::DragValue::new(&mut body.gravity_scale).speed(0.05))
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Linear damping");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut body.linear_damping)
                                .speed(0.01)
                                .range(0.0..=100.0),
                        )
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Angular damping");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut body.angular_damping)
                                .speed(0.01)
                                .range(0.0..=100.0),
                        )
                        .changed();
                });
                changed |= ui.checkbox(&mut body.allow_sleep, "Allow sleep").changed();
                changed |= ui
                    .checkbox(&mut body.bullet, "Continuous collision")
                    .changed();
                let mut velocity = body.linear_velocity.to_array();
                ui.label("Initial linear velocity");
                for (axis, value) in ["X", "Y", "Z"].into_iter().zip(velocity.iter_mut()) {
                    ui.horizontal(|ui| {
                        ui.label(axis);
                        changed |= ui.add(egui::DragValue::new(value).speed(0.1)).changed();
                    });
                }
                if changed {
                    body.linear_velocity = Vec3::from_array(velocity);
                }
                if ui.button("Remove Rigid Body").clicked() {
                    rigid_body_update = Some(None);
                } else if changed {
                    rigid_body_update = Some(Some(body));
                }
            } else if ui.button("Add Dynamic Rigid Body").clicked() {
                rigid_body_update = Some(Some(RigidBody::default()));
            }
        });
        if let Some(update) = rigid_body_update {
            self.status = Some(match self.update_rigid_body(entity, update) {
                Ok(()) => "Rigid Body component updated.".to_owned(),
                Err(error) => error,
            });
        }

        let mut collider_update: Option<Option<Collider>> = None;
        let existing_collider = self.authoring_world.get::<Collider>(entity).copied();
        ui.collapsing("Collider", |ui| {
            if let Some(mut collider) = existing_collider {
                let mut changed = false;
                ui.horizontal(|ui| {
                    if ui
                        .selectable_label(
                            matches!(collider.shape, ColliderShape::Sphere { .. }),
                            "Sphere",
                        )
                        .clicked()
                        && !matches!(collider.shape, ColliderShape::Sphere { .. })
                    {
                        collider.shape = ColliderShape::Sphere { radius: 0.5 };
                        changed = true;
                    }
                    if ui
                        .selectable_label(
                            matches!(collider.shape, ColliderShape::Box { .. }),
                            "Box",
                        )
                        .clicked()
                        && !matches!(collider.shape, ColliderShape::Box { .. })
                    {
                        collider.shape = ColliderShape::Box {
                            half_extents: Vec3::new(0.5, 0.5, 0.5),
                        };
                        changed = true;
                    }
                });
                match &mut collider.shape {
                    ColliderShape::Sphere { radius } => {
                        ui.horizontal(|ui| {
                            ui.label("Radius");
                            changed |= ui
                                .add(
                                    egui::DragValue::new(radius)
                                        .speed(0.05)
                                        .range(0.001..=10_000.0),
                                )
                                .changed();
                        });
                    }
                    ColliderShape::Box { half_extents } => {
                        let mut extents = half_extents.to_array();
                        for (axis, value) in ["Half X", "Half Y", "Half Z"]
                            .into_iter()
                            .zip(extents.iter_mut())
                        {
                            ui.horizontal(|ui| {
                                ui.label(axis);
                                changed |= ui
                                    .add(
                                        egui::DragValue::new(value)
                                            .speed(0.05)
                                            .range(0.001..=10_000.0),
                                    )
                                    .changed();
                            });
                        }
                        *half_extents = Vec3::from_array(extents);
                    }
                }
                for (label, value, speed) in [
                    ("Density", &mut collider.density, 0.05),
                    ("Friction", &mut collider.friction, 0.01),
                    ("Restitution", &mut collider.restitution, 0.01),
                ] {
                    ui.horizontal(|ui| {
                        ui.label(label);
                        changed |= ui
                            .add(
                                egui::DragValue::new(value)
                                    .speed(speed)
                                    .range(0.0..=10_000.0),
                            )
                            .changed();
                    });
                }
                changed |= ui.checkbox(&mut collider.sensor, "Sensor").changed();
                changed |= ui
                    .checkbox(&mut collider.contact_events, "Contact events")
                    .changed();
                changed |= ui
                    .checkbox(&mut collider.sensor_events, "Sensor events")
                    .changed();
                ui.label("Collision filtering (64-bit hexadecimal masks)");
                ui.horizontal(|ui| {
                    ui.label("Category");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut collider.category_bits)
                                .hexadecimal(16, false, true),
                        )
                        .on_hover_text("Bits identifying this collider for collision filtering")
                        .changed();
                });
                ui.horizontal(|ui| {
                    ui.label("Mask");
                    changed |= ui
                        .add(
                            egui::DragValue::new(&mut collider.mask_bits)
                                .hexadecimal(16, false, true),
                        )
                        .on_hover_text("Category bits this collider is allowed to interact with")
                        .changed();
                });
                if ui.button("Remove Collider").clicked() {
                    collider_update = Some(None);
                } else if changed {
                    collider_update = Some(Some(collider));
                }
            } else if ui.button("Add Sphere Collider").clicked() {
                collider_update = Some(Some(Collider::sphere(0.5)));
            } else if ui.button("Add Box Collider").clicked() {
                collider_update = Some(Some(Collider::cuboid(Vec3::new(0.5, 0.5, 0.5))));
            }
        });
        if let Some(update) = collider_update {
            self.status = Some(match self.update_collider(entity, update) {
                Ok(()) => "Collider component updated.".to_owned(),
                Err(error) => error,
            });
        }
    }

    fn draw_diagnostics(&mut self, ui: &mut egui::Ui) {
        ui.horizontal(|ui| {
            ui.heading("Script diagnostics");
            ui.label(format!("{} retained", self.diagnostics.len()));
            if self.diagnostics.evicted_count() > 0 {
                ui.colored_label(
                    egui::Color32::YELLOW,
                    format!("{} older entries evicted", self.diagnostics.evicted_count()),
                );
            }
            if ui.button("Clear").clicked() {
                self.diagnostics.clear();
                if let Some(session) = self.play_session.as_mut() {
                    session.clear_diagnostics();
                }
            }
        });
        ui.separator();
        egui::ScrollArea::vertical()
            .auto_shrink([false, false])
            .stick_to_bottom(true)
            .show(ui, |ui| {
                if self.diagnostics.is_empty() {
                    ui.weak("No script diagnostics have been reported.");
                }
                for diagnostic in self.diagnostics.entries() {
                    egui::Frame::group(ui.style()).show(ui, |ui| {
                        ui.horizontal_wrapped(|ui| {
                            ui.strong(format!("{:?}", diagnostic.phase));
                            ui.label(format!("Script #{}", diagnostic.script_id.get()));
                            ui.label(format!(
                                "Entity {}:{}",
                                diagnostic.entity.index(),
                                diagnostic.entity.generation()
                            ));
                        });
                        ui.label(&diagnostic.message);
                    });
                }
            });
    }
}

const ASSET_CATALOG_DIRECTORY: &str = ".z-ideal";
const ASSET_CATALOG_FILE: &str = "asset-catalog.json";

fn load_asset_catalog(project_root: &Path) -> Result<AssetCatalog, String> {
    let root = project_root
        .canonicalize()
        .map_err(|error| format!("could not resolve project root: {error}"))?;
    let directory = root.join(ASSET_CATALOG_DIRECTORY);
    let path = directory.join(ASSET_CATALOG_FILE);
    let directory_metadata = match fs::symlink_metadata(&directory) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(AssetCatalog::new());
        }
        Err(error) => {
            return Err(format!(
                "could not inspect asset catalog directory: {error}"
            ));
        }
    };
    if directory_metadata.file_type().is_symlink() || !directory_metadata.is_dir() {
        return Err("asset catalog directory must be a real directory".to_owned());
    }
    let metadata = match fs::symlink_metadata(&path) {
        Ok(metadata) => metadata,
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            return Ok(AssetCatalog::new());
        }
        Err(error) => return Err(format!("could not inspect asset catalog: {error}")),
    };
    if metadata.file_type().is_symlink() || !metadata.is_file() {
        return Err("asset catalog must be a regular file, not a symbolic link".to_owned());
    }
    let canonical_path = path
        .canonicalize()
        .map_err(|error| format!("could not resolve asset catalog: {error}"))?;
    if !canonical_path.starts_with(&root) {
        return Err("asset catalog resolves outside the project root".to_owned());
    }
    let mut bytes = Vec::new();
    File::open(&canonical_path)
        .and_then(|file| {
            file.take((MAX_ASSET_CATALOG_BYTES as u64) + 1)
                .read_to_end(&mut bytes)
        })
        .map_err(|error| format!("could not read asset catalog: {error}"))?;
    AssetCatalog::from_json(&bytes)
        .map_err(|error| format!("could not load asset catalog: {error}"))
}

fn persist_asset_catalog(project_root: &Path, catalog: &AssetCatalog) -> Result<(), String> {
    let root = project_root
        .canonicalize()
        .map_err(|error| format!("could not resolve project root: {error}"))?;
    let directory = root.join(ASSET_CATALOG_DIRECTORY);
    match fs::symlink_metadata(&directory) {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_dir() => {
            return Err("asset catalog directory must be a real directory".to_owned());
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            fs::create_dir(&directory)
                .map_err(|error| format!("could not create asset catalog directory: {error}"))?;
        }
        Err(error) => {
            return Err(format!(
                "could not inspect asset catalog directory: {error}"
            ));
        }
    }
    let canonical_directory = directory
        .canonicalize()
        .map_err(|error| format!("could not resolve asset catalog directory: {error}"))?;
    if !canonical_directory.starts_with(&root) {
        return Err("asset catalog directory resolves outside the project root".to_owned());
    }
    let destination = canonical_directory.join(ASSET_CATALOG_FILE);
    match fs::symlink_metadata(&destination) {
        Ok(metadata) if metadata.file_type().is_symlink() || !metadata.is_file() => {
            return Err("asset catalog destination must be a regular file".to_owned());
        }
        Ok(_) => {}
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {}
        Err(error) => {
            return Err(format!(
                "could not inspect asset catalog destination: {error}"
            ));
        }
    }
    let bytes = catalog
        .to_json()
        .map_err(|error| format!("could not serialize asset catalog: {error}"))?;
    let temp_path = loop {
        let id = NEXT_ASSET_CATALOG_TEMP_ID.fetch_add(1, Ordering::Relaxed);
        let candidate = canonical_directory.join(format!(
            ".{ASSET_CATALOG_FILE}.{}.{}.tmp",
            std::process::id(),
            id
        ));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(mut file) => {
                let result = (|| -> std::io::Result<()> {
                    file.write_all(&bytes)?;
                    file.sync_all()
                })();
                if let Err(error) = result {
                    drop(file);
                    let _ = fs::remove_file(&candidate);
                    return Err(format!("could not write asset catalog: {error}"));
                }
                drop(file);
                break candidate;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => {
                return Err(format!(
                    "could not create asset catalog staging file: {error}"
                ));
            }
        }
    };
    if let Err(error) = fs::rename(&temp_path, &destination) {
        let _ = fs::remove_file(&temp_path);
        return Err(format!("could not publish asset catalog: {error}"));
    }
    Ok(())
}

fn write_scene_document(
    project_root: &Path,
    requested_path: &Path,
    world: &World,
) -> Result<PathBuf, Box<dyn std::error::Error>> {
    let canonical_root = project_root.canonicalize()?;
    let requested = if requested_path.is_absolute() {
        requested_path.to_path_buf()
    } else {
        canonical_root.join(requested_path)
    };
    let file_name = requested.file_name().ok_or("scene path has no file name")?;
    if !requested
        .extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("zscene"))
    {
        return Err("scene files must use the .zscene extension".into());
    }
    let parent = requested
        .parent()
        .ok_or("scene path has no parent directory")?;
    let canonical_parent = parent.canonicalize()?;
    if !canonical_parent.starts_with(&canonical_root) {
        return Err("scene path resolves outside the project root".into());
    }
    let destination = canonical_parent.join(file_name);
    if let Ok(metadata) = fs::symlink_metadata(&destination) {
        if metadata.file_type().is_symlink() {
            return Err("refusing to replace a symbolic link with a scene document".into());
        }
        if !metadata.is_file() {
            return Err("scene destination exists and is not a regular file".into());
        }
    }

    let serialized = world.to_scene_json()?;
    if serialized.len() > MAX_SCENE_DOCUMENT_BYTES {
        return Err(
            format!("serialized scene exceeds the {MAX_SCENE_DOCUMENT_BYTES} byte limit").into(),
        );
    }

    let temp_path = loop {
        let id = NEXT_SCENE_TEMP_ID.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let candidate = canonical_parent.join(format!(
            ".{}.{}.{}.tmp",
            file_name.to_string_lossy(),
            std::process::id(),
            id
        ));
        match OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(&candidate)
        {
            Ok(mut file) => {
                let write_result = (|| -> std::io::Result<()> {
                    file.write_all(serialized.as_bytes())?;
                    file.sync_all()
                })();
                if let Err(error) = write_result {
                    drop(file);
                    let _ = fs::remove_file(&candidate);
                    return Err(error.into());
                }
                drop(file);
                break candidate;
            }
            Err(error) if error.kind() == std::io::ErrorKind::AlreadyExists => continue,
            Err(error) => return Err(error.into()),
        }
    };

    if let Err(error) = fs::rename(&temp_path, &destination) {
        let _ = fs::remove_file(&temp_path);
        return Err(error.into());
    }
    Ok(destination)
}

fn move_script_reference(scripts: &mut ScriptSet, index: usize, move_up: bool) -> bool {
    let destination = if move_up {
        index.checked_sub(1)
    } else {
        index
            .checked_add(1)
            .filter(|next| *next < scripts.scripts.len())
    };
    let Some(destination) = destination.filter(|_| index < scripts.scripts.len()) else {
        return false;
    };
    scripts.scripts.swap(index, destination);
    true
}

fn register_scene_components(world: &mut World) -> Result<(), z_ideal_scene::WorldError> {
    world.register_component::<Transform>()?;
    world.register_component::<PerspectiveCamera>()?;
    world.register_component::<GltfMeshInstance>()?;
    world.register_component::<GltfNodeName>()?;
    world.register_component::<RigidBody>()?;
    world.register_component::<Collider>()?;
    world.register_component::<ScriptSet>()?;
    world.register_component::<AudioEmitter>()?;
    world.register_component::<AudioListener>()?;
    Ok(())
}

fn is_audio_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            ["wav", "mp3", "flac", "ogg"]
                .iter()
                .any(|supported| extension.eq_ignore_ascii_case(supported))
        })
}

fn is_scene_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| extension.eq_ignore_ascii_case("zscene"))
}

fn is_gltf_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("gltf") || extension.eq_ignore_ascii_case("glb")
        })
}

fn asset_uris(project_root: &Path, entries: &[PathBuf]) -> Result<Vec<AssetUri>, String> {
    entries
        .iter()
        .map(|path| {
            let relative = path.strip_prefix(project_root).map_err(|error| {
                format!(
                    "asset path {} is outside the project root: {error}",
                    path.display()
                )
            })?;
            let uri = relative.to_string_lossy().replace('\\', "/");
            AssetUri::new(uri).map_err(|error| {
                format!(
                    "asset path {} is not a valid project URI: {error}",
                    path.display()
                )
            })
        })
        .collect()
}

fn scan_project_assets(project_root: &Path) -> Result<Vec<PathBuf>, String> {
    let assets_root = project_root.join("assets");
    if !assets_root.exists() {
        return Ok(Vec::new());
    }
    let canonical_root = project_root
        .canonicalize()
        .map_err(|error| error.to_string())?;
    let mut pending = vec![(assets_root, 0_usize)];
    let mut entries = Vec::new();
    while let Some((directory, depth)) = pending.pop() {
        if depth > MAX_ASSET_BROWSER_DEPTH {
            return Err(format!(
                "asset directory nesting exceeds {MAX_ASSET_BROWSER_DEPTH}"
            ));
        }
        let mut children = fs::read_dir(&directory)
            .map_err(|error| format!("{}: {error}", directory.display()))?
            .map(|entry| entry.map_err(|error| error.to_string()))
            .collect::<Result<Vec<_>, _>>()?;
        children.sort_by_key(|entry| entry.file_name());
        for child in children {
            let file_type = child.file_type().map_err(|error| error.to_string())?;
            if file_type.is_symlink() {
                continue;
            }
            let path = child.path();
            if file_type.is_dir() {
                let canonical = path.canonicalize().map_err(|error| error.to_string())?;
                if canonical.starts_with(&canonical_root) {
                    pending.push((path, depth + 1));
                }
            } else if file_type.is_file() {
                let supported = is_gltf_path(&path)
                    || is_audio_path(&path)
                    || path
                        .extension()
                        .and_then(|ext| ext.to_str())
                        .is_some_and(|ext| ext.eq_ignore_ascii_case("zscene"));
                if supported {
                    entries.push(path);
                    if entries.len() > MAX_ASSET_BROWSER_ENTRIES {
                        return Err(format!(
                            "asset browser entry limit ({MAX_ASSET_BROWSER_ENTRIES}) exceeded"
                        ));
                    }
                }
            }
        }
    }
    entries.sort();
    Ok(entries)
}

impl eframe::App for EditorApp {
    fn ui(&mut self, ui: &mut egui::Ui, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let elapsed = now
            .checked_duration_since(self.last_frame)
            .unwrap_or(Duration::ZERO);
        self.last_frame = now;

        self.poll_script_build_worker();
        self.poll_audio_build_worker();
        self.poll_asset_changes(now);
        if let Some(session) = self.play_session.as_mut() {
            match session.advance(elapsed) {
                Ok(_) => self.diagnostics = session.diagnostics().clone(),
                Err(error) => self.status = Some(format!("Runtime frame failed: {error}")),
            }
        }

        egui::Panel::top("toolbar").show(ui, |ui| self.draw_toolbar(ui));
        egui::Panel::left("scene_hierarchy")
            .resizable(true)
            .default_size(230.0)
            .show(ui, |ui| self.draw_hierarchy(ui));
        egui::Panel::bottom("diagnostics")
            .resizable(true)
            .default_size(250.0)
            .show(ui, |ui| self.draw_diagnostics(ui));

        egui::Panel::right("asset_browser")
            .resizable(true)
            .default_size(320.0)
            .show(ui, |ui| self.draw_asset_browser(ui));

        egui::CentralPanel::default().show(ui, |ui| {
            self.draw_scene_controls(ui);
            ui.separator();
            ui.columns(2, |columns| {
                egui::ScrollArea::vertical()
                    .id_salt("editor_inspector_and_runtime_packages")
                    .auto_shrink([false, false])
                    .show(&mut columns[0], |ui| {
                        self.draw_scene_inspector(ui);
                        ui.separator();
                        ui.collapsing("Export standalone game", |ui| {
                            ui.label("Game name");
                            ui.text_edit_singleline(&mut self.export_game_name);
                            ui.label("Target runtime executable (built for the target platform)");
                            ui.text_edit_singleline(&mut self.export_runtime_path);
                            ui.label("Output directory (must not already exist)");
                            ui.text_edit_singleline(&mut self.export_output_path);
                            ui.label("Optional cooked Lua package directory");
                            ui.text_edit_singleline(&mut self.export_scripts_path);
                            ui.label("Optional cooked audio package directory");
                            ui.text_edit_singleline(&mut self.export_audio_path);
                            ui.weak("Paths are project-relative unless absolute. Save the entry scene first. Optional packages must already be cooked.");
                            if ui.add_enabled(self.play_session.is_none() && self.current_scene_path.is_some(), egui::Button::new("Build game package")).clicked() {
                                self.export_game_package();
                            }
                        });
                        ui.separator();
                        ui.collapsing("Runtime packages and scripts", |ui| {
                            ui.label("Cooked Lua script package");
                            ui.horizontal(|ui| {
                                ui.add_enabled(
                                    self.play_session.is_some(),
                                    egui::TextEdit::singleline(&mut self.script_package_path)
                                        .hint_text("build/script-package-generation"),
                                );
                                if ui
                                    .add_enabled(
                                        self.play_session.is_some(),
                                        egui::Button::new("Mount package"),
                                    )
                                    .clicked()
                                {
                                    self.mount_package();
                                }
                                if ui
                                    .add_enabled(
                                        self.play_session.is_some(),
                                        egui::Button::new("Latest"),
                                    )
                                    .clicked()
                                {
                                    self.mount_latest_script_package();
                                }
                            });
                            ui.weak("Package mounting verifies the manifest and script sources before replacing the active package.");
                            ui.add_space(8.0);
                            ui.label("Cooked audio package");
                            ui.horizontal(|ui| {
                                ui.add_enabled(
                                    self.play_session.is_some(),
                                    egui::TextEdit::singleline(&mut self.audio_package_path)
                                        .hint_text("build/audio/generation-00000001"),
                                );
                                if ui
                                    .add_enabled(
                                        self.play_session.is_some(),
                                        egui::Button::new("Mount audio"),
                                    )
                                    .clicked()
                                {
                                    self.mount_audio_package();
                                }
                                if ui
                                    .add_enabled(
                                        self.play_session.is_some(),
                                        egui::Button::new("Latest"),
                                    )
                                    .clicked()
                                {
                                    self.mount_latest_audio_package();
                                }
                            });
                            ui.weak("During Play, assets/audio/ is watched and cooked into immutable build/editor-audio-packages generations. Verified generations are mounted automatically; manual mounting remains available for external packages.");
                            ui.add_space(8.0);
                            ui.label("Trusted Lua source file (direct attachment)");
                            ui.horizontal(|ui| {
                                ui.add_enabled(
                                    self.play_session.is_some(),
                                    egui::TextEdit::singleline(&mut self.script_source_path)
                                        .hint_text("player.lua"),
                                );
                                if ui
                                    .add_enabled(
                                        self.play_session.is_some(),
                                        egui::Button::new("Attach script"),
                                    )
                                    .clicked()
                                {
                                    self.attach_script_file();
                                }
                            });
                            ui.weak("Only attach developer-controlled trusted scripts. They execute in-process; do not load downloaded or untrusted scripts.");
                        });
                        if let Some(status) = &self.status {
                            ui.add_space(12.0);
                            ui.label(status);
                        }
                    });

                columns[1].vertical(|ui| {
                    self.draw_viewport_panel(ui);
                    ui.separator();
                    ui.label(if self.play_session.is_some() {
                        "The simulation is running against an isolated scene snapshot."
                    } else {
                        "Edit mode. Press Play to create an isolated runtime scene."
                    });
                });
            });
        });

        ui.ctx().request_repaint_after(Duration::from_millis(16));
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AssetBrowserFilter, AudioBuildEvent, AudioBuildWorker, AudioEmitter, AudioListener,
        Collider, ColliderShape, EditorApp, EditorViewportGpu, GizmoDrag, GizmoMode,
        GltfMeshInstance, GltfNodeName, RigidBody, RuntimeAudioPackage, ScriptBuildEvent,
        ScriptBuildWorker, ScriptReference, ScriptSet, Transform, TransformGizmoSpace, Vec3,
        asset_browser_matches, closest_rotation_ring_segment, entity_world_rotation,
        gizmo_screen_axes, gizmo_world_units_per_pixel, latest_verified_package_directory,
        move_script_reference, projected_gizmo_axis, prune_audio_package_generations,
        rotation_ring_points,
    };
    use eframe::egui::{self, Event, PointerButton, RawInput};
    use std::{collections::BTreeMap, path::PathBuf, thread, time::Instant};
    use z_ideal_assets::{AssetUri, GltfImporter};
    use z_ideal_math::PerspectiveCamera;
    use z_ideal_math::Quat;
    use z_ideal_runtime::{extract_render_scene, instantiate_default_gltf_scene};
    use z_ideal_scene::World;

    #[test]
    fn graphical_export_builds_verified_package_from_saved_scene() {
        use std::sync::atomic::{AtomicU64, Ordering};
        static NEXT_EXPORT_TEST: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "z-ideal-editor-export-{}-{}",
            std::process::id(),
            NEXT_EXPORT_TEST.fetch_add(1, Ordering::Relaxed)
        ));
        let project_storage = root.join("project-storage");
        std::fs::create_dir_all(project_storage.join("assets/scenes"))
            .expect("create project scene folder");
        #[cfg(unix)]
        let project = {
            let alias = root.join("project");
            std::os::unix::fs::symlink(&project_storage, &alias)
                .expect("create project-root symlink alias");
            alias
        };
        #[cfg(windows)]
        let project = project_storage.clone();
        let runtime = root.join("z-ideal-runtime-app");
        std::fs::write(&runtime, b"runtime test executable").expect("write runtime fixture");
        let mut app = EditorApp::new().expect("initialize editor app");
        app.project_root = project.clone();
        app.scene_path = "assets/scenes/main.zscene".to_owned();
        app.save_scene_file(true);
        assert!(
            app.current_scene_path.is_some(),
            "scene save should establish the export entry scene"
        );
        app.export_game_name = "Editor Export Test".to_owned();
        app.export_runtime_path = runtime.to_string_lossy().into_owned();
        app.export_output_path = "build/releases/test-game".to_owned();

        app.export_game_package();

        let output = project.join("build/releases/test-game");
        assert!(
            app.status
                .as_deref()
                .is_some_and(|status| status.contains("Exported")),
            "export status: {:?}",
            app.status
        );
        let manifest = z_ideal_assets::GamePackageManifest::load(&output)
            .expect("editor export should publish a verified game package");
        assert_eq!(manifest.game_name, "Editor Export Test");
        assert_eq!(manifest.entry_scene, "assets/scenes/main.zscene");
        assert!(output.join("bin/z-ideal-runtime-app").is_file());
        assert!(
            app.status
                .as_deref()
                .is_some_and(|status| status.contains("Exported"))
        );
        std::fs::remove_dir_all(root).expect("remove export fixture");
    }

    #[test]
    fn editor_ui_runs_with_egui_035_root_ui_panels() {
        let mut app = EditorApp::new().expect("initialize editor app");
        let context = egui::Context::default();
        let mut frame = eframe::Frame::_new_kittest();
        let output = context.run_ui(
            RawInput {
                screen_rect: Some(egui::Rect::from_min_size(
                    egui::Pos2::ZERO,
                    egui::vec2(1280.0, 800.0),
                )),
                ..RawInput::default()
            },
            |ui| eframe::App::ui(&mut app, ui, &mut frame),
        );
        assert!(
            !output.shapes.is_empty(),
            "editor panels should produce UI shapes"
        );
    }

    #[test]
    fn viewport_guidance_is_anchored_away_from_centered_empty_state() {
        let rect = egui::Rect::from_min_size(egui::pos2(10.0, 20.0), egui::vec2(300.0, 200.0));
        let anchor = super::viewport_hint_anchor(rect);

        assert_eq!(anchor, egui::pos2(18.0, 212.0));
        assert_ne!(anchor, rect.center());
    }

    #[test]
    fn viewport_color_image_preserves_rgba8_pixel_order_and_alpha() {
        let pixels = z_ideal_renderer::ViewportPixels {
            width: 2,
            height: 1,
            rgba8: vec![255, 0, 0, 255, 0, 128, 255, 128],
        };
        let image = super::viewport_color_image(&pixels).expect("convert RGBA8 pixels");
        assert_eq!(image.size, [2, 1]);
        assert_eq!(
            image.pixels,
            vec![
                egui::Color32::from_rgba_unmultiplied(255, 0, 0, 255),
                egui::Color32::from_rgba_unmultiplied(0, 128, 255, 128),
            ]
        );
    }

    #[test]
    fn viewport_color_image_rejects_extents_over_the_readback_budget() {
        let oversized = z_ideal_renderer::ViewportPixels {
            width: 16_384,
            height: 16_384,
            rgba8: Vec::new(),
        };
        let error = super::viewport_color_image(&oversized)
            .expect_err("reject oversized image before egui allocation");
        assert!(error.contains("presentation limit"));
    }

    #[test]
    fn viewport_presentation_uploads_rgba8_pixels_and_recreates_on_resize() {
        let context = egui::Context::default();
        let mut presentation = super::ViewportPresentation {
            texture: None,
            extent: None,
        };
        let first = z_ideal_renderer::ViewportPixels {
            width: 2,
            height: 1,
            rgba8: vec![255, 0, 0, 255, 0, 255, 0, 255],
        };
        presentation
            .update(&context, &first)
            .expect("upload first RGBA8 frame");
        assert_eq!(presentation.extent, Some([2, 1]));
        let first_texture = presentation
            .texture
            .as_ref()
            .expect("first frame texture")
            .id();

        let second = z_ideal_renderer::ViewportPixels {
            width: 2,
            height: 1,
            rgba8: vec![0, 0, 255, 255, 255, 255, 255, 255],
        };
        presentation
            .update(&context, &second)
            .expect("update existing RGBA8 texture");
        assert_eq!(
            presentation.texture.as_ref().expect("updated texture").id(),
            first_texture,
            "same-sized frames should update the existing egui texture"
        );

        let resized = z_ideal_renderer::ViewportPixels {
            width: 1,
            height: 2,
            rgba8: vec![0, 0, 0, 255, 128, 128, 128, 255],
        };
        presentation
            .update(&context, &resized)
            .expect("upload resized RGBA8 frame");
        assert_eq!(presentation.extent, Some([1, 2]));
        assert!(presentation.texture.is_some());
    }

    #[test]
    fn viewport_presentation_rejects_malformed_pixel_buffers_without_replacing_texture() {
        let context = egui::Context::default();
        let mut presentation = super::ViewportPresentation {
            texture: None,
            extent: None,
        };
        let valid = z_ideal_renderer::ViewportPixels {
            width: 1,
            height: 1,
            rgba8: vec![12, 34, 56, 255],
        };
        presentation
            .update(&context, &valid)
            .expect("upload valid viewport pixel");
        let previous_texture = presentation.texture.as_ref().expect("valid texture").id();

        let malformed = z_ideal_renderer::ViewportPixels {
            width: 2,
            height: 1,
            rgba8: vec![0, 0, 0, 255],
        };
        assert!(presentation.update(&context, &malformed).is_err());
        assert_eq!(presentation.extent, Some([1, 1]));
        assert_eq!(
            presentation
                .texture
                .as_ref()
                .expect("preserved texture")
                .id(),
            previous_texture
        );
    }

    #[test]
    fn asset_browser_filters_by_kind_and_case_insensitive_filename_query() {
        let scene = PathBuf::from("assets/scenes/Main.ZSCENE");
        let model = PathBuf::from("assets/models/Robot.GLB");
        let audio = PathBuf::from("assets/audio/Theme.WAV");

        assert!(asset_browser_matches(
            &scene,
            "main",
            AssetBrowserFilter::All
        ));
        assert!(asset_browser_matches(
            &scene,
            "MAIN",
            AssetBrowserFilter::Scenes
        ));
        assert!(!asset_browser_matches(
            &scene,
            "main",
            AssetBrowserFilter::Models
        ));
        assert!(asset_browser_matches(
            &model,
            "robot",
            AssetBrowserFilter::Models
        ));
        assert!(asset_browser_matches(
            &audio,
            "theme",
            AssetBrowserFilter::Audio
        ));
        assert!(!asset_browser_matches(
            &audio,
            "robot",
            AssetBrowserFilter::All
        ));
        assert!(!asset_browser_matches(
            &model,
            "robot",
            AssetBrowserFilter::Audio
        ));
    }

    fn perform_gizmo_drag(
        mode: GizmoMode,
        space: TransformGizmoSpace,
        initial_rotation: z_ideal_math::Quat,
    ) -> EditorApp {
        perform_gizmo_drag_with_parent(mode, space, initial_rotation, None)
    }

    fn perform_gizmo_drag_with_parent(
        mode: GizmoMode,
        space: TransformGizmoSpace,
        initial_rotation: z_ideal_math::Quat,
        parent_transform: Option<Transform>,
    ) -> EditorApp {
        let mut app = EditorApp::new().expect("initialize editor app");
        app.create_entity();
        let entity = app.selected_entity.expect("created entity selected");
        app.authoring_world
            .get_mut::<Transform>(entity)
            .expect("entity transform")
            .set_rotation(initial_rotation)
            .expect("set initial test rotation");
        if let Some(parent_transform) = parent_transform {
            let parent = app.authoring_world.spawn().expect("spawn transform parent");
            app.authoring_world
                .insert(parent, parent_transform)
                .expect("insert parent transform");
            app.authoring_world
                .set_parent(entity, Some(parent))
                .expect("parent selected entity");
        }
        app.gizmo_mode = mode;
        app.gizmo_space = space;
        let snapshot = app
            .prepare_viewport_snapshot()
            .expect("default camera snapshot");
        let context = egui::Context::default();
        let input = |events| RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            events,
            ..RawInput::default()
        };
        let hierarchy_rotation = entity_world_rotation(&app.authoring_world, entity)
            .expect("compose hierarchy orientation for gizmo handle");
        let local_axis = Vec3::X;
        let world_axis = if mode == GizmoMode::Scale || space == TransformGizmoSpace::Local {
            hierarchy_rotation * local_axis
        } else {
            local_axis
        };
        let (handle_axis, drag_axis) = gizmo_screen_axes(world_axis, Vec3::X, Vec3::Y, mode)
            .expect("test axis has a screen-space handle");
        let origin = egui::Pos2::new(400.0, 136.0);
        let (handle, drag_direction) = if mode == GizmoMode::Rotate {
            let viewport = egui::Rect::from_center_size(origin, egui::vec2(800.0, 230.0));
            let camera = app
                .authoring_world
                .get::<PerspectiveCamera>(snapshot.camera_entity)
                .expect("default viewport camera");
            let depth = -snapshot.view.transform_point3(Vec3::ZERO).z;
            let units_per_pixel = gizmo_world_units_per_pixel(
                depth,
                camera.vertical_fov_radians(),
                viewport.height(),
            )
            .expect("valid viewport scale");
            let points = rotation_ring_points(
                viewport,
                Vec3::ZERO,
                world_axis,
                units_per_pixel * 68.0,
                &snapshot,
            );
            let segment = if world_axis.x.abs() > 0.9 { 5 } else { 18 };
            let tangent = (points[segment + 1] - points[segment]).normalized();
            (
                points[segment] + (points[segment + 1] - points[segment]) * 0.5,
                tangent,
            )
        } else {
            (origin + handle_axis * 68.0, drag_axis)
        };
        let intermediate = handle + drag_direction * 20.0;
        let end = handle + drag_direction * 40.0;
        let mut draw_frame = |events| {
            let _ = context.run_ui(input(events), |ui| {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE)
                    .show(ui, |ui| app.draw_transform_gizmo(ui, &snapshot));
            });
        };

        draw_frame(Vec::new());
        draw_frame(vec![
            Event::PointerMoved(handle),
            Event::PointerButton {
                pos: handle,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
        ]);
        draw_frame(vec![Event::PointerMoved(intermediate)]);
        draw_frame(vec![Event::PointerMoved(end)]);
        draw_frame(vec![Event::PointerButton {
            pos: end,
            button: PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }]);
        drop(draw_frame);
        app
    }

    #[test]
    fn rotation_gizmo_drag_applies_world_axis_rotation_and_one_history_entry() {
        let app = perform_gizmo_drag(
            GizmoMode::Rotate,
            TransformGizmoSpace::World,
            z_ideal_math::Quat::IDENTITY,
        );
        let entity = app.selected_entity.expect("created entity selected");
        let transform = app
            .authoring_world
            .get::<Transform>(entity)
            .expect("entity transform");
        let (_, angle) = transform.rotation().to_axis_angle();

        assert!(
            angle > 0.3 && angle < 0.5,
            "expected about 0.4 radians, got {angle}"
        );
        assert_eq!(transform.translation(), Vec3::ZERO);
        assert_eq!(transform.scale(), Vec3::ONE);
        assert_eq!(app.scene_history.len(), 2);
    }

    #[test]
    fn scale_gizmo_drag_applies_axis_scale_and_one_history_entry() {
        let app = perform_gizmo_drag(
            GizmoMode::Scale,
            TransformGizmoSpace::World,
            z_ideal_math::Quat::IDENTITY,
        );
        let entity = app.selected_entity.expect("created entity selected");
        let transform = app
            .authoring_world
            .get::<Transform>(entity)
            .expect("entity transform");

        assert!(transform.scale().x > 1.2);
        assert!((transform.scale().y - 1.0).abs() < 1.0e-5);
        assert!((transform.scale().z - 1.0).abs() < 1.0e-5);
        assert_eq!(transform.translation(), Vec3::ZERO);
        assert_eq!(transform.rotation(), z_ideal_math::Quat::IDENTITY);
        assert_eq!(app.scene_history.len(), 2);
    }

    #[test]
    fn local_move_gizmo_uses_selected_entity_orientation() {
        let initial_rotation = z_ideal_math::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let app = perform_gizmo_drag(
            GizmoMode::Translate,
            TransformGizmoSpace::Local,
            initial_rotation,
        );
        let entity = app.selected_entity.expect("created entity selected");
        let world_position = app
            .authoring_world
            .world_transform(entity)
            .expect("entity world transform")
            .transform_point3(Vec3::ZERO);

        assert!(
            world_position.y > 0.3,
            "local X should follow the rotated +Y axis: {world_position:?}"
        );
        assert!(world_position.x.abs() < 1.0e-5);
        assert_eq!(app.scene_history.len(), 2);
    }

    #[test]
    fn local_rotation_gizmo_postmultiplies_delta_in_entity_space() {
        let initial_rotation = z_ideal_math::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let app = perform_gizmo_drag(
            GizmoMode::Rotate,
            TransformGizmoSpace::Local,
            initial_rotation,
        );
        let entity = app.selected_entity.expect("created entity selected");
        let actual = app
            .authoring_world
            .get::<Transform>(entity)
            .expect("entity transform")
            .rotation();
        let expected = initial_rotation * z_ideal_math::Quat::from_rotation_x(0.4);

        assert!((actual.dot(expected).abs() - 1.0).abs() < 1.0e-5);
        assert_eq!(app.scene_history.len(), 2);
    }

    #[test]
    fn world_move_gizmo_drag_preserves_world_axis_under_transformed_parent() {
        let parent_rotation = z_ideal_math::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let app = perform_gizmo_drag_with_parent(
            GizmoMode::Translate,
            TransformGizmoSpace::World,
            z_ideal_math::Quat::IDENTITY,
            Some(
                Transform::new(Vec3::ZERO, parent_rotation, Vec3::new(2.0, 1.0, 1.0))
                    .expect("valid parent transform"),
            ),
        );
        let entity = app.selected_entity.expect("created entity selected");
        let world_position = app
            .authoring_world
            .world_transform(entity)
            .expect("parented entity world transform")
            .transform_point3(Vec3::ZERO);

        assert!(
            world_position.x > 0.3,
            "world X drag should move along world X: {world_position:?}"
        );
        assert!(world_position.y.abs() < 1.0e-4);
        assert_eq!(app.scene_history.len(), 2);
    }

    #[test]
    fn local_rotation_gizmo_drag_uses_parented_entity_orientation() {
        let parent_rotation = z_ideal_math::Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let app = perform_gizmo_drag_with_parent(
            GizmoMode::Rotate,
            TransformGizmoSpace::Local,
            z_ideal_math::Quat::IDENTITY,
            Some(
                Transform::new(Vec3::ZERO, parent_rotation, Vec3::new(2.0, 1.0, 1.0))
                    .expect("valid parent transform"),
            ),
        );
        let entity = app.selected_entity.expect("created entity selected");
        let actual_world_rotation = entity_world_rotation(&app.authoring_world, entity)
            .expect("parented entity world orientation");
        let expected_world_rotation = parent_rotation * z_ideal_math::Quat::from_rotation_x(0.4);

        assert!((actual_world_rotation.dot(expected_world_rotation).abs() - 1.0).abs() < 1.0e-5);
        assert_eq!(app.scene_history.len(), 2);
    }

    #[test]
    fn rotation_ring_hit_testing_finds_nearest_segment_and_tangent() {
        let points = [
            egui::pos2(0.0, 0.0),
            egui::pos2(10.0, 0.0),
            egui::pos2(10.0, 10.0),
        ];

        let (segment, distance, tangent) =
            closest_rotation_ring_segment(&points, egui::pos2(5.0, 3.0))
                .expect("pointer is near first ring segment");
        assert_eq!(segment, 0);
        assert!((distance - 3.0).abs() < 1.0e-6);
        assert!((tangent - egui::Vec2::X).length() < 1.0e-6);

        let (segment, distance, tangent) =
            closest_rotation_ring_segment(&points, egui::pos2(12.0, 5.0))
                .expect("pointer is near second ring segment");
        assert_eq!(segment, 1);
        assert!((distance - 2.0).abs() < 1.0e-6);
        assert!((tangent - egui::Vec2::Y).length() < 1.0e-6);
    }

    #[test]
    fn gizmo_axis_projection_matches_camera_screen_basis() {
        let right =
            projected_gizmo_axis(Vec3::X, Vec3::X, Vec3::Y).expect("camera-right axis is visible");
        let up =
            projected_gizmo_axis(Vec3::Y, Vec3::X, Vec3::Y).expect("camera-up axis is visible");
        assert!((right - eframe::egui::Vec2::X).length() < 1.0e-6);
        assert!((up - eframe::egui::vec2(0.0, -1.0)).length() < 1.0e-6);
        assert!(
            projected_gizmo_axis(Vec3::Z, Vec3::X, Vec3::Y).is_none(),
            "the camera-forward axis has no screen-space direction"
        );
    }

    #[test]
    fn rotation_handles_remain_draggable_for_camera_facing_axes() {
        let (radial_x, tangent_x) = gizmo_screen_axes(Vec3::X, Vec3::X, Vec3::Y, GizmoMode::Rotate)
            .expect("X rotation handle");
        assert!((radial_x - egui::Vec2::X).length() < 1.0e-6);
        assert!((tangent_x - egui::vec2(0.0, 1.0)).length() < 1.0e-6);

        let (radial_z, tangent_z) = gizmo_screen_axes(Vec3::Z, Vec3::X, Vec3::Y, GizmoMode::Rotate)
            .expect("camera-facing Z rotation handle");
        let diagonal = egui::vec2(
            std::f32::consts::FRAC_1_SQRT_2,
            -std::f32::consts::FRAC_1_SQRT_2,
        );
        assert!((radial_z - diagonal).length() < 1.0e-6);
        assert!(
            (tangent_z
                - egui::vec2(
                    std::f32::consts::FRAC_1_SQRT_2,
                    std::f32::consts::FRAC_1_SQRT_2,
                ))
            .length()
                < 1.0e-6
        );
        assert!(
            gizmo_screen_axes(Vec3::Z, Vec3::X, Vec3::Y, GizmoMode::Translate).is_none(),
            "camera-facing translation has no screen-space axis direction"
        );
        assert!(
            gizmo_screen_axes(Vec3::Z, Vec3::X, Vec3::Y, GizmoMode::Scale).is_some(),
            "camera-facing scale receives a visible fallback handle"
        );
    }

    #[test]
    fn gizmo_world_units_per_pixel_scales_with_depth_and_rejects_invalid_viewports() {
        let near = gizmo_world_units_per_pixel(5.0, 60.0_f32.to_radians(), 200.0)
            .expect("valid near viewport scale");
        let far = gizmo_world_units_per_pixel(10.0, 60.0_f32.to_radians(), 200.0)
            .expect("valid far viewport scale");
        let taller = gizmo_world_units_per_pixel(5.0, 60.0_f32.to_radians(), 400.0)
            .expect("valid tall viewport scale");
        assert!((far / near - 2.0).abs() < 1.0e-6);
        assert!((near / taller - 2.0).abs() < 1.0e-6);
        assert!(gizmo_world_units_per_pixel(0.0, 1.0, 200.0).is_none());
        assert!(gizmo_world_units_per_pixel(5.0, f32::NAN, 200.0).is_none());
        assert!(gizmo_world_units_per_pixel(5.0, 1.0, 0.0).is_none());
    }

    #[test]
    fn viewport_translation_drag_updates_world_transform_and_commits_one_history_entry() {
        let mut app = EditorApp::new().expect("initialize editor app");
        app.create_entity();
        let entity = app.selected_entity.expect("created entity selected");
        let snapshot = app
            .prepare_viewport_snapshot()
            .expect("default camera snapshot");
        let context = egui::Context::default();
        let input = |events| RawInput {
            screen_rect: Some(egui::Rect::from_min_size(
                egui::Pos2::ZERO,
                egui::vec2(800.0, 600.0),
            )),
            events,
            ..RawInput::default()
        };
        let mut draw_frame = |events| {
            let _ = context.run_ui(input(events), |ui| {
                egui::CentralPanel::default()
                    .frame(egui::Frame::NONE)
                    .show(ui, |ui| app.draw_transform_gizmo(ui, &snapshot));
            });
        };

        draw_frame(Vec::new());
        let handle = egui::Pos2::new(468.0, 142.0);
        draw_frame(vec![
            Event::PointerMoved(handle),
            Event::PointerButton {
                pos: handle,
                button: PointerButton::Primary,
                pressed: true,
                modifiers: egui::Modifiers::NONE,
            },
        ]);
        draw_frame(vec![Event::PointerMoved(egui::Pos2::new(488.0, 142.0))]);
        draw_frame(vec![Event::PointerMoved(egui::Pos2::new(508.0, 142.0))]);
        draw_frame(vec![Event::PointerButton {
            pos: egui::Pos2::new(508.0, 142.0),
            button: PointerButton::Primary,
            pressed: false,
            modifiers: egui::Modifiers::NONE,
        }]);
        drop(draw_frame);

        let moved = app
            .authoring_world
            .world_transform(entity)
            .expect("entity world transform")
            .transform_point3(Vec3::ZERO);
        assert!(
            moved.x > 0.3,
            "dragging the projected world X handle should move the entity in +X: {moved:?}"
        );
        assert_eq!(
            app.scene_history.len(),
            2,
            "entity creation and the complete pointer drag each create one history entry"
        );

        app.undo_authoring_change();
        let restored = app
            .authoring_world
            .entities()
            .into_iter()
            .find(|candidate| {
                app.authoring_world.get::<Transform>(*candidate).is_some()
                    && app
                        .authoring_world
                        .get::<PerspectiveCamera>(*candidate)
                        .is_none()
            })
            .expect("created entity remains after undoing only the gizmo drag");
        assert_eq!(
            app.authoring_world
                .world_transform(restored)
                .expect("restored world transform")
                .transform_point3(Vec3::ZERO),
            Vec3::ZERO
        );
    }

    #[test]
    fn undo_finishes_an_active_gizmo_drag_before_restoring_scene_history() {
        let mut app = EditorApp::new().expect("initialize editor app");
        app.create_entity();
        let entity = app.selected_entity.expect("created entity selected");
        let history = app.capture_scene_change().expect("capture drag start");
        app.authoring_world
            .get_mut::<Transform>(entity)
            .expect("entity transform")
            .set_translation(Vec3::X)
            .expect("move entity during drag");
        app.gizmo_drag = Some(GizmoDrag {
            entity,
            axis: Vec3::X,
            mode: GizmoMode::Translate,
            space: TransformGizmoSpace::World,
            screen_axis: egui::Vec2::X,
            handle_segment: 0,
            units_per_pixel: 0.01,
            last_pointer: egui::Pos2::ZERO,
            last_error: None,
            history,
        });

        app.undo_authoring_change();

        assert!(app.gizmo_drag.is_none());
        let restored = app
            .authoring_world
            .entities()
            .into_iter()
            .find(|candidate| {
                app.authoring_world.get::<Transform>(*candidate).is_some()
                    && app
                        .authoring_world
                        .get::<PerspectiveCamera>(*candidate)
                        .is_none()
            })
            .expect("created entity remains after undo");
        assert_eq!(
            app.authoring_world
                .get::<Transform>(restored)
                .expect("restored transform")
                .translation(),
            Vec3::ZERO
        );
        assert!(app.scene_history.can_redo());
    }

    #[test]
    fn viewport_extracts_scene_through_runtime_contract_and_selects_a_live_camera() {
        let mut app = EditorApp::new().expect("initialize editor app");
        let snapshot = app
            .prepare_viewport_snapshot()
            .expect("default editor camera should produce a viewport snapshot");
        assert_eq!(snapshot.meshes.len(), 0);
        assert_eq!(app.viewport_camera, Some(snapshot.camera_entity));

        let stale_camera = app.viewport_camera.expect("camera selected above");
        app.authoring_world
            .despawn(stale_camera)
            .expect("remove stale viewport camera");
        assert!(app.prepare_viewport_snapshot().is_err());
        assert!(app.viewport_camera.is_none());
    }

    #[test]
    fn editor_undo_redo_restores_entity_creation_and_invalidates_stale_selection() {
        let mut app = EditorApp::new().expect("initialize editor app");
        let initial_count = app.authoring_world.entities().len();

        app.create_entity();
        assert_eq!(app.authoring_world.entities().len(), initial_count + 1);
        assert!(app.scene_history.can_undo());

        app.undo_authoring_change();
        assert_eq!(app.authoring_world.entities().len(), initial_count);
        assert!(app.selected_entity.is_none());
        assert!(app.scene_history.can_redo());

        app.redo_authoring_change();
        assert_eq!(app.authoring_world.entities().len(), initial_count + 1);
        assert!(app.selected_entity.is_none());
        assert!(!app.scene_history.can_redo());
    }

    #[test]
    fn editor_undo_redo_restores_inspector_component_changes() {
        let mut app = EditorApp::new().expect("initialize editor app");
        app.create_entity();
        let entity = app.selected_entity.expect("created entity");
        let camera =
            PerspectiveCamera::new(45.0_f32.to_radians(), 1.5, 0.1, 500.0).expect("valid camera");
        app.update_camera(entity, Some(camera))
            .expect("add camera component");
        assert!(
            app.authoring_world
                .get::<PerspectiveCamera>(entity)
                .is_some()
        );

        app.undo_authoring_change();
        let restored_entity = app
            .authoring_world
            .entities()
            .into_iter()
            .find(|candidate| {
                app.authoring_world.get::<Transform>(*candidate).is_some()
                    && app
                        .authoring_world
                        .get::<PerspectiveCamera>(*candidate)
                        .is_none()
            })
            .expect("entity restored without camera component");
        assert!(
            app.authoring_world
                .get::<PerspectiveCamera>(restored_entity)
                .is_none()
        );

        app.redo_authoring_change();
        assert_eq!(
            app.authoring_world
                .entities_with::<PerspectiveCamera>()
                .len(),
            2,
            "redo restores the inspector component edit"
        );
    }

    #[test]
    fn gltf_node_name_inspector_updates_and_removes_names_with_undo_redo() {
        let mut app = EditorApp::new().expect("initialize editor app");
        let entity = app.authoring_world.spawn().expect("spawn node");
        app.authoring_world
            .insert(
                entity,
                GltfNodeName {
                    value: "Original".to_owned(),
                },
            )
            .expect("insert node name");

        app.update_gltf_node_name(
            entity,
            Some(GltfNodeName {
                value: "Renamed node".to_owned(),
            }),
        )
        .expect("rename node");
        assert_eq!(
            app.authoring_world
                .get::<GltfNodeName>(entity)
                .map(|name| name.value.as_str()),
            Some("Renamed node")
        );

        let before_invalid_edit = app
            .authoring_world
            .to_scene_json()
            .expect("serialize scene before invalid edit");
        assert!(
            app.update_gltf_node_name(
                entity,
                Some(GltfNodeName {
                    value: format!("{}x", "a".repeat(1_024)),
                })
            )
            .is_err()
        );
        assert!(
            app.update_gltf_node_name(
                entity,
                Some(GltfNodeName {
                    value: "bad\nname".to_owned(),
                })
            )
            .is_err()
        );
        assert_eq!(
            app.authoring_world
                .to_scene_json()
                .expect("serialize scene after invalid edit"),
            before_invalid_edit
        );

        app.undo_authoring_change();
        app.authoring_world
            .entities()
            .into_iter()
            .find(|candidate| {
                app.authoring_world
                    .get::<GltfNodeName>(*candidate)
                    .is_some_and(|name| name.value == "Original")
            })
            .expect("undo restores original node name");
        app.redo_authoring_change();
        let renamed = app
            .authoring_world
            .entities()
            .into_iter()
            .find(|candidate| {
                app.authoring_world
                    .get::<GltfNodeName>(*candidate)
                    .is_some_and(|name| name.value == "Renamed node")
            })
            .expect("redo restores renamed node");
        app.update_gltf_node_name(renamed, None)
            .expect("remove node name");
        assert!(app.authoring_world.get::<GltfNodeName>(renamed).is_none());
    }

    #[test]
    fn script_set_reordering_preserves_bounds_and_attachment_order() {
        let mut scripts = ScriptSet::new(
            ["a.lua", "b.lua", "c.lua"]
                .into_iter()
                .map(|uri| {
                    ScriptReference::new(
                        z_ideal_assets::AssetUri::new(uri).expect("valid script URI"),
                    )
                })
                .collect(),
        )
        .expect("valid script set");
        assert!(!move_script_reference(&mut scripts, 0, true));
        assert!(!move_script_reference(&mut scripts, 2, false));
        assert!(move_script_reference(&mut scripts, 2, true));
        assert_eq!(
            scripts
                .scripts
                .iter()
                .map(|reference| reference.uri.as_str())
                .collect::<Vec<_>>(),
            ["a.lua", "c.lua", "b.lua"]
        );
        assert!(move_script_reference(&mut scripts, 1, false));
        assert_eq!(
            scripts
                .scripts
                .iter()
                .map(|reference| reference.uri.as_str())
                .collect::<Vec<_>>(),
            ["a.lua", "b.lua", "c.lua"]
        );
    }

    #[test]
    fn script_set_inspector_updates_are_validated_and_undoable() {
        let mut app = EditorApp::new().expect("initialize editor app");
        app.create_entity();
        let entity = app.selected_entity.expect("created entity");
        let reference = ScriptReference::new(
            z_ideal_assets::AssetUri::new("assets/scripts/player.lua").expect("valid asset URI"),
        );
        let scripts = ScriptSet::new(vec![reference.clone()]).expect("valid script set");
        app.update_script_set(entity, Some(scripts.clone()))
            .expect("add script reference");
        assert_eq!(app.authoring_world.get::<ScriptSet>(entity), Some(&scripts));

        let mut disabled = scripts.clone();
        disabled.scripts[0].enabled = false;
        app.update_script_set(entity, Some(disabled.clone()))
            .expect("disable script reference");
        assert_eq!(
            app.authoring_world.get::<ScriptSet>(entity),
            Some(&disabled)
        );

        app.undo_authoring_change();
        let restored_entity = app.authoring_world.entities_with::<ScriptSet>()[0];
        assert_eq!(
            app.authoring_world.get::<ScriptSet>(restored_entity),
            Some(&scripts),
            "undo restores the enabled script reference"
        );
        app.redo_authoring_change();
        let redone_entity = app.authoring_world.entities_with::<ScriptSet>()[0];
        assert_eq!(
            app.authoring_world.get::<ScriptSet>(redone_entity),
            Some(&disabled),
            "redo restores the disabled state"
        );

        app.update_script_set(redone_entity, None)
            .expect("remove script set component");
        assert!(app.authoring_world.entities_with::<ScriptSet>().is_empty());

        let duplicate = ScriptSet {
            scripts: vec![reference.clone(), reference],
        };
        assert!(
            app.update_script_set(redone_entity, Some(duplicate))
                .is_err()
        );
        assert!(app.authoring_world.entities_with::<ScriptSet>().is_empty());
    }

    #[test]
    fn hierarchy_entity_creation_selection_transform_edit_and_deletion_work() {
        let mut app = EditorApp::new().expect("initialize editor app");
        let initial_count = app.authoring_world.entities().len();
        app.create_entity();
        let entity = app.selected_entity.expect("created entity is selected");
        assert_eq!(app.authoring_world.entities().len(), initial_count + 1);
        assert!(app.authoring_world.get::<Transform>(entity).is_some());

        let transform = app
            .authoring_world
            .get_mut::<Transform>(entity)
            .expect("created entity has a mutable transform");
        transform
            .set_translation(Vec3::new(3.0, 2.0, 1.0))
            .expect("valid inspector translation is accepted");
        assert_eq!(
            app.authoring_world
                .get::<Transform>(entity)
                .unwrap()
                .translation(),
            Vec3::new(3.0, 2.0, 1.0)
        );

        app.delete_selected_entity();
        assert!(!app.authoring_world.is_alive(entity));
        assert!(app.selected_entity.is_none());
        assert_eq!(app.authoring_world.entities().len(), initial_count);
    }

    #[test]
    fn hierarchy_parenting_rejects_cycles_and_supports_detaching_to_root() {
        let mut app = EditorApp::new().expect("initialize editor app");
        app.create_entity();
        let parent = app.selected_entity.expect("first created entity");
        app.create_entity();
        let child = app.selected_entity.expect("second created entity");

        app.set_selected_parent(Some(parent))
            .expect("child should accept a live parent");
        assert_eq!(app.authoring_world.parent_of(child), Some(parent));
        assert_eq!(app.authoring_world.children_of(parent), vec![child]);

        app.selected_entity = Some(parent);
        assert!(
            app.set_selected_parent(Some(child)).is_err(),
            "parenting an ancestor under its descendant must be rejected"
        );
        assert_eq!(
            app.authoring_world.parent_of(parent),
            None,
            "a rejected cycle must not mutate the hierarchy"
        );

        app.selected_entity = Some(child);
        app.set_selected_parent(None)
            .expect("child should detach to become a root");
        assert_eq!(app.authoring_world.parent_of(child), None);
        assert!(app.authoring_world.children_of(parent).is_empty());
    }

    #[test]
    fn camera_inspector_component_updates_are_validated_and_preserve_previous_values() {
        let mut app = EditorApp::new().expect("initialize editor app");
        app.create_entity();
        let entity = app.selected_entity.expect("created entity is selected");

        let camera =
            PerspectiveCamera::new(1.0, 16.0 / 9.0, 0.1, 500.0).expect("valid camera descriptor");
        app.update_camera(entity, Some(camera))
            .expect("valid camera can be added");
        assert_eq!(
            app.authoring_world.get::<PerspectiveCamera>(entity),
            Some(&camera)
        );

        let updated =
            PerspectiveCamera::new(0.8, 4.0 / 3.0, 0.2, 250.0).expect("valid replacement camera");
        app.update_camera(entity, Some(updated))
            .expect("valid camera can be edited");
        assert_eq!(
            app.authoring_world.get::<PerspectiveCamera>(entity),
            Some(&updated)
        );

        let invalid: PerspectiveCamera = serde_json::from_str(
            r#"{"vertical_fov_radians":0.0,"aspect_ratio":1.0,"near_plane":0.1,"far_plane":100.0}"#,
        )
        .expect("serde can represent malformed persisted data for validation tests");
        assert!(app.update_camera(entity, Some(invalid)).is_err());
        assert_eq!(
            app.authoring_world.get::<PerspectiveCamera>(entity),
            Some(&updated),
            "invalid edits must not replace the last valid camera"
        );
        app.update_camera(entity, None)
            .expect("camera can be removed");
        assert!(
            app.authoring_world
                .get::<PerspectiveCamera>(entity)
                .is_none()
        );
    }

    #[test]
    fn audio_components_are_editable_and_scene_history_restores_them() {
        let mut app = EditorApp::new().expect("create editor");
        let entity = app.authoring_world.spawn().expect("spawn entity");
        app.selected_entity = Some(entity);
        let emitter = AudioEmitter::new("audio/ambience.ogg").expect("valid emitter");
        app.update_audio_emitter(entity, Some(emitter.clone()))
            .expect("add audio emitter");
        app.update_audio_listener(entity, Some(AudioListener::default()))
            .expect("add audio listener");
        assert_eq!(
            app.authoring_world.get::<AudioEmitter>(entity),
            Some(&emitter)
        );
        assert_eq!(
            app.authoring_world.get::<AudioListener>(entity),
            Some(&AudioListener::default())
        );
        app.undo_authoring_change();
        assert!(
            app.authoring_world
                .entities_with::<AudioListener>()
                .is_empty()
        );
        app.undo_authoring_change();
        assert!(
            app.authoring_world
                .entities_with::<AudioEmitter>()
                .is_empty()
        );
        app.redo_authoring_change();
        let restored_entity = app.authoring_world.entities_with::<AudioEmitter>()[0];
        assert_eq!(
            app.authoring_world.get::<AudioEmitter>(restored_entity),
            Some(&emitter)
        );
    }

    #[test]
    fn physics_inspector_component_updates_are_validated_and_preserve_previous_values() {
        let mut app = EditorApp::new().expect("initialize editor app");
        app.create_entity();
        let entity = app.selected_entity.expect("created entity is selected");

        let body = RigidBody::default();
        app.update_rigid_body(entity, Some(body))
            .expect("default rigid body is valid");
        assert_eq!(app.authoring_world.get::<RigidBody>(entity), Some(&body));
        let invalid_body = RigidBody {
            gravity_scale: f32::NAN,
            ..body
        };
        assert!(app.update_rigid_body(entity, Some(invalid_body)).is_err());
        assert_eq!(
            app.authoring_world.get::<RigidBody>(entity),
            Some(&body),
            "invalid edits must not replace the last valid component"
        );
        app.update_rigid_body(entity, None)
            .expect("rigid body can be removed");
        assert!(app.authoring_world.get::<RigidBody>(entity).is_none());

        let collider = Collider::sphere(0.75);
        app.update_collider(entity, Some(collider))
            .expect("valid sphere collider is accepted");
        let invalid = Collider {
            shape: ColliderShape::Sphere { radius: 0.0 },
            ..collider
        };
        assert!(app.update_collider(entity, Some(invalid)).is_err());
        assert_eq!(
            app.authoring_world.get::<Collider>(entity),
            Some(&collider),
            "invalid edits must not replace the last valid component"
        );
        let filtered = Collider {
            category_bits: 0x0000_0000_0000_0004,
            mask_bits: 0x0000_0000_0000_000C,
            ..collider
        };
        app.update_collider(entity, Some(filtered))
            .expect("collision filters are editable");
        assert_eq!(app.authoring_world.get::<Collider>(entity), Some(&filtered));
        app.undo_authoring_change();
        let restored = app.authoring_world.entities_with::<Collider>()[0];
        assert_eq!(
            app.authoring_world.get::<Collider>(restored),
            Some(&collider)
        );
        app.redo_authoring_change();
        let redone = app.authoring_world.entities_with::<Collider>()[0];
        assert_eq!(app.authoring_world.get::<Collider>(redone), Some(&filtered));
        app.update_collider(redone, None)
            .expect("collider can be removed");
        assert!(app.authoring_world.get::<Collider>(redone).is_none());
    }

    #[test]
    fn scene_save_as_writes_a_bounded_document_and_updates_current_path() {
        use std::{
            fs,
            sync::atomic::{AtomicU64, Ordering},
        };

        static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "z-ideal-editor-save-scene-{}-{}",
            std::process::id(),
            NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(root.join("assets/scenes")).expect("create scene directory");
        let mut app = EditorApp::new().expect("initialize editor app");
        app.project_root = root.clone();
        app.scene_path = "assets/scenes/main.zscene".to_owned();

        app.save_scene_file(true);

        let saved = root.join("assets/scenes/main.zscene");
        assert!(saved.is_file(), "save-as should create the scene document");
        let source = fs::read_to_string(&saved).expect("read saved scene");
        let mut loaded = z_ideal_scene::World::new();
        super::register_scene_components(&mut loaded).expect("register scene components");
        loaded
            .load_scene_json(&source)
            .expect("saved document validates");
        assert_eq!(
            loaded.entities().len(),
            app.authoring_world.entities().len()
        );
        let canonical_saved = saved.canonicalize().expect("canonicalize saved scene path");
        assert_eq!(
            app.current_scene_path.as_deref(),
            Some(canonical_saved.as_path())
        );

        app.authoring_world
            .spawn()
            .expect("add another scene entity");
        app.save_scene_file(false);
        let updated = fs::read_to_string(&saved).expect("read updated scene");
        let mut reloaded = z_ideal_scene::World::new();
        super::register_scene_components(&mut reloaded).expect("register scene components");
        reloaded
            .load_scene_json(&updated)
            .expect("updated document validates");
        assert_eq!(
            reloaded.entities().len(),
            app.authoring_world.entities().len()
        );
        fs::remove_dir_all(root).expect("remove save fixture");
    }

    #[test]
    fn scene_save_rejects_paths_outside_project_and_symbolic_link_destinations() {
        use std::{
            fs,
            sync::atomic::{AtomicU64, Ordering},
        };

        static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "z-ideal-editor-save-path-{}-{}",
            std::process::id(),
            NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let outside = root.with_extension("outside");
        fs::create_dir_all(root.join("assets/scenes")).expect("create scene directory");
        fs::create_dir_all(&outside).expect("create outside directory");
        let world = EditorApp::new()
            .expect("initialize editor app")
            .authoring_world;

        assert!(
            super::write_scene_document(&root, &outside.join("escape.zscene"), &world).is_err()
        );
        assert!(
            super::write_scene_document(
                &root,
                PathBuf::from("assets/scenes/wrong.json").as_path(),
                &world
            )
            .is_err()
        );

        #[cfg(unix)]
        {
            use std::os::unix::fs::symlink;
            let target = root.join("assets/scenes/real.zscene");
            fs::write(&target, "keep existing target").expect("write symlink target");
            let link = root.join("assets/scenes/link.zscene");
            symlink(&target, &link).expect("create scene symlink");
            assert!(super::write_scene_document(&root, &link, &world).is_err());
            assert_eq!(
                fs::read_to_string(&target).expect("read untouched target"),
                "keep existing target"
            );
        }

        fs::remove_dir_all(root).expect("remove project fixture");
        fs::remove_dir_all(outside).expect("remove outside fixture");
    }

    #[test]
    fn script_build_worker_publishes_a_verified_package_without_blocking_the_ui() {
        use std::{
            fs,
            sync::atomic::{AtomicU64, Ordering},
            time::Duration,
        };

        static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "z-ideal-editor-worker-{}-{}",
            std::process::id(),
            NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let source = root.join("scripts");
        let output = root.join("packages");
        fs::create_dir_all(&source).expect("create script source");
        fs::write(source.join("player.lua"), "return {}").expect("write script");

        let worker = ScriptBuildWorker::start(source.clone(), output, Duration::from_millis(10))
            .expect("start background script build worker");
        let deadline = Instant::now() + Duration::from_secs(5);
        let published = loop {
            if let Some(event) = worker.try_recv() {
                match event {
                    ScriptBuildEvent::Published {
                        generation,
                        directory,
                    } => break (generation, directory),
                    ScriptBuildEvent::Failed(error) => {
                        panic!("background script build failed: {error}");
                    }
                }
            }
            assert!(
                Instant::now() < deadline,
                "worker did not publish a package"
            );
            thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(published.0, 1);
        let package = z_ideal_runtime::RuntimeScriptPackage::open(&published.1)
            .expect("worker package is verified");
        assert_eq!(package.len(), 1);
        drop(package);

        fs::write(source.join("player.lua"), "return { changed = true }")
            .expect("edit script while worker is running");
        let replacement = loop {
            if let Some(event) = worker.try_recv() {
                match event {
                    ScriptBuildEvent::Published {
                        generation,
                        directory,
                    } => break (generation, directory),
                    ScriptBuildEvent::Failed(error) => {
                        panic!("background rebuild failed: {error}");
                    }
                }
            }
            assert!(
                Instant::now() < deadline,
                "worker did not publish the changed package"
            );
            thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(replacement.0, 2);
        let replacement_package = z_ideal_runtime::RuntimeScriptPackage::open(&replacement.1)
            .expect("replacement package is verified");
        assert_eq!(replacement_package.len(), 1);
        drop(replacement_package);
        drop(worker);
        fs::remove_dir_all(root).expect("remove worker fixture");
    }

    #[test]
    fn play_mode_mounts_background_script_generations_on_the_editor_thread() {
        use std::{
            fs,
            sync::atomic::{AtomicU64, Ordering},
            time::Duration,
        };

        static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "z-ideal-editor-play-watch-{}-{}",
            std::process::id(),
            NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let scripts = root.join("assets/scripts");
        fs::create_dir_all(&scripts).expect("create project script directory");
        fs::write(scripts.join("player.lua"), "return {}").expect("write script");

        let mut app = EditorApp::new().expect("initialize editor app");
        app.project_root = root.clone();
        app.start_play();
        assert!(app.play_session.is_some());
        assert!(app.script_build_worker.is_some());

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            app.poll_script_build_worker();
            if app
                .play_session
                .as_ref()
                .is_some_and(|session| session.mounted_generation() == Some(1))
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "initial script generation was not mounted"
            );
            thread::sleep(Duration::from_millis(10));
        }

        fs::write(scripts.join("player.lua"), "return { revision = 2 }")
            .expect("change project script");
        loop {
            app.poll_script_build_worker();
            if app
                .play_session
                .as_ref()
                .is_some_and(|session| session.mounted_generation() == Some(2))
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "replacement script generation was not mounted"
            );
            thread::sleep(Duration::from_millis(10));
        }

        app.stop_play();
        assert!(app.play_session.is_none());
        assert!(app.script_build_worker.is_none());
        fs::remove_dir_all(root).expect("remove play-mode watcher fixture");
    }

    #[test]
    fn play_mode_starts_script_watcher_when_source_directory_is_created_later() {
        use std::{
            fs,
            sync::atomic::{AtomicU64, Ordering},
            time::Duration,
        };

        static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "z-ideal-editor-late-script-dir-{}-{}",
            std::process::id(),
            NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).expect("create project root without scripts");

        let mut app = EditorApp::new().expect("initialize editor app");
        app.project_root = root.clone();
        app.start_play();
        assert!(app.play_session.is_some());
        assert!(app.script_build_worker.is_none());
        assert!(app.script_build_start_retry_at.is_some());

        let scripts = root.join("assets/scripts");
        fs::create_dir_all(&scripts).expect("create script source directory after Play");
        fs::write(scripts.join("late.lua"), "return { created = true }")
            .expect("write script after Play");

        let deadline = Instant::now() + Duration::from_secs(5);
        loop {
            app.poll_script_build_worker();
            if app
                .play_session
                .as_ref()
                .is_some_and(|session| session.mounted_generation() == Some(1))
            {
                break;
            }
            assert!(
                Instant::now() < deadline,
                "watcher did not start and mount the first late-created generation"
            );
            thread::sleep(Duration::from_millis(10));
        }
        assert!(app.script_build_worker.is_some());
        app.stop_play();
        fs::remove_dir_all(root).expect("remove late-directory watcher fixture");
    }

    #[test]
    fn package_discovery_selects_latest_complete_generation_and_verifies_it() {
        use std::fs;

        let root = std::env::temp_dir().join(format!(
            "z-ideal-editor-package-discovery-{}",
            std::process::id()
        ));
        let output = root.join("packages");
        fs::create_dir_all(&output).expect("create package output");
        for name in ["script-package-0001", "script-package-0002"] {
            let directory = output.join(name);
            fs::create_dir_all(&directory).expect("create package generation");
            fs::write(directory.join("manifest.json"), "{}").expect("write package manifest");
            fs::write(directory.join("verified"), "yes").expect("write verification marker");
        }
        fs::create_dir_all(output.join("script-package-in-progress"))
            .expect("create incomplete generation");

        let latest = latest_verified_package_directory(
            &output,
            "script-package-",
            "manifest.json",
            |path| {
                path.join("verified")
                    .is_file()
                    .then_some(())
                    .ok_or_else(|| "verification marker is missing".to_owned())
            },
        )
        .expect("discover latest verified generation")
        .expect("complete generation exists");
        assert_eq!(
            latest.file_name().and_then(|name| name.to_str()),
            Some("script-package-0002")
        );

        let invalid_output = root.join("invalid-packages");
        let invalid = invalid_output.join("script-package-0003");
        fs::create_dir_all(&invalid).expect("create invalid package");
        fs::write(invalid.join("manifest.json"), "{}").expect("write invalid manifest");
        assert!(
            latest_verified_package_directory(
                &invalid_output,
                "script-package-",
                "manifest.json",
                |_| Err("package source verification failed".to_owned()),
            )
            .is_err(),
            "an invalid newest package must not be silently skipped"
        );
        fs::remove_dir_all(root).expect("remove package discovery fixture");
    }

    #[test]
    fn audio_generation_retention_preserves_active_and_recent_packages() {
        use std::{
            fs,
            sync::atomic::{AtomicU64, Ordering},
            time::Duration,
        };

        static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "z-ideal-audio-retention-{}-{}",
            std::process::id(),
            NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).expect("create retention fixture");
        let mut generations = Vec::new();
        for index in 0..5 {
            let directory = root.join(format!("audio-package-test-{index}"));
            fs::create_dir_all(&directory).expect("create package generation");
            fs::write(
                directory.join(z_ideal_assets::AUDIO_BUILD_MANIFEST_FILE),
                b"{}",
            )
            .expect("write package manifest marker");
            generations.push(directory);
            thread::sleep(Duration::from_millis(15));
        }
        let incomplete = root.join("audio-package-in-progress");
        fs::create_dir_all(&incomplete).expect("create in-progress package");
        fs::create_dir_all(root.join("unrelated-directory")).expect("create unrelated directory");

        let removed = prune_audio_package_generations(&root, &[generations[0].clone()], 2)
            .expect("prune old package generations");

        assert_eq!(removed, 2);
        assert!(
            generations[0].is_dir(),
            "active package must remain mounted and available"
        );
        assert!(!generations[1].exists());
        assert!(!generations[2].exists());
        assert!(generations[3].is_dir());
        assert!(generations[4].is_dir());
        assert!(incomplete.is_dir(), "in-progress builds must not be pruned");
        assert!(root.join("unrelated-directory").is_dir());

        fs::remove_dir_all(root).expect("remove retention fixture");
    }

    #[test]
    fn audio_build_worker_publishes_verified_immutable_generations() {
        use std::{
            fs,
            sync::atomic::{AtomicU64, Ordering},
            time::Duration,
        };

        static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "z-ideal-editor-audio-worker-{}-{}",
            std::process::id(),
            NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed)
        ));
        let source = root.join("assets/audio");
        let output = root.join("build/audio");
        fs::create_dir_all(&source).expect("create audio source directory");
        fs::write(source.join("ambience.wav"), b"first encoded source")
            .expect("write audio source");

        let worker = AudioBuildWorker::start(source.clone(), output, Duration::from_millis(10))
            .expect("start background audio build worker");
        let deadline = Instant::now() + Duration::from_secs(5);
        let first = loop {
            if let Some(event) = worker.try_recv() {
                match event {
                    AudioBuildEvent::Published {
                        generation,
                        directory,
                    } => break (generation, directory),
                    AudioBuildEvent::Failed(error) => panic!("audio build failed: {error}"),
                }
            }
            assert!(
                Instant::now() < deadline,
                "audio worker did not publish initial package"
            );
            thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(first.0, 1);
        let package =
            RuntimeAudioPackage::open_cooked(&first.1).expect("verify first cooked package");
        assert_eq!(package.audio_uris().len(), 1);
        drop(package);

        fs::write(source.join("ambience.wav"), b"replacement encoded source")
            .expect("modify audio source");
        let second = loop {
            if let Some(event) = worker.try_recv() {
                match event {
                    AudioBuildEvent::Published {
                        generation,
                        directory,
                    } => break (generation, directory),
                    AudioBuildEvent::Failed(error) => panic!("audio rebuild failed: {error}"),
                }
            }
            assert!(
                Instant::now() < deadline,
                "audio worker did not publish replacement package"
            );
            thread::sleep(Duration::from_millis(10));
        };
        assert_eq!(second.0, 2);
        assert_ne!(first.1, second.1);
        assert!(
            first.1.is_dir(),
            "published generations remain immutable and available"
        );
        let package =
            RuntimeAudioPackage::open_cooked(&second.1).expect("verify replacement package");
        assert_eq!(package.audio_uris().len(), 1);

        drop(worker);
        fs::remove_dir_all(root).expect("remove audio worker fixture");
    }

    #[test]
    fn scene_loading_replaces_authoring_world_only_after_valid_document_load() {
        use std::fs;
        let mut app = EditorApp::new().expect("initialize editor app");
        let root =
            std::env::temp_dir().join(format!("z-ideal-editor-scene-{}", std::process::id()));
        let scenes = root.join("assets/scenes");
        fs::create_dir_all(&scenes).expect("create scene directory");
        let scene_path = scenes.join("valid.zscene");
        fs::write(&scene_path, r#"{"schema_version":1,"next_scene_entity_id":2,"entities":[{"id":1,"parent":null,"components":{}}]}"#).expect("write scene");
        app.project_root = root.clone();
        app.open_scene_asset(&scene_path);
        assert_eq!(app.scene_path, "assets/scenes/valid.zscene");
        assert_eq!(app.authoring_world.entities().len(), 1);
        let loaded = app
            .authoring_world
            .to_scene_json()
            .expect("serialize loaded scene");
        fs::write(&scene_path, "not a scene").expect("write invalid scene");
        app.load_scene_file();
        assert_eq!(
            app.authoring_world
                .to_scene_json()
                .expect("scene remains intact"),
            loaded
        );
        assert!(
            app.status
                .as_deref()
                .is_some_and(|status| status.contains("Could not load scene"))
        );
        fs::remove_dir_all(root).expect("remove scene directory");
    }

    #[test]
    fn scene_asset_open_rejects_paths_outside_the_project_root() {
        use std::fs;

        let root = std::env::temp_dir().join(format!(
            "z-ideal-editor-scene-boundary-{}",
            std::process::id()
        ));
        let outside = root.with_extension("outside.zscene");
        fs::create_dir_all(&root).expect("create project root");
        fs::write(&outside, "not a project asset").expect("create outside scene");
        let mut app = EditorApp::new().expect("initialize editor app");
        app.project_root = root.clone();
        let original = app
            .authoring_world
            .to_scene_json()
            .expect("serialize original authoring scene");

        app.open_scene_asset(&outside);

        assert_eq!(
            app.authoring_world
                .to_scene_json()
                .expect("authoring scene remains unchanged"),
            original
        );
        assert!(app.status.as_deref().is_some_and(|status| {
            status.contains("scene asset path resolves outside the project root")
        }));
        fs::remove_file(outside).expect("remove outside scene");
        fs::remove_dir_all(root).expect("remove project root");
    }

    #[test]
    fn gltf_asset_import_adds_scene_entities_and_pins_imported_cpu_asset() {
        use std::fs;
        let root = std::env::temp_dir().join(format!("z-ideal-editor-gltf-{}", std::process::id()));
        let models = root.join("assets/models");
        fs::create_dir_all(&models).expect("create model directory");
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/z-ideal-runtime/tests/fixtures/sample_scene.gltf");
        let target = models.join("sample_scene.gltf");
        fs::copy(fixture, &target).expect("copy glTF fixture");
        let mut app = EditorApp::new().expect("initialize editor app");
        app.project_root = root.clone();
        app.import_gltf_file(&target);
        assert!(
            !app.authoring_world
                .entities_with::<GltfMeshInstance>()
                .is_empty()
        );
        assert_eq!(app.imported_assets.len(), 1);
        let viewport = app
            .prepare_viewport_snapshot()
            .expect("imported scene should be extractable by the viewport");
        assert_eq!(
            viewport.meshes.len(),
            app.authoring_world
                .entities_with::<GltfMeshInstance>()
                .len()
        );
        assert!(
            app.status
                .as_deref()
                .is_some_and(|status| status.contains("Imported assets/models/sample_scene.gltf"))
        );
        fs::remove_dir_all(root).expect("remove model directory");
    }

    #[test]
    fn gltf_mesh_instance_inspector_validates_edits_and_supports_undo_redo() {
        use std::fs;

        let root = std::env::temp_dir().join(format!(
            "z-ideal-editor-gltf-mesh-edit-{}",
            std::process::id()
        ));
        let models = root.join("assets/models");
        fs::create_dir_all(&models).expect("create model directory");
        let fixture = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/z-ideal-runtime/tests/fixtures/sample_scene.gltf");
        let target = models.join("sample_scene.gltf");
        fs::copy(fixture, &target).expect("copy glTF fixture");

        let mut app = EditorApp::new().expect("initialize editor app");
        app.project_root = root.clone();
        app.import_gltf_file(&target);
        let entity = app
            .authoring_world
            .entities_with::<GltfMeshInstance>()
            .into_iter()
            .next()
            .expect("imported scene contains a mesh instance");
        let original = app
            .authoring_world
            .get::<GltfMeshInstance>(entity)
            .cloned()
            .expect("mesh instance component");

        let before_invalid_edit = app
            .authoring_world
            .to_scene_json()
            .expect("serialize scene before invalid edit");
        let mut invalid = original.clone();
        invalid.mesh_index = usize::MAX;
        assert!(
            app.update_gltf_mesh_instance(entity, Some(invalid))
                .is_err()
        );
        let mut missing_source = original.clone();
        missing_source.source_uri = z_ideal_assets::AssetUri::new("models/not-imported.gltf")
            .expect("valid missing asset URI");
        assert!(
            app.update_gltf_mesh_instance(entity, Some(missing_source))
                .is_err()
        );
        assert_eq!(
            app.authoring_world
                .to_scene_json()
                .expect("invalid edits leave scene unchanged"),
            before_invalid_edit
        );

        app.update_gltf_mesh_instance(entity, None)
            .expect("remove mesh instance");
        assert!(
            app.authoring_world
                .get::<GltfMeshInstance>(entity)
                .is_none()
        );
        app.undo_authoring_change();
        let restored = app
            .authoring_world
            .entities()
            .into_iter()
            .find_map(|candidate| {
                app.authoring_world
                    .get::<GltfMeshInstance>(candidate)
                    .cloned()
                    .map(|component| (candidate, component))
            })
            .expect("undo restores mesh instance");
        assert_eq!(restored.1, original);
        app.redo_authoring_change();
        assert!(
            app.authoring_world
                .get::<GltfMeshInstance>(restored.0)
                .is_none()
        );

        fs::remove_dir_all(root).expect("remove model directory");
    }

    #[test]
    fn asset_browser_scans_supported_assets_without_following_symlinks() {
        use std::fs;
        let root =
            std::env::temp_dir().join(format!("z-ideal-editor-assets-{}", std::process::id()));
        let assets = root.join("assets/models");
        fs::create_dir_all(&assets).expect("create asset directory");
        fs::write(assets.join("mesh.glb"), b"glb").expect("write model");
        fs::write(assets.join("notes.txt"), b"notes").expect("write unsupported file");
        let audio = root.join("assets/audio/theme.wav");
        fs::create_dir_all(audio.parent().expect("audio parent")).expect("create audio directory");
        fs::write(&audio, b"wav").expect("write audio source");
        let entries = super::scan_project_assets(&root).expect("scan project assets");
        assert_eq!(entries, vec![audio, assets.join("mesh.glb")]);
        fs::remove_dir_all(root).expect("remove asset directory");
    }

    #[test]
    fn asset_catalog_persists_and_reloads_with_project_root() {
        use std::fs;
        use z_ideal_assets::{AssetCatalog, AssetKind, AssetUri};

        let root = std::env::temp_dir().join(format!(
            "z-ideal-editor-persistent-catalog-{}",
            std::process::id()
        ));
        fs::create_dir_all(&root).expect("create project root");
        let mut catalog = AssetCatalog::new();
        let metadata = z_ideal_assets::AssetMetadata::new(
            AssetUri::new("audio/theme.wav").expect("URI"),
            AssetKind::Audio,
            42,
            Default::default(),
            "audio-importer/1",
        );
        catalog.upsert(metadata.clone()).expect("register metadata");

        super::persist_asset_catalog(&root, &catalog).expect("persist catalog");
        let restored = super::load_asset_catalog(&root).expect("load catalog");
        assert_eq!(restored.get(metadata.id), Some(&metadata));
        assert_eq!(
            fs::read(root.join(".z-ideal/asset-catalog.json")).expect("read catalog file"),
            catalog.to_json().expect("serialize catalog")
        );

        fs::remove_dir_all(root).expect("remove project fixture");
    }

    #[test]
    fn asset_browser_registers_bounded_audio_metadata_in_project_catalog() {
        use std::fs;
        use z_ideal_assets::{AssetKind, AssetUri};

        let root = std::env::temp_dir().join(format!(
            "z-ideal-editor-audio-catalog-{}",
            std::process::id()
        ));
        let audio_dir = root.join("assets/audio/music");
        fs::create_dir_all(&audio_dir).expect("create audio directory");
        let source = audio_dir.join("theme.ogg");
        fs::write(&source, b"encoded-audio-fixture").expect("write encoded audio fixture");

        let mut app = EditorApp::new().expect("initialize editor app");
        app.project_root = root.clone();
        app.import_audio_file(&source);

        let uri = AssetUri::new("audio/music/theme.ogg").expect("audio URI");
        let metadata = app
            .asset_catalog
            .entries()
            .find(|entry| entry.uri == uri)
            .expect("registered audio metadata");
        assert_eq!(metadata.kind, AssetKind::Audio);
        assert_eq!(app.asset_catalog.entries().count(), 1);
        let persisted = super::load_asset_catalog(&root).expect("reload registered audio catalog");
        assert_eq!(persisted.get(metadata.id), Some(metadata));
        assert!(
            app.status
                .as_deref()
                .is_some_and(|status| status.contains("Registered or refreshed audio asset"))
        );

        fs::remove_dir_all(root).expect("remove audio catalog fixture");
    }

    #[test]
    fn editor_polls_asset_changes_and_reports_same_size_modifications_and_removals() {
        use std::{fs, time::Duration};
        use z_ideal_assets::{AssetChangeKind, AssetChangeLimits, AssetChangeTracker};

        let root =
            std::env::temp_dir().join(format!("z-ideal-editor-asset-watch-{}", std::process::id()));
        let models = root.join("assets/models");
        fs::create_dir_all(&models).expect("create asset directory");
        let model = models.join("mesh.glb");
        fs::write(&model, b"first").expect("write initial model");

        let mut app = EditorApp::new().expect("initialize editor app");
        app.project_root = root.clone();
        app.asset_change_tracker =
            AssetChangeTracker::new(AssetChangeLimits::default()).expect("create tracker");
        app.asset_change_tracker
            .scan(
                &root,
                super::asset_uris(&root, std::slice::from_ref(&model)).expect("model URI"),
            )
            .expect("establish initial snapshot");

        fs::write(&model, b"other").expect("modify model without changing its size");
        let scan_time = Instant::now() + Duration::from_secs(3);
        app.poll_asset_changes(scan_time);
        assert_eq!(app.asset_changes.len(), 1);
        assert_eq!(app.asset_changes[0].kind, AssetChangeKind::Modified);
        assert!(app.asset_changes[0].uri.as_str().ends_with("mesh.glb"));

        fs::remove_file(&model).expect("remove model");
        app.poll_asset_changes(scan_time + Duration::from_secs(3));
        assert_eq!(app.asset_changes.len(), 1);
        assert_eq!(app.asset_changes[0].kind, AssetChangeKind::Removed);
        assert!(app.asset_entries.is_empty());

        fs::remove_dir_all(root).expect("remove asset watch fixture");
    }

    #[test]
    fn graphical_play_and_stop_controls_manage_an_isolated_session() {
        let mut app = EditorApp::new().expect("initialize editor app");
        let authoring_before = app
            .authoring_world
            .to_scene_json()
            .expect("serialize authoring world");

        app.start_play();
        assert!(
            app.play_session.is_some(),
            "play control should create a session"
        );
        let play_identity = app
            .play_session
            .as_ref()
            .expect("play session")
            .simulation()
            .world()
            .identity();
        assert_ne!(play_identity, app.authoring_world.identity());

        app.stop_play();
        assert!(
            app.play_session.is_none(),
            "stop control should release the session"
        );
        assert_eq!(
            app.authoring_world
                .to_scene_json()
                .expect("serialize authoring world after stop"),
            authoring_before,
            "play and stop must not mutate the authoring scene"
        );
    }

    #[test]
    fn phase6_authoring_save_load_and_play_stop_round_trip_is_transactional() {
        use std::{
            fs,
            sync::atomic::{AtomicU64, Ordering},
        };

        static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);
        let root = std::env::temp_dir().join(format!(
            "z-ideal-editor-phase6-roundtrip-{}-{}",
            std::process::id(),
            NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(root.join("assets/scenes")).expect("create scene directory");
        let mut app = EditorApp::new().expect("initialize editor app");
        app.project_root = root.clone();
        app.scene_path = "assets/scenes/phase6.zscene".to_owned();

        app.create_entity();
        let parent = app.selected_entity.expect("created parent");
        app.create_entity();
        let child = app.selected_entity.expect("created child");
        app.set_selected_parent(Some(parent))
            .expect("parent child entity");
        app.authoring_world
            .get_mut::<Transform>(child)
            .expect("child transform")
            .set_translation(Vec3::new(2.0, 3.0, -4.0))
            .expect("set child transform");
        app.update_audio_emitter(
            child,
            Some(AudioEmitter::new("audio/phase6.wav").expect("valid audio emitter")),
        )
        .expect("author audio emitter");
        let authored = app
            .authoring_world
            .to_scene_json()
            .expect("serialize authored scene");

        app.save_scene_file(true);
        let saved_path = root.join("assets/scenes/phase6.zscene");
        assert!(
            saved_path.is_file(),
            "save should persist the authored scene"
        );
        let canonical_saved_path =
            fs::canonicalize(&saved_path).expect("saved scene path canonicalizes");
        let canonical_current_path = app
            .current_scene_path
            .as_deref()
            .map(fs::canonicalize)
            .transpose()
            .expect("current scene path canonicalizes");
        assert_eq!(
            canonical_current_path.as_deref(),
            Some(canonical_saved_path.as_path())
        );

        app.start_play();
        let session = app.play_session.as_mut().expect("play session starts");
        let runtime_child = session
            .simulation()
            .world()
            .entities_with::<AudioEmitter>()
            .into_iter()
            .next()
            .expect("audio emitter is present in the runtime snapshot");
        session
            .simulation_mut()
            .world_mut()
            .get_mut::<Transform>(runtime_child)
            .expect("runtime child transform")
            .set_translation(Vec3::splat(99.0))
            .expect("runtime-only edit");
        assert_eq!(
            app.authoring_world
                .to_scene_json()
                .expect("authoring scene"),
            authored,
            "runtime edits must not leak into the authoring world"
        );
        app.stop_play();
        assert!(app.play_session.is_none());
        assert_eq!(
            app.authoring_world
                .to_scene_json()
                .expect("authoring scene after stop"),
            authored,
            "stopping play must preserve the exact authoring document"
        );

        app.create_entity();
        assert_eq!(app.authoring_world.entities().len(), 4);
        app.load_scene_file();
        assert_eq!(
            app.authoring_world
                .to_scene_json()
                .expect("reloaded authoring scene"),
            authored,
            "loading the saved scene must replace later authoring changes"
        );
        let loaded_child = app.authoring_world.entities_with::<AudioEmitter>()[0];
        assert_eq!(
            app.authoring_world
                .parent_of(loaded_child)
                .map(|entity| entity.index()),
            Some(parent.index())
        );
        assert_eq!(
            app.authoring_world.get::<AudioEmitter>(loaded_child),
            Some(&AudioEmitter::new("audio/phase6.wav").expect("valid audio emitter"))
        );
        fs::remove_dir_all(root).expect("remove phase 6 fixture");
    }

    #[test]
    #[ignore = "requires a Vulkan ICD; exercises the editor's actual PBR viewport owner"]
    fn editor_viewport_gpu_renders_imported_scene_into_rgba8_pixels() {
        let fixture = std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/z-ideal-runtime/tests/fixtures/sample_scene.gltf");
        let imported = GltfImporter::import(&fixture).expect("import sample glTF fixture");
        let uri = AssetUri::new("assets/sample_scene.gltf").expect("project asset URI");
        let mut world = World::new();
        instantiate_default_gltf_scene(&mut world, &imported, uri.clone())
            .expect("instantiate imported sample scene");
        world
            .register_component::<PerspectiveCamera>()
            .expect("register viewport camera component");
        let camera = world.spawn().expect("spawn viewport camera");
        world
            .insert(
                camera,
                PerspectiveCamera::new(1.0, 1.0, 0.1, 100.0).expect("valid projection"),
            )
            .expect("attach camera projection");
        world
            .insert(
                camera,
                Transform::new(Vec3::new(0.0, 0.0, 5.0), Quat::IDENTITY, Vec3::ONE)
                    .expect("valid camera transform"),
            )
            .expect("attach camera transform");
        let snapshot = extract_render_scene(&world, camera).expect("extract render snapshot");
        assert_eq!(snapshot.meshes.len(), 1);
        let imports = BTreeMap::from([(uri, imported)]);
        let mut gpu = EditorViewportGpu::new().expect("create editor Vulkan viewport owner");
        let pixels = gpu
            .render(&imports, 1, &snapshot, [48, 48])
            .expect("render editor viewport frame")
            .expect("first viewport frame is rendered immediately");
        assert_eq!([pixels.width, pixels.height], [48, 48]);
        let (rgba_pixels, remainder) = pixels.rgba8.as_chunks::<4>();
        assert!(remainder.is_empty());
        assert!(rgba_pixels.iter().any(|pixel| pixel[..3] != [6, 8, 10]));

        let mut resized_snapshot = snapshot;
        let mut resized_camera =
            PerspectiveCamera::new(1.0, 1.0, 0.1, 100.0).expect("valid resized projection");
        resized_camera
            .set_aspect_ratio(2.0)
            .expect("set viewport aspect ratio");
        resized_snapshot.projection = resized_camera
            .projection_matrix()
            .expect("build resized viewport projection");
        let resized = gpu
            .render(&imports, 1, &resized_snapshot, [64, 32])
            .expect("resize editor viewport target")
            .expect("resized viewport renders immediately");
        assert_eq!([resized.width, resized.height], [64, 32]);
    }

    #[test]
    fn graphical_diagnostics_receive_runtime_script_failures() {
        use std::{
            fs,
            sync::atomic::{AtomicU64, Ordering},
            time::Duration,
        };

        static NEXT_TEST_ID: AtomicU64 = AtomicU64::new(1);
        let mut app = EditorApp::new().expect("initialize editor app");
        let root = std::env::temp_dir().join(format!(
            "z-ideal-editor-gui-{}-{}",
            std::process::id(),
            NEXT_TEST_ID.fetch_add(1, Ordering::Relaxed)
        ));
        fs::create_dir_all(&root).expect("create temporary script directory");
        let source_path = root.join("diagnostic.lua");
        fs::write(
            &source_path,
            "return { start = function(self) error('diagnostic from graphical editor test') end }",
        )
        .expect("write trusted test script");

        app.start_play();
        app.script_source_path = source_path.display().to_string();
        app.attach_script_file();
        {
            let session = app.play_session.as_mut().expect("play session");
            session
                .advance(Duration::ZERO)
                .expect("advance script lifecycle");
            app.diagnostics = session.diagnostics().clone();
        }
        let diagnostic = app.diagnostics.latest().expect("visible script diagnostic");
        assert!(
            diagnostic
                .message
                .contains("diagnostic from graphical editor test")
        );
        app.stop_play();
        fs::remove_dir_all(root).expect("remove temporary script directory");
    }
}
