//! Native graphical editor shell for play-mode control and script diagnostics.

use std::{
    collections::BTreeMap,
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
use z_ideal_assets::{AssetUri, GltfImport, GltfImporter};
use z_ideal_editor::{
    EditorPlaySession, RuntimeSimulationConfig, SceneHistory, SceneSnapshot, ScriptDiagnosticsPanel,
};
use z_ideal_math::{PerspectiveCamera, Quat, Transform, Vec3};
use z_ideal_runtime::{
    GltfMeshInstance, GltfNodeName, MAX_SCRIPT_REFERENCES_PER_ENTITY, RenderSceneSnapshot,
    ScriptReference, ScriptSet, extract_render_scene, instantiate_default_gltf_scene,
};
use z_ideal_scene::{Collider, ColliderShape, Entity, RigidBody, RigidBodyType, World};
use z_ideal_scripting::{MAX_SCRIPT_SOURCE_BYTES, ScriptConfig, ScriptInstance};

const MAX_SCENE_DOCUMENT_BYTES: usize = 16 * 1024 * 1024;
const MAX_ASSET_BROWSER_ENTRIES: usize = 4_096;
const MAX_ASSET_BROWSER_DEPTH: usize = 32;
static NEXT_SCENE_TEMP_ID: AtomicU64 = AtomicU64::new(1);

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

struct EditorApp {
    project_root: PathBuf,
    authoring_world: World,
    scene_history: SceneHistory,
    play_session: Option<EditorPlaySession>,
    script_build_worker: Option<ScriptBuildWorker>,
    script_build_retry_at: Option<Instant>,
    script_build_start_retry_at: Option<Instant>,
    diagnostics: ScriptDiagnosticsPanel,
    script_package_path: String,
    script_source_path: String,
    script_reference_input: String,
    scene_path: String,
    current_scene_path: Option<PathBuf>,
    selected_entity: Option<Entity>,
    viewport_camera: Option<Entity>,
    asset_entries: Vec<PathBuf>,
    imported_assets: BTreeMap<AssetUri, GltfImport>,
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
        Ok(Self {
            project_root,
            authoring_world,
            scene_history: SceneHistory::default(),
            play_session: None,
            script_build_worker: None,
            script_build_retry_at: None,
            script_build_start_retry_at: None,
            diagnostics: ScriptDiagnosticsPanel::default(),
            script_package_path: String::new(),
            script_source_path: String::new(),
            script_reference_input: String::new(),
            scene_path: String::new(),
            current_scene_path: None,
            selected_entity: None,
            viewport_camera: None,
            asset_entries,
            imported_assets: BTreeMap::new(),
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

    fn undo_authoring_change(&mut self) {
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
                let count = entries.len();
                self.asset_entries = entries;
                self.status = Some(format!(
                    "Asset browser refreshed: {count} supported file(s)."
                ));
            }
            Err(error) => self.status = Some(format!("Could not scan project assets: {error}")),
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
        extract_render_scene(self.active_viewport_world(), camera)
            .map_err(|error| format!("Could not extract viewport scene: {error}"))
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
                    ui.set_min_height(220.0);
                    ui.centered_and_justified(|ui| {
                        ui.vertical_centered(|ui| {
                            ui.strong("Vulkan image presentation is not connected yet");
                            ui.label("The selected camera and ECS mesh instances are now extracted through the runtime scene contract.");
                            ui.label("A persistent offscreen Vulkan target and a safe texture-transfer bridge to egui are still required.");
                        });
                    });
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
        ui.separator();
        egui::ScrollArea::vertical().show(ui, |ui| {
            if self.asset_entries.is_empty() {
                ui.weak(
                    "No supported assets found. Add .gltf, .glb, or .zscene files under assets/.",
                );
            }
            let entries = self.asset_entries.clone();
            for path in entries {
                let relative = path.strip_prefix(&self.project_root).unwrap_or(&path);
                ui.horizontal(|ui| {
                    ui.label(if is_gltf_path(&path) { "◇" } else { "▤" });
                    ui.label(relative.to_string_lossy());
                    if is_gltf_path(&path)
                        && ui
                            .add_enabled(self.play_session.is_none(), egui::Button::new("Import"))
                            .clicked()
                    {
                        self.import_gltf_file(&path);
                    }
                });
            }
        });
        ui.separator();
        ui.label(format!(
            "{} imported glTF asset(s) cached",
            self.imported_assets.len()
        ));
    }

    fn start_play(&mut self) {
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
            }
            Err(error) => self.status = Some(format!("Could not start play mode: {error}")),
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
            let mut scale = transform.scale().to_array();
            let mut translation_changed = false;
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
                ui.label("Scale");
                for (axis, value) in ["X", "Y", "Z"].into_iter().zip(scale.iter_mut()) {
                    ui.horizontal(|ui| {
                        ui.label(axis);
                        scale_changed |= ui.add(egui::DragValue::new(value).speed(0.1)).changed();
                    });
                }
            });
            if translation_changed || scale_changed {
                let updated = Transform::new(
                    if translation_changed {
                        Vec3::from_array(translation)
                    } else {
                        transform.translation()
                    },
                    transform.rotation(),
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

    fn draw_gltf_inspector(&mut self, ui: &mut egui::Ui, entity: Entity) {
        let mesh = self
            .authoring_world
            .get::<GltfMeshInstance>(entity)
            .cloned();
        let existing_name = self.authoring_world.get::<GltfNodeName>(entity).cloned();
        if mesh.is_none() && existing_name.is_none() {
            return;
        }

        ui.collapsing("glTF Node", |ui| {
            if let Some(mesh) = &mesh {
                ui.label(format!("Source: {}", mesh.source_uri));
                ui.label(format!("Mesh index: {}", mesh.mesh_index));
                ui.label(format!("Source node: {}", mesh.source_node_index));
            }
            let mut name = existing_name
                .as_ref()
                .map_or_else(String::new, |component| component.value.clone());
            ui.horizontal(|ui| {
                ui.label("Node name");
                ui.add(egui::TextEdit::singleline(&mut name).desired_width(180.0));
            });
            ui.horizontal(|ui| {
                if ui.button("Apply name").clicked() {
                    let next = (!name.trim().is_empty()).then(|| GltfNodeName {
                        value: name.clone(),
                    });
                    self.status = Some(match self.update_gltf_node_name(entity, next) {
                        Ok(()) => "glTF node name updated.".to_owned(),
                        Err(error) => error,
                    });
                }
                if existing_name.is_some() && ui.button("Remove name").clicked() {
                    self.status = Some(match self.update_gltf_node_name(entity, None) {
                        Ok(()) => "glTF node name removed.".to_owned(),
                        Err(error) => error,
                    });
                }
            });
        });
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
    Ok(())
}

fn is_gltf_path(path: &Path) -> bool {
    path.extension()
        .and_then(|extension| extension.to_str())
        .is_some_and(|extension| {
            extension.eq_ignore_ascii_case("gltf") || extension.eq_ignore_ascii_case("glb")
        })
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
    fn update(&mut self, context: &egui::Context, _frame: &mut eframe::Frame) {
        let now = Instant::now();
        let elapsed = now
            .checked_duration_since(self.last_frame)
            .unwrap_or(Duration::ZERO);
        self.last_frame = now;

        self.poll_script_build_worker();
        if let Some(session) = self.play_session.as_mut() {
            match session.advance(elapsed) {
                Ok(_) => self.diagnostics = session.diagnostics().clone(),
                Err(error) => self.status = Some(format!("Runtime frame failed: {error}")),
            }
        }

        egui::TopBottomPanel::top("toolbar").show(context, |ui| self.draw_toolbar(ui));
        egui::SidePanel::left("scene_hierarchy")
            .resizable(true)
            .default_width(230.0)
            .show(context, |ui| self.draw_hierarchy(ui));
        egui::TopBottomPanel::bottom("diagnostics")
            .resizable(true)
            .default_height(250.0)
            .show(context, |ui| self.draw_diagnostics(ui));

        egui::SidePanel::right("asset_browser")
            .resizable(true)
            .default_width(320.0)
            .show(context, |ui| self.draw_asset_browser(ui));

        egui::CentralPanel::default().show(context, |ui| {
            self.draw_scene_controls(ui);
            self.draw_scene_inspector(ui);
            ui.separator();
            self.draw_viewport_panel(ui);
            ui.separator();
            ui.label(if self.play_session.is_some() {
                "The simulation is running against an isolated scene snapshot."
            } else {
                "Edit mode. Press Play to create an isolated runtime scene."
            });
            ui.add_space(12.0);
            ui.label("Cooked Lua script package");
            ui.horizontal(|ui| {
                ui.add_enabled(
                    self.play_session.is_some(),
                    egui::TextEdit::singleline(&mut self.script_package_path)
                        .hint_text("build/script-package-generation"),
                );
                if ui.add_enabled(self.play_session.is_some(), egui::Button::new("Mount package")).clicked() {
                    self.mount_package();
                }
            });
            ui.weak("Package mounting verifies the manifest and script sources before replacing the active package.");
            ui.add_space(8.0);
            ui.label("Trusted Lua source file (direct attachment)");
            ui.horizontal(|ui| {
                ui.add_enabled(
                    self.play_session.is_some(),
                    egui::TextEdit::singleline(&mut self.script_source_path)
                        .hint_text("player.lua"),
                );
                if ui.add_enabled(self.play_session.is_some(), egui::Button::new("Attach script")).clicked() {
                    self.attach_script_file();
                }
            });
            ui.weak("Only attach developer-controlled trusted scripts. They execute in-process; do not load downloaded or untrusted scripts.");
            if let Some(status) = &self.status {
                ui.add_space(12.0);
                ui.label(status);
            }
        });

        context.request_repaint_after(Duration::from_millis(16));
    }
}

#[cfg(test)]
mod tests {
    use super::{
        Collider, ColliderShape, EditorApp, GltfMeshInstance, GltfNodeName, RigidBody,
        ScriptBuildEvent, ScriptBuildWorker, ScriptReference, ScriptSet, Transform, Vec3,
        move_script_reference,
    };
    use std::{path::PathBuf, thread, time::Instant};
    use z_ideal_math::PerspectiveCamera;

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
        assert_eq!(app.current_scene_path.as_deref(), Some(saved.as_path()));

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
    fn scene_loading_replaces_authoring_world_only_after_valid_document_load() {
        use std::fs;
        let mut app = EditorApp::new().expect("initialize editor app");
        let root =
            std::env::temp_dir().join(format!("z-ideal-editor-scene-{}", std::process::id()));
        fs::create_dir_all(&root).expect("create scene directory");
        let scene_path = root.join("valid.zscene");
        fs::write(&scene_path, r#"{"schema_version":1,"next_scene_entity_id":2,"entities":[{"id":1,"parent":null,"components":{}}]}"#).expect("write scene");
        app.project_root = root.clone();
        app.scene_path = "valid.zscene".to_owned();
        app.load_scene_file();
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
    fn asset_browser_scans_supported_assets_without_following_symlinks() {
        use std::fs;
        let root =
            std::env::temp_dir().join(format!("z-ideal-editor-assets-{}", std::process::id()));
        let assets = root.join("assets/models");
        fs::create_dir_all(&assets).expect("create asset directory");
        fs::write(assets.join("mesh.glb"), b"glb").expect("write model");
        fs::write(assets.join("notes.txt"), b"notes").expect("write unsupported file");
        let entries = super::scan_project_assets(&root).expect("scan project assets");
        assert_eq!(entries, vec![assets.join("mesh.glb")]);
        fs::remove_dir_all(root).expect("remove asset directory");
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
