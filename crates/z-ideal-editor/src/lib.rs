//! Editor application and authoring workflows.
#![forbid(unsafe_code)]

use std::{
    collections::VecDeque,
    num::NonZeroUsize,
    path::{Path, PathBuf},
    sync::atomic::{AtomicU64, Ordering},
    time::{Duration, Instant},
};
use thiserror::Error;
mod history;
pub mod transform_gizmo;

pub use transform_gizmo::{
    TransformGizmoError, TransformGizmoSpace, entity_world_rotation, rotate_entity, scale_entity,
    translate_entity,
};

pub use history::{
    DEFAULT_SCENE_HISTORY_BYTES, DEFAULT_SCENE_HISTORY_ENTRIES, SceneHistory, SceneHistoryError,
    SceneSnapshot,
};

use z_ideal_assets::{ScriptBuildError, ScriptBuildManifest, ScriptBuildPipeline};
pub use z_ideal_runtime::{
    RuntimeFrameReport, RuntimeSimulation, RuntimeSimulationConfig, RuntimeSimulationError,
};
use z_ideal_runtime::{RuntimeScriptPackage, RuntimeScriptPackageError};
use z_ideal_scene::{SceneError, World, WorldError};
pub use z_ideal_scripting::{ScriptDiagnostic, ScriptId, ScriptPhase};

static NEXT_SCHEDULER_ID: AtomicU64 = AtomicU64::new(1);
pub const DEFAULT_SCRIPT_DIAGNOSTIC_CAPACITY: usize = 256;

#[derive(Debug, Clone)]
pub struct ScriptDiagnosticsPanel {
    entries: VecDeque<ScriptDiagnostic>,
    capacity: NonZeroUsize,
    evicted_count: u64,
}

impl Default for ScriptDiagnosticsPanel {
    fn default() -> Self {
        Self::new(NonZeroUsize::new(DEFAULT_SCRIPT_DIAGNOSTIC_CAPACITY).expect("non-zero constant"))
    }
}

impl ScriptDiagnosticsPanel {
    #[must_use]
    pub fn new(capacity: NonZeroUsize) -> Self {
        Self {
            entries: VecDeque::with_capacity(capacity.get()),
            capacity,
            evicted_count: 0,
        }
    }

    pub fn extend(&mut self, diagnostics: impl IntoIterator<Item = ScriptDiagnostic>) -> usize {
        let mut evicted = 0;
        for diagnostic in diagnostics {
            if self.entries.len() == self.capacity.get() {
                self.entries.pop_front();
                self.evicted_count = self.evicted_count.saturating_add(1);
                evicted += 1;
            }
            self.entries.push_back(diagnostic);
        }
        evicted
    }

    pub fn entries(&self) -> impl ExactSizeIterator<Item = &ScriptDiagnostic> {
        self.entries.iter()
    }
    #[must_use]
    pub fn latest(&self) -> Option<&ScriptDiagnostic> {
        self.entries.back()
    }
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
    #[must_use]
    pub const fn capacity(&self) -> usize {
        self.capacity.get()
    }
    #[must_use]
    pub const fn evicted_count(&self) -> u64 {
        self.evicted_count
    }
    pub fn clear(&mut self) {
        self.entries.clear();
        self.evicted_count = 0;
    }
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct ScriptFingerprintEntry {
    uri: String,
    content_hash: u64,
}

fn fingerprint(
    pipeline: &ScriptBuildPipeline,
    source: &Path,
) -> Result<Vec<ScriptFingerprintEntry>, ScriptBuildError> {
    Ok(pipeline
        .discover(source)?
        .into_iter()
        .map(|asset| ScriptFingerprintEntry {
            uri: asset.metadata().uri.as_str().to_owned(),
            content_hash: asset.metadata().content_hash,
        })
        .collect())
}

#[derive(Debug, Clone)]
pub struct ScriptPackageBuild {
    generation: u64,
    package: z_ideal_runtime::RuntimeScriptPackage,
}

impl ScriptPackageBuild {
    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }
    #[must_use]
    pub const fn package(&self) -> &RuntimeScriptPackage {
        &self.package
    }

    #[must_use]
    pub fn into_package(self) -> RuntimeScriptPackage {
        self.package
    }
}

#[derive(Debug, Error)]
pub enum ScriptPackageBuildError {
    #[error(transparent)]
    Build(#[from] ScriptBuildError),
    #[error(transparent)]
    Package(#[from] z_ideal_runtime::RuntimeScriptPackageError),
    #[error("script package generation counter is exhausted")]
    GenerationExhausted,
    #[error("could not remove stale script package at {path}: {source}")]
    Cleanup {
        path: PathBuf,
        #[source]
        source: std::io::Error,
    },
}

/// Debounced, polling-based script package rebuild scheduler.
///
/// Call poll from the editor main loop. Script content is imported and hashed
/// on each poll, detecting same-size edits without relying on timestamp
/// granularity. Successful builds use unique immutable directories and are
/// verified before publication. Cooking is synchronous on the calling thread;
/// a GUI frontend should invoke poll on a worker if builds may be large.
#[derive(Debug)]
pub struct ScriptPackageBuildScheduler {
    source_directory: PathBuf,
    output_directory: PathBuf,
    debounce: Duration,
    pipeline: ScriptBuildPipeline,
    scheduler_id: u64,
    generation: u64,
    observed: Option<Vec<ScriptFingerprintEntry>>,
    pending_since: Option<Instant>,
}

impl ScriptPackageBuildScheduler {
    #[must_use]
    pub fn new(source: impl Into<PathBuf>, output: impl Into<PathBuf>, debounce: Duration) -> Self {
        Self {
            source_directory: source.into(),
            output_directory: output.into(),
            debounce,
            pipeline: ScriptBuildPipeline::default(),
            scheduler_id: NEXT_SCHEDULER_ID.fetch_add(1, Ordering::Relaxed),
            generation: 0,
            observed: None,
            pending_since: None,
        }
    }

    pub fn poll(
        &mut self,
        now: Instant,
    ) -> Result<Option<ScriptPackageBuild>, ScriptPackageBuildError> {
        let current = fingerprint(&self.pipeline, &self.source_directory)?;
        if self.observed.as_ref() != Some(&current) {
            self.observed = Some(current.clone());
            self.pending_since = Some(now);
        }
        let Some(pending_since) = self.pending_since else {
            return Ok(None);
        };
        if now
            .checked_duration_since(pending_since)
            .unwrap_or(Duration::ZERO)
            < self.debounce
        {
            return Ok(None);
        }

        let generation = self
            .generation
            .checked_add(1)
            .ok_or(ScriptPackageBuildError::GenerationExhausted)?;
        let package_dir = self.output_directory.join(format!(
            "script-package-{}-{}-{}",
            std::process::id(),
            self.scheduler_id,
            generation
        ));
        let manifest = self.pipeline.cook(&self.source_directory, &package_dir)?;
        if manifest_fingerprint(&manifest) != current {
            remove_stale_package(&package_dir)?;
            self.observed = Some(fingerprint(&self.pipeline, &self.source_directory)?);
            self.pending_since = Some(now);
            return Ok(None);
        }

        let package = match z_ideal_runtime::RuntimeScriptPackage::open(&package_dir) {
            Ok(package) => package,
            Err(error) => {
                remove_stale_package(&package_dir)?;
                return Err(error.into());
            }
        };
        let after_build = match fingerprint(&self.pipeline, &self.source_directory) {
            Ok(fingerprint) => fingerprint,
            Err(error) => {
                drop(package);
                remove_stale_package(&package_dir)?;
                self.pending_since = Some(now);
                return Err(error.into());
            }
        };
        if after_build != current {
            drop(package);
            remove_stale_package(&package_dir)?;
            self.observed = Some(after_build);
            self.pending_since = Some(now);
            return Ok(None);
        }

        self.generation = generation;
        self.pending_since = None;
        Ok(Some(ScriptPackageBuild {
            generation,
            package,
        }))
    }

    #[must_use]
    pub const fn generation(&self) -> u64 {
        self.generation
    }
    #[must_use]
    pub const fn has_pending_build(&self) -> bool {
        self.pending_since.is_some()
    }
}

#[derive(Debug, Error)]
pub enum EditorPlaySessionError {
    #[error(transparent)]
    Build(#[from] ScriptPackageBuildError),
    #[error(transparent)]
    Runtime(#[from] RuntimeSimulationError),
    #[error(transparent)]
    Package(#[from] RuntimeScriptPackageError),
    #[error(transparent)]
    AudioPackage(#[from] z_ideal_runtime::RuntimeAudioPackageError),
    #[error(transparent)]
    SceneDocument(#[from] SceneError),
}

/// Editor-owned play-mode orchestration for simulation and cooked script rebuilds.
///
/// Rebuilds are mounted only after a complete package has been cooked and
/// verified. Replacing a package asks RuntimeSimulation to shut down and detach
/// its old package-managed scripts before the new package becomes active.
pub struct EditorPlaySession {
    simulation: RuntimeSimulation,
    scheduler: ScriptPackageBuildScheduler,
    diagnostics: ScriptDiagnosticsPanel,
    mounted_generation: Option<u64>,
    pending_package: Option<(PathBuf, u64)>,
}

impl EditorPlaySession {
    /// Creates play mode from a serialized snapshot of the authoring world.
    ///
    /// The authoring world is never mutated by the play session. The runtime
    /// receives an independent World identity and entity handles. Projects with
    /// custom serializable components should use `new_from_world_with_components`
    /// to register those component types in the runtime registry before loading.
    pub fn new_from_world(
        authoring_world: &World,
        simulation_config: RuntimeSimulationConfig,
        source_directory: impl Into<PathBuf>,
        output_directory: impl Into<PathBuf>,
        debounce: Duration,
    ) -> Result<Self, EditorPlaySessionError> {
        Self::new_from_world_with_components(
            authoring_world,
            simulation_config,
            source_directory,
            output_directory,
            debounce,
            |_| Ok(()),
        )
    }

    /// Creates play mode from the authoring world after registering project components.
    ///
    /// The registration callback runs against the fresh runtime World, which already
    /// contains built-in runtime components. It must register every additional component
    /// type serialized by the authoring world. Scene loading is transactional; an
    /// unknown component or invalid document returns an error without changing the
    /// authoring world.
    pub fn new_from_world_with_components(
        authoring_world: &World,
        simulation_config: RuntimeSimulationConfig,
        source_directory: impl Into<PathBuf>,
        output_directory: impl Into<PathBuf>,
        debounce: Duration,
        register_components: impl FnOnce(&mut World) -> Result<(), WorldError>,
    ) -> Result<Self, EditorPlaySessionError> {
        let scene = authoring_world.to_scene_document()?;
        let mut session = Self::new(
            simulation_config,
            source_directory,
            output_directory,
            debounce,
        )?;
        register_components(session.simulation.world_mut())
            .map_err(RuntimeSimulationError::Scene)?;
        session.simulation.world_mut().load_scene_document(&scene)?;
        Ok(session)
    }

    pub fn new(
        simulation_config: RuntimeSimulationConfig,
        source_directory: impl Into<PathBuf>,
        output_directory: impl Into<PathBuf>,
        debounce: Duration,
    ) -> Result<Self, RuntimeSimulationError> {
        Ok(Self {
            simulation: RuntimeSimulation::new(simulation_config)?,
            scheduler: ScriptPackageBuildScheduler::new(
                source_directory,
                output_directory,
                debounce,
            ),
            diagnostics: ScriptDiagnosticsPanel::default(),
            mounted_generation: None,
            pending_package: None,
        })
    }

    /// Polls for script changes and mounts a newly cooked package generation.
    ///
    /// This method performs discovery, cooking and package verification
    /// synchronously. A GUI should invoke it on a worker and marshal the
    /// completed package back to the play-mode owner thread.
    pub fn poll_script_changes(
        &mut self,
        now: Instant,
    ) -> Result<Option<u64>, EditorPlaySessionError> {
        if let Some(generation) = self.retry_pending_package()? {
            return Ok(Some(generation));
        }

        let Some(build) = self.scheduler.poll(now)? else {
            return Ok(None);
        };
        let generation = build.generation();
        let directory = build.package().directory().to_path_buf();
        let diagnostics = match self
            .simulation
            .mount_script_package_with_state(build.into_package())
        {
            Ok(diagnostics) => diagnostics,
            Err(error) => {
                self.pending_package = Some((directory, generation));
                return Err(error.into());
            }
        };
        self.diagnostics.extend(diagnostics);
        self.mounted_generation = Some(generation);
        Ok(Some(generation))
    }

    /// Opens and mounts a verified cooked script package from disk.
    ///
    /// Package validation completes before the runtime replaces any mounted
    /// package. Diagnostics produced while starting replacement scripts are
    /// appended to this session's bounded history.
    pub fn mount_script_package_from_path(
        &mut self,
        directory: impl AsRef<Path>,
    ) -> Result<(), EditorPlaySessionError> {
        let package = RuntimeScriptPackage::open(directory)?;
        let diagnostics = self.simulation.mount_script_package_with_state(package)?;
        self.diagnostics.extend(diagnostics);
        Ok(())
    }

    /// Mounts a worker-published package generation on the simulation owner thread.
    ///
    /// The directory and generation are retained for retry if validation or state
    /// migration fails. The previous package remains authoritative until mounting
    /// succeeds.
    pub fn mount_script_package_generation_from_path(
        &mut self,
        directory: impl AsRef<Path>,
        generation: u64,
    ) -> Result<(), EditorPlaySessionError> {
        let directory = directory.as_ref().to_path_buf();
        self.pending_package = Some((directory.clone(), generation));
        let package = RuntimeScriptPackage::open(&directory)?;
        let diagnostics = self.simulation.mount_script_package_with_state(package)?;
        self.diagnostics.extend(diagnostics);
        self.pending_package = None;
        self.mounted_generation = Some(generation);
        Ok(())
    }

    /// Retries a package generation whose earlier mount failed.
    pub fn retry_pending_package(&mut self) -> Result<Option<u64>, EditorPlaySessionError> {
        let Some((directory, generation)) = self.pending_package.clone() else {
            return Ok(None);
        };
        let package = RuntimeScriptPackage::open(&directory)?;
        let diagnostics = self.simulation.mount_script_package_with_state(package)?;
        self.diagnostics.extend(diagnostics);
        self.pending_package = None;
        self.mounted_generation = Some(generation);
        Ok(Some(generation))
    }

    /// Mounts a verified cooked audio package using an explicitly initialized device.
    ///
    /// Every clip is decoded before the active runtime audio system is replaced.
    /// A failed package verification or decode leaves the previous audio system
    /// installed. Device creation remains the caller's responsibility.
    pub fn mount_audio_package(
        &mut self,
        package: &z_ideal_runtime::RuntimeAudioPackage,
        engine: z_ideal_audio::AudioEngine,
    ) -> Result<usize, EditorPlaySessionError> {
        Ok(self.simulation.mount_audio_package(package, engine)?)
    }

    /// Advances the runtime and appends script diagnostics to bounded history.
    pub fn advance(
        &mut self,
        elapsed: Duration,
    ) -> Result<RuntimeFrameReport, RuntimeSimulationError> {
        let report = self.simulation.advance(elapsed)?;
        self.diagnostics
            .extend(report.script_diagnostics.iter().cloned());
        Ok(report)
    }

    /// Dispatches an application event to scripts and records diagnostics.
    pub fn dispatch_event(
        &mut self,
        name: &str,
        payload: &serde_json::Value,
    ) -> Vec<ScriptDiagnostic> {
        let diagnostics = self.simulation.dispatch_event(name, payload);
        self.diagnostics.extend(diagnostics.iter().cloned());
        diagnostics
    }

    /// Shuts down script attachments and records any shutdown diagnostics.
    pub fn shutdown(&mut self) -> Vec<ScriptDiagnostic> {
        let diagnostics = self.simulation.shutdown();
        self.diagnostics.extend(diagnostics.iter().cloned());
        diagnostics
    }

    #[must_use]
    pub const fn simulation(&self) -> &RuntimeSimulation {
        &self.simulation
    }

    pub fn simulation_mut(&mut self) -> &mut RuntimeSimulation {
        &mut self.simulation
    }

    /// Clears retained diagnostics and resets the history eviction counter.
    pub fn clear_diagnostics(&mut self) {
        self.diagnostics.clear();
    }

    #[must_use]
    pub const fn diagnostics(&self) -> &ScriptDiagnosticsPanel {
        &self.diagnostics
    }

    #[must_use]
    pub const fn mounted_generation(&self) -> Option<u64> {
        self.mounted_generation
    }
}

fn manifest_fingerprint(manifest: &ScriptBuildManifest) -> Vec<ScriptFingerprintEntry> {
    manifest
        .scripts
        .iter()
        .map(|entry| ScriptFingerprintEntry {
            uri: entry.metadata.uri.as_str().to_owned(),
            content_hash: entry.metadata.content_hash,
        })
        .collect()
}

fn remove_stale_package(path: &Path) -> Result<(), ScriptPackageBuildError> {
    std::fs::remove_dir_all(path).map_err(|source| ScriptPackageBuildError::Cleanup {
        path: path.to_path_buf(),
        source,
    })
}

pub const CRATE_NAME: &str = "z-ideal-editor";

#[cfg(test)]
mod tests {
    use super::*;
    use std::{
        fs,
        num::NonZeroUsize,
        sync::atomic::{AtomicU64, Ordering},
    };
    use z_ideal_assets::AssetUri;
    use z_ideal_runtime::{ScriptReference, ScriptSet};
    use z_ideal_scene::{Component, World};
    use z_ideal_scripting::{ScriptConfig, ScriptHost, ScriptInstance};

    static TEST_SEQUENCE: AtomicU64 = AtomicU64::new(0);
    struct TestTree(PathBuf);
    impl TestTree {
        fn new() -> Self {
            let n = TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir()
                .join(format!("z-ideal-editor-tests-{}-{n}", std::process::id()));
            fs::create_dir_all(&path).expect("create test tree");
            Self(path)
        }
    }
    impl Drop for TestTree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn diagnostic(id: u64) -> ScriptDiagnostic {
        let mut world = World::new();
        let entity = world.spawn().expect("spawn entity");
        let mut host = ScriptHost::new();
        let source =
            format!("return {{ update = function() error('expected diagnostic {id}') end }}");
        let script = ScriptInstance::load(
            format!("diagnostic-{id}.lua"),
            &source,
            ScriptConfig::default(),
        )
        .expect("load script");
        host.attach(&world, entity, script).expect("attach script");
        assert!(host.start_all(&mut world).is_empty());
        let mut diagnostics = host.update_all(&mut world, 0.016);
        assert_eq!(diagnostics.len(), 1);
        diagnostics.remove(0)
    }

    fn pcm16_wav(samples: &[i16]) -> Vec<u8> {
        let data_bytes = std::mem::size_of_val(samples) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&48_000_u32.to_le_bytes());
        wav.extend_from_slice(&96_000_u32.to_le_bytes());
        wav.extend_from_slice(&2_u16.to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for sample in samples {
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        wav
    }

    #[test]
    fn play_session_mounts_cooked_audio_package_for_scene_emitters() {
        let tree = TestTree::new();
        let scripts = tree.0.join("scripts");
        let audio_source = tree.0.join("audio-source");
        let cooked = tree.0.join("audio-cooked");
        fs::create_dir_all(&scripts).expect("scripts directory");
        fs::create_dir_all(audio_source.join("audio")).expect("audio directory");
        fs::write(
            audio_source.join("audio/ambience.wav"),
            pcm16_wav(&[800; 64]),
        )
        .expect("write audio source");
        z_ideal_assets::AudioBuildPipeline
            .cook(&audio_source, &cooked)
            .expect("cook audio package");
        let package = z_ideal_runtime::RuntimeAudioPackage::open_cooked(&cooked)
            .expect("verify cooked package");
        let mut session = EditorPlaySession::new(
            RuntimeSimulationConfig::default(),
            &scripts,
            tree.0.join("script-output"),
            Duration::ZERO,
        )
        .expect("play session");
        let listener = session
            .simulation_mut()
            .world_mut()
            .spawn()
            .expect("spawn listener");
        session
            .simulation_mut()
            .world_mut()
            .insert(listener, z_ideal_scene::AudioListener::default())
            .expect("insert listener");
        let listener = session
            .simulation_mut()
            .world_mut()
            .spawn()
            .expect("spawn listener");
        session
            .simulation_mut()
            .world_mut()
            .insert(listener, z_ideal_scene::AudioListener::default())
            .expect("insert listener");
        let entity = session
            .simulation_mut()
            .world_mut()
            .spawn()
            .expect("spawn emitter");
        session
            .simulation_mut()
            .world_mut()
            .insert(
                entity,
                z_ideal_scene::AudioEmitter::new("audio/ambience.wav").expect("emitter"),
            )
            .expect("insert emitter");
        assert_eq!(
            session
                .mount_audio_package(
                    &package,
                    z_ideal_audio::AudioEngine::open_null().expect("null engine"),
                )
                .expect("mount package"),
            1
        );
        session.advance(Duration::ZERO).expect("advance");
        assert_eq!(session.simulation().audio_active_voice_count(), 1);
        let _ = session.shutdown();
    }

    #[test]
    fn crate_name_is_not_empty() {
        assert!(!CRATE_NAME.is_empty());
    }

    #[test]
    fn retains_diagnostics_in_runtime_order() {
        let mut panel = ScriptDiagnosticsPanel::default();
        assert_eq!(panel.extend([diagnostic(1), diagnostic(2)]), 0);
        let messages: Vec<_> = panel
            .entries()
            .map(|entry| entry.message.as_str())
            .collect();
        assert!(messages[0].contains("expected diagnostic 1"));
        assert!(messages[1].contains("expected diagnostic 2"));
        assert!(panel.latest().is_some());
    }

    #[test]
    fn evicts_oldest_entries_and_reports_eviction_count() {
        let mut panel = ScriptDiagnosticsPanel::new(NonZeroUsize::new(2).expect("non-zero"));
        assert_eq!(
            panel.extend([diagnostic(1), diagnostic(2), diagnostic(3)]),
            1
        );
        assert_eq!(panel.len(), 2);
        assert_eq!(panel.evicted_count(), 1);
        assert_eq!(panel.extend([diagnostic(4), diagnostic(5)]), 2);
        assert_eq!(panel.evicted_count(), 3);
    }

    #[test]
    fn clear_resets_entries_and_eviction_count() {
        let mut panel = ScriptDiagnosticsPanel::new(NonZeroUsize::new(1).expect("non-zero"));
        panel.extend([diagnostic(1), diagnostic(2)]);
        panel.clear();
        assert!(panel.is_empty());
        assert_eq!(panel.evicted_count(), 0);
        assert!(panel.latest().is_none());
    }

    #[test]
    fn capacity_is_nonzero_by_construction() {
        let panel = ScriptDiagnosticsPanel::new(NonZeroUsize::new(7).expect("non-zero"));
        assert_eq!(panel.capacity(), 7);
    }

    #[test]
    fn scheduler_debounces_and_publishes_verified_package() {
        let tree = TestTree::new();
        let source = tree.0.join("scripts");
        fs::create_dir_all(&source).expect("create scripts");
        fs::write(source.join("player.lua"), "return {}").expect("write script");
        let mut scheduler = ScriptPackageBuildScheduler::new(
            &source,
            tree.0.join("out"),
            Duration::from_millis(20),
        );
        let start = Instant::now();
        assert!(scheduler.poll(start).expect("scan").is_none());
        assert!(scheduler.has_pending_build());
        assert!(
            scheduler
                .poll(start + Duration::from_millis(19))
                .expect("debounce")
                .is_none()
        );
        let build = scheduler
            .poll(start + Duration::from_millis(20))
            .expect("build")
            .expect("published");
        assert_eq!(build.generation(), 1);
        assert_eq!(build.package().len(), 1);
        assert!(
            build
                .package()
                .script_uris()
                .any(|uri| uri.as_str() == "player.lua")
        );
        assert!(!scheduler.has_pending_build());
        assert!(
            scheduler
                .poll(start + Duration::from_millis(21))
                .expect("unchanged")
                .is_none()
        );
    }

    #[test]
    fn scheduler_detects_same_length_edits_and_keeps_prior_package() {
        let tree = TestTree::new();
        let source = tree.0.join("scripts");
        fs::create_dir_all(&source).expect("create scripts");
        fs::write(source.join("player.lua"), "return {a=1}").expect("write script");
        let mut scheduler =
            ScriptPackageBuildScheduler::new(&source, tree.0.join("out"), Duration::ZERO);
        let start = Instant::now();
        let first = scheduler
            .poll(start)
            .expect("first build")
            .expect("package");
        fs::write(source.join("player.lua"), "return {b=2}").expect("same-size rewrite");
        let second = scheduler
            .poll(start + Duration::from_millis(1))
            .expect("second build")
            .expect("package");
        assert_eq!(first.generation(), 1);
        assert_eq!(second.generation(), 2);
        assert_ne!(first.package().directory(), second.package().directory());
        assert_eq!(scheduler.generation(), 2);
    }

    #[test]
    fn play_session_uses_an_isolated_scene_snapshot_and_leaves_authoring_world_unchanged() {
        let tree = TestTree::new();
        let source = tree.0.join("scripts");
        fs::create_dir_all(&source).expect("create scripts");
        let mut authoring = World::new();
        authoring
            .register_component::<z_ideal_math::Transform>()
            .expect("register Transform");
        let entity = authoring.spawn().expect("spawn authoring entity");
        authoring
            .insert(
                entity,
                z_ideal_math::Transform::new(
                    z_ideal_math::Vec3::new(1.0, 2.0, 3.0),
                    z_ideal_math::Quat::IDENTITY,
                    z_ideal_math::Vec3::ONE,
                )
                .expect("valid transform"),
            )
            .expect("insert authoring transform");
        let authoring_before = authoring
            .to_scene_json()
            .expect("serialize authoring scene");
        let authoring_identity = authoring.identity();

        let mut session = EditorPlaySession::new_from_world(
            &authoring,
            RuntimeSimulationConfig::default(),
            &source,
            tree.0.join("packages"),
            Duration::ZERO,
        )
        .expect("create isolated play session");
        let play_world = session.simulation().world();
        assert_ne!(play_world.identity(), authoring_identity);
        let play_entity = play_world.entities()[0];
        assert_eq!(
            play_world
                .get::<z_ideal_math::Transform>(play_entity)
                .expect("copied transform")
                .translation(),
            z_ideal_math::Vec3::new(1.0, 2.0, 3.0)
        );

        let replacement = z_ideal_math::Transform::new(
            z_ideal_math::Vec3::new(9.0, 8.0, 7.0),
            z_ideal_math::Quat::IDENTITY,
            z_ideal_math::Vec3::ONE,
        )
        .expect("valid replacement");
        *session
            .simulation_mut()
            .world_mut()
            .get_mut::<z_ideal_math::Transform>(play_entity)
            .expect("play transform") = replacement;
        session
            .simulation_mut()
            .world_mut()
            .spawn()
            .expect("play-only entity");
        assert!(session.shutdown().is_empty());
        assert_eq!(
            authoring
                .to_scene_json()
                .expect("authoring remains serializable"),
            authoring_before
        );
        assert_eq!(authoring.entities(), vec![entity]);
        assert_eq!(
            authoring
                .get::<z_ideal_math::Transform>(entity)
                .expect("authoring transform")
                .translation(),
            z_ideal_math::Vec3::new(1.0, 2.0, 3.0)
        );
    }

    #[test]
    fn play_session_scene_snapshot_requires_custom_component_registration() {
        #[derive(Debug, Clone, PartialEq, serde::Serialize, serde::Deserialize)]
        struct CustomValue(u32);
        impl z_ideal_scene::Component for CustomValue {
            const ID: &'static str = "test.editor_custom_value";
        }

        let tree = TestTree::new();
        let source = tree.0.join("scripts");
        fs::create_dir_all(&source).expect("create scripts");
        let mut authoring = World::new();
        authoring
            .register_component::<CustomValue>()
            .expect("register custom component");
        let entity = authoring.spawn().expect("spawn");
        authoring
            .insert(entity, CustomValue(7))
            .expect("insert custom value");
        assert!(matches!(
            EditorPlaySession::new_from_world(
                &authoring,
                RuntimeSimulationConfig::default(),
                &source,
                tree.0.join("packages"),
                Duration::ZERO,
            ),
            Err(EditorPlaySessionError::SceneDocument(SceneError::UnknownComponent(id)))
                if id == CustomValue::ID
        ));

        let session = EditorPlaySession::new_from_world_with_components(
            &authoring,
            RuntimeSimulationConfig::default(),
            &source,
            tree.0.join("packages-with-custom"),
            Duration::ZERO,
            |runtime_world| runtime_world.register_component::<CustomValue>(),
        )
        .expect("register custom component before loading snapshot");
        let play_entity = session.simulation().world().entities()[0];
        assert_eq!(
            session.simulation().world().get::<CustomValue>(play_entity),
            Some(&CustomValue(7))
        );
    }

    #[test]
    fn play_session_mounts_verified_generations_advances_scripts_and_keeps_diagnostics() {
        let tree = TestTree::new();
        let source = tree.0.join("scripts");
        fs::create_dir_all(&source).expect("create scripts");
        fs::write(
            source.join("player.lua"),
            "return { update = function() error('play mode diagnostic') end }",
        )
        .expect("write first script");

        let mut session = EditorPlaySession::new(
            z_ideal_runtime::RuntimeSimulationConfig::default(),
            &source,
            tree.0.join("packages"),
            Duration::ZERO,
        )
        .expect("create play session");
        let entity = session
            .simulation_mut()
            .world_mut()
            .spawn()
            .expect("spawn scripted entity");
        session
            .simulation_mut()
            .world_mut()
            .insert(
                entity,
                ScriptSet::new(vec![ScriptReference::new(
                    AssetUri::new("player.lua").expect("valid URI"),
                )])
                .expect("valid script set"),
            )
            .expect("insert script set");

        let now = Instant::now();
        assert_eq!(
            session.poll_script_changes(now).expect("initial package"),
            Some(1)
        );
        assert_eq!(session.mounted_generation(), Some(1));
        let report = session.advance(Duration::ZERO).expect("advance play mode");
        assert_eq!(report.script_diagnostics.len(), 1);
        assert!(
            session
                .diagnostics()
                .latest()
                .expect("diagnostic history")
                .message
                .contains("play mode diagnostic")
        );

        fs::write(source.join("player.lua"), "return {}").expect("write replacement");
        assert_eq!(
            session
                .poll_script_changes(now + Duration::from_millis(1))
                .expect("replacement package"),
            Some(2)
        );
        assert_eq!(session.mounted_generation(), Some(2));
        assert_eq!(session.diagnostics().len(), 1);
        session.clear_diagnostics();
        assert!(session.diagnostics().is_empty());
        assert_eq!(session.diagnostics().evicted_count(), 0);
        assert!(session.shutdown().is_empty());
    }

    #[test]
    fn worker_published_package_generation_mounts_and_is_recorded() {
        let tree = TestTree::new();
        let source = tree.0.join("scripts");
        let output = tree.0.join("packages");
        fs::create_dir_all(&source).expect("create scripts");
        fs::write(source.join("player.lua"), "return {}").expect("write script");
        let package_directory = output.join("published-generation");
        ScriptBuildPipeline::default()
            .cook(&source, &package_directory)
            .expect("cook package");

        let mut session = EditorPlaySession::new(
            RuntimeSimulationConfig::default(),
            &source,
            &output,
            Duration::ZERO,
        )
        .expect("create play session");
        session
            .mount_script_package_generation_from_path(&package_directory, 17)
            .expect("mount worker-published package");
        assert_eq!(session.mounted_generation(), Some(17));
        assert_eq!(
            session.retry_pending_package().expect("no pending retry"),
            None
        );
        assert!(session.shutdown().is_empty());
    }

    #[test]
    fn invalid_source_does_not_replace_last_good_package() {
        let tree = TestTree::new();
        let source = tree.0.join("scripts");
        fs::create_dir_all(&source).expect("create scripts");
        fs::write(source.join("player.lua"), "return {}").expect("valid source");
        let mut scheduler =
            ScriptPackageBuildScheduler::new(&source, tree.0.join("out"), Duration::ZERO);
        let start = Instant::now();
        let first = scheduler
            .poll(start)
            .expect("first build")
            .expect("package");
        fs::write(source.join("player.lua"), "").expect("empty invalid source");
        assert!(scheduler.poll(start + Duration::from_millis(1)).is_err());
        assert_eq!(scheduler.generation(), first.generation());
        assert!(
            first
                .package()
                .load_asset(&z_ideal_assets::AssetUri::new("player.lua").expect("URI"))
                .is_ok()
        );
    }
}
