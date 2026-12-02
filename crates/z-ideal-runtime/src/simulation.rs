//! Fixed-step orchestration for scene scripts and physics.
use std::{
    collections::{HashMap, HashSet},
    time::Duration,
};

use super::ScriptSet;
use serde_json::{Value as JsonValue, json};
use thiserror::Error;
use z_ideal_assets::AssetUri;
use z_ideal_math::{PerspectiveCamera, Transform};
use z_ideal_physics::{
    FixedStepAccumulator, FixedStepConfig, FixedStepError, PhysicsScene, PhysicsSceneError,
    PhysicsSceneEvent, PhysicsWorldConfig,
};
use z_ideal_scene::{AudioEmitter, AudioListener, Collider, Entity, RigidBody, World, WorldError};
use z_ideal_scripting::{
    ScriptConfig, ScriptDiagnostic, ScriptError, ScriptHost, ScriptHostError, ScriptId,
    ScriptInstance, ScriptRegistryError,
};

#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct RuntimeSimulationConfig {
    /// Box3D world configuration.
    pub physics: PhysicsWorldConfig,
    /// Engine fixed-step accumulation and catch-up policy.
    pub fixed_step: FixedStepConfig,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RuntimePhysicsOperation {
    /// Synchronize scene components before a fixed step.
    SynchronizeBeforeStep,
    /// Advance the physics backend by one fixed step.
    Step,
    /// Write simulated transforms back to the scene.
    Writeback,
    /// Translate physics events to scene entities.
    ReadEvents,
    /// Synchronize scene changes made during the variable update.
    SynchronizeAfterFrame,
}

#[derive(Debug, Error)]
pub enum RuntimeSimulationError {
    #[error("physics fixed step {physics:?} does not match runtime fixed step {runtime:?}")]
    FixedStepDurationMismatch {
        /// Physics backend fixed-step duration.
        physics: Duration,
        /// Runtime accumulator fixed-step duration.
        runtime: Duration,
    },
    #[error(transparent)]
    FixedStep(#[from] FixedStepError),
    #[error(transparent)]
    Scene(#[from] WorldError),
    #[error("failed to initialize runtime physics scene: {0}")]
    PhysicsInitialization(#[source] z_ideal_physics::PhysicsError),
    #[error(
        "runtime physics operation {operation:?} failed after {completed_steps} of {planned_steps} planned steps: {source}"
    )]
    Physics {
        /// Operation that failed.
        operation: RuntimePhysicsOperation,
        /// Number of fixed steps planned for this frame.
        planned_steps: u32,
        /// Number of fully completed fixed steps in the frame.
        completed_steps: u32,
        #[source]
        source: PhysicsSceneError,
    },
    #[error(transparent)]
    Script(#[from] ScriptHostError),
    #[error(transparent)]
    ScriptRegistry(#[from] ScriptRegistryError),
    #[error(transparent)]
    ScriptLoad(#[from] ScriptError),
    #[error(transparent)]
    ScriptPackage(#[from] super::RuntimeScriptPackageError),
    #[error(transparent)]
    AudioPackage(#[from] super::RuntimeAudioPackageError),
    #[error("entity {entity:?} references script {uri}, but no script package is mounted")]
    MissingScriptPackage {
        /// Entity with the script reference.
        entity: Entity,
        /// Missing package script URI.
        uri: AssetUri,
    },
}

#[derive(Debug, Clone, PartialEq)]
pub struct RuntimeFrameReport {
    /// Number of completed fixed simulation steps.
    pub fixed_steps: u32,
    /// Fractional progress toward the next fixed step.
    pub interpolation_alpha: f64,
    /// Whole fixed-step time discarded by the catch-up policy.
    pub dropped_time: Duration,
    /// Physics events generated during this frame, in deterministic order.
    pub physics_events: Vec<PhysicsSceneEvent>,
    /// Script errors and warnings produced during callback dispatch.
    pub script_diagnostics: Vec<ScriptDiagnostic>,
    /// Non-fatal audio emitter synchronization issues for this frame.
    pub audio_diagnostics: Vec<String>,
}

pub struct RuntimeSimulation {
    world: World,
    physics: PhysicsScene,
    scripts: ScriptHost,
    fixed_steps: FixedStepAccumulator,
    script_package: Option<super::RuntimeScriptPackage>,
    package_attachments: HashMap<(Entity, AssetUri), ScriptId>,
    audio: Option<super::RuntimeAudioSystem>,
}

impl RuntimeSimulation {
    pub fn new(config: RuntimeSimulationConfig) -> Result<Self, RuntimeSimulationError> {
        if config.physics.fixed_step != config.fixed_step.step_duration() {
            return Err(RuntimeSimulationError::FixedStepDurationMismatch {
                physics: config.physics.fixed_step,
                runtime: config.fixed_step.step_duration(),
            });
        }
        let mut world = World::new();
        world.register_component::<Transform>()?;
        world.register_component::<PerspectiveCamera>()?;
        world.register_component::<super::GltfMeshInstance>()?;
        world.register_component::<super::GltfNodeName>()?;
        world.register_component::<RigidBody>()?;
        world.register_component::<Collider>()?;
        world.register_component::<ScriptSet>()?;
        world.register_component::<AudioEmitter>()?;
        world.register_component::<AudioListener>()?;
        let physics = PhysicsScene::new(config.physics)
            .map_err(RuntimeSimulationError::PhysicsInitialization)?;
        Ok(Self {
            world,
            physics,
            scripts: ScriptHost::new(),
            fixed_steps: FixedStepAccumulator::new(config.fixed_step),
            script_package: None,
            package_attachments: HashMap::new(),
            audio: None,
        })
    }

    #[must_use]
    pub const fn world(&self) -> &World {
        &self.world
    }

    pub fn world_mut(&mut self) -> &mut World {
        &mut self.world
    }

    #[must_use]
    pub const fn scripts(&self) -> &ScriptHost {
        &self.scripts
    }

    pub fn scripts_mut(&mut self) -> &mut ScriptHost {
        &mut self.scripts
    }

    /// Installs an explicitly initialized audio engine for scene emitters.
    pub fn set_audio_engine(
        &mut self,
        engine: z_ideal_audio::AudioEngine,
    ) -> Result<(), z_ideal_audio::AudioError> {
        if let Some(mut audio) = self.audio.take() {
            audio.shutdown()?;
        }
        self.audio = Some(super::RuntimeAudioSystem::new(engine));
        Ok(())
    }

    /// Verifies and prepares a cooked audio package before replacing playback.
    ///
    /// All package clips are decoded into a candidate audio system first. If
    /// package verification or decoding fails, the currently installed audio
    /// system remains active. The supplied engine is explicitly initialized by
    /// the caller, so this method never opens a device implicitly.
    pub fn mount_audio_package(
        &mut self,
        package: &super::RuntimeAudioPackage,
        engine: z_ideal_audio::AudioEngine,
    ) -> Result<usize, RuntimeSimulationError> {
        let mut candidate = super::RuntimeAudioSystem::new(engine);
        candidate.load_package(package)?;
        let asset_count = package.audio_uris().len();
        if let Some(audio) = self.audio.as_mut() {
            audio.shutdown().map_err(|source| {
                RuntimeSimulationError::AudioPackage(super::RuntimeAudioPackageError::Audio(source))
            })?;
        }
        self.audio = Some(candidate);
        Ok(asset_count)
    }

    /// Loads encoded audio bytes into the installed runtime audio cache.
    pub fn load_audio_clip(
        &mut self,
        uri: AssetUri,
        encoded: &[u8],
    ) -> Result<(), z_ideal_audio::AudioError> {
        let audio = self
            .audio
            .as_mut()
            .ok_or(z_ideal_audio::AudioError::DeviceNotRunning)?;
        audio.load_clip(uri, encoded)
    }

    /// Loads a discovered, bounded audio asset from a runtime package.
    pub fn load_audio_clip_from_package(
        &mut self,
        package: &super::RuntimeAudioPackage,
        uri: &AssetUri,
    ) -> Result<(), RuntimeSimulationError> {
        let audio = self.audio.as_mut().ok_or_else(|| {
            RuntimeSimulationError::AudioPackage(super::RuntimeAudioPackageError::Audio(
                z_ideal_audio::AudioError::DeviceNotRunning,
            ))
        })?;
        package.load_clip(audio, uri)?;
        Ok(())
    }

    /// Synchronizes scene emitters after scripts or other systems edit the world.
    pub fn sync_audio(&mut self) -> Vec<super::RuntimeAudioDiagnostic> {
        self.audio
            .as_mut()
            .map_or_else(Vec::new, |audio| audio.sync(&self.world))
    }

    #[must_use]
    pub fn audio_active_voice_count(&self) -> usize {
        self.audio
            .as_ref()
            .map_or(0, super::RuntimeAudioSystem::active_voice_count)
    }

    #[must_use]
    pub const fn physics_scene(&self) -> &PhysicsScene {
        &self.physics
    }

    pub fn physics_scene_mut(&mut self) -> &mut PhysicsScene {
        &mut self.physics
    }

    pub fn attach_script_asset(
        &mut self,
        entity: Entity,
        asset: &z_ideal_assets::ScriptAsset,
        config: ScriptConfig,
    ) -> Result<ScriptId, RuntimeSimulationError> {
        let mut instance = ScriptInstance::load_asset(asset, config)?;
        instance.register_component::<Transform>()?;
        instance.register_component::<RigidBody>()?;
        instance.register_component::<Collider>()?;
        Ok(self.scripts.attach(&self.world, entity, instance)?)
    }

    pub fn attach_script_instance(
        &mut self,
        entity: Entity,
        instance: ScriptInstance,
    ) -> Result<ScriptId, RuntimeSimulationError> {
        Ok(self.scripts.attach(&self.world, entity, instance)?)
    }

    /// Reloads an attached script with fresh script-table state.
    ///
    /// The script host preserves its attachment identity, world/entity binding,
    /// registered components and prefabs, and pause state across the replacement.
    pub fn reload_script(
        &mut self,
        id: ScriptId,
        source: &str,
        config: ScriptConfig,
    ) -> Result<(), RuntimeSimulationError> {
        self.scripts.reload(&mut self.world, id, source, config)?;
        Ok(())
    }

    /// Reloads an attached script while migrating its JSON-compatible state.
    ///
    /// The old script's save_state and replacement's restore_state hooks run
    /// under the normal VM execution budgets. The script is shut down before
    /// migration and restarted after the replacement is committed.
    pub fn reload_script_with_state(
        &mut self,
        id: ScriptId,
        source: &str,
        config: ScriptConfig,
    ) -> Result<(), RuntimeSimulationError> {
        self.scripts
            .reload_with_state(&mut self.world, id, source, config)?;
        Ok(())
    }

    /// Loads a verified source asset from a cooked package and attaches it.
    ///
    /// The package manifest and every source file are verified when the package
    /// is opened; the selected source is re-verified immediately before loading.
    pub fn attach_script_from_package(
        &mut self,
        entity: Entity,
        package: &super::RuntimeScriptPackage,
        uri: &AssetUri,
        config: ScriptConfig,
    ) -> Result<ScriptId, RuntimeSimulationError> {
        let asset = package.load_asset(uri)?;
        self.attach_script_asset(entity, &asset, config)
    }

    /// Mounts a verified script package for scene-driven ScriptSet components.
    ///
    /// Existing package-managed scripts are shut down and detached before the
    /// new package becomes active. Direct ScriptHost attachments are unaffected.
    pub fn mount_script_package(
        &mut self,
        package: super::RuntimeScriptPackage,
    ) -> Result<(), RuntimeSimulationError> {
        self.mount_script_package_with_state(package).map(|_| ())
    }

    /// Replaces a mounted package and migrates every existing package-managed
    /// attachment as one prepared batch.
    ///
    /// All candidate assets are verified and loaded before old instances are shut
    /// down. ScriptHost then prepares every replacement VM and state migration
    /// before committing any replacement. If preparation fails, the old package
    /// remains mounted and all old attachments remain present in Shutdown state,
    /// allowing a corrected package to be retried. Start failures after the batch
    /// swap are returned as diagnostics; the new package remains mounted.
    pub fn mount_script_package_with_state(
        &mut self,
        package: super::RuntimeScriptPackage,
    ) -> Result<Vec<z_ideal_scripting::ScriptDiagnostic>, RuntimeSimulationError> {
        let mut attachments: Vec<_> = self
            .package_attachments
            .iter()
            .filter_map(|((entity, uri), id)| {
                self.world
                    .is_alive(*entity)
                    .then_some((*entity, uri.clone(), *id))
            })
            .collect();
        attachments.sort_by(|(left_entity, left_uri, _), (right_entity, right_uri, _)| {
            left_entity
                .index()
                .cmp(&right_entity.index())
                .then_with(|| left_entity.generation().cmp(&right_entity.generation()))
                .then_with(|| left_uri.cmp(right_uri))
        });

        let mut assets = Vec::with_capacity(attachments.len());
        for (_, uri, _) in &attachments {
            assets.push(package.load_asset(uri)?);
        }
        let replacements: Vec<_> = attachments
            .iter()
            .zip(&assets)
            .map(|((_, _, id), asset)| (*id, asset.source()))
            .collect();
        let diagnostics = self.scripts.reload_many_with_state(
            &mut self.world,
            &replacements,
            ScriptConfig::default(),
        )?;
        self.script_package = Some(package);
        log_script_diagnostics(&diagnostics);
        Ok(diagnostics)
    }

    /// Unmounts the package after orderly shutdown of its managed attachments.
    pub fn unmount_script_package(&mut self) -> Result<(), RuntimeSimulationError> {
        self.detach_package_attachments()?;
        self.script_package = None;
        Ok(())
    }

    fn detach_package_attachments(&mut self) -> Result<(), RuntimeSimulationError> {
        let mut attachments: Vec<_> = self
            .package_attachments
            .iter()
            .map(|(key, id)| (key.clone(), *id))
            .collect();
        attachments.sort_by(
            |((left_entity, left_uri), _), ((right_entity, right_uri), _)| {
                left_entity
                    .index()
                    .cmp(&right_entity.index())
                    .then_with(|| left_entity.generation().cmp(&right_entity.generation()))
                    .then_with(|| left_uri.cmp(right_uri))
            },
        );
        for (key, id) in attachments {
            let (entity, _) = &key;
            if self.world.is_alive(*entity) && self.scripts.attached_entity(id).is_some() {
                self.scripts.detach(&mut self.world, id)?;
            }
            self.package_attachments.remove(&key);
        }
        Ok(())
    }

    fn synchronize_script_attachments(&mut self) -> Result<(), RuntimeSimulationError> {
        let mut desired = Vec::new();
        let mut desired_set = HashSet::new();
        for entity in self.world.entities_with::<ScriptSet>() {
            if let Some(set) = self.world.get::<ScriptSet>(entity) {
                for reference in &set.scripts {
                    if reference.enabled {
                        let key = (entity, reference.uri.clone());
                        if desired_set.insert(key.clone()) {
                            desired.push(key);
                        }
                    }
                }
            }
        }

        // Resolve and verify every newly requested asset before detaching any
        // currently running attachment. A missing/corrupt package entry must
        // not partially apply a ScriptSet edit.
        let mut pending_assets = Vec::new();
        for (entity, uri) in &desired {
            if self
                .package_attachments
                .get(&(*entity, uri.clone()))
                .is_some_and(|id| self.scripts.attached_entity(*id) == Some(*entity))
            {
                continue;
            }
            let package = self.script_package.as_ref().ok_or_else(|| {
                RuntimeSimulationError::MissingScriptPackage {
                    entity: *entity,
                    uri: uri.clone(),
                }
            })?;
            pending_assets.push(((*entity, uri.clone()), package.load_asset(uri)?));
        }

        let stale: Vec<_> = self
            .package_attachments
            .keys()
            .filter(|key| !desired_set.contains(*key))
            .cloned()
            .collect();
        let mut stale = stale;
        stale.sort_by(|(left_entity, left_uri), (right_entity, right_uri)| {
            left_entity
                .index()
                .cmp(&right_entity.index())
                .then_with(|| left_entity.generation().cmp(&right_entity.generation()))
                .then_with(|| left_uri.cmp(right_uri))
        });
        // Prepare and attach the entire new set before retiring the previous
        // set. ScriptHost validates all entities, VM states, world bindings and
        // attachment IDs before inserting any of these instances.
        let mut pending_instances = Vec::with_capacity(pending_assets.len());
        let mut pending_keys = Vec::with_capacity(pending_assets.len());
        for (key, asset) in pending_assets {
            let mut instance = ScriptInstance::load_asset(&asset, ScriptConfig::default())?;
            instance.register_component::<Transform>()?;
            instance.register_component::<RigidBody>()?;
            instance.register_component::<Collider>()?;
            let entity = key.0;
            pending_keys.push(key);
            pending_instances.push((entity, instance));
        }
        let ids = self.scripts.attach_many(&self.world, pending_instances)?;
        for ((entity, uri), id) in pending_keys.into_iter().zip(ids) {
            self.package_attachments.insert((entity, uri), id);
        }

        // If shutdown of an old attachment fails, the new set remains fully
        // attached and recorded. A later synchronization retries retirement
        // without duplicating the new attachments.
        for key in stale {
            if let Some(id) = self.package_attachments.get(&key).copied() {
                let (entity, _) = &key;
                if self.world.is_alive(*entity) && self.scripts.attached_entity(id).is_some() {
                    self.scripts.detach(&mut self.world, id)?;
                }
                self.package_attachments.remove(&key);
            }
        }
        Ok(())
    }

    pub fn set_paused(&mut self, paused: bool) {
        self.fixed_steps.set_paused(paused);
        self.scripts.set_paused(paused);
    }

    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.fixed_steps.is_paused()
    }

    pub fn dispatch_event(&mut self, name: &str, payload: &JsonValue) -> Vec<ScriptDiagnostic> {
        let diagnostics = self
            .scripts
            .dispatch_event_all(&mut self.world, name, payload);
        log_script_diagnostics(&diagnostics);
        diagnostics
    }

    pub fn advance(
        &mut self,
        frame_delta: Duration,
    ) -> Result<RuntimeFrameReport, RuntimeSimulationError> {
        // Validate elapsed-time arithmetic before script attachment/lifecycle
        // callbacks or physics synchronization can produce frame side effects.
        self.fixed_steps.validate_advance(frame_delta)?;
        self.synchronize_script_attachments()?;
        let mut diagnostics = Vec::new();
        append_script_diagnostics(&mut diagnostics, self.scripts.start_all(&mut self.world));
        let plan = self.fixed_steps.advance(frame_delta)?;
        let fixed_delta_seconds = self.fixed_steps.config().step_duration().as_secs_f64();
        let mut completed_steps = 0;
        let mut physics_events = Vec::new();

        for _ in 0..plan.steps {
            append_script_diagnostics(
                &mut diagnostics,
                self.scripts
                    .fixed_update_all(&mut self.world, fixed_delta_seconds),
            );
            self.physics
                .synchronize(&mut self.world)
                .map_err(|source| RuntimeSimulationError::Physics {
                    operation: RuntimePhysicsOperation::SynchronizeBeforeStep,
                    planned_steps: plan.steps,
                    completed_steps,
                    source,
                })?;
            self.physics
                .step()
                .map_err(|source| RuntimeSimulationError::Physics {
                    operation: RuntimePhysicsOperation::Step,
                    planned_steps: plan.steps,
                    completed_steps,
                    source: source.into(),
                })?;
            self.physics
                .writeback_dynamic_transforms(&mut self.world)
                .map_err(|source| RuntimeSimulationError::Physics {
                    operation: RuntimePhysicsOperation::Writeback,
                    planned_steps: plan.steps,
                    completed_steps,
                    source,
                })?;
            let step_events =
                self.physics
                    .events()
                    .map_err(|source| RuntimeSimulationError::Physics {
                        operation: RuntimePhysicsOperation::ReadEvents,
                        planned_steps: plan.steps,
                        completed_steps,
                        source,
                    })?;
            for event in &step_events {
                let (name, payload) = physics_event_payload(*event);
                append_script_diagnostics(
                    &mut diagnostics,
                    self.scripts
                        .dispatch_event_all(&mut self.world, name, &payload),
                );
            }
            physics_events.extend(step_events);
            completed_steps += 1;
        }

        append_script_diagnostics(
            &mut diagnostics,
            self.scripts
                .update_all(&mut self.world, frame_delta.as_secs_f64()),
        );
        self.physics
            .synchronize(&mut self.world)
            .map_err(|source| RuntimeSimulationError::Physics {
                operation: RuntimePhysicsOperation::SynchronizeAfterFrame,
                planned_steps: plan.steps,
                completed_steps,
                source,
            })?;
        let audio_diagnostics = self
            .sync_audio()
            .into_iter()
            .map(|diagnostic| diagnostic.to_string())
            .collect();

        Ok(RuntimeFrameReport {
            fixed_steps: completed_steps,
            interpolation_alpha: plan.interpolation_alpha,
            dropped_time: plan.dropped_time,
            physics_events,
            script_diagnostics: diagnostics,
            audio_diagnostics,
        })
    }

    pub fn shutdown(&mut self) -> Vec<ScriptDiagnostic> {
        let diagnostics = self.scripts.shutdown_all(&mut self.world);
        if let Some(audio) = self.audio.as_mut() {
            let _ = audio.shutdown();
        }
        log_script_diagnostics(&diagnostics);
        diagnostics
    }
}

fn physics_event_payload(event: PhysicsSceneEvent) -> (&'static str, JsonValue) {
    let entity =
        |entity: Entity| json!({ "index": entity.index(), "generation": entity.generation() });
    match event {
        PhysicsSceneEvent::ContactBegin { entity_a, entity_b } => (
            "physics.contact_begin",
            json!({ "entity_a": entity(entity_a), "entity_b": entity(entity_b) }),
        ),
        PhysicsSceneEvent::ContactEnd { entity_a, entity_b } => (
            "physics.contact_end",
            json!({ "entity_a": entity(entity_a), "entity_b": entity(entity_b) }),
        ),
        PhysicsSceneEvent::SensorBegin { sensor, visitor } => (
            "physics.sensor_begin",
            json!({ "sensor": entity(sensor), "visitor": entity(visitor) }),
        ),
        PhysicsSceneEvent::SensorEnd { sensor, visitor } => (
            "physics.sensor_end",
            json!({ "sensor": entity(sensor), "visitor": entity(visitor) }),
        ),
    }
}

fn append_script_diagnostics(accumulated: &mut Vec<ScriptDiagnostic>, next: Vec<ScriptDiagnostic>) {
    log_script_diagnostics(&next);
    accumulated.extend(next);
}

fn log_script_diagnostics(diagnostics: &[ScriptDiagnostic]) {
    for diagnostic in diagnostics {
        tracing::error!(
            target: "z_ideal::script",
            script_id = diagnostic.script_id.get(),
            entity_index = diagnostic.entity.index(),
            entity_generation = diagnostic.entity.generation(),
            phase = ?diagnostic.phase,
            message = %diagnostic.message,
            "script callback failed"
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use serde::{Deserialize, Serialize};
    use std::time::Duration;
    use z_ideal_math::{PerspectiveCamera, Vec3};
    use z_ideal_scene::{Component, RigidBodyType};

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct Counter {
        value: u32,
    }

    impl Component for Counter {
        const ID: &'static str = "test.runtime_simulation_counter";
    }

    fn config(step: Duration) -> RuntimeSimulationConfig {
        RuntimeSimulationConfig {
            physics: PhysicsWorldConfig {
                fixed_step: step,
                ..PhysicsWorldConfig::default()
            },
            fixed_step: FixedStepConfig::new(step, 8).expect("fixed-step policy"),
        }
    }

    fn counter_script() -> ScriptInstance {
        let mut script = ScriptInstance::load(
            "counter.lua",
            r#"
                return {
                    start = function(self, engine)
                        self.fixed_count = 0
                    end,
                    fixed_update = function(self, dt, engine)
                        self.fixed_count = self.fixed_count + 1
                    end,
                    update = function(self, dt, engine)
                        engine.components.set(
                            engine.entity,
                            "test.runtime_simulation_counter",
                            { value = self.fixed_count }
                        )
                    end
                }
            "#,
            ScriptConfig::default(),
        )
        .expect("load counter script");
        script
            .register_component::<Counter>()
            .expect("register script component");
        script
    }

    #[test]
    fn runtime_simulation_reloads_attached_scripts_with_state_and_keeps_component_bindings() {
        let mut simulation = RuntimeSimulation::new(RuntimeSimulationConfig::default())
            .expect("create runtime simulation");
        let entity = simulation.world_mut().spawn().expect("spawn script entity");
        simulation
            .world_mut()
            .register_component::<Counter>()
            .expect("register test counter");
        simulation
            .world_mut()
            .insert(entity, Counter { value: 0 })
            .expect("insert test counter");

        let mut instance = ScriptInstance::load(
            "runtime-reload.lua",
            r#"
                return {
                    start = function(self) self.value = 3 end,
                    update = function(self, dt, engine)
                        self.value = self.value + 1
                        engine.components.set(engine.entity, "test.runtime_simulation_counter", { value = self.value })
                    end,
                    save_state = function(self) return { value = self.value } end
                }
            "#,
            ScriptConfig::default(),
        )
        .expect("load original script");
        instance
            .register_component::<Counter>()
            .expect("register script component");
        let id = simulation
            .attach_script_instance(entity, instance)
            .expect("attach script");
        let first = simulation
            .advance(Duration::ZERO)
            .expect("run original script");
        assert!(first.script_diagnostics.is_empty());
        assert_eq!(
            simulation.world().get::<Counter>(entity),
            Some(&Counter { value: 4 })
        );

        simulation
            .reload_script_with_state(
                id,
                r#"
                    return {
                        restore_state = function(self, state) self.value = state.value end,
                        update = function(self, dt, engine)
                            self.value = self.value + 1
                            engine.components.set(engine.entity, "test.runtime_simulation_counter", { value = self.value })
                        end
                    }
                "#,
                ScriptConfig::default(),
            )
            .expect("reload script with state");
        let second = simulation
            .advance(Duration::ZERO)
            .expect("run replacement script");
        assert!(second.script_diagnostics.is_empty());
        assert_eq!(
            simulation.world().get::<Counter>(entity),
            Some(&Counter { value: 5 })
        );
    }

    #[test]
    fn runtime_world_registers_builtin_camera_and_gltf_scene_components() {
        let mut source = RuntimeSimulation::new(RuntimeSimulationConfig::default())
            .expect("create source simulation");
        let entity = source.world_mut().spawn().expect("spawn camera node");
        source
            .world_mut()
            .insert(
                entity,
                PerspectiveCamera::new(1.0, 16.0 / 9.0, 0.1, 100.0).expect("valid camera"),
            )
            .expect("insert camera");
        source
            .world_mut()
            .insert(
                entity,
                super::super::GltfNodeName {
                    value: "camera-node".to_owned(),
                },
            )
            .expect("insert glTF node name");
        source
            .world_mut()
            .insert(
                entity,
                super::super::GltfMeshInstance {
                    source_uri: AssetUri::new("models/scene.gltf").expect("asset URI"),
                    mesh_index: 2,
                    source_node_index: 4,
                },
            )
            .expect("insert glTF mesh reference");
        source
            .world_mut()
            .insert(
                entity,
                AudioEmitter::new("audio/ambience.ogg").expect("valid emitter"),
            )
            .expect("insert audio emitter");
        source
            .world_mut()
            .insert(entity, AudioListener::default())
            .expect("insert audio listener");

        let document = source.world().to_scene_json().expect("serialize scene");
        let mut restored = RuntimeSimulation::new(RuntimeSimulationConfig::default())
            .expect("create restored simulation");
        restored
            .world_mut()
            .load_scene_json(&document)
            .expect("load packaged scene document");
        let restored_entity = restored.world().entities()[0];
        assert_eq!(
            restored
                .world()
                .get::<super::super::GltfNodeName>(restored_entity),
            Some(&super::super::GltfNodeName {
                value: "camera-node".to_owned(),
            })
        );
        assert_eq!(
            restored
                .world()
                .get::<super::super::GltfMeshInstance>(restored_entity)
                .map(|instance| (instance.mesh_index, instance.source_node_index)),
            Some((2, 4))
        );
        assert!(
            restored
                .world()
                .get::<PerspectiveCamera>(restored_entity)
                .is_some()
        );
        assert_eq!(
            restored.world().get::<AudioEmitter>(restored_entity),
            Some(&AudioEmitter::new("audio/ambience.ogg").expect("valid emitter"))
        );
        assert_eq!(
            restored.world().get::<AudioListener>(restored_entity),
            Some(&AudioListener::default())
        );
    }

    #[test]
    fn rejects_mismatched_physics_and_script_step_durations() {
        assert!(matches!(
            RuntimeSimulation::new(RuntimeSimulationConfig {
                physics: PhysicsWorldConfig::default(),
                fixed_step: FixedStepConfig::new(Duration::from_millis(10), 8)
                    .expect("valid accumulator"),
            }),
            Err(RuntimeSimulationError::FixedStepDurationMismatch { .. })
        ));
    }

    #[test]
    fn advances_script_lifecycle_using_bounded_fixed_steps() {
        let mut simulation =
            RuntimeSimulation::new(config(Duration::from_millis(10))).expect("simulation");
        let entity = simulation.world_mut().spawn().expect("spawn");
        simulation
            .world_mut()
            .register_component::<Counter>()
            .expect("register Counter");
        simulation
            .world_mut()
            .insert(entity, Counter { value: 0 })
            .expect("insert Counter");
        simulation
            .attach_script_instance(entity, counter_script())
            .expect("attach script");

        let report = simulation
            .advance(Duration::from_millis(55))
            .expect("advance frame");
        assert_eq!(report.fixed_steps, 5);
        assert_eq!(report.dropped_time, Duration::ZERO);
        assert!((report.interpolation_alpha - 0.5).abs() < 1.0e-12);
        assert!(report.script_diagnostics.is_empty());
        assert_eq!(
            simulation.world().get::<Counter>(entity),
            Some(&Counter { value: 5 })
        );
    }

    #[test]
    fn overflowing_frame_delta_is_rejected_before_script_lifecycle_side_effects() {
        let mut simulation =
            RuntimeSimulation::new(config(Duration::from_millis(10))).expect("simulation");
        let entity = simulation.world_mut().spawn().expect("spawn");
        simulation
            .world_mut()
            .register_component::<Counter>()
            .expect("register Counter");
        simulation
            .world_mut()
            .insert(entity, Counter { value: 0 })
            .expect("insert Counter");
        simulation
            .advance(Duration::from_millis(5))
            .expect("retain fractional fixed-step time");

        let mut script = ScriptInstance::load(
            "overflow.lua",
            r#"
                return {
                    start = function(self, engine)
                        engine.components.set(
                            engine.entity,
                            "test.runtime_simulation_counter",
                            { value = 1 }
                        )
                    end
                }
            "#,
            ScriptConfig::default(),
        )
        .expect("load lifecycle script");
        script
            .register_component::<Counter>()
            .expect("register script component");
        simulation
            .attach_script_instance(entity, script)
            .expect("attach script");

        assert!(matches!(
            simulation.advance(Duration::MAX),
            Err(RuntimeSimulationError::FixedStep(
                FixedStepError::ElapsedTimeOverflow
            ))
        ));
        assert_eq!(
            simulation.world().get::<Counter>(entity),
            Some(&Counter { value: 0 }),
            "start must not run for a frame rejected by accumulator overflow"
        );

        simulation
            .advance(Duration::from_millis(5))
            .expect("valid frame starts attached script");
        assert_eq!(
            simulation.world().get::<Counter>(entity),
            Some(&Counter { value: 1 })
        );
    }

    #[test]
    fn synchronizes_and_steps_scene_physics_with_the_same_fixed_clock() {
        let mut simulation =
            RuntimeSimulation::new(config(Duration::from_millis(10))).expect("simulation");
        let entity = simulation.world_mut().spawn().expect("spawn");
        simulation
            .world_mut()
            .insert(
                entity,
                Transform::new(
                    Vec3::new(0.0, 10.0, 0.0),
                    z_ideal_math::Quat::IDENTITY,
                    Vec3::ONE,
                )
                .expect("transform"),
            )
            .expect("insert transform");
        simulation
            .world_mut()
            .insert(entity, RigidBody::default())
            .expect("insert rigid body");
        simulation
            .world_mut()
            .insert(entity, Collider::sphere(0.5))
            .expect("insert collider");

        let report = simulation
            .advance(Duration::from_millis(100))
            .expect("advance physics");
        assert_eq!(report.fixed_steps, 8);
        assert_eq!(report.dropped_time, Duration::from_millis(20));
        assert_eq!(simulation.physics_scene().body_count(), 1);
        let transform = simulation
            .world()
            .get::<Transform>(entity)
            .expect("dynamic transform");
        assert!(transform.translation().y < 10.0);
    }

    #[test]
    fn pause_suppresses_fixed_and_variable_script_updates() {
        let mut simulation =
            RuntimeSimulation::new(config(Duration::from_millis(10))).expect("simulation");
        let entity = simulation.world_mut().spawn().expect("spawn");
        simulation
            .world_mut()
            .register_component::<Counter>()
            .expect("register Counter");
        simulation
            .world_mut()
            .insert(entity, Counter { value: 0 })
            .expect("insert Counter");
        simulation
            .attach_script_instance(entity, counter_script())
            .expect("attach script");

        simulation.set_paused(true);
        let paused = simulation
            .advance(Duration::from_millis(50))
            .expect("paused frame");
        assert_eq!(paused.fixed_steps, 0);
        assert_eq!(paused.dropped_time, Duration::from_millis(50));
        assert_eq!(
            simulation.world().get::<Counter>(entity),
            Some(&Counter { value: 0 })
        );

        simulation.set_paused(false);
        let resumed = simulation
            .advance(Duration::from_millis(10))
            .expect("resumed frame");
        assert_eq!(resumed.fixed_steps, 1);
        assert_eq!(
            simulation.world().get::<Counter>(entity),
            Some(&Counter { value: 1 })
        );
    }

    #[test]
    fn dispatches_external_events_and_runs_shutdown() {
        let mut simulation =
            RuntimeSimulation::new(config(Duration::from_millis(10))).expect("simulation");
        let entity = simulation.world_mut().spawn().expect("spawn");
        simulation
            .world_mut()
            .register_component::<Counter>()
            .expect("register Counter");
        simulation
            .world_mut()
            .insert(entity, Counter { value: 0 })
            .expect("insert Counter");
        let mut script = ScriptInstance::load(
            "events.lua",
            r#"
                return {
                    on_event = function(self, name, payload, engine)
                        engine.components.set(
                            engine.entity,
                            "test.runtime_simulation_counter",
                            { value = payload.value }
                        )
                    end,
                    shutdown = function(self, engine)
                        engine.components.set(
                            engine.entity,
                            "test.runtime_simulation_counter",
                            { value = 99 }
                        )
                    end
                }
            "#,
            ScriptConfig::default(),
        )
        .expect("load event script");
        script
            .register_component::<Counter>()
            .expect("register component");
        simulation
            .attach_script_instance(entity, script)
            .expect("attach script");
        simulation.advance(Duration::ZERO).expect("start script");

        let diagnostics = simulation.dispatch_event("test.changed", &json!({ "value": 7 }));
        assert!(diagnostics.is_empty());
        assert_eq!(
            simulation.world().get::<Counter>(entity),
            Some(&Counter { value: 7 })
        );
        assert!(simulation.shutdown().is_empty());
        assert_eq!(
            simulation.world().get::<Counter>(entity),
            Some(&Counter { value: 99 })
        );
    }

    #[test]
    fn reports_script_errors_without_aborting_the_frame() {
        let mut simulation =
            RuntimeSimulation::new(config(Duration::from_millis(10))).expect("simulation");
        let failing_entity = simulation.world_mut().spawn().expect("spawn failing");
        let healthy_entity = simulation.world_mut().spawn().expect("spawn healthy");
        let failing = ScriptInstance::load(
            "failing.lua",
            "return { update = function() error('expected') end }",
            ScriptConfig::default(),
        )
        .expect("load failing script");
        let healthy = counter_script();
        simulation
            .attach_script_instance(failing_entity, failing)
            .expect("attach failing");
        simulation
            .world_mut()
            .register_component::<Counter>()
            .expect("register Counter");
        simulation
            .world_mut()
            .insert(healthy_entity, Counter { value: 0 })
            .expect("insert Counter");
        simulation
            .attach_script_instance(healthy_entity, healthy)
            .expect("attach healthy");

        let report = simulation
            .advance(Duration::ZERO)
            .expect("script errors are diagnostic");
        assert_eq!(report.script_diagnostics.len(), 1);
        assert_eq!(report.script_diagnostics[0].entity, failing_entity);
        assert_eq!(
            simulation.world().get::<Counter>(healthy_entity),
            Some(&Counter { value: 0 })
        );
    }

    #[test]
    fn dispatches_sensor_events_to_scripts_with_generation_safe_entity_data() {
        let mut simulation =
            RuntimeSimulation::new(config(Duration::from_millis(10))).expect("simulation");
        let sensor = simulation.world_mut().spawn().expect("sensor entity");
        let visitor = simulation.world_mut().spawn().expect("visitor entity");
        simulation
            .world_mut()
            .register_component::<Counter>()
            .expect("register Counter");
        simulation
            .world_mut()
            .insert(sensor, Counter { value: 0 })
            .expect("insert Counter");
        let mut sensor_body = RigidBody {
            body_type: RigidBodyType::Static,
            ..RigidBody::default()
        };
        sensor_body.linear_velocity = Vec3::ZERO;
        let mut sensor_collider = Collider::sphere(1.0);
        sensor_collider.sensor = true;
        sensor_collider.sensor_events = true;
        let mut visitor_collider = Collider::sphere(0.5);
        visitor_collider.sensor_events = true;
        simulation
            .world_mut()
            .insert(sensor, sensor_body)
            .expect("insert sensor body");
        simulation
            .world_mut()
            .insert(sensor, sensor_collider)
            .expect("insert sensor collider");
        simulation
            .world_mut()
            .insert(visitor, RigidBody::default())
            .expect("insert visitor body");
        simulation
            .world_mut()
            .insert(visitor, visitor_collider)
            .expect("insert visitor collider");

        let mut script = ScriptInstance::load(
            "sensor.lua",
            r#"
                return {
                    on_event = function(self, name, payload, engine)
                        if name == "physics.sensor_begin" then
                            engine.components.set(
                                engine.entity,
                                "test.runtime_simulation_counter",
                                { value = payload.visitor.index }
                            )
                        end
                    end
                }
            "#,
            ScriptConfig::default(),
        )
        .expect("load sensor script");
        script
            .register_component::<Counter>()
            .expect("register component");
        simulation
            .attach_script_instance(sensor, script)
            .expect("attach sensor script");

        let report = simulation
            .advance(Duration::from_millis(10))
            .expect("advance one physics step");
        assert!(report.physics_events.iter().any(|event| matches!(
            event,
            PhysicsSceneEvent::SensorBegin {
                sensor: event_sensor,
                visitor: event_visitor,
            } if *event_sensor == sensor && *event_visitor == visitor
        )));
        assert_eq!(
            simulation.world().get::<Counter>(sensor),
            Some(&Counter {
                value: visitor.index(),
            })
        );
    }

    #[test]
    fn runtime_built_in_script_bindings_accept_physics_components() {
        let mut simulation =
            RuntimeSimulation::new(config(Duration::from_millis(10))).expect("simulation");
        let entity = simulation.world_mut().spawn().expect("spawn");
        let asset = z_ideal_assets::LuaScriptImporter::default()
            .import(
                z_ideal_assets::AssetUri::new("scripts/physics.lua").expect("URI"),
                br#"return { start = function(self, engine) engine.components.set(engine.entity, "z_ideal.physics.rigid_body", { body_type = "static", gravity_scale = 1.0, linear_damping = 0.0, angular_damping = 0.0, allow_sleep = true, bullet = false, linear_velocity = {0,0,0} }) end }"#,
            )
            .expect("import script");
        simulation
            .attach_script_asset(entity, &asset, ScriptConfig::default())
            .expect("attach imported script");
        let report = simulation
            .advance(Duration::ZERO)
            .expect("run script start");
        assert!(report.script_diagnostics.is_empty());
        assert_eq!(
            simulation
                .world()
                .get::<RigidBody>(entity)
                .map(|body| body.body_type),
            Some(RigidBodyType::Static)
        );
        assert_eq!(
            simulation
                .world()
                .get::<Collider>(entity)
                .map(|collider| collider.shape),
            None
        );
    }
}

#[cfg(test)]
mod package_attachment_tests {
    use super::*;
    use crate::{RuntimeScriptPackage, RuntimeScriptPackageError};
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };
    use z_ideal_assets::{AssetUri, ScriptBuildPipeline};
    use z_ideal_scripting::ScriptState;

    static TEST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    struct TestTree(PathBuf);

    impl TestTree {
        fn new() -> Self {
            let sequence = TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "z-ideal-runtime-package-attach-{}-{sequence}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create test tree");
            Self(path)
        }
    }

    impl Drop for TestTree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    #[test]
    fn attaches_and_runs_a_verified_cooked_script() {
        let tree = TestTree::new();
        let source = tree.0.join("source");
        fs::create_dir_all(&source).expect("source directory");
        fs::write(
            source.join("player.lua"),
            "return { update = function(self, dt, engine) assert(engine.entity ~= nil) end }",
        )
        .expect("write script");
        let package_dir = tree.0.join("package");
        ScriptBuildPipeline::default()
            .cook(&source, &package_dir)
            .expect("cook package");
        let package = RuntimeScriptPackage::open(&package_dir).expect("open package");

        let mut simulation = RuntimeSimulation::new(RuntimeSimulationConfig {
            physics: PhysicsWorldConfig {
                fixed_step: Duration::from_millis(10),
                ..PhysicsWorldConfig::default()
            },
            fixed_step: FixedStepConfig::new(Duration::from_millis(10), 8).expect("fixed step"),
        })
        .expect("simulation");
        let entity = simulation.world_mut().spawn().expect("spawn entity");
        let script_id = simulation
            .attach_script_from_package(
                entity,
                &package,
                &AssetUri::new("player.lua").expect("script URI"),
                ScriptConfig::default(),
            )
            .expect("attach package script");
        assert_eq!(simulation.scripts().len(), 1);
        assert_eq!(
            simulation.scripts().attached_entity(script_id),
            Some(entity)
        );

        let report = simulation.advance(Duration::ZERO).expect("run script");
        assert!(report.script_diagnostics.is_empty());
        assert_eq!(
            simulation.scripts().script_state(script_id),
            Some(ScriptState::Started)
        );
        assert!(simulation.shutdown().is_empty());
    }

    #[test]
    fn rejects_tampered_package_source_before_script_attachment() {
        let tree = TestTree::new();
        let source = tree.0.join("source");
        fs::create_dir_all(&source).expect("source directory");
        fs::write(source.join("player.lua"), "return {}").expect("write script");
        let package_dir = tree.0.join("package");
        ScriptBuildPipeline::default()
            .cook(&source, &package_dir)
            .expect("cook package");
        let package = RuntimeScriptPackage::open(&package_dir).expect("open package");
        fs::write(
            package_dir.join("scripts/player.lua"),
            "return { update = function() end }",
        )
        .expect("tamper source");

        let mut simulation = RuntimeSimulation::new(RuntimeSimulationConfig {
            physics: PhysicsWorldConfig {
                fixed_step: Duration::from_millis(10),
                ..PhysicsWorldConfig::default()
            },
            fixed_step: FixedStepConfig::new(Duration::from_millis(10), 8).expect("fixed step"),
        })
        .expect("simulation");
        let entity = simulation.world_mut().spawn().expect("spawn entity");
        assert!(matches!(
            simulation.attach_script_from_package(
                entity,
                &package,
                &AssetUri::new("player.lua").expect("script URI"),
                ScriptConfig::default(),
            ),
            Err(RuntimeSimulationError::ScriptPackage(
                RuntimeScriptPackageError::Build(
                    z_ideal_assets::ScriptBuildError::SourceMetadataMismatch { .. }
                )
            ))
        ));
        assert!(simulation.scripts().is_empty());
    }
}

#[cfg(test)]
mod scene_script_attachment_tests {
    use super::*;
    use crate::{RuntimeScriptPackage, ScriptReference, ScriptSet};
    use std::{
        fs,
        path::PathBuf,
        sync::atomic::{AtomicU64, Ordering},
    };
    use z_ideal_assets::{AssetUri, ScriptBuildPipeline};
    use z_ideal_scripting::ScriptState;

    static TEST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    struct TestTree(PathBuf);

    impl TestTree {
        fn new() -> Self {
            let sequence = TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed);
            let path = std::env::temp_dir().join(format!(
                "z-ideal-runtime-scene-script-{}-{sequence}",
                std::process::id()
            ));
            fs::create_dir_all(&path).expect("create test tree");
            Self(path)
        }
    }

    impl Drop for TestTree {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn simulation() -> RuntimeSimulation {
        RuntimeSimulation::new(RuntimeSimulationConfig {
            physics: PhysicsWorldConfig {
                fixed_step: Duration::from_millis(10),
                ..PhysicsWorldConfig::default()
            },
            fixed_step: FixedStepConfig::new(Duration::from_millis(10), 8).expect("fixed step"),
        })
        .expect("simulation")
    }

    fn package(tree: &TestTree, source_text: &str) -> RuntimeScriptPackage {
        let source = tree.0.join("source");
        fs::create_dir_all(&source).expect("source directory");
        fs::write(source.join("actor.lua"), source_text).expect("write source");
        let package = tree.0.join("package");
        ScriptBuildPipeline::default()
            .cook(&source, &package)
            .expect("cook package");
        RuntimeScriptPackage::open(package).expect("open package")
    }

    #[test]
    fn package_generation_swap_migrates_scene_script_state_as_a_batch() {
        let tree = TestTree::new();
        let make_package = |name: &str, source_text: &str| {
            let source = tree.0.join(format!("source-{name}"));
            fs::create_dir_all(&source).expect("create package source");
            fs::write(source.join("actor.lua"), source_text).expect("write package script");
            let output = tree.0.join(format!("package-{name}"));
            ScriptBuildPipeline::default()
                .cook(&source, &output)
                .expect("cook package");
            RuntimeScriptPackage::open(output).expect("open package")
        };
        let first_package = make_package(
            "first",
            r#"
                return {
                    start = function(self) self.value = 41 end,
                    save_state = function(self) return { value = self.value } end,
                    update = function(self) assert(self.value == 41) end
                }
            "#,
        );
        let rejected_package = make_package(
            "rejected",
            "return { restore_state = function() error('migration refused') end }",
        );
        let replacement_package = make_package(
            "replacement",
            r#"
                return {
                    restore_state = function(self, state) self.value = state.value end,
                    update = function(self) assert(self.value == 41) end
                }
            "#,
        );

        let mut simulation = simulation();
        simulation
            .mount_script_package(first_package)
            .expect("mount first package");
        let entity = simulation.world_mut().spawn().expect("spawn owner");
        simulation
            .world_mut()
            .insert(
                entity,
                ScriptSet::new(vec![ScriptReference::new(
                    AssetUri::new("actor.lua").expect("URI"),
                )])
                .expect("script set"),
            )
            .expect("insert ScriptSet");
        let first_frame = simulation
            .advance(Duration::ZERO)
            .expect("start first script");
        assert!(first_frame.script_diagnostics.is_empty());
        let original_id = *simulation
            .package_attachments
            .values()
            .next()
            .expect("package attachment");

        assert!(matches!(
            simulation.mount_script_package_with_state(rejected_package),
            Err(RuntimeSimulationError::Script(ScriptHostError::Script(
                ScriptError::Execution {
                    phase: z_ideal_scripting::ScriptPhase::Reload,
                    ..
                }
            )))
        ));
        assert_eq!(simulation.scripts().len(), 1);
        assert_eq!(
            simulation.scripts().script_state(original_id),
            Some(ScriptState::Shutdown)
        );

        let diagnostics = simulation
            .mount_script_package_with_state(replacement_package)
            .expect("retry with valid replacement package");
        assert!(diagnostics.is_empty());
        assert_eq!(simulation.scripts().len(), 1);
        assert_eq!(
            simulation.package_attachments.values().copied().next(),
            Some(original_id)
        );
        assert_eq!(
            simulation.scripts().script_state(original_id),
            Some(ScriptState::Started)
        );
        let replacement_frame = simulation
            .advance(Duration::ZERO)
            .expect("run replacement script");
        assert!(replacement_frame.script_diagnostics.is_empty());
    }

    #[test]
    fn scene_script_set_attaches_in_order_and_shutdown_detaches_resources() {
        let tree = TestTree::new();
        let package = package(
            &tree,
            r#"
                return {
                    start = function(self, engine)
                        self.spawned = engine.entities.spawn()
                    end,
                    shutdown = function(self, engine)
                        engine.entities.destroy(self.spawned)
                    end
                }
            "#,
        );
        let mut simulation = simulation();
        simulation
            .mount_script_package(package)
            .expect("mount package");
        let entity = simulation.world_mut().spawn().expect("spawn owner");
        simulation
            .world_mut()
            .insert(
                entity,
                ScriptSet::new(vec![ScriptReference::new(
                    AssetUri::new("actor.lua").expect("URI"),
                )])
                .expect("script set"),
            )
            .expect("insert ScriptSet");

        let started = simulation.advance(Duration::ZERO).expect("start script");
        assert!(started.script_diagnostics.is_empty());
        assert_eq!(simulation.scripts().len(), 1);
        assert_eq!(simulation.world().entities().len(), 2);

        simulation
            .world_mut()
            .remove::<ScriptSet>(entity)
            .expect("remove ScriptSet");
        let detached = simulation
            .advance(Duration::ZERO)
            .expect("detach removed script");
        assert!(detached.script_diagnostics.is_empty());
        assert!(simulation.scripts().is_empty());
        assert_eq!(simulation.world().entities(), vec![entity]);
    }

    #[test]
    fn failed_old_script_shutdown_keeps_new_set_attached_without_duplicating_it() {
        let tree = TestTree::new();
        let source = tree.0.join("source-shutdown-failure");
        fs::create_dir_all(&source).expect("create package source");
        fs::write(
            source.join("old.lua"),
            "return { shutdown = function() error('intentional shutdown failure') end }",
        )
        .expect("write old script");
        fs::write(source.join("new.lua"), "return { update = function() end }")
            .expect("write new script");
        let package_path = tree.0.join("package-shutdown-failure");
        ScriptBuildPipeline::default()
            .cook(&source, &package_path)
            .expect("cook package");
        let mut simulation = simulation();
        simulation
            .mount_script_package(RuntimeScriptPackage::open(package_path).expect("open package"))
            .expect("mount package");
        let entity = simulation.world_mut().spawn().expect("spawn owner");
        let make_set = |uri: &str| {
            ScriptSet::new(vec![ScriptReference::new(AssetUri::new(uri).expect("URI"))])
                .expect("script set")
        };
        simulation
            .world_mut()
            .insert(entity, make_set("old.lua"))
            .expect("insert old set");
        simulation
            .advance(Duration::ZERO)
            .expect("attach old script");
        simulation
            .world_mut()
            .insert(entity, make_set("new.lua"))
            .expect("replace script set");

        assert!(matches!(
            simulation.advance(Duration::ZERO),
            Err(RuntimeSimulationError::Script(_))
        ));
        assert_eq!(simulation.scripts().len(), 2);
        let old_key = (entity, AssetUri::new("old.lua").expect("URI"));
        let new_key = (entity, AssetUri::new("new.lua").expect("URI"));
        assert!(simulation.package_attachments.contains_key(&old_key));
        let new_id = *simulation
            .package_attachments
            .get(&new_key)
            .expect("new attachment recorded before old shutdown");

        assert!(matches!(
            simulation.advance(Duration::ZERO),
            Err(RuntimeSimulationError::Script(_))
        ));
        assert_eq!(simulation.scripts().len(), 2);
        assert_eq!(simulation.package_attachments.get(&new_key), Some(&new_id));
    }

    #[test]
    fn invalid_new_script_source_does_not_detach_existing_script_attachment() {
        let tree = TestTree::new();
        let source = tree.0.join("source-invalid-lua");
        fs::create_dir_all(&source).expect("create package source");
        fs::write(
            source.join("actor.lua"),
            "return { update = function() end }",
        )
        .expect("write valid script");
        fs::write(source.join("broken.lua"), "return { start = function(")
            .expect("write invalid script");
        let package_path = tree.0.join("package-invalid-lua");
        ScriptBuildPipeline::default()
            .cook(&source, &package_path)
            .expect("cook package");
        let mut simulation = simulation();
        simulation
            .mount_script_package(RuntimeScriptPackage::open(package_path).expect("open package"))
            .expect("mount package");
        let entity = simulation.world_mut().spawn().expect("spawn owner");
        let make_set = |uri: &str| {
            ScriptSet::new(vec![ScriptReference::new(AssetUri::new(uri).expect("URI"))])
                .expect("script set")
        };
        simulation
            .world_mut()
            .insert(entity, make_set("actor.lua"))
            .expect("insert initial ScriptSet");
        simulation
            .advance(Duration::ZERO)
            .expect("attach initial script");
        let old_key = (entity, AssetUri::new("actor.lua").expect("URI"));
        let old_id = *simulation
            .package_attachments
            .get(&old_key)
            .expect("old attachment");

        simulation
            .world_mut()
            .insert(entity, make_set("broken.lua"))
            .expect("replace ScriptSet");
        assert!(matches!(
            simulation.advance(Duration::ZERO),
            Err(RuntimeSimulationError::ScriptLoad(_))
        ));
        assert_eq!(simulation.scripts().len(), 1);
        assert_eq!(simulation.package_attachments.get(&old_key), Some(&old_id));
        assert_eq!(simulation.scripts().attached_entity(old_id), Some(entity));
    }

    #[test]
    fn missing_new_script_asset_does_not_detach_existing_script_attachment() {
        let tree = TestTree::new();
        let package = package(
            &tree,
            "return { start = function(self) self.started = true end }",
        );
        let mut simulation = simulation();
        simulation
            .mount_script_package(package)
            .expect("mount package");
        let entity = simulation.world_mut().spawn().expect("spawn owner");
        let script_set = |uri: &str| {
            ScriptSet::new(vec![ScriptReference::new(AssetUri::new(uri).expect("URI"))])
                .expect("script set")
        };
        simulation
            .world_mut()
            .insert(entity, script_set("actor.lua"))
            .expect("insert initial ScriptSet");
        simulation
            .advance(Duration::ZERO)
            .expect("attach initial script");
        let original_id = *simulation
            .package_attachments
            .get(&(entity, AssetUri::new("actor.lua").expect("URI")))
            .expect("initial attachment");

        simulation
            .world_mut()
            .insert(entity, script_set("missing.lua"))
            .expect("replace ScriptSet");
        assert!(matches!(
            simulation.advance(Duration::ZERO),
            Err(RuntimeSimulationError::ScriptPackage(_))
        ));
        assert_eq!(simulation.scripts().len(), 1);
        assert_eq!(
            simulation.scripts().attached_entity(original_id),
            Some(entity)
        );
        assert_eq!(
            simulation
                .package_attachments
                .get(&(entity, AssetUri::new("actor.lua").expect("URI"))),
            Some(&original_id)
        );
    }

    #[test]
    fn enabled_scene_script_requires_a_mounted_package() {
        let mut simulation = simulation();
        let entity = simulation.world_mut().spawn().expect("spawn");
        simulation
            .world_mut()
            .insert(
                entity,
                ScriptSet::new(vec![ScriptReference::new(
                    AssetUri::new("actor.lua").expect("URI"),
                )])
                .expect("script set"),
            )
            .expect("insert ScriptSet");
        assert!(matches!(
            simulation.advance(Duration::ZERO),
            Err(RuntimeSimulationError::MissingScriptPackage {
                entity: missing_entity,
                ..
            }) if missing_entity == entity
        ));
        assert!(simulation.scripts().is_empty());
    }

    #[test]
    fn disabled_scene_script_does_not_require_a_package_or_attach() {
        let mut simulation = simulation();
        let entity = simulation.world_mut().spawn().expect("spawn");
        simulation
            .world_mut()
            .insert(
                entity,
                ScriptSet::new(vec![ScriptReference::with_enabled(
                    AssetUri::new("actor.lua").expect("URI"),
                    false,
                )])
                .expect("script set"),
            )
            .expect("insert ScriptSet");
        let report = simulation.advance(Duration::ZERO).expect("advance");
        assert!(report.script_diagnostics.is_empty());
        assert!(simulation.scripts().is_empty());
    }

    #[test]
    fn changing_scene_script_reference_detaches_previous_instance() {
        let tree = TestTree::new();
        let package = package(
            &tree,
            "return { start = function(self, engine) self.started = true end }",
        );
        let mut simulation = simulation();
        simulation.mount_script_package(package).expect("mount");
        let entity = simulation.world_mut().spawn().expect("spawn");
        let reference = |uri: &str| {
            ScriptSet::new(vec![ScriptReference::new(AssetUri::new(uri).expect("URI"))])
                .expect("script set")
        };
        simulation
            .world_mut()
            .insert(entity, reference("actor.lua"))
            .expect("insert script set");
        simulation.advance(Duration::ZERO).expect("attach");
        assert_eq!(simulation.scripts().len(), 1);

        simulation
            .world_mut()
            .insert(entity, ScriptSet::default())
            .expect("clear script references");
        simulation.advance(Duration::ZERO).expect("detach");
        assert!(simulation.scripts().is_empty());
    }
}

#[cfg(test)]
mod script_set_order_tests {
    use super::*;
    use crate::{RuntimeScriptPackage, ScriptReference, ScriptSet};
    use std::{
        fs,
        sync::atomic::{AtomicU64, Ordering},
    };
    use z_ideal_assets::ScriptBuildPipeline;
    use z_ideal_math::Vec3;

    static TEST_SEQUENCE: AtomicU64 = AtomicU64::new(0);

    #[test]
    fn scripts_execute_in_scene_reference_order() {
        let sequence = TEST_SEQUENCE.fetch_add(1, Ordering::Relaxed);
        let root = std::env::temp_dir().join(format!(
            "z-ideal-script-order-{}-{sequence}",
            std::process::id()
        ));
        let source = root.join("source");
        let package_dir = root.join("package");
        fs::create_dir_all(&source).expect("source directory");
        fs::write(
            source.join("first.lua"),
            r#"
                return {
                    update = function(self, dt, engine)
                        engine.transforms.set(engine.entity, {
                            translation = {1, 0, 0},
                            rotation = {0, 0, 0, 1},
                            scale = {1, 1, 1}
                        })
                    end
                }
            "#,
        )
        .expect("write first script");
        fs::write(
            source.join("second.lua"),
            r#"
                return {
                    update = function(self, dt, engine)
                        local transform = engine.transforms.get(engine.entity)
                        assert(transform.translation[1] == 1)
                        transform.translation[1] = 2
                        engine.transforms.set(engine.entity, transform)
                    end
                }
            "#,
        )
        .expect("write second script");
        ScriptBuildPipeline::default()
            .cook(&source, &package_dir)
            .expect("cook scripts");
        let package = RuntimeScriptPackage::open(&package_dir).expect("open package");
        let mut simulation = RuntimeSimulation::new(RuntimeSimulationConfig {
            physics: PhysicsWorldConfig {
                fixed_step: Duration::from_millis(10),
                ..PhysicsWorldConfig::default()
            },
            fixed_step: FixedStepConfig::new(Duration::from_millis(10), 8).expect("fixed step"),
        })
        .expect("simulation");
        simulation
            .mount_script_package(package)
            .expect("mount package");
        let entity = simulation.world_mut().spawn().expect("spawn entity");
        simulation
            .world_mut()
            .insert(entity, Transform::default())
            .expect("insert transform");
        simulation
            .world_mut()
            .insert(
                entity,
                ScriptSet::new(vec![
                    ScriptReference::new(
                        z_ideal_assets::AssetUri::new("first.lua").expect("first URI"),
                    ),
                    ScriptReference::new(
                        z_ideal_assets::AssetUri::new("second.lua").expect("second URI"),
                    ),
                ])
                .expect("script set"),
            )
            .expect("insert script set");

        let report = simulation.advance(Duration::ZERO).expect("advance scripts");
        assert!(report.script_diagnostics.is_empty());
        assert_eq!(
            simulation
                .world()
                .get::<Transform>(entity)
                .expect("updated transform")
                .translation(),
            Vec3::new(2.0, 0.0, 0.0)
        );
        let _ = fs::remove_dir_all(&root);
    }
}
