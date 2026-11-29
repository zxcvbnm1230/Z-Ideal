//! Deterministic ownership and dispatch for scripts attached to scene entities.

use std::collections::BTreeMap;

use serde_json::Value as JsonValue;
use z_ideal_scene::{Entity, World};

use crate::{ScriptConfig, ScriptError, ScriptInstance, ScriptPhase, ScriptState};

/// Stable insertion-order identifier for one script attachment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, PartialOrd, Ord)]
pub struct ScriptId(u64);

impl ScriptId {
    /// Returns the stable numeric attachment identifier.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Diagnostic produced when one attached script fails a lifecycle operation.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ScriptDiagnostic {
    /// Attachment that produced the diagnostic.
    pub script_id: ScriptId,
    /// Entity to which the script is attached.
    pub entity: Entity,
    /// Lifecycle operation that failed.
    pub phase: ScriptPhase,
    /// Human-readable source-aware error.
    pub message: String,
}

/// Errors returned by script attachment management.
#[derive(Debug, thiserror::Error)]
pub enum ScriptHostError {
    /// An attachment target is not alive in the supplied world.
    #[error("cannot attach script to stale entity {0:?}")]
    StaleEntity(Entity),
    /// The script is not in the Loaded state when attached.
    #[error("only a Loaded script can be attached; current state is {0:?}")]
    InvalidScriptState(ScriptState),
    /// Attachment identifiers are exhausted.
    #[error("script attachment identifier space is exhausted")]
    IdExhausted,
    /// The requested attachment does not exist.
    #[error("script attachment {0:?} does not exist")]
    UnknownScript(ScriptId),
    /// One attachment ID was supplied more than once in a batch reload.
    #[error("script attachment {0:?} occurs more than once in a reload batch")]
    DuplicateReloadScript(ScriptId),
    /// Script binding or shutdown failed.
    #[error(transparent)]
    Script(#[from] ScriptError),
}

struct AttachedScript {
    entity: Entity,
    instance: ScriptInstance,
}

/// Owns script instances attached to entities and dispatches their lifecycle.
///
/// Scripts are visited in attachment insertion order. Multiple scripts may be
/// attached to one entity. A callback failure is recorded and does not prevent
/// other scripts from running. A failed script remains attached; the host/editor
/// decides whether to retry, inspect or detach it.
#[derive(Default)]
pub struct ScriptHost {
    scripts: BTreeMap<ScriptId, AttachedScript>,
    next_id: u64,
    paused: bool,
}

impl ScriptHost {
    /// Creates an empty script host.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Attaches a Loaded script instance to a live entity in this world.
    ///
    /// The script is bound to this World's opaque identity at attachment time.
    pub fn attach(
        &mut self,
        world: &World,
        entity: Entity,
        mut instance: ScriptInstance,
    ) -> Result<ScriptId, ScriptHostError> {
        if !world.is_alive(entity) {
            return Err(ScriptHostError::StaleEntity(entity));
        }
        if instance.state() != ScriptState::Loaded {
            return Err(ScriptHostError::InvalidScriptState(instance.state()));
        }
        instance.bind_entity(world, entity)?;
        instance.set_paused(self.paused);

        let next_id = self
            .next_id
            .checked_add(1)
            .ok_or(ScriptHostError::IdExhausted)?;
        let id = ScriptId(next_id);
        self.next_id = next_id;
        self.scripts.insert(id, AttachedScript { entity, instance });
        Ok(id)
    }

    /// Attaches a batch of Loaded scripts after validating every entry.
    ///
    /// Entity liveness, lifecycle state, world binding, and the complete ID
    /// range are checked before any attachment is inserted. The returned IDs
    /// correspond to the input order. This prevents partial attachment when a
    /// later batch entry is invalid.
    pub fn attach_many(
        &mut self,
        world: &World,
        instances: Vec<(Entity, ScriptInstance)>,
    ) -> Result<Vec<ScriptId>, ScriptHostError> {
        let count = u64::try_from(instances.len()).map_err(|_| ScriptHostError::IdExhausted)?;
        let final_id = self
            .next_id
            .checked_add(count)
            .ok_or(ScriptHostError::IdExhausted)?;

        for (entity, instance) in &instances {
            if !world.is_alive(*entity) {
                return Err(ScriptHostError::StaleEntity(*entity));
            }
            if instance.state() != ScriptState::Loaded {
                return Err(ScriptHostError::InvalidScriptState(instance.state()));
            }
            instance.validate_world_binding(world)?;
        }

        let mut ids = Vec::with_capacity(instances.len());
        for (offset, (entity, mut instance)) in instances.into_iter().enumerate() {
            instance.bind_entity(world, entity)?;
            instance.set_paused(self.paused);
            let id = ScriptId(
                self.next_id + u64::try_from(offset).map_err(|_| ScriptHostError::IdExhausted)? + 1,
            );
            ids.push(id);
            self.scripts.insert(id, AttachedScript { entity, instance });
        }
        self.next_id = final_id;
        Ok(ids)
    }

    /// Detaches one script after successful shutdown.
    ///
    /// If shutdown fails, the attachment is retained so the caller can inspect
    /// the error and retry orderly teardown.
    pub fn detach(&mut self, world: &mut World, id: ScriptId) -> Result<(), ScriptHostError> {
        let attached = self
            .scripts
            .get_mut(&id)
            .ok_or(ScriptHostError::UnknownScript(id))?;
        if attached.instance.state() != ScriptState::Shutdown {
            attached.instance.shutdown_with_world(world)?;
        }
        self.scripts.remove(&id);
        Ok(())
    }

    /// Reloads one attached script with fresh script-table state.
    ///
    /// A Started instance is shut down first. Its attachment identity, entity/world
    /// binding, component registry, prefab registry and pause state are preserved.
    /// The replacement is started before this method succeeds. On shutdown, load,
    /// or start failure the attachment remains present for inspection/retry.
    pub fn reload(
        &mut self,
        world: &mut World,
        id: ScriptId,
        source: &str,
        config: ScriptConfig,
    ) -> Result<(), ScriptHostError> {
        let attached = self
            .scripts
            .get_mut(&id)
            .ok_or(ScriptHostError::UnknownScript(id))?;
        if attached.instance.state() == ScriptState::Started {
            attached.instance.shutdown_with_world(world)?;
        }
        attached.instance.reload(source, config)?;
        attached.instance.start_with_world(world)?;
        Ok(())
    }

    /// Reloads one attached script while migrating its JSON-compatible state.
    ///
    /// Migration uses save_state(self) on the old source and
    /// restore_state(self, state) on the replacement. A failed migration leaves
    /// the old, shutdown instance attached; a failed replacement start leaves the
    /// replacement attached in Loaded state.
    pub fn reload_with_state(
        &mut self,
        world: &mut World,
        id: ScriptId,
        source: &str,
        config: ScriptConfig,
    ) -> Result<(), ScriptHostError> {
        let attached = self
            .scripts
            .get_mut(&id)
            .ok_or(ScriptHostError::UnknownScript(id))?;
        if attached.instance.state() == ScriptState::Started {
            attached.instance.shutdown_with_world(world)?;
        }
        attached.instance.reload_with_state(source, config)?;
        attached.instance.start_with_world(world)?;
        Ok(())
    }

    /// Reloads several attached scripts as one prepared generation.
    ///
    /// All requested IDs and replacement states are validated first. Started old
    /// instances are then shut down, every replacement VM is loaded and migrated,
    /// and only after all migrations succeed are the attached instances swapped.
    /// Thus a source/load/state-migration failure never leaves a partially replaced
    /// batch. If shutdown fails, no replacement is committed. Replacement start
    /// failures are returned as diagnostics after the complete batch has been swapped.
    pub fn reload_many_with_state(
        &mut self,
        world: &mut World,
        replacements: &[(ScriptId, &str)],
        config: ScriptConfig,
    ) -> Result<Vec<ScriptDiagnostic>, ScriptHostError> {
        let mut seen = std::collections::BTreeSet::new();
        for (id, _) in replacements {
            if !seen.insert(*id) {
                return Err(ScriptHostError::DuplicateReloadScript(*id));
            }
            if !self.scripts.contains_key(id) {
                return Err(ScriptHostError::UnknownScript(*id));
            }
        }

        for (id, _) in replacements {
            let attached = self
                .scripts
                .get_mut(id)
                .ok_or(ScriptHostError::UnknownScript(*id))?;
            if attached.instance.state() == ScriptState::Started {
                attached.instance.shutdown_with_world(world)?;
            }
        }

        let mut prepared = Vec::with_capacity(replacements.len());
        for (id, source) in replacements {
            let attached = self
                .scripts
                .get(id)
                .ok_or(ScriptHostError::UnknownScript(*id))?;
            let instance = attached
                .instance
                .prepare_reload_with_state(source, config)?;
            prepared.push((*id, instance));
        }

        for (id, instance) in prepared {
            let attached = self
                .scripts
                .get_mut(&id)
                .ok_or(ScriptHostError::UnknownScript(id))?;
            attached.instance = instance;
        }

        let mut diagnostics = Vec::new();
        for (id, _) in replacements {
            let attached = self
                .scripts
                .get_mut(id)
                .ok_or(ScriptHostError::UnknownScript(*id))?;
            if let Err(error) = attached.instance.start_with_world(world) {
                diagnostics.push(ScriptDiagnostic {
                    script_id: *id,
                    entity: attached.entity,
                    phase: ScriptPhase::Start,
                    message: error.to_string(),
                });
            }
        }
        Ok(diagnostics)
    }

    /// Returns the entity associated with an attachment.
    #[must_use]
    pub fn attached_entity(&self, id: ScriptId) -> Option<Entity> {
        self.scripts.get(&id).map(|attached| attached.entity)
    }

    /// Returns the lifecycle state for an attachment.
    #[must_use]
    pub fn script_state(&self, id: ScriptId) -> Option<ScriptState> {
        self.scripts
            .get(&id)
            .map(|attached| attached.instance.state())
    }

    /// Returns the number of attached scripts.
    #[must_use]
    pub fn len(&self) -> usize {
        self.scripts.len()
    }

    /// Returns whether the host has no attached scripts.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.scripts.is_empty()
    }

    /// Pauses or resumes fixed and variable updates for every attached script.
    ///
    /// Event and shutdown callbacks remain available while paused.
    pub fn set_paused(&mut self, paused: bool) {
        self.paused = paused;
        for attached in self.scripts.values_mut() {
            attached.instance.set_paused(paused);
        }
    }

    /// Returns whether fixed and variable updates are suppressed.
    #[must_use]
    pub const fn is_paused(&self) -> bool {
        self.paused
    }

    /// Starts all Loaded scripts in insertion order.
    pub fn start_all(&mut self, world: &mut World) -> Vec<ScriptDiagnostic> {
        let mut diagnostics = self.prune_stale(world);
        for (id, attached) in &mut self.scripts {
            if !world.is_alive(attached.entity) {
                continue;
            }
            if attached.instance.state() == ScriptState::Loaded
                && let Err(error) = attached.instance.start_with_world(world)
            {
                diagnostics.push(diagnostic(*id, attached.entity, ScriptPhase::Start, error));
            }
        }
        diagnostics.extend(self.prune_stale(world));
        diagnostics
    }

    /// Runs one fixed simulation step for every Started script.
    pub fn fixed_update_all(
        &mut self,
        world: &mut World,
        fixed_delta_seconds: f64,
    ) -> Vec<ScriptDiagnostic> {
        let mut diagnostics = self.prune_stale(world);
        for (id, attached) in &mut self.scripts {
            if !world.is_alive(attached.entity) {
                continue;
            }
            if attached.instance.state() == ScriptState::Started
                && let Err(error) = attached
                    .instance
                    .fixed_update_with_world(world, fixed_delta_seconds)
            {
                diagnostics.push(diagnostic(
                    *id,
                    attached.entity,
                    ScriptPhase::FixedUpdate,
                    error,
                ));
            }
        }
        diagnostics.extend(self.prune_stale(world));
        diagnostics
    }

    /// Runs one frame update for every Started script.
    pub fn update_all(&mut self, world: &mut World, delta_seconds: f64) -> Vec<ScriptDiagnostic> {
        let mut diagnostics = self.prune_stale(world);
        for (id, attached) in &mut self.scripts {
            if !world.is_alive(attached.entity) {
                continue;
            }
            if attached.instance.state() == ScriptState::Started
                && let Err(error) = attached.instance.update_with_world(world, delta_seconds)
            {
                diagnostics.push(diagnostic(*id, attached.entity, ScriptPhase::Update, error));
            }
        }
        diagnostics.extend(self.prune_stale(world));
        diagnostics
    }

    /// Dispatches one JSON event to every Started script in insertion order.
    pub fn dispatch_event_all(
        &mut self,
        world: &mut World,
        name: &str,
        payload: &JsonValue,
    ) -> Vec<ScriptDiagnostic> {
        let mut diagnostics = self.prune_stale(world);
        for (id, attached) in &mut self.scripts {
            if !world.is_alive(attached.entity) {
                continue;
            }
            if attached.instance.state() == ScriptState::Started
                && let Err(error) = attached
                    .instance
                    .dispatch_event_with_world(world, name, payload)
            {
                diagnostics.push(diagnostic(*id, attached.entity, ScriptPhase::Event, error));
            }
        }
        diagnostics.extend(self.prune_stale(world));
        diagnostics
    }

    /// Shuts down every non-shutdown script without detaching it.
    pub fn shutdown_all(&mut self, world: &mut World) -> Vec<ScriptDiagnostic> {
        let mut diagnostics = self.prune_stale(world);
        for (id, attached) in &mut self.scripts {
            if !world.is_alive(attached.entity) {
                continue;
            }
            if attached.instance.state() != ScriptState::Shutdown
                && let Err(error) = attached.instance.shutdown_with_world(world)
            {
                diagnostics.push(diagnostic(
                    *id,
                    attached.entity,
                    ScriptPhase::Shutdown,
                    error,
                ));
            }
        }
        diagnostics.extend(self.prune_stale(world));
        diagnostics
    }

    fn prune_stale(&mut self, world: &mut World) -> Vec<ScriptDiagnostic> {
        let stale: Vec<_> = self
            .scripts
            .iter()
            .filter_map(|(id, attached)| (!world.is_alive(attached.entity)).then_some(*id))
            .collect();
        let mut diagnostics = Vec::new();
        for id in stale {
            if let Some(mut attached) = self.scripts.remove(&id)
                && attached.instance.state() != ScriptState::Shutdown
                && let Err(error) = attached.instance.shutdown_with_world(world)
            {
                diagnostics.push(diagnostic(
                    id,
                    attached.entity,
                    ScriptPhase::Shutdown,
                    error,
                ));
            }
        }
        diagnostics
    }
}

fn diagnostic(
    script_id: ScriptId,
    entity: Entity,
    phase: ScriptPhase,
    error: ScriptError,
) -> ScriptDiagnostic {
    ScriptDiagnostic {
        script_id,
        entity,
        phase,
        message: error.to_string(),
    }
}

#[cfg(test)]
mod tests {
    use super::{ScriptHost, ScriptHostError, ScriptId};
    use crate::{ScriptConfig, ScriptInstance};
    use serde::{Deserialize, Serialize};
    use z_ideal_scene::{Component, World};

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct Counter {
        value: u32,
    }

    impl Component for Counter {
        const ID: &'static str = "test.script_host_counter";
    }

    fn world_with_entities(count: usize) -> (World, Vec<z_ideal_scene::Entity>) {
        let mut world = World::new();
        world
            .register_component::<Counter>()
            .expect("register counter");
        let mut entities = Vec::new();
        for _ in 0..count {
            let entity = world.spawn().expect("spawn entity");
            world
                .insert(entity, Counter { value: 0 })
                .expect("insert counter");
            entities.push(entity);
        }
        (world, entities)
    }

    fn script(source: &str) -> ScriptInstance {
        let mut script =
            ScriptInstance::load("host.lua", source, ScriptConfig::default()).expect("load script");
        script
            .register_component::<Counter>()
            .expect("register counter binding");
        script
    }

    #[test]
    fn batch_attach_validates_every_entry_before_inserting_any_attachment() {
        let (mut world, entities) = world_with_entities(1);
        let stale = world.spawn().expect("spawn entity to despawn");
        world.despawn(stale).expect("despawn stale entity");
        let mut host = ScriptHost::new();
        let result = host.attach_many(
            &world,
            vec![
                (entities[0], script("return {}")),
                (stale, script("return {}")),
            ],
        );
        assert!(matches!(result, Err(ScriptHostError::StaleEntity(entity)) if entity == stale));
        assert!(host.is_empty());

        let ids = host
            .attach_many(
                &world,
                vec![
                    (entities[0], script("return {}")),
                    (entities[0], script("return {}")),
                ],
            )
            .expect("attach valid batch");
        assert_eq!(ids.len(), 2);
        assert_eq!(ids[1].get(), ids[0].get() + 1);
        assert!(
            ids.iter()
                .all(|id| host.attached_entity(*id) == Some(entities[0]))
        );
    }

    #[test]
    fn multiple_scripts_on_one_entity_run_in_attachment_order() {
        let (mut world, entities) = world_with_entities(1);
        let entity = entities[0];
        let mut host = ScriptHost::new();
        let first = script(
            r#"
            return {
                update = function(self, dt, engine)
                    engine.components.set(engine.entity, "test.script_host_counter", { value = 2 })
                end
            }
        "#,
        );
        let second = script(
            r#"
            return {
                update = function(self, dt, engine)
                    local value = engine.components.get(engine.entity, "test.script_host_counter")
                    assert(value.value == 2)
                    value.value = 3
                    engine.components.set(engine.entity, "test.script_host_counter", value)
                end
            }
        "#,
        );
        let first_id = host.attach(&world, entity, first).expect("attach first");
        let second_id = host.attach(&world, entity, second).expect("attach second");
        assert_eq!(host.attached_entity(first_id), Some(entity));
        assert_eq!(host.attached_entity(second_id), Some(entity));
        assert!(host.start_all(&mut world).is_empty());
        assert!(host.update_all(&mut world, 0.016).is_empty());
        assert_eq!(world.get::<Counter>(entity), Some(&Counter { value: 3 }));
    }

    #[test]
    fn one_script_error_does_not_prevent_other_scripts_from_updating() {
        let (mut world, entities) = world_with_entities(2);
        let mut host = ScriptHost::new();
        host.attach(
            &world,
            entities[0],
            script("return { update = function() error('expected failure') end }"),
        )
        .expect("attach failing script");
        host.attach(
            &world,
            entities[1],
            script(r#"
                return {
                    update = function(self, dt, engine)
                        engine.components.set(engine.entity, "test.script_host_counter", { value = 9 })
                    end
                }
            "#),
        ).expect("attach working script");
        assert!(host.start_all(&mut world).is_empty());
        let diagnostics = host.update_all(&mut world, 0.016);
        assert_eq!(diagnostics.len(), 1);
        assert_eq!(diagnostics[0].entity, entities[0]);
        assert_eq!(
            world.get::<Counter>(entities[1]),
            Some(&Counter { value: 9 })
        );
    }

    #[test]
    fn event_failure_is_diagnosed_without_blocking_later_attachments() {
        let (mut world, entities) = world_with_entities(2);
        let mut host = ScriptHost::new();
        let failing_id = host
            .attach(
                &world,
                entities[0],
                script("return { on_event = function() error('expected event failure') end }"),
            )
            .expect("attach failing script");
        host.attach(
            &world,
            entities[1],
            script(r#"
                return {
                    on_event = function(self, name, payload, engine)
                        engine.components.set(engine.entity, "test.script_host_counter", { value = 12 })
                    end
                }
            "#),
        )
        .expect("attach working script");
        assert!(host.start_all(&mut world).is_empty());

        let diagnostics = host.dispatch_event_all(
            &mut world,
            "test-event",
            &serde_json::json!({ "sequence": 1 }),
        );
        assert_eq!(diagnostics.len(), 1);
        assert_eq!(diagnostics[0].script_id, failing_id);
        assert_eq!(diagnostics[0].phase, crate::ScriptPhase::Event);
        assert!(diagnostics[0].message.contains("expected event failure"));
        assert_eq!(
            world.get::<Counter>(entities[1]),
            Some(&Counter { value: 12 })
        );
        assert_eq!(host.len(), 2);
    }

    #[test]
    fn paused_host_suppresses_updates_but_still_dispatches_events() {
        let (mut world, entities) = world_with_entities(1);
        let entity = entities[0];
        let mut host = ScriptHost::new();
        host.attach(
            &world,
            entity,
            script(r#"
                return {
                    update = function(self, dt, engine)
                        engine.components.set(engine.entity, "test.script_host_counter", { value = 5 })
                    end,
                    on_event = function(self, name, payload, engine)
                        engine.components.set(engine.entity, "test.script_host_counter", { value = 8 })
                    end
                }
            "#),
        ).expect("attach script");
        assert!(host.start_all(&mut world).is_empty());
        host.set_paused(true);
        assert!(host.is_paused());
        assert!(host.update_all(&mut world, 0.016).is_empty());
        assert_eq!(world.get::<Counter>(entity), Some(&Counter { value: 0 }));
        assert!(
            host.dispatch_event_all(&mut world, "changed", &serde_json::json!({}))
                .is_empty()
        );
        assert_eq!(world.get::<Counter>(entity), Some(&Counter { value: 8 }));
    }

    #[test]
    fn scripts_attached_while_paused_inherit_pause_and_resume_together() {
        let (mut world, entities) = world_with_entities(1);
        let entity = entities[0];
        let mut host = ScriptHost::new();
        host.set_paused(true);
        let id = host
            .attach(
                &world,
                entity,
                script(r#"
                    return {
                        fixed_update = function(self, dt, engine)
                            engine.components.set(engine.entity, "test.script_host_counter", { value = 3 })
                        end,
                        update = function(self, dt, engine)
                            engine.components.set(engine.entity, "test.script_host_counter", { value = 7 })
                        end
                    }
                "#),
            )
            .expect("attach while paused");

        assert!(host.is_paused());
        assert!(host.start_all(&mut world).is_empty());
        assert!(host.fixed_update_all(&mut world, 0.02).is_empty());
        assert!(host.update_all(&mut world, 0.016).is_empty());
        assert_eq!(host.script_state(id), Some(crate::ScriptState::Started));
        assert_eq!(world.get::<Counter>(entity), Some(&Counter { value: 0 }));

        host.set_paused(false);
        assert!(!host.is_paused());
        assert!(host.fixed_update_all(&mut world, 0.02).is_empty());
        assert_eq!(world.get::<Counter>(entity), Some(&Counter { value: 3 }));
        assert!(host.update_all(&mut world, 0.016).is_empty());
        assert_eq!(world.get::<Counter>(entity), Some(&Counter { value: 7 }));
    }

    #[test]
    fn batch_reload_rejects_duplicate_and_unknown_ids_before_shutdown() {
        let (mut world, entities) = world_with_entities(1);
        let mut host = ScriptHost::new();
        let id = host
            .attach(&world, entities[0], script("return {}"))
            .expect("attach script");
        assert!(host.start_all(&mut world).is_empty());

        assert!(matches!(
            host.reload_many_with_state(
                &mut world,
                &[(id, "return {}"), (id, "return {}")],
                ScriptConfig::default()
            ),
            Err(ScriptHostError::DuplicateReloadScript(found)) if found == id
        ));
        assert!(matches!(
            host.reload_many_with_state(
                &mut world,
                &[(ScriptId(u64::MAX), "return {}")],
                ScriptConfig::default()
            ),
            Err(ScriptHostError::UnknownScript(found)) if found == ScriptId(u64::MAX)
        ));
        assert_eq!(host.script_state(id), Some(crate::ScriptState::Started));
    }

    #[test]
    fn batch_reload_prepares_every_migration_before_replacing_any_attachment() {
        let (mut world, entities) = world_with_entities(2);
        let mut host = ScriptHost::new();
        let first = script(
            "return { start = function(self) self.value = 11 end, save_state = function(self) return { value = self.value } end }",
        );
        let second = script(
            "return { start = function(self) self.value = 22 end, save_state = function(self) return { value = self.value } end }",
        );
        let first_id = host
            .attach(&world, entities[0], first)
            .expect("attach first");
        let second_id = host
            .attach(&world, entities[1], second)
            .expect("attach second");
        assert!(host.start_all(&mut world).is_empty());

        let failed = host.reload_many_with_state(
            &mut world,
            &[
                (
                    first_id,
                    "return { restore_state = function(self, state) self.value = state.value end }",
                ),
                (
                    second_id,
                    "return { restore_state = function() error('reject second migration') end }",
                ),
            ],
            ScriptConfig::default(),
        );
        assert!(matches!(
            failed,
            Err(ScriptHostError::Script(crate::ScriptError::Execution {
                phase: crate::ScriptPhase::Reload,
                ..
            }))
        ));
        assert_eq!(
            host.script_state(first_id),
            Some(crate::ScriptState::Shutdown)
        );
        assert_eq!(
            host.script_state(second_id),
            Some(crate::ScriptState::Shutdown)
        );

        let diagnostics = host
            .reload_many_with_state(
                &mut world,
                &[
                    (
                        first_id,
                        "return { restore_state = function(self, state) self.value = state.value end, update = function(self, dt, engine) engine.components.set(engine.entity, 'test.script_host_counter', { value = self.value }) end }",
                    ),
                    (
                        second_id,
                        "return { restore_state = function(self, state) self.value = state.value end, update = function(self, dt, engine) engine.components.set(engine.entity, 'test.script_host_counter', { value = self.value }) end }",
                    ),
                ],
                ScriptConfig::default(),
            )
            .expect("retry complete batch");
        assert!(diagnostics.is_empty());
        assert!(host.update_all(&mut world, 0.016).is_empty());
        assert_eq!(
            world.get::<Counter>(entities[0]),
            Some(&Counter { value: 11 })
        );
        assert_eq!(
            world.get::<Counter>(entities[1]),
            Some(&Counter { value: 22 })
        );
        assert_eq!(host.attached_entity(first_id), Some(entities[0]));
        assert_eq!(host.attached_entity(second_id), Some(entities[1]));
    }

    #[test]
    fn reload_replaces_started_attachment_with_fresh_state_and_preserves_identity() {
        let (mut world, entities) = world_with_entities(1);
        let entity = entities[0];
        let mut host = ScriptHost::new();
        let id = host
            .attach(
                &world,
                entity,
                script(
                    r#"
                        return {
                            start = function(self) self.value = 3 end,
                            update = function(self, dt, engine)
                                engine.components.set(engine.entity, "test.script_host_counter", { value = self.value })
                            end
                        }
                    "#,
                ),
            )
            .expect("attach original script");
        assert!(host.start_all(&mut world).is_empty());
        assert!(host.update_all(&mut world, 0.016).is_empty());
        assert_eq!(world.get::<Counter>(entity), Some(&Counter { value: 3 }));

        host.reload(
            &mut world,
            id,
            r#"
                return {
                    start = function(self, engine)
                        self.value = 10
                        engine.components.set(engine.entity, "test.script_host_counter", { value = self.value })
                    end,
                    update = function(self, dt, engine)
                        self.value = self.value + 1
                        engine.components.set(engine.entity, "test.script_host_counter", { value = self.value })
                    end
                }
            "#,
            ScriptConfig::default(),
        )
        .expect("reload with fresh script state");

        assert_eq!(host.attached_entity(id), Some(entity));
        assert_eq!(host.script_state(id), Some(crate::ScriptState::Started));
        assert_eq!(world.get::<Counter>(entity), Some(&Counter { value: 10 }));
        assert!(host.update_all(&mut world, 0.016).is_empty());
        assert_eq!(world.get::<Counter>(entity), Some(&Counter { value: 11 }));
    }

    #[test]
    fn failed_fresh_reload_keeps_shutdown_attachment_for_inspection_and_retry() {
        let (mut world, entities) = world_with_entities(1);
        let entity = entities[0];
        let mut host = ScriptHost::new();
        let id = host
            .attach(
                &world,
                entity,
                script("return { shutdown = function(self) self.stopped = true end }"),
            )
            .expect("attach script");
        assert!(host.start_all(&mut world).is_empty());

        assert!(matches!(
            host.reload(&mut world, id, "return 42", ScriptConfig::default(),),
            Err(ScriptHostError::Script(
                crate::ScriptError::MissingScriptTable { .. }
            ))
        ));
        assert_eq!(host.len(), 1);
        assert_eq!(host.attached_entity(id), Some(entity));
        assert_eq!(host.script_state(id), Some(crate::ScriptState::Shutdown));

        host.reload(&mut world, id, "return {}", ScriptConfig::default())
            .expect("retry reload from retained shutdown attachment");
        assert_eq!(host.script_state(id), Some(crate::ScriptState::Started));
    }

    #[test]
    fn reload_with_state_preserves_attachment_identity_world_and_component_registry() {
        let (mut world, entities) = world_with_entities(1);
        let entity = entities[0];
        let mut host = ScriptHost::new();
        let instance = script(
            r#"
                return {
                    start = function(self, engine)
                        self.value = engine.components.get(engine.entity, "test.script_host_counter").value
                    end,
                    update = function(self, dt, engine) self.value = self.value + 5 end,
                    save_state = function(self) return { value = self.value } end
                }
            "#,
        );
        let id = host.attach(&world, entity, instance).expect("attach");
        assert!(host.start_all(&mut world).is_empty());
        assert!(host.update_all(&mut world, 0.016).is_empty());
        assert_eq!(host.attached_entity(id), Some(entity));

        host.reload_with_state(
            &mut world,
            id,
            r#"
                return {
                    restore_state = function(self, state) self.value = state.value end,
                    start = function(self, engine)
                        engine.components.set(engine.entity, "test.script_host_counter", { value = self.value })
                    end,
                    update = function(self, dt, engine)
                        self.value = self.value + 1
                        engine.components.set(engine.entity, "test.script_host_counter", { value = self.value })
                    end
                }
            "#,
            ScriptConfig::default(),
        )
        .expect("reload attached script with state");

        assert_eq!(host.attached_entity(id), Some(entity));
        assert_eq!(host.script_state(id), Some(crate::ScriptState::Started));
        assert_eq!(world.get::<Counter>(entity), Some(&Counter { value: 5 }));
        assert!(host.update_all(&mut world, 0.016).is_empty());
        assert_eq!(world.get::<Counter>(entity), Some(&Counter { value: 6 }));
    }

    #[test]
    fn despawned_entity_automatically_detaches_its_scripts() {
        let (mut world, entities) = world_with_entities(1);
        let mut host = ScriptHost::new();
        host.attach(&world, entities[0], script("return {}"))
            .expect("attach");
        assert!(host.start_all(&mut world).is_empty());
        world
            .despawn(entities[0])
            .expect("despawn attachment target");
        assert!(host.update_all(&mut world, 0.016).is_empty());
        assert!(host.is_empty());
    }

    #[test]
    fn attachment_rejects_stale_entities_and_non_loaded_instances() {
        let (mut world, entities) = world_with_entities(1);
        let mut host = ScriptHost::new();
        let stale = entities[0];
        world.despawn(stale).expect("despawn");
        assert!(matches!(
            host.attach(&world, stale, script("return {}")),
            Err(ScriptHostError::StaleEntity(_))
        ));

        let mut started = script("return {}");
        started.start().expect("start without host");
        let other = world.spawn().expect("spawn another");
        assert!(matches!(
            host.attach(&world, other, started),
            Err(ScriptHostError::InvalidScriptState(_))
        ));
    }

    #[test]
    fn despawning_attachment_stops_later_scripts_on_that_entity() {
        let (mut world, entities) = world_with_entities(1);
        let mut host = ScriptHost::new();
        host.attach(
                &world,
                entities[0],
                script("return { update = function(self, dt, engine) engine.entities.destroy(engine.entity) end }"),
            ).expect("attach destroyer");
        host.attach(
            &world,
            entities[0],
            script("return { update = function() error('must not run after despawn') end }"),
        )
        .expect("attach observer");
        assert!(host.start_all(&mut world).is_empty());
        assert!(host.update_all(&mut world, 0.016).is_empty());
        assert!(host.is_empty());
        assert!(!world.is_alive(entities[0]));
    }

    #[test]
    fn detach_runs_shutdown_and_removes_attachment_only_after_success() {
        let (mut world, entities) = world_with_entities(1);
        let entity = entities[0];
        let mut host = ScriptHost::new();
        let instance = script(
            r#"
                return {
                    shutdown = function(self, engine)
                        engine.components.set(engine.entity, "test.script_host_counter", { value = 14 })
                    end
                }
            "#,
        );
        let id = host.attach(&world, entity, instance).expect("attach");
        assert!(host.start_all(&mut world).is_empty());
        host.detach(&mut world, id).expect("detach");
        assert!(host.is_empty());
        assert_eq!(world.get::<Counter>(entity), Some(&Counter { value: 14 }));
    }

    #[test]
    fn host_fixed_update_shutdown_and_state_queries_cover_full_lifecycle() {
        let (mut world, entities) = world_with_entities(1);
        let entity = entities[0];
        let mut host = ScriptHost::new();
        let id = host.attach(
            &world,
            entity,
            script(r#"
                return {
                    fixed_update = function(self, dt, engine)
                        engine.components.set(engine.entity, "test.script_host_counter", { value = 6 })
                    end,
                    shutdown = function(self, engine)
                        engine.components.set(engine.entity, "test.script_host_counter", { value = 11 })
                    end
                }
            "#),
        ).expect("attach");
        assert_eq!(host.len(), 1);
        assert!(id.get() > 0);
        assert_eq!(host.script_state(id), Some(crate::ScriptState::Loaded));
        assert!(host.start_all(&mut world).is_empty());
        assert_eq!(host.script_state(id), Some(crate::ScriptState::Started));
        assert!(host.fixed_update_all(&mut world, 0.02).is_empty());
        assert_eq!(world.get::<Counter>(entity), Some(&Counter { value: 6 }));
        assert!(host.shutdown_all(&mut world).is_empty());
        assert_eq!(host.script_state(id), Some(crate::ScriptState::Shutdown));
        assert_eq!(world.get::<Counter>(entity), Some(&Counter { value: 11 }));
        assert!(host.shutdown_all(&mut world).is_empty());
    }

    #[test]
    fn failed_shutdown_keeps_attachment_available_for_retry() {
        let (mut world, entities) = world_with_entities(1);
        let mut host = ScriptHost::new();
        let id = host
            .attach(
                &world,
                entities[0],
                script("return { shutdown = function() error('shutdown failed') end }"),
            )
            .expect("attach");
        assert!(host.start_all(&mut world).is_empty());
        let diagnostics = host.shutdown_all(&mut world);
        assert_eq!(diagnostics.len(), 1);
        assert_eq!(host.script_state(id), Some(crate::ScriptState::Started));
        assert_eq!(host.len(), 1);
        assert!(matches!(
            host.detach(&mut world, id),
            Err(ScriptHostError::Script(_))
        ));
        assert_eq!(host.len(), 1);
    }

    #[test]
    fn host_reports_unknown_attachments_and_identifier_exhaustion() {
        let (mut world, entities) = world_with_entities(1);
        let mut host = ScriptHost::new();
        assert!(matches!(
            host.detach(&mut world, ScriptId(99)),
            Err(ScriptHostError::UnknownScript(_))
        ));
        host.next_id = u64::MAX;
        assert!(matches!(
            host.attach(&world, entities[0], script("return {}")),
            Err(ScriptHostError::IdExhausted)
        ));
        assert!(host.is_empty());
    }
}

#[cfg(test)]
mod attached_entity_api_tests {
    use super::ScriptHost;
    use crate::{ScriptConfig, ScriptInstance};
    use z_ideal_scene::World;

    #[test]
    fn attached_script_can_use_its_scoped_entity_handle() {
        let mut world = World::new();
        let entity = world.spawn().expect("spawn attached entity");
        let instance = ScriptInstance::load(
            "attached_entity.lua",
            r#"
                return {
                    start = function(self, engine)
                        assert(engine.entity ~= nil)
                        engine.entities.destroy(engine.entity)
                    end
                }
            "#,
            ScriptConfig::default(),
        )
        .expect("load script");

        let mut host = ScriptHost::new();
        let id = host
            .attach(&world, entity, instance)
            .expect("attach script");
        assert_eq!(host.attached_entity(id), Some(entity));
        assert!(host.start_all(&mut world).is_empty());
        assert!(!world.is_alive(entity));
    }
}
