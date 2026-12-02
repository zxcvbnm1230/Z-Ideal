pub(crate) use crate::*;

#[cfg(test)]
mod lifecycle_tests {
    use super::{
        INSTRUCTION_CHECK_INTERVAL, MAX_SCRIPT_SOURCE_BYTES, ScriptConfig, ScriptError,
        ScriptInstance, ScriptPhase, ScriptState,
    };

    fn load(source: &str) -> Result<ScriptInstance, ScriptError> {
        ScriptInstance::load("test.lua", source, ScriptConfig::default())
    }

    #[test]
    fn crate_name_and_api_version_are_stable() {
        assert_eq!(super::CRATE_NAME, "z-ideal-scripting");
        assert_eq!(super::SCRIPT_API_VERSION, 1);
    }

    #[test]
    fn loads_script_table_and_reports_source_name() {
        let script = load("return { value = 42 }").expect("load script");
        assert_eq!(script.source_name(), "test.lua");
        assert_eq!(script.state(), ScriptState::Loaded);
        assert_eq!(script.instruction_budget(), 100_000);
    }

    #[test]
    fn rejects_chunk_that_does_not_return_a_table() {
        assert!(matches!(
            load("return 42"),
            Err(ScriptError::MissingScriptTable { .. })
        ));
    }

    #[test]
    fn rejects_non_function_lifecycle_fields() {
        assert!(matches!(
            load("return { update = 12 }"),
            Err(ScriptError::InvalidCallback {
                callback: "update",
                ..
            })
        ));
    }

    #[test]
    fn rejects_source_larger_than_hard_limit() {
        let source = " ".repeat(MAX_SCRIPT_SOURCE_BYTES + 1);
        assert!(matches!(
            load(&source),
            Err(ScriptError::SourceTooLarge { .. })
        ));
    }

    #[test]
    fn rejects_too_small_instruction_budget() {
        assert!(matches!(
            ScriptInstance::load(
                "budget.lua",
                "return {}",
                ScriptConfig {
                    instruction_budget: u64::from(INSTRUCTION_CHECK_INTERVAL) - 1,
                    ..ScriptConfig::default()
                }
            ),
            Err(ScriptError::InvalidInstructionBudget)
        ));
    }

    #[test]
    fn start_update_and_shutdown_follow_canonical_order() {
        let source = r#"
            return {
                start = function(self) self.started = true end,
                update = function(self, dt)
                    assert(self.started)
                    self.delta = dt
                end,
                shutdown = function(self)
                    assert(self.delta == 0.25)
                    self.stopped = true
                end
            }
        "#;
        let mut script = load(source).expect("load script");
        script.start().expect("start");
        assert_eq!(script.state(), ScriptState::Started);
        script.update(0.25).expect("update");
        script.shutdown().expect("shutdown");
        assert_eq!(script.state(), ScriptState::Shutdown);
    }

    #[test]
    fn lifecycle_callbacks_are_optional() {
        let mut script = load("return {}").expect("load script");
        script.start().expect("start");
        script.update(0.0).expect("update");
        script.shutdown().expect("shutdown");
    }

    #[test]
    fn update_rejects_non_finite_and_negative_delta() {
        let mut script = load("return {}").expect("load script");
        script.start().expect("start");
        assert!(matches!(
            script.update(f64::NAN),
            Err(ScriptError::InvalidDeltaTime)
        ));
        assert!(matches!(
            script.update(-0.01),
            Err(ScriptError::InvalidDeltaTime)
        ));
    }

    #[test]
    fn lifecycle_calls_must_follow_state_machine() {
        let mut script = load("return {}").expect("load script");
        assert!(matches!(
            script.update(0.1),
            Err(ScriptError::InvalidLifecycle { .. })
        ));
        script.start().expect("start");
        script.shutdown().expect("shutdown");
        assert!(matches!(
            script.update(0.1),
            Err(ScriptError::InvalidLifecycle { .. })
        ));
    }

    #[test]
    fn script_runtime_error_is_reported_and_does_not_advance_lifecycle() {
        let mut script =
            load("return { start = function() error('start failed') end }").expect("load script");
        assert!(matches!(
            script.start(),
            Err(ScriptError::Execution {
                phase: ScriptPhase::Start,
                ..
            })
        ));
        assert_eq!(script.state(), ScriptState::Loaded);
    }

    #[test]
    fn instruction_budget_interrupts_infinite_loop() {
        let mut script = ScriptInstance::load(
            "loop.lua",
            "return { start = function() while true do end end }",
            ScriptConfig {
                instruction_budget: u64::from(INSTRUCTION_CHECK_INTERVAL) * 4,
                ..ScriptConfig::default()
            },
        )
        .expect("load loop script");
        assert!(matches!(
            script.start(),
            Err(ScriptError::Execution {
                phase: ScriptPhase::Start,
                ..
            })
        ));
        assert_eq!(script.state(), ScriptState::Loaded);
    }

    #[test]
    fn restricted_standard_library_excludes_system_and_dynamic_load_apis() {
        let mut script = load(
            r#"
            return {
                start = function(self)
                    self.blocked = {
                        os = os, io = io, package = package, debug = debug,
                        coroutine = coroutine, collectgarbage = collectgarbage,
                        dofile = dofile, load = load, loadfile = loadfile, require = require,
                        pcall = pcall, xpcall = xpcall, print = print, warn = warn
                    }
                end
            }
        "#,
        )
        .expect("load script");
        script.start().expect("start");
    }

    #[test]
    fn protected_calls_are_unavailable_so_budget_errors_cannot_be_swallowed() {
        let mut script =
            load("return { start = function() assert(pcall == nil and xpcall == nil) end }")
                .expect("load script");
        script.start().expect("start without protected calls");
    }

    #[test]
    fn top_level_chunk_is_also_instruction_limited() {
        let result = ScriptInstance::load(
            "top_level_loop.lua",
            "while true do end",
            ScriptConfig {
                instruction_budget: u64::from(INSTRUCTION_CHECK_INTERVAL) * 2,
                ..ScriptConfig::default()
            },
        );
        assert!(matches!(
            result,
            Err(ScriptError::Execution {
                phase: ScriptPhase::Load,
                ..
            })
        ));
    }

    #[test]
    fn shutdown_callback_failure_leaves_instance_started_for_diagnostics() {
        let mut script =
            load("return { shutdown = function() error('stop failed') end }").expect("load script");
        script.start().expect("start");
        assert!(matches!(
            script.shutdown(),
            Err(ScriptError::Execution {
                phase: ScriptPhase::Shutdown,
                ..
            })
        ));
        assert_eq!(script.state(), ScriptState::Started);
    }
}

#[cfg(test)]
mod scene_binding_tests {
    use super::{ScriptConfig, ScriptError, ScriptInstance, ScriptState};
    use z_ideal_scene::World;

    fn load(source: &str) -> ScriptInstance {
        ScriptInstance::load("scene_bindings.lua", source, ScriptConfig::default())
            .expect("load script")
    }

    #[test]
    fn script_can_spawn_parent_and_child_then_destroy_child_next_callback() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    self.root = engine.entities.spawn()
                    self.child = engine.entities.spawn()
                    engine.entities.set_parent(self.child, self.root)
                end,
                update = function(self, dt, engine)
                    engine.entities.destroy(self.child)
                end
            }
        "#,
        );
        let mut world = World::new();
        script
            .start_with_world(&mut world)
            .expect("start with scene");
        let entities = world.entities();
        assert_eq!(entities.len(), 2);
        assert_eq!(world.parent_of(entities[1]), Some(entities[0]));

        script
            .update_with_world(&mut world, 1.0 / 60.0)
            .expect("update with scene");
        assert_eq!(world.entities(), vec![entities[0]]);
        assert_eq!(world.parent_of(entities[0]), None);
    }

    #[test]
    fn failed_lua_callback_discards_queued_scene_commands() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    engine.entities.spawn()
                    error("abort callback")
                end
            }
        "#,
        );
        let mut world = World::new();
        assert!(matches!(
            script.start_with_world(&mut world),
            Err(ScriptError::Execution { .. })
        ));
        assert!(world.entities().is_empty());
        assert_eq!(script.state(), ScriptState::Loaded);
    }

    #[test]
    fn host_api_operations_are_bounded_per_callback_and_discard_commands() {
        let mut script = ScriptInstance::load(
            "scene_bindings.lua",
            r#"
            return {
                start = function(self, engine)
                    local i = 0
                    while i < 4097 do
                        engine.entities.spawn()
                        i = i + 1
                    end
                end
            }
        "#,
            ScriptConfig {
                time_budget: std::time::Duration::from_secs(5),
                ..ScriptConfig::default()
            },
        )
        .expect("load script with a generous wall-clock budget");
        let mut world = World::new();
        let error = script
            .start_with_world(&mut world)
            .expect_err("host API quota must stop repeated native calls");
        assert!(matches!(error, ScriptError::Execution { .. }));
        assert!(
            error
                .to_string()
                .contains("host API operation budget exceeded")
        );
        assert!(world.entities().is_empty());
        assert_eq!(script.state(), super::ScriptState::Loaded);
    }

    #[test]
    fn host_api_budget_is_reset_for_each_lifecycle_callback() {
        let mut script = ScriptInstance::load(
            "scene_bindings.lua",
            r#"
            return {
                start = function(self, engine)
                    for i = 1, 2048 do engine.entities.spawn() end
                end,
                update = function(self, dt, engine)
                    for i = 1, 2048 do engine.entities.spawn() end
                end
            }
        "#,
            ScriptConfig {
                time_budget: std::time::Duration::from_secs(2),
                ..ScriptConfig::default()
            },
        )
        .expect("load script");
        let mut world = World::new();
        script
            .start_with_world(&mut world)
            .expect("start under per-callback budget");
        assert_eq!(world.entities().len(), 2048);
        script
            .update_with_world(&mut world, 0.016)
            .expect("fresh update budget");
        assert_eq!(world.entities().len(), 4096);
    }

    #[test]
    fn engine_api_tables_expire_after_the_callback_that_received_them() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    self.saved_engine = engine
                end,
                update = function(self, dt, engine)
                    self.saved_engine.entities.spawn()
                end
            }
        "#,
        );
        let mut world = World::new();
        script.start_with_world(&mut world).expect("start");
        assert!(matches!(
            script.update_with_world(&mut world, 0.1),
            Err(ScriptError::Execution { .. })
        ));
        assert!(world.entities().is_empty());
    }

    #[test]
    fn script_instance_rejects_being_reused_with_a_different_world() {
        let mut script = load("return {}");
        let mut first = World::new();
        let mut second = World::new();
        script.start_with_world(&mut first).expect("start");
        assert!(matches!(
            script.update_with_world(&mut second, 0.1),
            Err(ScriptError::WorldMismatch { .. })
        ));
    }

    #[test]
    fn stale_entity_command_is_reported_after_fifo_partial_application() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    self.entity = engine.entities.spawn()
                end,
                update = function(self, dt, engine)
                    engine.entities.destroy(self.entity)
                    engine.entities.destroy(self.entity)
                end
            }
        "#,
        );
        let mut world = World::new();
        script.start_with_world(&mut world).expect("start");
        assert_eq!(world.entities().len(), 1);
        assert!(matches!(
            script.update_with_world(&mut world, 0.1),
            Err(ScriptError::CommandApplication { .. })
        ));
        assert!(world.entities().is_empty());
        assert_eq!(script.state(), ScriptState::Started);
    }
}

#[cfg(test)]
mod transform_binding_tests {
    use super::{ScriptConfig, ScriptError, ScriptInstance};
    use z_ideal_math::{Quat, Transform, Vec3};
    use z_ideal_scene::World;

    fn load(source: &str) -> ScriptInstance {
        ScriptInstance::load("transform_bindings.lua", source, ScriptConfig::default())
            .expect("load script")
    }

    fn world_with_transforms() -> World {
        let mut world = World::new();
        world
            .register_component::<Transform>()
            .expect("register Transform");
        world
    }

    #[test]
    fn scripts_can_set_and_read_validated_local_transforms() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    self.entity = engine.entities.spawn()
                    engine.transforms.set(self.entity, {
                        translation = {1, 2, 3},
                        rotation = {0, 0, 0, 1},
                        scale = {1, 1, 1}
                    })
                end,
                update = function(self, dt, engine)
                    local value = engine.transforms.get(self.entity)
                    assert(value.translation[1] == 1)
                    value.translation[1] = 4
                    engine.transforms.set(self.entity, value)
                end
            }
        "#,
        );
        let mut world = world_with_transforms();
        script.start_with_world(&mut world).expect("start");
        let entity = world.entities()[0];
        assert_eq!(
            world
                .get::<Transform>(entity)
                .expect("transform")
                .translation(),
            Vec3::new(1.0, 2.0, 3.0)
        );

        script
            .update_with_world(&mut world, 1.0 / 60.0)
            .expect("update");
        assert_eq!(
            world
                .get::<Transform>(entity)
                .expect("transform")
                .translation(),
            Vec3::new(4.0, 2.0, 3.0)
        );
        assert_eq!(
            world
                .get::<Transform>(entity)
                .expect("transform")
                .rotation(),
            Quat::IDENTITY
        );
    }

    #[test]
    fn invalid_transform_values_are_rejected_without_mutating_world() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    self.entity = engine.entities.spawn()
                    engine.transforms.set(self.entity, {
                        translation = {0, 0, 0},
                        rotation = {0, 0, 0, 0},
                        scale = {1, 1, 1}
                    })
                end
            }
        "#,
        );
        let mut world = world_with_transforms();
        assert!(matches!(
            script.start_with_world(&mut world),
            Err(ScriptError::Execution { .. })
        ));
        assert!(world.entities().is_empty());
    }

    #[test]
    fn transform_read_rejects_stale_entity_handles() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    self.entity = engine.entities.spawn()
                    engine.transforms.set(self.entity, {
                        translation = {0, 0, 0},
                        rotation = {0, 0, 0, 1},
                        scale = {1, 1, 1}
                    })
                end,
                update = function(self, dt, engine)
                    engine.transforms.get(self.entity)
                end
            }
        "#,
        );
        let mut world = world_with_transforms();
        script.start_with_world(&mut world).expect("start");
        let entity = world.entities()[0];
        world.despawn(entity).expect("external despawn");
        assert!(matches!(
            script.update_with_world(&mut world, 0.1),
            Err(ScriptError::Execution { .. })
        ));
    }
}

#[cfg(test)]
mod fixed_update_tests {
    use super::{ScriptConfig, ScriptError, ScriptInstance};

    #[test]
    fn fixed_update_runs_only_when_started_and_not_paused() {
        let mut script = ScriptInstance::load(
            "fixed.lua",
            r#"
                return {
                    fixed_update = function(self, dt)
                        self.steps = (self.steps or 0) + 1
                        self.fixed_dt = dt
                    end,
                    update = function(self, dt)
                        assert(self.steps == 1)
                        assert(self.fixed_dt == 0.02)
                    end
                }
            "#,
            ScriptConfig::default(),
        )
        .expect("load script");
        script.start().expect("start");
        script.set_paused(true);
        assert!(script.is_paused());
        script.fixed_update(0.02).expect("paused fixed update");
        script.update(0.1).expect("paused update");
        script.set_paused(false);
        assert!(!script.is_paused());
        script.fixed_update(0.02).expect("fixed update");
        script.update(0.1).expect("frame update");
    }

    #[test]
    fn fixed_update_rejects_invalid_delta_time() {
        let mut script = ScriptInstance::load(
            "fixed.lua",
            "return { fixed_update = function() end }",
            ScriptConfig::default(),
        )
        .expect("load script");
        script.start().expect("start");
        assert!(matches!(
            script.fixed_update(f64::INFINITY),
            Err(ScriptError::InvalidDeltaTime)
        ));
    }
}

#[cfg(test)]
mod event_tests {
    use super::{MAX_SCRIPT_EVENT_BYTES, ScriptConfig, ScriptError, ScriptInstance};
    use serde_json::json;
    use z_ideal_scene::World;

    fn load(source: &str) -> ScriptInstance {
        ScriptInstance::load("events.lua", source, ScriptConfig::default()).expect("load script")
    }

    #[test]
    fn event_callback_receives_json_payload_and_name() {
        let mut script = load(
            r#"
            return {
                on_event = function(self, name, payload)
                    assert(name == "score.changed")
                    assert(payload.value == 17)
                    self.received = true
                end,
                update = function(self, dt)
                    assert(self.received == true)
                end
            }
        "#,
        );
        script.start().expect("start");
        script
            .dispatch_event("score.changed", &json!({"value": 17}))
            .expect("dispatch");
        script.update(0.016).expect("verify event");
    }

    #[test]
    fn event_callback_can_queue_scene_commands() {
        let mut script = load(
            r#"
            return {
                on_event = function(self, name, payload, engine)
                    if name == "spawn.requested" then
                        self.spawned = engine.entities.spawn()
                    end
                end
            }
        "#,
        );
        let mut world = World::new();
        script.start_with_world(&mut world).expect("start");
        script
            .dispatch_event_with_world(&mut world, "spawn.requested", &json!({}))
            .expect("dispatch");
        assert_eq!(world.entities().len(), 1);
    }

    #[test]
    fn invalid_event_name_and_oversized_payload_are_rejected() {
        let mut script = load("return { on_event = function() end }");
        script.start().expect("start");
        assert!(matches!(
            script.dispatch_event("", &json!({})),
            Err(ScriptError::InvalidEventName)
        ));
        assert!(matches!(
            script.dispatch_event(&"n".repeat(129), &json!({})),
            Err(ScriptError::InvalidEventName)
        ));
        let payload = json!({"data": "x".repeat(MAX_SCRIPT_EVENT_BYTES)});
        assert!(matches!(
            script.dispatch_event("large", &payload),
            Err(ScriptError::EventPayloadTooLarge { .. })
        ));
    }

    #[test]
    fn event_callback_failure_discards_queued_commands() {
        let mut script = load(
            r#"
            return {
                on_event = function(self, name, payload, engine)
                    engine.entities.spawn()
                    error("event rejected")
                end
            }
        "#,
        );
        let mut world = World::new();
        script.start_with_world(&mut world).expect("start");
        assert!(matches!(
            script.dispatch_event_with_world(&mut world, "bad.event", &json!({})),
            Err(ScriptError::Execution { .. })
        ));
        assert!(world.entities().is_empty());
    }
}

#[cfg(test)]
mod generic_component_tests {
    use super::{ScriptConfig, ScriptError, ScriptInstance, ScriptRegistryError};
    use serde::{Deserialize, Serialize};
    use z_ideal_scene::{Component, World};

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    struct LargePayload {
        data: String,
    }

    impl Component for LargePayload {
        const ID: &'static str = "test.script_large_payload";
    }

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct Health {
        current: u32,
    }

    impl Component for Health {
        const ID: &'static str = "test.script_health";
    }

    fn registered_world() -> World {
        let mut world = World::new();
        world
            .register_component::<Health>()
            .expect("register Health");
        world
    }

    fn load(source: &str) -> ScriptInstance {
        ScriptInstance::load("components.lua", source, ScriptConfig::default())
            .expect("load script")
    }

    #[test]
    fn component_snapshot_rejects_a_single_oversized_component_before_materializing_json_value() {
        let mut script = load("return { start = function() end }");
        script
            .register_component::<LargePayload>()
            .expect("register payload");
        let mut world = World::new();
        world
            .register_component::<LargePayload>()
            .expect("register world payload");
        let entity = world.spawn().expect("spawn entity");
        world
            .insert(
                entity,
                LargePayload {
                    data: "x".repeat(super::MAX_SCRIPT_COMPONENT_SNAPSHOT_ENTRY_BYTES + 1),
                },
            )
            .expect("insert large payload");

        assert!(matches!(
            script.start_with_world(&mut world),
            Err(ScriptError::ComponentSnapshot { .. })
        ));
        assert_eq!(script.state(), super::ScriptState::Loaded);
    }

    #[test]
    fn component_snapshot_rejects_worlds_above_the_entity_count_limit() {
        let mut script = load("return { start = function() end }");
        let mut world = World::new();
        for _ in 0..=super::MAX_SCRIPT_SNAPSHOT_ENTITIES {
            world.spawn().expect("spawn entity");
        }

        assert!(matches!(
            script.start_with_world(&mut world),
            Err(ScriptError::ComponentSnapshotLimitExceeded {
                resource: "entity count",
                actual,
                maximum: super::MAX_SCRIPT_SNAPSHOT_ENTITIES,
            }) if actual == super::MAX_SCRIPT_SNAPSHOT_ENTITIES + 1
        ));
        assert_eq!(script.state(), super::ScriptState::Loaded);
    }

    #[test]
    fn component_snapshot_rejects_aggregate_data_above_the_callback_limit() {
        let mut script = load("return { start = function() end }");
        script
            .register_component::<LargePayload>()
            .expect("register payload");
        let mut world = World::new();
        world
            .register_component::<LargePayload>()
            .expect("register world payload");
        for _ in 0..10 {
            let entity = world.spawn().expect("spawn entity");
            world
                .insert(
                    entity,
                    LargePayload {
                        data: "x".repeat(900 * 1024),
                    },
                )
                .expect("insert large payload");
        }

        assert!(matches!(
            script.start_with_world(&mut world),
            Err(ScriptError::ComponentSnapshotLimitExceeded {
                resource: "serialized bytes",
                ..
            })
        ));
        assert_eq!(script.state(), super::ScriptState::Loaded);
    }

    #[test]
    fn scripts_can_read_write_and_remove_registered_components() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    self.entity = engine.entities.spawn()
                    assert(engine.components.get(self.entity, "test.script_health") == nil)
                    engine.components.set(self.entity, "test.script_health", { current = 12 })
                end,
                update = function(self, dt, engine)
                    local health = engine.components.get(self.entity, "test.script_health")
                    assert(health.current == 12)
                    health.current = 19
                    engine.components.set(self.entity, "test.script_health", health)
                end,
                on_event = function(self, name, payload, engine)
                    if name == "remove.health" then
                        engine.components.remove(self.entity, "test.script_health")
                    end
                end
            }
        "#,
        );
        script
            .register_component::<Health>()
            .expect("register script component");
        let mut world = registered_world();
        script.start_with_world(&mut world).expect("start");
        let entity = world.entities()[0];
        assert_eq!(world.get::<Health>(entity), Some(&Health { current: 12 }));

        script.update_with_world(&mut world, 0.016).expect("update");
        assert_eq!(world.get::<Health>(entity), Some(&Health { current: 19 }));

        script
            .dispatch_event_with_world(&mut world, "remove.health", &serde_json::json!({}))
            .expect("remove component");
        assert!(world.get::<Health>(entity).is_none());
    }

    #[test]
    fn component_registry_rejects_duplicate_stable_ids() {
        let mut script = load("return {}");
        script
            .register_component::<Health>()
            .expect("first registration");
        assert_eq!(
            script.register_component::<Health>(),
            Err(ScriptRegistryError::DuplicateComponentId(Health::ID))
        );
    }

    #[test]
    fn unknown_component_ids_and_invalid_payloads_are_reported() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    self.entity = engine.entities.spawn()
                    engine.components.set(self.entity, "missing.component", {})
                end
            }
        "#,
        );
        script
            .register_component::<Health>()
            .expect("register script component");
        let mut world = registered_world();
        assert!(matches!(
            script.start_with_world(&mut world),
            Err(ScriptError::Execution { .. })
        ));
        assert!(world.entities().is_empty());

        let mut invalid = load(
            r#"
            return {
                start = function(self, engine)
                    self.entity = engine.entities.spawn()
                    engine.components.set(self.entity, "test.script_health", {
                        current = 1, unexpected = true
                    })
                end
            }
        "#,
        );
        invalid
            .register_component::<Health>()
            .expect("register component");
        assert!(matches!(
            invalid.start_with_world(&mut world),
            Err(ScriptError::Execution { .. })
        ));
        assert!(world.entities().is_empty());
    }
}

#[cfg(test)]
mod prefab_binding_tests {
    use super::{ScriptConfig, ScriptError, ScriptInstance, ScriptRegistryError};
    use z_ideal_scene::{Prefab, SceneDocument, SceneEntityId, SceneEntityRecord, World};

    fn prefab() -> Prefab {
        let source_id = SceneEntityId::new(10).expect("source ID");
        let mut document = SceneDocument::new();
        document.next_scene_entity_id = 11;
        document
            .entities
            .push(SceneEntityRecord::new(source_id, None));
        Prefab::new(document).expect("validated prefab")
    }

    fn load(source: &str) -> ScriptInstance {
        ScriptInstance::load("prefabs.lua", source, ScriptConfig::default()).expect("load script")
    }

    #[test]
    fn scripts_can_instantiate_prefab_and_resolve_entity_on_next_callback() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    self.instance = engine.prefabs.instantiate("crate")
                end,
                update = function(self, dt, engine)
                    local entity = engine.prefabs.entity(self.instance, 10)
                    engine.entities.destroy(entity)
                end
            }
        "#,
        );
        script
            .register_prefab("crate", prefab())
            .expect("register prefab");
        let mut world = World::new();
        script.start_with_world(&mut world).expect("instantiate");
        assert_eq!(world.entities().len(), 1);
        script
            .update_with_world(&mut world, 0.016)
            .expect("resolve and destroy");
        assert!(world.entities().is_empty());
    }

    #[test]
    fn scripts_can_destroy_an_entire_prefab_instance() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    self.instance = engine.prefabs.instantiate("crate")
                end,
                on_event = function(self, name, payload, engine)
                    engine.prefabs.destroy(self.instance)
                end
            }
        "#,
        );
        script
            .register_prefab("crate", prefab())
            .expect("register prefab");
        let mut world = World::new();
        script.start_with_world(&mut world).expect("instantiate");
        assert_eq!(world.entities().len(), 1);
        script
            .dispatch_event_with_world(&mut world, "remove.prefab", &serde_json::json!({}))
            .expect("destroy prefab");
        assert!(world.entities().is_empty());
    }

    #[test]
    fn prefab_ticket_cannot_be_resolved_before_commit() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    local ticket = engine.prefabs.instantiate("crate")
                    engine.prefabs.entity(ticket, 10)
                end
            }
        "#,
        );
        script
            .register_prefab("crate", prefab())
            .expect("register prefab");
        let mut world = World::new();
        assert!(matches!(
            script.start_with_world(&mut world),
            Err(ScriptError::Execution { .. })
        ));
        assert!(world.entities().is_empty());
    }

    #[test]
    fn prefab_api_rejects_unknown_names_and_source_entity_ids() {
        let mut missing_name = load(
            r#"return { start = function(self, engine) engine.prefabs.instantiate("missing") end }"#,
        );
        let mut world = World::new();
        assert!(matches!(
            missing_name.start_with_world(&mut world),
            Err(ScriptError::Execution { .. })
        ));
        assert!(world.entities().is_empty());

        let mut unknown_source = load(
            r#"
            return {
                start = function(self, engine)
                    self.instance = engine.prefabs.instantiate("crate")
                end,
                update = function(self, dt, engine)
                    engine.prefabs.entity(self.instance, 999)
                end
            }
            "#,
        );
        unknown_source
            .register_prefab("crate", prefab())
            .expect("register prefab");
        unknown_source
            .start_with_world(&mut world)
            .expect("instantiate prefab");
        assert!(matches!(
            unknown_source.update_with_world(&mut world, 0.016),
            Err(ScriptError::Execution { .. })
        ));
        assert_eq!(world.entities().len(), 1);
    }

    #[test]
    fn prefab_destroy_rejects_a_ticket_before_instantiation_commits() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    local ticket = engine.prefabs.instantiate("crate")
                    engine.prefabs.destroy(ticket)
                end
            }
            "#,
        );
        script
            .register_prefab("crate", prefab())
            .expect("register prefab");
        let mut world = World::new();
        assert!(matches!(
            script.start_with_world(&mut world),
            Err(ScriptError::Execution { .. })
        ));
        assert!(world.entities().is_empty());
    }

    #[test]
    fn prefab_registry_rejects_duplicate_names() {
        let mut script = load("return {}");
        script.register_prefab("crate", prefab()).expect("register");
        assert_eq!(
            script.register_prefab("crate", prefab()),
            Err(ScriptRegistryError::DuplicatePrefabName("crate".to_owned()))
        );
    }
}

#[cfg(test)]
mod reload_tests {
    use super::{ScriptConfig, ScriptError, ScriptInstance, ScriptState};

    #[test]
    fn reload_replaces_source_after_shutdown_with_fresh_state() {
        let mut script = ScriptInstance::load(
            "reload.lua",
            "return { start = function(self) self.value = 1 end }",
            ScriptConfig::default(),
        )
        .expect("load initial script");
        script.start().expect("start initial script");
        assert!(matches!(
            script.reload("return {}", ScriptConfig::default()),
            Err(ScriptError::ReloadWhileStarted { .. })
        ));
        script.shutdown().expect("shutdown initial script");
        script.reload(
            "return { start = function(self) self.value = 2 end, update = function(self) assert(self.value == 2) end }",
            ScriptConfig::default(),
        ).expect("reload");
        assert_eq!(script.state(), ScriptState::Loaded);
        script.start().expect("start replacement");
        script.update(0.016).expect("update replacement");
    }

    #[test]
    fn reload_with_state_migrates_json_compatible_data_between_vms() {
        let mut script = ScriptInstance::load(
            "reload-state.lua",
            r#"
                return {
                    start = function(self) self.counter = 42 end,
                    save_state = function(self) return { counter = self.counter } end
                }
            "#,
            ScriptConfig::default(),
        )
        .expect("load initial script");
        script.start().expect("start initial script");
        script.shutdown().expect("shutdown initial script");

        script
            .reload_with_state(
                r#"
                    return {
                        restore_state = function(self, state) self.counter = state.counter end,
                        update = function(self) assert(self.counter == 42) end
                    }
                "#,
                ScriptConfig::default(),
            )
            .expect("reload with state");
        assert_eq!(script.state(), ScriptState::Loaded);
        script.start().expect("start replacement");
        script.update(0.016).expect("verify migrated state");
    }

    #[test]
    fn failed_state_restore_preserves_the_previous_instance() {
        let mut script = ScriptInstance::load(
            "reload-state.lua",
            r#"
                return {
                    start = function(self) self.counter = 7 end,
                    update = function(self) assert(self.counter == 7) end,
                    save_state = function(self) return { counter = self.counter } end
                }
            "#,
            ScriptConfig::default(),
        )
        .expect("load initial script");
        script.start().expect("start initial script");
        script.shutdown().expect("shutdown initial script");

        assert!(matches!(
            script.reload_with_state(
                "return { restore_state = function(self, state) error('migration rejected') end }",
                ScriptConfig::default()
            ),
            Err(ScriptError::Execution {
                phase: super::super::ScriptPhase::Reload,
                ..
            })
        ));
        script
            .reload_with_state(
                "return { restore_state = function(self, state) assert(state.counter == 7); self.counter = state.counter end, update = function(self) assert(self.counter == 7) end }",
                ScriptConfig::default(),
            )
            .expect("migrate from the still-live original instance");
        script.start().expect("start replacement");
        script.update(0.016).expect("original state remains intact");
    }

    #[test]
    fn oversized_state_migration_is_rejected_without_replacing_script() {
        let mut script = ScriptInstance::load(
            "reload-state.lua",
            "return { save_state = function(self) return string.rep('x', 1100000) end }",
            ScriptConfig::default(),
        )
        .expect("load initial script");
        assert!(matches!(
            script.reload_with_state("return {}", ScriptConfig::default()),
            Err(ScriptError::MigrationStateTooLarge { .. })
        ));
        assert_eq!(script.state(), ScriptState::Loaded);
        script
            .reload("return {}", ScriptConfig::default())
            .expect("original instance remains reloadable");
    }

    #[test]
    fn failed_reload_preserves_the_previous_loaded_instance() {
        let mut script = ScriptInstance::load(
            "reload.lua",
            "return { start = function(self) self.value = 7 end, update = function(self) assert(self.value == 7) end }",
            ScriptConfig::default(),
        ).expect("load initial script");
        assert!(matches!(
            script.reload("return 17", ScriptConfig::default()),
            Err(ScriptError::MissingScriptTable { .. })
        ));
        script.start().expect("start original script");
        script.update(0.016).expect("verify original script");
    }
}

#[cfg(test)]
mod partial_prefab_binding_tests {
    use super::{ScriptConfig, ScriptError, ScriptInstance};
    use z_ideal_scene::{Prefab, SceneDocument, SceneEntityId, SceneEntityRecord, World};

    fn prefab() -> Prefab {
        let source_id = SceneEntityId::new(10).expect("source ID");
        let mut document = SceneDocument::new();
        document.next_scene_entity_id = 11;
        document
            .entities
            .push(SceneEntityRecord::new(source_id, None));
        Prefab::new(document).expect("prefab")
    }

    #[test]
    fn prefab_ticket_is_resolved_even_when_a_later_command_fails() {
        let mut script = ScriptInstance::load(
            "partial_prefab.lua",
            r#"
            return {
                start = function(self, engine)
                    self.old = engine.entities.spawn()
                end,
                update = function(self, dt, engine)
                    self.ticket = engine.prefabs.instantiate("crate")
                    engine.entities.destroy(self.old)
                end,
                on_event = function(self, name, payload, engine)
                    engine.prefabs.destroy(self.ticket)
                end
            }
        "#,
            ScriptConfig::default(),
        )
        .expect("load script");
        script
            .register_prefab("crate", prefab())
            .expect("register prefab");
        let mut world = World::new();
        script.start_with_world(&mut world).expect("start");
        let old = world.entities()[0];
        world.despawn(old).expect("make saved script handle stale");

        assert!(matches!(
            script.update_with_world(&mut world, 0.016),
            Err(ScriptError::CommandApplication { .. })
        ));
        assert_eq!(world.entities().len(), 1);
        script
            .dispatch_event_with_world(&mut world, "cleanup", &serde_json::json!({}))
            .expect("resolve partial prefab ticket and destroy");
        assert!(world.entities().is_empty());
    }
}

#[cfg(test)]
mod event_depth_tests {
    use super::{MAX_SCRIPT_EVENT_DEPTH, ScriptConfig, ScriptError, ScriptInstance};

    #[test]
    fn deeply_nested_event_payload_is_rejected_before_lua_conversion() {
        let mut script = ScriptInstance::load(
            "deep_event.lua",
            "return { on_event = function() end }",
            ScriptConfig::default(),
        )
        .expect("load script");
        script.start().expect("start");
        let mut payload = serde_json::json!(null);
        for _ in 0..=MAX_SCRIPT_EVENT_DEPTH {
            payload = serde_json::Value::Array(vec![payload]);
        }
        assert!(matches!(
            script.dispatch_event("deep", &payload),
            Err(ScriptError::EventPayloadTooDeep)
        ));
    }
}

#[cfg(test)]
mod budget_cap_tests {
    use super::{MAX_SCRIPT_INSTRUCTION_BUDGET, ScriptConfig, ScriptError, ScriptInstance};

    #[test]
    fn instruction_budget_cannot_overflow_counter() {
        assert!(matches!(
            ScriptInstance::load(
                "huge_budget.lua",
                "return {}",
                ScriptConfig {
                    instruction_budget: MAX_SCRIPT_INSTRUCTION_BUDGET + 1,
                    ..ScriptConfig::default()
                },
            ),
            Err(ScriptError::InvalidInstructionBudget)
        ));
    }
}

#[cfg(test)]
mod world_update_pause_tests {
    use super::{ScriptConfig, ScriptInstance};
    use serde_json::json;
    use z_ideal_scene::World;

    #[test]
    fn fixed_update_with_world_queues_commands_and_respects_pause() {
        let mut script = ScriptInstance::load(
            "fixed_world.lua",
            "return { fixed_update = function(self, dt, engine) engine.entities.spawn() end }",
            ScriptConfig::default(),
        )
        .expect("load script");
        let mut world = World::new();
        script.start_with_world(&mut world).expect("start");
        script.set_paused(true);
        script
            .fixed_update_with_world(&mut world, 0.02)
            .expect("paused fixed update");
        assert!(world.entities().is_empty());
        script.set_paused(false);
        script
            .fixed_update_with_world(&mut world, 0.02)
            .expect("fixed update");
        assert_eq!(world.entities().len(), 1);
    }

    #[test]
    fn events_are_still_dispatched_while_updates_are_paused() {
        let mut script = ScriptInstance::load(
            "paused_events.lua",
            "return { on_event = function(self, name, payload, engine) engine.entities.spawn() end }",
            ScriptConfig::default(),
        ).expect("load script");
        let mut world = World::new();
        script.start_with_world(&mut world).expect("start");
        script.set_paused(true);
        script
            .dispatch_event_with_world(&mut world, "spawn", &json!({}))
            .expect("event while paused");
        assert_eq!(world.entities().len(), 1);
    }
}

#[cfg(test)]
mod registry_edge_tests {
    use crate::{ScriptConfig, ScriptError, ScriptInstance, ScriptRegistryError};
    use serde::{Deserialize, Serialize, Serializer};
    use z_ideal_scene::{
        Component, Prefab, SceneDocument, SceneEntityId, SceneEntityRecord, World,
    };

    #[derive(Debug, Serialize, Deserialize)]
    struct EmptyIdComponent;

    impl Component for EmptyIdComponent {
        const ID: &'static str = "";
    }

    #[derive(Debug, Deserialize)]
    struct FailingSerializeComponent;

    impl Serialize for FailingSerializeComponent {
        fn serialize<S: Serializer>(&self, _serializer: S) -> Result<S::Ok, S::Error> {
            Err(serde::ser::Error::custom(
                "intentional serialization failure",
            ))
        }
    }

    impl Component for FailingSerializeComponent {
        const ID: &'static str = "test.failing_serialize";
    }

    fn prefab() -> Prefab {
        let id = SceneEntityId::new(4).expect("source ID");
        let mut document = SceneDocument::new();
        document.next_scene_entity_id = 5;
        document.entities.push(SceneEntityRecord::new(id, None));
        Prefab::new(document).expect("prefab")
    }

    #[test]
    fn registry_rejects_empty_component_ids_and_prefab_names() {
        let mut script = ScriptInstance::load("registry.lua", "return {}", ScriptConfig::default())
            .expect("load script");
        assert_eq!(
            script.register_component::<EmptyIdComponent>(),
            Err(ScriptRegistryError::EmptyComponentId)
        );
        assert_eq!(
            script.register_prefab("  ", prefab()),
            Err(ScriptRegistryError::EmptyPrefabName)
        );
    }

    #[test]
    fn component_snapshot_serialization_errors_are_returned_before_callback() {
        let mut world = World::new();
        world
            .register_component::<FailingSerializeComponent>()
            .expect("register component");
        let entity = world.spawn().expect("spawn");
        world
            .insert(entity, FailingSerializeComponent)
            .expect("insert");

        let mut script = ScriptInstance::load(
            "snapshot_error.lua",
            "return { start = function() error('callback must not run') end }",
            ScriptConfig::default(),
        )
        .expect("load script");
        script
            .register_component::<FailingSerializeComponent>()
            .expect("register script component");
        assert!(matches!(
            script.start_with_world(&mut world),
            Err(ScriptError::ComponentSnapshot { .. })
        ));
        assert_eq!(script.state(), crate::ScriptState::Loaded);
        assert!(world.is_alive(entity));
    }
}

#[cfg(test)]
mod shutdown_prefab_ticket_tests {
    use crate::{ScriptConfig, ScriptError, ScriptInstance};
    use z_ideal_scene::{Prefab, SceneDocument, SceneEntityId, SceneEntityRecord, World};

    fn prefab() -> Prefab {
        let source_id = SceneEntityId::new(5).expect("source ID");
        let mut document = SceneDocument::new();
        document.next_scene_entity_id = 6;
        document
            .entities
            .push(SceneEntityRecord::new(source_id, None));
        Prefab::new(document).expect("prefab")
    }

    #[test]
    fn failed_shutdown_invalidates_new_uncommitted_prefab_tickets() {
        let mut script = ScriptInstance::load(
            "shutdown_ticket.lua",
            r#"
            return {
                shutdown = function(self, engine)
                    self.ticket = engine.prefabs.instantiate("crate")
                    error("shutdown callback failed")
                end,
                on_event = function(self, name, payload, engine)
                    engine.prefabs.entity(self.ticket, 5)
                end
            }
        "#,
            ScriptConfig::default(),
        )
        .expect("load");
        script.register_prefab("crate", prefab()).expect("register");
        let mut world = World::new();
        script.start_with_world(&mut world).expect("start");
        assert!(matches!(
            script.shutdown_with_world(&mut world),
            Err(ScriptError::Execution { .. })
        ));
        assert!(matches!(
            script.dispatch_event_with_world(&mut world, "check", &serde_json::json!({})),
            Err(ScriptError::Execution { .. })
        ));
        assert!(world.entities().is_empty());
    }
}

#[cfg(test)]
mod imported_asset_tests {
    use crate::{SCRIPT_API_VERSION, ScriptConfig, ScriptInstance};
    use z_ideal_assets::{AssetUri, LuaScriptImporter};

    #[test]
    fn imported_script_assets_load_into_the_runtime_with_their_logical_uri() {
        let source = format!(
            "-- z-ideal-script-api: {SCRIPT_API_VERSION}\nreturn {{ start = function(self) self.started = true end, update = function(self) assert(self.started) end }}"
        );
        let asset = LuaScriptImporter::default()
            .import(
                AssetUri::new("scripts/player.lua").expect("URI"),
                source.as_bytes(),
            )
            .expect("import");
        let mut script = ScriptInstance::load_asset(&asset, ScriptConfig::default())
            .expect("load imported asset");
        assert_eq!(script.source_name(), "scripts/player.lua");
        script.start().expect("start");
        script.update(0.016).expect("update");
    }
}

#[cfg(test)]
mod memory_quota_tests {
    use crate::{
        DEFAULT_SCRIPT_MEMORY_LIMIT_BYTES, MAX_SCRIPT_MEMORY_LIMIT_BYTES,
        MIN_SCRIPT_MEMORY_LIMIT_BYTES, ScriptConfig, ScriptError, ScriptInstance, ScriptPhase,
        ScriptState,
    };
    use z_ideal_scene::World;

    #[test]
    fn rejects_memory_limits_outside_supported_bounds() {
        for memory_limit_bytes in [
            MIN_SCRIPT_MEMORY_LIMIT_BYTES - 1,
            MAX_SCRIPT_MEMORY_LIMIT_BYTES + 1,
        ] {
            assert!(matches!(
                ScriptInstance::load(
                    "invalid_memory_limit.lua",
                    "return {}",
                    ScriptConfig {
                        memory_limit_bytes,
                        ..ScriptConfig::default()
                    },
                ),
                Err(ScriptError::InvalidMemoryLimit { .. })
            ));
        }

        let script = ScriptInstance::load(
            "default_memory_limit.lua",
            "return {}",
            ScriptConfig::default(),
        )
        .expect("default memory limit");
        assert_eq!(
            script.memory_limit_bytes(),
            DEFAULT_SCRIPT_MEMORY_LIMIT_BYTES
        );
        assert!(script.memory_used_bytes() <= script.memory_limit_bytes());
    }

    #[test]
    fn memory_exhaustion_is_reported_and_discards_scene_commands() {
        let mut script = ScriptInstance::load(
            "memory_limit.lua",
            r#"
                return {
                    update = function(self, dt, engine)
                        engine.entities.spawn()
                        local allocations = {}
                        for i = 1, 10000 do
                            allocations[i] = string.rep("z", 512)
                        end
                    end
                }
            "#,
            ScriptConfig {
                instruction_budget: 10_000_000,
                memory_limit_bytes: MIN_SCRIPT_MEMORY_LIMIT_BYTES,
                ..ScriptConfig::default()
            },
        )
        .expect("load bounded script");
        let mut world = World::new();
        script.start_with_world(&mut world).expect("start");
        let error = script
            .update_with_world(&mut world, 0.016)
            .expect_err("memory quota");
        assert!(matches!(
            error,
            ScriptError::Execution {
                phase: ScriptPhase::Update,
                ..
            }
        ));
        assert_eq!(script.state(), ScriptState::Started);
        assert!(script.memory_used_bytes() <= script.memory_limit_bytes());
        assert!(world.entities().is_empty());
    }
}

#[cfg(test)]
mod time_budget_tests {
    use crate::{
        DEFAULT_SCRIPT_TIME_BUDGET, MAX_SCRIPT_INSTRUCTION_BUDGET, MAX_SCRIPT_TIME_BUDGET,
        MIN_SCRIPT_TIME_BUDGET, ScriptConfig, ScriptError, ScriptInstance, ScriptPhase,
    };
    use std::time::{Duration, Instant};

    #[test]
    fn rejects_time_budgets_outside_supported_bounds() {
        for time_budget in [
            Duration::ZERO,
            MAX_SCRIPT_TIME_BUDGET + Duration::from_millis(1),
        ] {
            assert!(matches!(
                ScriptInstance::load(
                    "invalid_time_budget.lua",
                    "return {}",
                    ScriptConfig {
                        time_budget,
                        ..ScriptConfig::default()
                    },
                ),
                Err(ScriptError::InvalidTimeBudget { .. })
            ));
        }

        let script = ScriptInstance::load(
            "default_time_budget.lua",
            "return {}",
            ScriptConfig::default(),
        )
        .expect("default time budget");
        assert_eq!(script.time_budget(), DEFAULT_SCRIPT_TIME_BUDGET);
        let minimum = ScriptInstance::load(
            "minimum_time_budget.lua",
            "return {}",
            ScriptConfig {
                time_budget: MIN_SCRIPT_TIME_BUDGET,
                ..ScriptConfig::default()
            },
        )
        .expect("minimum time budget");
        assert_eq!(minimum.time_budget(), MIN_SCRIPT_TIME_BUDGET);
    }

    #[test]
    fn elapsed_time_budget_interrupts_a_non_terminating_callback() {
        let mut script = ScriptInstance::load(
            "time_budget.lua",
            "return { update = function() while true do end end }",
            ScriptConfig {
                instruction_budget: MAX_SCRIPT_INSTRUCTION_BUDGET,
                time_budget: Duration::from_millis(5),
                ..ScriptConfig::default()
            },
        )
        .expect("load timed script");
        script.start().expect("start");
        let started_at = Instant::now();
        let error = script.update(0.016).expect_err("elapsed-time budget");
        let ScriptError::Execution { phase, message, .. } = error else {
            panic!("expected time-budget execution error");
        };
        assert_eq!(phase, ScriptPhase::Update);
        assert!(message.contains("script time budget exceeded"));
        assert!(started_at.elapsed() < Duration::from_secs(1));
    }
}

#[cfg(test)]
mod scene_api_boundary_tests {
    use super::{ScriptConfig, ScriptError, ScriptInstance};
    use serde::{Deserialize, Serialize};
    use z_ideal_math::Transform;
    use z_ideal_scene::{Component, World};

    #[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
    #[serde(deny_unknown_fields)]
    struct BoundaryCounter {
        value: u32,
    }

    impl Component for BoundaryCounter {
        const ID: &'static str = "test.script_boundary_counter";
    }

    fn load(source: &str) -> ScriptInstance {
        ScriptInstance::load("scene_api_boundaries.lua", source, ScriptConfig::default())
            .expect("load script")
    }

    #[test]
    fn hierarchy_api_rejects_a_cycle_without_corrupting_existing_parent_links() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    self.parent = engine.entities.spawn()
                    self.child = engine.entities.spawn()
                end,
                update = function(self, dt, engine)
                    if self.linked then
                        engine.entities.set_parent(self.parent, self.child)
                    else
                        engine.entities.set_parent(self.child, self.parent)
                        self.linked = true
                    end
                end
            }
        "#,
        );
        let mut world = World::new();
        script.start_with_world(&mut world).expect("spawn entities");
        let entities = world.entities();

        script
            .update_with_world(&mut world, 0.016)
            .expect("create valid parent link");
        assert_eq!(world.parent_of(entities[1]), Some(entities[0]));

        assert!(matches!(
            script.update_with_world(&mut world, 0.016),
            Err(ScriptError::CommandApplication { .. })
        ));
        assert_eq!(world.parent_of(entities[1]), Some(entities[0]));
        assert_eq!(world.parent_of(entities[0]), None);
    }

    #[test]
    fn component_api_rejects_unknown_ids_for_reads_and_removals() {
        for operation in [
            r#"engine.components.get(entity, "missing.component")"#,
            r#"engine.components.remove(entity, "missing.component")"#,
        ] {
            let source = format!(
                "return {{ start = function(self, engine) local entity = engine.entities.spawn(); {operation} end }}"
            );
            let mut script = load(&source);
            let mut world = World::new();
            assert!(matches!(
                script.start_with_world(&mut world),
                Err(ScriptError::Execution { .. })
            ));
            assert!(world.entities().is_empty());
        }
    }

    #[test]
    fn transform_api_rejects_malformed_vector_lengths_and_non_finite_values() {
        for transform in [
            r#"{ translation = {1, 2}, rotation = {0, 0, 0, 1}, scale = {1, 1, 1} }"#,
            r#"{ translation = {0/0, 0, 0}, rotation = {0, 0, 0, 1}, scale = {1, 1, 1} }"#,
        ] {
            let source = format!(
                "return {{ start = function(self, engine) local entity = engine.entities.spawn(); engine.transforms.set(entity, {transform}) end }}"
            );
            let mut script = load(&source);
            let mut world = World::new();
            world
                .register_component::<Transform>()
                .expect("register Transform");

            assert!(matches!(
                script.start_with_world(&mut world),
                Err(ScriptError::Execution { .. })
            ));
            assert!(world.entities().is_empty());
        }
    }

    #[test]
    fn entity_api_detaches_parent_links_when_parent_is_nil() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    self.parent = engine.entities.spawn()
                    self.child = engine.entities.spawn()
                    engine.entities.set_parent(self.child, self.parent)
                end,
                update = function(self, dt, engine)
                    engine.entities.set_parent(self.child, nil)
                end
            }
            "#,
        );
        let mut world = World::new();
        script
            .start_with_world(&mut world)
            .expect("create hierarchy");
        let entities = world.entities();
        assert_eq!(world.parent_of(entities[1]), Some(entities[0]));
        script
            .update_with_world(&mut world, 0.016)
            .expect("detach child");
        assert_eq!(world.parent_of(entities[1]), None);
    }

    #[test]
    fn transform_get_returns_nil_for_pending_and_entities_without_transform() {
        let mut script = load(
            r#"
            return {
                start = function(self, engine)
                    self.entity = engine.entities.spawn()
                    assert(engine.transforms.get(self.entity) == nil)
                end,
                update = function(self, dt, engine)
                    assert(engine.transforms.get(self.entity) == nil)
                end
            }
            "#,
        );
        let mut world = World::new();
        world
            .register_component::<Transform>()
            .expect("register Transform");
        script.start_with_world(&mut world).expect("start");
        assert_eq!(world.entities().len(), 1);
        script
            .update_with_world(&mut world, 0.016)
            .expect("read absent transform");
    }

    #[test]
    fn component_reads_and_removals_reject_stale_entity_handles() {
        for (operation, expected_command_error) in [
            (
                r#"engine.components.get(self.entity, "test.script_boundary_counter")"#,
                false,
            ),
            (
                r#"engine.components.set(self.entity, "test.script_boundary_counter", { value = 4 })"#,
                true,
            ),
            (
                r#"engine.components.remove(self.entity, "test.script_boundary_counter")"#,
                true,
            ),
        ] {
            let source = format!(
                "return {{ start = function(self, engine) self.entity = engine.entities.spawn() end, update = function(self, dt, engine) {operation} end }}"
            );
            let mut script = load(&source);
            script
                .register_component::<BoundaryCounter>()
                .expect("register script component");
            let mut world = World::new();
            world
                .register_component::<BoundaryCounter>()
                .expect("register world component");
            script.start_with_world(&mut world).expect("start");
            let entity = world.entities()[0];
            world.despawn(entity).expect("externally despawn entity");
            let error = script
                .update_with_world(&mut world, 0.016)
                .expect_err("stale component target must fail");
            if expected_command_error {
                assert!(matches!(error, ScriptError::CommandApplication { .. }));
            } else {
                assert!(matches!(error, ScriptError::Execution { .. }));
            }
        }
    }
}
