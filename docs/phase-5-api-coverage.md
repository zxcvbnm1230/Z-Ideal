# Phase 5 public API test-coverage audit

This inventory maps the public physics and scripting entry points and the Lua host
surface to focused automated tests. It is a test-location index, not a claim that
native-call hard deadlines, process isolation, or packaged rendering are complete.

## Physics

### Fixed-step accumulator

| Public API | Focused test coverage |
|---|---|
| `FixedStepConfig::new`, `step_duration`, `max_catch_up_steps` | `rejects_zero_step_duration_and_zero_catch_up_limit`, `default_policy_is_sixty_hertz_with_eight_catch_up_steps` |
| `FixedStepAccumulator::new`, `config`, `is_paused`, `set_paused`, `reset`, `advance`, `accumulated_time` | `emits_no_step_until_one_full_step_has_accumulated`, `emits_multiple_steps_and_preserves_fractional_remainder`, `caps_catch_up_work_and_drops_only_excess_whole_steps`, `frame_partitioning_preserves_total_step_count_without_drops`, `pausing_clears_remainder_and_ignores_elapsed_time`, `reset_discards_pending_time_without_changing_pause_state`, `reports_duration_overflow_without_mutating_accumulator`, `interpolation_fraction_is_always_below_one` |

### PhysicsWorld

| Public API | Focused test coverage |
|---|---|
| `new`, `config`, `body_count`, `joint_count` | `exposes_world_configuration_body_count_and_validated_gravity_updates`, `weld_joint_tracks_connected_bodies_and_can_be_destroyed` |
| `set_gravity` | `exposes_world_configuration_body_count_and_validated_gravity_updates`, `runtime_body_state_rejects_invalid_values_without_mutation` |
| `create_body`, `destroy_body` | `dynamic_sphere_moves_under_gravity_after_fixed_steps`, `body_handle_is_invalidated_on_destroy_and_generation_changes_on_reuse`, `handles_cannot_be_used_across_worlds` |
| `step`, `events` | `dynamic_sphere_moves_under_gravity_after_fixed_steps`, `contact_begin_events_are_captured_and_sorted_by_engine_handles`, `sensor_begin_and_end_events_are_delivered_across_steps` |
| `cast_ray` | `ray_cast_returns_world_hits_in_distance_order_and_honors_query_masks`, `invalid_ray_inputs_are_rejected` |
| `cast_shape`, `overlap_shape` | `sphere_overlap_returns_matching_bodies_in_stable_handle_order`, `shape_cast_returns_world_hits_sorted_by_fraction_and_honors_masks`, `rotated_box_and_capsule_queries_are_supported`, `invalid_shape_query_inputs_are_rejected` |
| `set_body_transform`, `set_body_linear_velocity`, `body_state` | `runtime_body_state_can_be_updated_and_read_back`, `runtime_body_state_rejects_invalid_values_without_mutation` |
| `create_weld_joint`, `joint_bodies`, `destroy_joint` | `weld_joint_tracks_connected_bodies_and_can_be_destroyed`, `weld_joint_rejects_same_body_and_invalid_descriptors`, `weld_joint_rejects_stale_and_cross_world_body_handles`, `destroying_either_body_invalidates_attached_joint_handles`, `reused_joint_slots_advance_generation_and_world_identity_is_checked` |
| Descriptor/config validation and descriptor/query value constructors (`PhysicsWorldConfig::validate`, `ColliderDesc::sphere`/`cuboid`, `PhysicsRayCast::new`, `PhysicsShapeCast::new`, `PhysicsShapeOverlap::new`) | `rejects_invalid_world_configuration_before_initialization`, `rejects_invalid_body_and_collider_descriptors`, `world_config_validation_covers_each_independent_constraint`, `body_and_collider_descriptor_validation_rejects_invalid_fields`, `ray_cast_returns_world_hits_in_distance_order_and_honors_query_masks`, `shape_cast_returns_world_hits_sorted_by_fraction_and_honors_masks`, `sphere_overlap_returns_matching_bodies_in_stable_handle_order` |

### PhysicsScene

| Public API | Focused test coverage |
|---|---|
| `new`, `physics_world`, `physics_world_mut`, `body_count` | `scene_exposes_its_physics_world_with_mutable_configuration`, `synchronizes_scene_components_and_removes_bodies_when_components_are_removed` |
| `synchronize` | `synchronizes_scene_components_and_removes_bodies_when_components_are_removed`, `static_and_kinematic_transforms_are_pushed_from_scene`, `descriptor_changes_recreate_the_native_body`, `invalid_mutated_body_descriptor_does_not_remove_stale_native_bodies`, `invalid_mutated_collider_descriptor_does_not_remove_stale_native_bodies` |
| `step`, `writeback_dynamic_transforms` | `dynamic_simulation_writes_back_scene_transform`, `parented_dynamic_body_uses_world_pose_and_writes_back_local_pose`, `dynamic_parent_and_child_writeback_is_hierarchy_ordered`, `dynamic_collider_rescaling_preserves_simulated_body_state` |
| `events` | `scene_sensor_events_resolve_to_scene_entities`, `scene_sensor_end_events_keep_the_destroyed_entity_reference_for_the_step`, `scene_event_translation_reports_unmapped_physics_bodies` |
| `cast_ray`, `cast_shape`, `overlap_shape` | `scene_ray_cast_hits_are_sorted_and_resolve_to_entities`, `scene_shape_cast_and_overlap_queries_resolve_entity_handles`, `scene_queries_report_unmapped_bodies_instead_of_dropping_hits`, `scene_ray_cast_propagates_invalid_query_errors` |

## Scene hierarchy

| Public API | Focused test coverage |
|---|---|
| World::root_entities, children_of, siblings_of | sibling_order_can_be_changed_for_roots_and_children, sibling_order_survives_scene_serialization_and_parent_despawn |
| World::set_sibling_index | sibling_order_can_be_changed_for_roots_and_children |
| World::set_parent, despawn, scene serialization | hierarchy_rejects_cycles_without_mutating_existing_parent, despawning_parent_detaches_children, sibling_order_survives_scene_serialization_and_parent_despawn |

## Lua scripting

### ScriptInstance

| Public API | Focused test coverage |
|---|---|
| `load`, `source_name`, `instruction_budget` | `loads_script_table_and_reports_source_name`, `rejects_source_larger_than_hard_limit`, `rejects_too_small_instruction_budget` |
| `load_asset` | `imported_script_assets_load_into_the_runtime_with_their_logical_uri` |
| `register_component` | `scripts_can_read_write_and_remove_registered_components`, `component_registry_rejects_duplicate_stable_ids`, `registry_rejects_empty_component_ids_and_prefab_names` |
| `register_prefab` | `scripts_can_instantiate_prefab_and_resolve_entity_on_next_callback`, `scripts_can_destroy_an_entire_prefab_instance`, `prefab_registry_rejects_duplicate_names`, `registry_rejects_empty_component_ids_and_prefab_names` |
| `state`, `start`, `update`, `shutdown` | `start_update_and_shutdown_follow_canonical_order`, `lifecycle_callbacks_are_optional`, `lifecycle_calls_must_follow_state_machine`, `shutdown_callback_failure_leaves_instance_started_for_diagnostics` |
| `reload`, `reload_with_state` | `reload_replaces_source_after_shutdown_with_fresh_state`, `reload_with_state_migrates_json_compatible_data_between_vms`, `failed_state_restore_preserves_the_previous_instance`, `oversized_state_migration_is_rejected_without_replacing_script`, `failed_reload_preserves_the_previous_loaded_instance` |
| `set_paused`, `is_paused`, `fixed_update`, `fixed_update_with_world` | `fixed_update_runs_only_when_started_and_not_paused`, `fixed_update_rejects_invalid_delta_time`, `fixed_update_with_world_queues_commands_and_respects_pause` |
| `start_with_world`, `update_with_world`, `dispatch_event`, `dispatch_event_with_world`, `shutdown_with_world` | `script_can_spawn_parent_and_child_then_destroy_child_next_callback`, `event_callback_receives_json_payload_and_name`, `event_callback_can_queue_scene_commands`, `event_callback_failure_discards_queued_commands`, `events_are_still_dispatched_while_updates_are_paused`, `shutdown_callback_failure_leaves_instance_started_for_diagnostics` |
| Runtime limits and metrics: `memory_limit_bytes`, `memory_used_bytes`, `time_budget` | `rejects_memory_limits_outside_supported_bounds`, `memory_exhaustion_is_reported_and_discards_scene_commands`, `rejects_time_budgets_outside_supported_bounds`, `elapsed_time_budget_interrupts_a_non_terminating_callback` |

### ScriptHost

| Public API | Focused test coverage |
|---|---|
| `new`, `attach`, `attach_many`, `len`, `is_empty` | `batch_attach_validates_every_entry_before_inserting_any_attachment`, `multiple_scripts_on_one_entity_run_in_attachment_order`, `host_reports_unknown_attachments_and_identifier_exhaustion` |
| `detach` | `detach_runs_shutdown_and_removes_attachment_only_after_success`, `failed_shutdown_keeps_attachment_available_for_retry` |
| `reload`, `reload_with_state`, `reload_many_with_state` | `reload_replaces_started_attachment_with_fresh_state_and_preserves_identity`, `failed_fresh_reload_keeps_shutdown_attachment_for_inspection_and_retry`, `reload_with_state_preserves_attachment_identity_world_and_component_registry`, `batch_reload_rejects_duplicate_and_unknown_ids_before_shutdown`, `batch_reload_prepares_every_migration_before_replacing_any_attachment` |
| `attached_entity`, `script_state` | `multiple_scripts_on_one_entity_run_in_attachment_order`, `host_fixed_update_shutdown_and_state_queries_cover_full_lifecycle`, `attachment_rejects_stale_entities_and_non_loaded_instances` |
| `set_paused`, `is_paused` | `paused_host_suppresses_updates_but_still_dispatches_events`, `scripts_attached_while_paused_inherit_pause_and_resume_together` |
| `start_all`, `fixed_update_all`, `update_all`, `dispatch_event_all`, `shutdown_all` | `one_script_error_does_not_prevent_other_scripts_from_updating`, `event_failure_is_diagnosed_without_blocking_later_attachments`, `paused_host_suppresses_updates_but_still_dispatches_events`, `host_fixed_update_shutdown_and_state_queries_cover_full_lifecycle`, `despawned_entity_automatically_detaches_its_scripts` |

### Lua callback-scoped engine API

| Lua entry point | Focused test coverage |
|---|---|
| `engine.entity` and `entities.spawn` | `attached_script_can_use_its_scoped_entity_handle`, `script_can_spawn_parent_and_child_then_destroy_child_next_callback` |
| `entities.destroy` | `script_can_spawn_parent_and_child_then_destroy_child_next_callback`, `stale_entity_command_is_reported_after_fifo_partial_application` |
| `entities.set_parent` | `hierarchy_api_rejects_a_cycle_without_corrupting_existing_parent_links`, `entity_api_detaches_parent_links_when_parent_is_nil` |
| `transforms.get` | `scripts_can_set_and_read_validated_local_transforms`, `transform_read_rejects_stale_entity_handles`, `transform_get_returns_nil_for_pending_and_entities_without_transform` |
| `transforms.set` | `scripts_can_set_and_read_validated_local_transforms`, `invalid_transform_values_are_rejected_without_mutating_world`, `transform_api_rejects_malformed_vector_lengths_and_non_finite_values` |
| `components.get` | `scripts_can_read_write_and_remove_registered_components`, `unknown_component_ids_and_invalid_payloads_are_reported`, `component_api_rejects_unknown_ids_for_reads_and_removals`, `component_reads_and_removals_reject_stale_entity_handles` |
| `components.set` | `scripts_can_read_write_and_remove_registered_components`, `unknown_component_ids_and_invalid_payloads_are_reported`, `component_api_rejects_unknown_ids_for_reads_and_removals` |
| `components.remove` | `scripts_can_read_write_and_remove_registered_components`, `component_api_rejects_unknown_ids_for_reads_and_removals`, `component_reads_and_removals_reject_stale_entity_handles` |
| `prefabs.instantiate` | `scripts_can_instantiate_prefab_and_resolve_entity_on_next_callback`, `prefab_api_rejects_unknown_names_and_source_entity_ids` |
| `prefabs.entity` | `scripts_can_instantiate_prefab_and_resolve_entity_on_next_callback`, `prefab_ticket_cannot_be_resolved_before_commit`, `prefab_ticket_is_resolved_even_when_a_later_command_fails` |
| `prefabs.destroy` | `scripts_can_destroy_an_entire_prefab_instance`, `prefab_destroy_rejects_a_ticket_before_instantiation_commits`, `failed_shutdown_invalidates_new_uncommitted_prefab_tickets` |

## Explicitly out of scope for this coverage gate

The API coverage gate does not establish hard deadlines for native host calls,
strict accounting of Rust-side allocations, process isolation, or safe execution
of untrusted scripts. Those remain separate security/architecture requirements.
Packaged-runtime Vulkan scene rendering is integrated and has separate renderer
and runtime GPU regressions, including the owned PBR descriptor-set post-fence
reuse test. This audit does not establish editor Vulkan viewport presentation;
that remains a separate editor integration task.
