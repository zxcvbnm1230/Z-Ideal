//! Hierarchy-aware transform-gizmo operations shared by editor interaction modes.

use thiserror::Error;
use z_ideal_math::{Quat, Transform, Vec3};
use z_ideal_scene::{Entity, World, WorldError};

/// Coordinate frame used to interpret a translation- or rotation-gizmo drag.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TransformGizmoSpace {
    /// The drag delta is expressed in the entity's local frame.
    Local,
    /// The drag delta is expressed in world coordinates.
    World,
}

/// Failures while applying a transform-gizmo operation.
#[derive(Debug, Clone, PartialEq, Error)]
pub enum TransformGizmoError {
    /// An operation delta contains a NaN or infinity.
    #[error("transform gizmo delta must contain only finite values")]
    NonFiniteDelta,
    /// A rotation delta is not a finite, non-zero quaternion.
    #[error("transform gizmo rotation must be a finite, non-zero quaternion")]
    InvalidRotation,
    /// The entity does not have a Transform component.
    #[error("entity {0:?} has no Transform component")]
    MissingTransform(Entity),
    /// A parent transform cannot be inverted or decomposed safely.
    #[error("parent transform for entity {0:?} is singular or non-finite")]
    InvalidParentTransform(Entity),
    /// The resulting transform scale is not finite.
    #[error("transform gizmo scale result must contain only finite values")]
    InvalidScale,
    /// The scene world rejected an entity or hierarchy query.
    #[error(transparent)]
    World(#[from] WorldError),
}

/// Applies a translation-gizmo drag to an entity's local Transform.
///
/// In local mode, `delta` is rotated by the entity's local rotation. In world
/// mode, `delta` is applied to the entity's world position and converted back
/// through the inverse parent world matrix. Rotation and scale are preserved.
///
/// Callers should capture one scene snapshot when a drag begins and commit it
/// when the drag ends, rather than creating one history entry per pointer move.
pub fn translate_entity(
    world: &mut World,
    entity: Entity,
    delta: Vec3,
    space: TransformGizmoSpace,
) -> Result<(), TransformGizmoError> {
    if !delta.is_finite() {
        return Err(TransformGizmoError::NonFiniteDelta);
    }
    let transform = get_transform(world, entity)?;
    let translation = match space {
        TransformGizmoSpace::Local => transform.translation() + transform.rotation() * delta,
        TransformGizmoSpace::World => {
            let world_matrix = world.world_transform(entity)?;
            let desired_world_position = world_matrix.transform_point3(Vec3::ZERO) + delta;
            if let Some(parent) = world.parent_of(entity) {
                let parent_matrix = world.world_transform(parent)?;
                let determinant = parent_matrix.determinant();
                if !determinant.is_finite() || determinant.abs() <= 1.0e-8 {
                    return Err(TransformGizmoError::InvalidParentTransform(entity));
                }
                let inverse = parent_matrix.inverse();
                if !inverse.is_finite() {
                    return Err(TransformGizmoError::InvalidParentTransform(entity));
                }
                inverse.transform_point3(desired_world_position)
            } else {
                desired_world_position
            }
        }
    };
    if !translation.is_finite() {
        return Err(TransformGizmoError::InvalidParentTransform(entity));
    }
    world
        .get_mut::<Transform>(entity)
        .ok_or(TransformGizmoError::MissingTransform(entity))?
        .set_translation(translation)
        .map_err(|_| TransformGizmoError::InvalidParentTransform(entity))?;
    Ok(())
}

/// Returns an entity's world orientation, composing ancestor rotations
/// from root to entity while excluding scale from orientation.
pub fn entity_world_rotation(world: &World, entity: Entity) -> Result<Quat, TransformGizmoError> {
    let local_rotation = get_transform(world, entity)?.rotation();
    Ok(accumulated_parent_rotation(world, entity)? * local_rotation)
}

/// Applies an incremental rotation-gizmo delta.
///
/// Local deltas are post-multiplied onto the entity's local rotation. World
/// deltas are applied around world axes and converted through the accumulated
/// ancestor rotations. Parent scale is intentionally excluded from orientation
/// composition; this avoids treating non-uniform scale as rotation. Translation
/// and scale are preserved.
pub fn rotate_entity(
    world: &mut World,
    entity: Entity,
    delta: Quat,
    space: TransformGizmoSpace,
) -> Result<(), TransformGizmoError> {
    let delta_length = delta.length_squared();
    if !delta.is_finite() || !delta_length.is_finite() || delta_length <= f32::EPSILON {
        return Err(TransformGizmoError::InvalidRotation);
    }
    let delta = delta.normalize();
    let transform = get_transform(world, entity)?;
    let rotation = match space {
        TransformGizmoSpace::Local => transform.rotation() * delta,
        TransformGizmoSpace::World => {
            let parent_rotation = accumulated_parent_rotation(world, entity)?;
            let world_rotation = parent_rotation * transform.rotation();
            parent_rotation.inverse() * (delta * world_rotation)
        }
    };
    if !rotation.is_finite() || rotation.length_squared() <= f32::EPSILON {
        return Err(TransformGizmoError::InvalidRotation);
    }
    world
        .get_mut::<Transform>(entity)
        .ok_or(TransformGizmoError::MissingTransform(entity))?
        .set_rotation(rotation)
        .map_err(|_| TransformGizmoError::InvalidRotation)?;
    Ok(())
}

/// Applies component-wise local scale factors to an entity.
///
/// This operation is local-axis aligned, independent of the selected translation
/// coordinate space. Negative factors are supported for mirroring; zero scale is
/// also accepted by the scene Transform contract. Translation and rotation are
/// preserved.
pub fn scale_entity(
    world: &mut World,
    entity: Entity,
    factor: Vec3,
) -> Result<(), TransformGizmoError> {
    if !factor.is_finite() {
        return Err(TransformGizmoError::NonFiniteDelta);
    }
    let transform = get_transform(world, entity)?;
    let scale = transform.scale() * factor;
    if !scale.is_finite() {
        return Err(TransformGizmoError::InvalidScale);
    }
    world
        .get_mut::<Transform>(entity)
        .ok_or(TransformGizmoError::MissingTransform(entity))?
        .set_scale(scale)
        .map_err(|_| TransformGizmoError::InvalidScale)?;
    Ok(())
}

fn get_transform(world: &World, entity: Entity) -> Result<Transform, TransformGizmoError> {
    if !world.is_alive(entity) {
        return Err(WorldError::StaleEntity(entity).into());
    }
    world
        .get::<Transform>(entity)
        .copied()
        .ok_or(TransformGizmoError::MissingTransform(entity))
}

fn accumulated_parent_rotation(world: &World, entity: Entity) -> Result<Quat, TransformGizmoError> {
    let mut ancestors = Vec::new();
    let mut current = world.parent_of(entity);
    while let Some(parent) = current {
        let transform = get_transform(world, parent)?;
        ancestors.push(transform.rotation());
        current = world.parent_of(parent);
    }
    let mut rotation = Quat::IDENTITY;
    for ancestor in ancestors.into_iter().rev() {
        rotation *= ancestor;
    }
    Ok(rotation)
}

#[cfg(test)]
mod tests {
    use super::{
        TransformGizmoError, TransformGizmoSpace, entity_world_rotation, rotate_entity,
        scale_entity, translate_entity,
    };
    use z_ideal_math::{Quat, Transform, Vec3};
    use z_ideal_scene::{World, WorldError};

    fn world_with_transforms() -> World {
        let mut world = World::new();
        world
            .register_component::<Transform>()
            .expect("register transform");
        world
    }

    #[test]
    fn world_orientation_composes_hierarchy_rotations_without_parent_scale() {
        let mut world = world_with_transforms();
        let parent = world.spawn().expect("spawn parent");
        let child = world.spawn().expect("spawn child");
        let parent_rotation = Quat::from_rotation_z(std::f32::consts::FRAC_PI_2);
        let child_rotation = Quat::from_rotation_x(std::f32::consts::FRAC_PI_4);
        world
            .insert(
                parent,
                Transform::new(Vec3::ZERO, parent_rotation, Vec3::new(2.0, 3.0, 4.0))
                    .expect("parent transform"),
            )
            .expect("insert parent");
        world
            .insert(
                child,
                Transform::new(Vec3::ZERO, child_rotation, Vec3::ONE).expect("child transform"),
            )
            .expect("insert child");
        world.set_parent(child, Some(parent)).expect("parent child");

        let actual = entity_world_rotation(&world, child).expect("world orientation");
        let expected = parent_rotation * child_rotation;
        assert!((actual.dot(expected).abs() - 1.0).abs() < 1.0e-5);
    }

    #[test]
    fn local_translation_uses_entity_rotation_and_preserves_other_components() {
        let mut world = world_with_transforms();
        let entity = world.spawn().expect("spawn entity");
        let original = Transform::new(
            Vec3::new(1.0, 2.0, 3.0),
            Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
            Vec3::splat(2.0),
        )
        .expect("valid transform");
        world.insert(entity, original).expect("insert transform");

        translate_entity(&mut world, entity, Vec3::X, TransformGizmoSpace::Local)
            .expect("apply local drag");

        let updated = world.get::<Transform>(entity).expect("updated transform");
        assert!((updated.translation() - Vec3::new(1.0, 2.0, 2.0)).length() < 1.0e-5);
        assert_eq!(updated.rotation(), original.rotation());
        assert_eq!(updated.scale(), original.scale());
    }

    #[test]
    fn world_translation_converts_through_rotated_scaled_parent() {
        let mut world = world_with_transforms();
        let parent = world.spawn().expect("spawn parent");
        let child = world.spawn().expect("spawn child");
        world
            .insert(
                parent,
                Transform::new(
                    Vec3::new(4.0, 0.0, 0.0),
                    Quat::from_rotation_y(std::f32::consts::FRAC_PI_2),
                    Vec3::splat(2.0),
                )
                .expect("parent transform"),
            )
            .expect("insert parent");
        world
            .insert(
                child,
                Transform::new(Vec3::X, Quat::IDENTITY, Vec3::ONE).expect("child transform"),
            )
            .expect("insert child");
        world.set_parent(child, Some(parent)).expect("parent child");
        let before = world
            .world_transform(child)
            .expect("world transform")
            .transform_point3(Vec3::ZERO);

        translate_entity(&mut world, child, Vec3::Y * 3.0, TransformGizmoSpace::World)
            .expect("apply world drag");

        let after = world
            .world_transform(child)
            .expect("world transform")
            .transform_point3(Vec3::ZERO);
        assert!((after - (before + Vec3::Y * 3.0)).length() < 1.0e-5);
    }

    #[test]
    fn world_translation_rejects_singular_parent_without_mutating_child() {
        let mut world = world_with_transforms();
        let parent = world.spawn().expect("spawn parent");
        let child = world.spawn().expect("spawn child");
        world
            .insert(
                parent,
                Transform::new(Vec3::ZERO, Quat::IDENTITY, Vec3::new(1.0, 0.0, 1.0))
                    .expect("singular but finite parent"),
            )
            .expect("insert parent");
        let original = Transform::default();
        world.insert(child, original).expect("insert child");
        world.set_parent(child, Some(parent)).expect("parent child");

        assert_eq!(
            translate_entity(&mut world, child, Vec3::X, TransformGizmoSpace::World),
            Err(TransformGizmoError::InvalidParentTransform(child))
        );
        assert_eq!(world.get::<Transform>(child), Some(&original));
    }

    #[test]
    fn local_rotation_applies_incremental_delta_and_preserves_position_and_scale() {
        let mut world = world_with_transforms();
        let entity = world.spawn().expect("spawn entity");
        let original = Transform::new(Vec3::new(2.0, 3.0, 4.0), Quat::IDENTITY, Vec3::splat(2.0))
            .expect("transform");
        world.insert(entity, original).expect("insert transform");
        let delta = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);

        rotate_entity(&mut world, entity, delta, TransformGizmoSpace::Local)
            .expect("rotate locally");

        let updated = world.get::<Transform>(entity).expect("updated transform");
        assert!(updated.rotation().dot(delta).abs() > 1.0 - 1.0e-5);
        assert_eq!(updated.translation(), original.translation());
        assert_eq!(updated.scale(), original.scale());
    }

    #[test]
    fn world_rotation_respects_parent_orientation_without_parent_scale_contamination() {
        let mut world = world_with_transforms();
        let parent = world.spawn().expect("spawn parent");
        let child = world.spawn().expect("spawn child");
        let parent_rotation = Quat::from_rotation_y(std::f32::consts::FRAC_PI_2);
        world
            .insert(
                parent,
                Transform::new(Vec3::ZERO, parent_rotation, Vec3::new(2.0, 3.0, 4.0))
                    .expect("parent transform"),
            )
            .expect("insert parent");
        world
            .insert(child, Transform::default())
            .expect("insert child");
        world.set_parent(child, Some(parent)).expect("parent child");
        let delta = Quat::from_rotation_x(std::f32::consts::FRAC_PI_2);

        rotate_entity(&mut world, child, delta, TransformGizmoSpace::World)
            .expect("rotate in world space");

        let local = world
            .get::<Transform>(child)
            .expect("child transform")
            .rotation();
        let resulting_world = parent_rotation * local;
        let expected_world = delta * parent_rotation;
        assert!(resulting_world.dot(expected_world).abs() > 1.0 - 1.0e-5);
    }

    #[test]
    fn scale_gizmo_applies_component_factors_and_preserves_translation_and_rotation() {
        let mut world = world_with_transforms();
        let entity = world.spawn().expect("spawn entity");
        let original = Transform::new(
            Vec3::new(1.0, 2.0, 3.0),
            Quat::from_rotation_x(0.5),
            Vec3::new(2.0, 3.0, 4.0),
        )
        .expect("transform");
        world.insert(entity, original).expect("insert transform");

        scale_entity(&mut world, entity, Vec3::new(0.5, 2.0, -1.0)).expect("scale entity");

        let updated = world.get::<Transform>(entity).expect("updated transform");
        assert_eq!(updated.scale(), Vec3::new(1.0, 6.0, -4.0));
        assert_eq!(updated.translation(), original.translation());
        assert_eq!(updated.rotation(), original.rotation());
    }

    #[test]
    fn invalid_rotation_and_scale_deltas_are_rejected_without_mutation() {
        let mut world = world_with_transforms();
        let entity = world.spawn().expect("spawn entity");
        let original = Transform::default();
        world.insert(entity, original).expect("insert transform");

        assert_eq!(
            rotate_entity(
                &mut world,
                entity,
                Quat::from_xyzw(0.0, 0.0, 0.0, 0.0),
                TransformGizmoSpace::Local
            ),
            Err(TransformGizmoError::InvalidRotation)
        );
        assert_eq!(
            scale_entity(&mut world, entity, Vec3::splat(f32::NAN)),
            Err(TransformGizmoError::NonFiniteDelta)
        );
        assert_eq!(world.get::<Transform>(entity), Some(&original));

        let large_scale = Transform::new(Vec3::ZERO, Quat::IDENTITY, Vec3::splat(2.0))
            .expect("finite initial scale");
        world
            .insert(entity, large_scale)
            .expect("replace transform");
        assert_eq!(
            scale_entity(&mut world, entity, Vec3::splat(f32::MAX)),
            Err(TransformGizmoError::InvalidScale)
        );
        assert_eq!(world.get::<Transform>(entity), Some(&large_scale));
    }

    #[test]
    fn gizmo_translation_round_trips_through_scene_history() {
        let mut world = world_with_transforms();
        let entity = world.spawn().expect("spawn entity");
        world
            .insert(entity, Transform::default())
            .expect("insert transform");
        let mut history = crate::SceneHistory::default();
        let checkpoint = crate::SceneHistory::capture(&world).expect("capture before drag");

        translate_entity(
            &mut world,
            entity,
            Vec3::new(2.0, -1.0, 4.0),
            TransformGizmoSpace::World,
        )
        .expect("apply gizmo drag");
        history.commit(checkpoint).expect("commit drag");
        assert_eq!(
            world
                .get::<Transform>(entity)
                .expect("translated")
                .translation(),
            Vec3::new(2.0, -1.0, 4.0)
        );

        assert!(history.undo(&mut world).expect("undo drag"));
        let restored = world.entities()[0];
        assert_eq!(
            world
                .get::<Transform>(restored)
                .expect("restored")
                .translation(),
            Vec3::ZERO
        );
        assert!(history.redo(&mut world).expect("redo drag"));
        let redone = world.entities()[0];
        assert_eq!(
            world
                .get::<Transform>(redone)
                .expect("redone")
                .translation(),
            Vec3::new(2.0, -1.0, 4.0)
        );
    }

    #[test]
    fn rejects_invalid_delta_and_missing_or_stale_entities() {
        let mut world = world_with_transforms();
        let entity = world.spawn().expect("spawn entity");
        assert_eq!(
            translate_entity(
                &mut world,
                entity,
                Vec3::splat(f32::NAN),
                TransformGizmoSpace::World
            ),
            Err(TransformGizmoError::NonFiniteDelta)
        );
        assert_eq!(
            translate_entity(&mut world, entity, Vec3::X, TransformGizmoSpace::Local),
            Err(TransformGizmoError::MissingTransform(entity))
        );
        world.despawn(entity).expect("despawn entity");
        assert!(matches!(
            translate_entity(&mut world, entity, Vec3::X, TransformGizmoSpace::World),
            Err(TransformGizmoError::World(WorldError::StaleEntity(stale))) if stale == entity
        ));
    }
}
