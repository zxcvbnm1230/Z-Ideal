//! Bounded, serialization-backed undo/redo for authoring scenes.
use std::collections::VecDeque;

use thiserror::Error;
use z_ideal_scene::{SceneError, World};

/// Maximum retained serialized scene history, including undo and redo snapshots.
pub const DEFAULT_SCENE_HISTORY_BYTES: usize = 64 * 1024 * 1024;
/// Maximum retained snapshots across both history directions.
pub const DEFAULT_SCENE_HISTORY_ENTRIES: usize = 128;

/// A validated scene snapshot captured before an authoring operation.
#[derive(Debug)]
pub struct SceneSnapshot(String);

/// Errors produced while capturing or restoring editor scene history.
#[derive(Debug, Error)]
pub enum SceneHistoryError {
    /// Scene serialization or validation failed.
    #[error(transparent)]
    Scene(#[from] SceneError),
    /// One snapshot exceeds the configured history memory budget.
    #[error("scene snapshot is {actual} bytes; history limit is {limit} bytes")]
    SnapshotTooLarge { actual: usize, limit: usize },
}

/// Bounded undo/redo history for a registered authoring World.
///
/// Snapshots use the world's versioned scene format. Restores are staged by
/// load_scene_json, so malformed history never partially mutates a world.
/// The world must have the same component registrations when it is restored.
#[derive(Debug)]
pub struct SceneHistory {
    undo: VecDeque<String>,
    redo: VecDeque<String>,
    retained_bytes: usize,
    max_entries: usize,
    max_bytes: usize,
}

impl Default for SceneHistory {
    fn default() -> Self {
        Self::with_limits(DEFAULT_SCENE_HISTORY_ENTRIES, DEFAULT_SCENE_HISTORY_BYTES)
    }
}

impl SceneHistory {
    /// Creates history with explicit total entry and serialized-byte limits.
    ///
    /// A zero entry or byte limit disables retention while preserving capture and
    /// restore validation behavior.
    #[must_use]
    pub fn with_limits(max_entries: usize, max_bytes: usize) -> Self {
        Self {
            undo: VecDeque::new(),
            redo: VecDeque::new(),
            retained_bytes: 0,
            max_entries,
            max_bytes,
        }
    }

    /// Captures the current authoring scene before applying a user operation.
    pub fn capture(world: &World) -> Result<SceneSnapshot, SceneHistoryError> {
        let serialized = world.to_scene_json()?;
        Ok(SceneSnapshot(serialized))
    }

    /// Commits a previously captured snapshot after its authoring operation succeeds.
    ///
    /// A new edit invalidates redo history. Oldest snapshots are evicted until both
    /// configured limits are satisfied. Oversized snapshots are rejected rather
    /// than silently truncated.
    pub fn commit(&mut self, snapshot: SceneSnapshot) -> Result<(), SceneHistoryError> {
        // commit is called only after a successful edit, so even an oversized
        // snapshot must invalidate redo history to prevent replay over that edit.
        self.clear_redo();
        let size = snapshot.0.len();
        if self.max_entries == 0 || self.max_bytes == 0 {
            return Ok(());
        }
        if size > self.max_bytes {
            return Err(SceneHistoryError::SnapshotTooLarge {
                actual: size,
                limit: self.max_bytes,
            });
        }
        if self
            .undo
            .back()
            .is_some_and(|previous| previous == &snapshot.0)
        {
            return Ok(());
        }
        while self.undo.len() + self.redo.len() >= self.max_entries
            || self.retained_bytes.saturating_add(size) > self.max_bytes
        {
            if let Some(oldest) = self.undo.pop_front() {
                self.retained_bytes = self.retained_bytes.saturating_sub(oldest.len());
            } else if let Some(oldest) = self.redo.pop_front() {
                self.retained_bytes = self.retained_bytes.saturating_sub(oldest.len());
            } else {
                break;
            }
        }
        self.retained_bytes = self.retained_bytes.saturating_add(size);
        self.undo.push_back(snapshot.0);
        Ok(())
    }

    /// Restores the most recent pre-edit snapshot.
    ///
    /// Returns false when there is no undo entry. On a restore error, both stacks
    /// and the current world remain unchanged.
    pub fn undo(&mut self, world: &mut World) -> Result<bool, SceneHistoryError> {
        let Some(previous) = self.undo.back().cloned() else {
            return Ok(false);
        };
        let current = Self::capture(world)?;
        self.check_snapshot_size(current.0.len())?;
        world.load_scene_json(&previous)?;
        if let Some(removed) = self.undo.pop_back() {
            self.retained_bytes = self.retained_bytes.saturating_sub(removed.len());
        }
        self.push_opposite(current.0, true);
        Ok(true)
    }

    /// Reapplies the most recently undone scene snapshot.
    ///
    /// Returns false when there is no redo entry. On a restore error, both stacks
    /// and the current world remain unchanged.
    pub fn redo(&mut self, world: &mut World) -> Result<bool, SceneHistoryError> {
        let Some(next) = self.redo.back().cloned() else {
            return Ok(false);
        };
        let current = Self::capture(world)?;
        self.check_snapshot_size(current.0.len())?;
        world.load_scene_json(&next)?;
        if let Some(removed) = self.redo.pop_back() {
            self.retained_bytes = self.retained_bytes.saturating_sub(removed.len());
        }
        self.push_opposite(current.0, false);
        Ok(true)
    }

    /// Returns whether an undo snapshot is available.
    #[must_use]
    pub fn can_undo(&self) -> bool {
        !self.undo.is_empty()
    }

    /// Returns whether a redo snapshot is available.
    #[must_use]
    pub fn can_redo(&self) -> bool {
        !self.redo.is_empty()
    }

    /// Returns the total number of retained snapshots.
    #[must_use]
    pub fn len(&self) -> usize {
        self.undo.len() + self.redo.len()
    }

    /// Returns whether no snapshots are retained.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.undo.is_empty() && self.redo.is_empty()
    }

    /// Returns the serialized bytes retained by both history stacks.
    #[must_use]
    pub const fn retained_bytes(&self) -> usize {
        self.retained_bytes
    }

    /// Drops all undo and redo history.
    pub fn clear(&mut self) {
        self.undo.clear();
        self.redo.clear();
        self.retained_bytes = 0;
    }

    fn check_snapshot_size(&self, actual: usize) -> Result<(), SceneHistoryError> {
        if actual > self.max_bytes {
            return Err(SceneHistoryError::SnapshotTooLarge {
                actual,
                limit: self.max_bytes,
            });
        }
        Ok(())
    }

    fn clear_redo(&mut self) {
        for snapshot in self.redo.drain(..) {
            self.retained_bytes = self.retained_bytes.saturating_sub(snapshot.len());
        }
    }

    fn push_opposite(&mut self, snapshot: String, to_redo: bool) {
        let size = snapshot.len();
        if self.max_entries == 0 || size > self.max_bytes || self.max_bytes == 0 {
            return;
        }
        while self.undo.len() + self.redo.len() >= self.max_entries
            || self.retained_bytes.saturating_add(size) > self.max_bytes
        {
            let removed = if to_redo {
                self.redo.pop_front().or_else(|| self.undo.pop_front())
            } else {
                self.undo.pop_front().or_else(|| self.redo.pop_front())
            };
            let Some(removed) = removed else {
                break;
            };
            self.retained_bytes = self.retained_bytes.saturating_sub(removed.len());
        }
        self.retained_bytes = self.retained_bytes.saturating_add(size);
        if to_redo {
            self.redo.push_back(snapshot);
        } else {
            self.undo.push_back(snapshot);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{SceneHistory, SceneHistoryError};
    use z_ideal_math::{Quat, Transform, Vec3};
    use z_ideal_scene::World;

    fn world() -> (World, z_ideal_scene::Entity) {
        let mut world = World::new();
        world
            .register_component::<Transform>()
            .expect("register transform");
        let entity = world.spawn().expect("spawn entity");
        world
            .insert(entity, Transform::default())
            .expect("insert transform");
        (world, entity)
    }

    #[test]
    fn undo_and_redo_restore_versioned_scene_snapshots() {
        let (mut world, entity) = world();
        let mut history = SceneHistory::default();
        let before = SceneHistory::capture(&world).expect("capture before edit");
        world
            .insert(
                entity,
                Transform::new(Vec3::new(3.0, 2.0, 1.0), Quat::IDENTITY, Vec3::ONE)
                    .expect("valid transform"),
            )
            .expect("edit transform");
        history.commit(before).expect("commit edit");

        assert!(history.undo(&mut world).expect("undo"));
        let restored = world.entities()[0];
        assert_eq!(
            world
                .get::<Transform>(restored)
                .expect("restored transform")
                .translation(),
            Vec3::ZERO
        );
        assert!(history.redo(&mut world).expect("redo"));
        let restored = world.entities()[0];
        assert_eq!(
            world
                .get::<Transform>(restored)
                .expect("redone transform")
                .translation(),
            Vec3::new(3.0, 2.0, 1.0)
        );
    }

    #[test]
    fn a_new_edit_clears_redo_history() {
        let (mut world, entity) = world();
        let mut history = SceneHistory::default();
        let first = SceneHistory::capture(&world).expect("capture first state");
        world
            .insert(
                entity,
                Transform::new(Vec3::ONE, Quat::IDENTITY, Vec3::ONE).expect("transform"),
            )
            .expect("first edit");
        history.commit(first).expect("commit first edit");
        assert!(history.undo(&mut world).expect("undo"));

        let second = SceneHistory::capture(&world).expect("capture second state");
        let restored_entity = world.entities()[0];
        world
            .insert(
                restored_entity,
                Transform::new(Vec3::splat(2.0), Quat::IDENTITY, Vec3::ONE).expect("transform"),
            )
            .expect("second edit");
        history.commit(second).expect("commit second edit");
        assert!(!history.can_redo());
    }

    #[test]
    fn oversized_committed_edit_still_invalidates_redo_history() {
        let (mut world, _) = world();
        let snapshot = SceneHistory::capture(&world).expect("capture");
        let size = snapshot.0.len();
        let mut history = SceneHistory::with_limits(2, size);
        history.commit(snapshot).expect("commit initial snapshot");
        assert!(history.undo(&mut world).expect("undo unchanged scene"));
        assert!(history.can_redo());

        let oversized = super::SceneSnapshot("x".repeat(size + 1));
        assert!(matches!(
            history.commit(oversized),
            Err(SceneHistoryError::SnapshotTooLarge { .. })
        ));
        assert!(!history.can_redo());
    }

    #[test]
    fn history_enforces_total_entry_and_byte_limits() {
        let (world, _) = world();
        let snapshot = SceneHistory::capture(&world).expect("capture");
        let size = snapshot.0.len();
        let mut history = SceneHistory::with_limits(1, size);
        history.commit(snapshot).expect("within limits");
        assert_eq!(history.len(), 1);
        assert_eq!(history.retained_bytes(), size);
        let oversized = SceneHistory::capture(&world).expect("capture second");
        let mut tiny = SceneHistory::with_limits(2, size - 1);
        assert!(matches!(
            tiny.commit(oversized),
            Err(SceneHistoryError::SnapshotTooLarge { .. })
        ));
    }
}
