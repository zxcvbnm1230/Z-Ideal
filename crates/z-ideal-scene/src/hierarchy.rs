//! Parent/child relationships with cycle-safe updates and persistent sibling order.

use std::collections::HashMap;

use crate::Entity;

/// Invalid hierarchy operation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, thiserror::Error)]
pub enum HierarchyError {
    /// An entity cannot parent itself.
    #[error("an entity cannot be its own parent")]
    SelfParent,
    /// The requested parent would create a cycle.
    #[error("the requested parent would create a hierarchy cycle")]
    Cycle,
    /// The requested sibling position is outside the current sibling list.
    #[error("sibling index {index} is outside the valid range 0..{sibling_count}")]
    InvalidSiblingIndex {
        /// Requested zero-based sibling position.
        index: usize,
        /// Number of siblings, including the entity being moved.
        sibling_count: usize,
    },
}

/// World-owned parent/child index with stable, editable sibling ordering.
#[derive(Debug, Default)]
pub(crate) struct Hierarchy {
    parents: HashMap<Entity, Entity>,
    siblings: HashMap<Option<Entity>, Vec<Entity>>,
}

impl Hierarchy {
    pub(crate) fn add_root(&mut self, entity: Entity) {
        self.siblings.entry(None).or_default().push(entity);
    }

    pub(crate) fn parent_of(&self, entity: Entity) -> Option<Entity> {
        self.parents.get(&entity).copied()
    }

    pub(crate) fn roots(&self) -> Vec<Entity> {
        self.siblings.get(&None).cloned().unwrap_or_default()
    }

    pub(crate) fn children_of(&self, entity: Entity) -> Vec<Entity> {
        self.siblings
            .get(&Some(entity))
            .cloned()
            .unwrap_or_default()
    }

    pub(crate) fn siblings_of(&self, entity: Entity) -> Vec<Entity> {
        self.siblings
            .get(&self.parent_of(entity))
            .cloned()
            .unwrap_or_default()
    }

    pub(crate) fn set_sibling_index(
        &mut self,
        entity: Entity,
        index: usize,
    ) -> Result<(), HierarchyError> {
        let parent = self.parent_of(entity);
        let siblings =
            self.siblings
                .get_mut(&parent)
                .ok_or(HierarchyError::InvalidSiblingIndex {
                    index,
                    sibling_count: 0,
                })?;
        let sibling_count = siblings.len();
        let Some(current_index) = siblings.iter().position(|sibling| *sibling == entity) else {
            return Err(HierarchyError::InvalidSiblingIndex {
                index,
                sibling_count,
            });
        };
        if index >= sibling_count {
            return Err(HierarchyError::InvalidSiblingIndex {
                index,
                sibling_count,
            });
        }
        if current_index != index {
            let moved = siblings.remove(current_index);
            siblings.insert(index, moved);
        }
        Ok(())
    }

    pub(crate) fn ordered_entities(&self) -> Vec<Entity> {
        let mut ordered = Vec::with_capacity(self.siblings.values().map(Vec::len).sum::<usize>());
        let mut pending: Vec<_> = self.roots().into_iter().rev().collect();
        while let Some(entity) = pending.pop() {
            ordered.push(entity);
            pending.extend(self.children_of(entity).into_iter().rev());
        }
        ordered
    }

    pub(crate) fn set_parent(
        &mut self,
        child: Entity,
        parent: Option<Entity>,
    ) -> Result<(), HierarchyError> {
        if let Some(parent) = parent {
            if child == parent {
                return Err(HierarchyError::SelfParent);
            }
            let mut cursor = Some(parent);
            while let Some(ancestor) = cursor {
                if ancestor == child {
                    return Err(HierarchyError::Cycle);
                }
                cursor = self.parents.get(&ancestor).copied();
            }
        }

        let old_parent = self.parent_of(child);
        if old_parent == parent {
            return Ok(());
        }
        self.remove_from_siblings(child, old_parent);
        if let Some(parent) = parent {
            self.parents.insert(child, parent);
        } else {
            self.parents.remove(&child);
        }
        self.siblings.entry(parent).or_default().push(child);
        Ok(())
    }

    fn remove_from_siblings(&mut self, entity: Entity, parent: Option<Entity>) {
        let remove_list = if let Some(siblings) = self.siblings.get_mut(&parent) {
            siblings.retain(|sibling| *sibling != entity);
            siblings.is_empty()
        } else {
            false
        };
        if remove_list {
            self.siblings.remove(&parent);
        }
    }

    pub(crate) fn remove_entity(&mut self, entity: Entity) {
        let parent = self.parents.remove(&entity);
        self.remove_from_siblings(entity, parent);

        let children = self.siblings.remove(&Some(entity)).unwrap_or_default();
        if !children.is_empty() {
            let roots = self.siblings.entry(None).or_default();
            for child in children {
                self.parents.remove(&child);
                roots.push(child);
            }
        }
    }
}
