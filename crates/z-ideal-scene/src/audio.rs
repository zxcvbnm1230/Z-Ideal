//! Serializable spatial audio authoring components.

use serde::{Deserialize, Serialize};

use crate::Component;

/// Marks an entity as an audio listener.
///
/// Listener orientation and position are taken from the entity's Transform.
/// When several active listeners exist, runtime policy selects one explicitly.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioListener {
    /// Whether this listener participates in runtime listener selection.
    pub active: bool,
}

impl Default for AudioListener {
    fn default() -> Self {
        Self { active: true }
    }
}

impl Component for AudioListener {
    const ID: &'static str = "z_ideal.audio.listener";
}

/// Describes an audio clip emitter attached to an entity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct AudioEmitter {
    /// Project-relative audio asset URI.
    pub clip_uri: String,
    /// Linear amplitude multiplier in the range 0..=4.
    pub gain: f32,
    /// Playback-rate multiplier in the range 0.25..=4.
    pub pitch: f32,
    /// Whether playback loops after reaching the end of the clip.
    pub looping: bool,
    /// Whether distance attenuation and listener-relative positioning apply.
    pub spatial: bool,
    /// Distance at which spatial attenuation begins.
    pub min_distance: f32,
    /// Distance at which spatial attenuation reaches silence.
    pub max_distance: f32,
}

impl AudioEmitter {
    /// Creates an emitter for a project-relative clip URI.
    pub fn new(clip_uri: impl Into<String>) -> Result<Self, String> {
        let emitter = Self {
            clip_uri: clip_uri.into(),
            gain: 1.0,
            pitch: 1.0,
            looping: false,
            spatial: true,
            min_distance: 1.0,
            max_distance: 100.0,
        };
        emitter.validate()?;
        Ok(emitter)
    }

    /// Validates values loaded from scene data or edited by tools.
    pub fn validate(&self) -> Result<(), String> {
        let uri = self.clip_uri.as_str();
        if uri.is_empty()
            || uri.len() > 1024
            || uri.starts_with('/')
            || uri.contains('\\')
            || uri
                .split('/')
                .any(|part| part.is_empty() || part == "." || part == "..")
            || uri.chars().any(char::is_control)
        {
            return Err("audio clip URI must be a normalized project-relative path".to_owned());
        }
        if !self.gain.is_finite() || !(0.0..=4.0).contains(&self.gain) {
            return Err("audio emitter gain must be finite and between 0 and 4".to_owned());
        }
        if !self.pitch.is_finite() || !(0.25..=4.0).contains(&self.pitch) {
            return Err("audio emitter pitch must be finite and between 0.25 and 4".to_owned());
        }
        if !self.min_distance.is_finite()
            || !self.max_distance.is_finite()
            || self.min_distance <= 0.0
            || self.max_distance <= self.min_distance
        {
            return Err("audio emitter distances must be finite, positive, and ordered".to_owned());
        }
        Ok(())
    }
}

impl Component for AudioEmitter {
    const ID: &'static str = "z_ideal.audio.emitter";

    fn validate(&self) -> Result<(), String> {
        AudioEmitter::validate(self)
    }
}

#[cfg(test)]
mod tests {
    use super::{AudioEmitter, AudioListener};
    use crate::World;

    #[test]
    fn listener_is_serializable_and_registered_with_stable_identity() {
        let mut world = World::new();
        world
            .register_component::<AudioListener>()
            .expect("register listener");
        let entity = world.spawn().expect("spawn entity");
        world
            .insert(entity, AudioListener::default())
            .expect("insert listener");
        let json = world.to_scene_json().expect("serialize listener");
        let mut restored = World::new();
        restored
            .register_component::<AudioListener>()
            .expect("register listener");
        restored.load_scene_json(&json).expect("restore listener");
        assert_eq!(
            restored.get::<AudioListener>(restored.entities()[0]),
            Some(&AudioListener { active: true })
        );
    }

    #[test]
    fn emitter_rejects_unsafe_paths_and_invalid_parameters() {
        for uri in [
            "",
            "/absolute.wav",
            "../outside.wav",
            "audio/../outside.wav",
            "audio\\\\outside.wav",
        ] {
            assert!(AudioEmitter::new(uri).is_err(), "accepted URI {uri:?}");
        }
        let mut emitter = AudioEmitter::new("audio/music.ogg").expect("valid emitter");
        emitter.gain = f32::NAN;
        assert!(emitter.validate().is_err());
        emitter.gain = 1.0;
        emitter.max_distance = emitter.min_distance;
        assert!(emitter.validate().is_err());
    }

    #[test]
    fn emitter_round_trips_through_scene_serialization() {
        let mut world = World::new();
        world
            .register_component::<AudioEmitter>()
            .expect("register emitter");
        let entity = world.spawn().expect("spawn entity");
        let emitter = AudioEmitter::new("audio/ambience.ogg").expect("valid emitter");
        world
            .insert(entity, emitter.clone())
            .expect("insert emitter");
        let json = world.to_scene_json().expect("serialize emitter");
        let mut restored = World::new();
        restored
            .register_component::<AudioEmitter>()
            .expect("register emitter");
        restored.load_scene_json(&json).expect("restore emitter");
        assert_eq!(
            restored.get::<AudioEmitter>(restored.entities()[0]),
            Some(&emitter)
        );
    }
}
