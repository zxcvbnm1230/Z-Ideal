//! Scene-driven audio emitter playback synchronization.
use std::collections::HashMap;

use z_ideal_assets::AssetUri;
use z_ideal_audio::{
    AudioClipCache, AudioEngine, AudioError, AudioPlaybackSettings, AudioSpatialSettings,
    AudioVoiceId,
};
use z_ideal_math::{Mat4, Vec3};
use z_ideal_scene::{AudioEmitter, AudioListener, Entity, World, WorldError};

/// A non-fatal issue encountered while synchronizing scene audio emitters.
#[derive(Debug, thiserror::Error)]
pub enum RuntimeAudioDiagnostic {
    /// An emitter URI could not be represented as a validated asset URI.
    #[error("entity {entity:?} has invalid audio URI {uri:?}")]
    InvalidUri { entity: Entity, uri: String },
    /// The emitter's clip has not been loaded into the runtime audio cache.
    #[error("entity {entity:?} references audio clip {uri}, which is not loaded")]
    MissingClip { entity: Entity, uri: AssetUri },
    /// A spatial emitter has no active listener in the scene.
    #[error("spatial audio emitter {entity:?} has no active audio listener")]
    MissingListener { entity: Entity },
    /// A scene world transform could not be resolved.
    #[error("could not resolve audio transform for entity {entity:?}: {source}")]
    WorldTransform {
        entity: Entity,
        #[source]
        source: WorldError,
    },
    /// A world transform cannot provide a finite position and listener-right axis.
    #[error("entity {entity:?} has a non-finite or degenerate spatial transform")]
    InvalidSpatialTransform { entity: Entity },
    /// Playback could not be started, updated, or stopped for this entity.
    #[error("audio playback synchronization failed for entity {entity:?}: {source}")]
    Playback {
        entity: Entity,
        #[source]
        source: AudioError,
    },
}

#[derive(Debug, Clone, PartialEq)]
struct PlaybackKey {
    uri: AssetUri,
    settings: AudioPlaybackSettings,
}

#[derive(Debug)]
struct ActiveEmitter {
    key: PlaybackKey,
    voice: AudioVoiceId,
    spatial: AudioSpatialSettings,
}

#[derive(Debug, Clone, Copy)]
struct ListenerPose {
    position: Vec3,
    right: Vec3,
}

fn listener_pose(world: &World) -> Result<Option<ListenerPose>, RuntimeAudioDiagnostic> {
    // entities_with is sorted by entity slot; the first active listener is the
    // deterministic winner when a scene contains multiple active listeners.
    for entity in world.entities_with::<AudioListener>() {
        let Some(listener) = world.get::<AudioListener>(entity) else {
            continue;
        };
        if !listener.active {
            continue;
        }
        let matrix = world
            .world_transform(entity)
            .map_err(|source| RuntimeAudioDiagnostic::WorldTransform { entity, source })?;
        if !matrix.is_finite() {
            return Err(RuntimeAudioDiagnostic::InvalidSpatialTransform { entity });
        }
        let right = matrix.x_axis.truncate();
        let right_length_squared = right.length_squared();
        if !right_length_squared.is_finite() || right_length_squared <= f32::EPSILON {
            return Err(RuntimeAudioDiagnostic::InvalidSpatialTransform { entity });
        }
        return Ok(Some(ListenerPose {
            position: matrix.w_axis.truncate(),
            right: right / right_length_squared.sqrt(),
        }));
    }
    Ok(None)
}

fn spatial_settings(
    world: &World,
    entity: Entity,
    emitter: &AudioEmitter,
    listener: ListenerPose,
) -> Result<AudioSpatialSettings, RuntimeAudioDiagnostic> {
    let matrix: Mat4 = world
        .world_transform(entity)
        .map_err(|source| RuntimeAudioDiagnostic::WorldTransform { entity, source })?;
    if !matrix.is_finite() {
        return Err(RuntimeAudioDiagnostic::InvalidSpatialTransform { entity });
    }
    let position = matrix.w_axis.truncate();
    let offset = position - listener.position;
    let distance = offset.length();
    if !position.is_finite() || !distance.is_finite() {
        return Err(RuntimeAudioDiagnostic::InvalidSpatialTransform { entity });
    }
    let attenuation_gain = if distance <= emitter.min_distance {
        1.0
    } else if distance >= emitter.max_distance {
        0.0
    } else {
        (emitter.max_distance - distance) / (emitter.max_distance - emitter.min_distance)
    };
    let pan = if distance > f32::EPSILON {
        (offset.dot(listener.right) / distance).clamp(-1.0, 1.0)
    } else {
        0.0
    };
    Ok(AudioSpatialSettings {
        attenuation_gain,
        pan,
    })
}

/// Owns runtime voices and the decoded clip cache for one scene simulation.
///
/// Call `sync` after scene/script updates. Emitters with changed URI or
/// playback settings are restarted; removed emitters are stopped. Spatial
/// emitters use the first active listener by entity slot order, world-space
/// distance, linear attenuation between min/max distance, and listener-right
/// stereo balance. Scenes without an active listener report a diagnostic and
/// do not play spatial emitters; non-spatial emitters remain independent.
pub struct RuntimeAudioSystem {
    engine: AudioEngine,
    clips: AudioClipCache,
    active: HashMap<Entity, ActiveEmitter>,
}

impl RuntimeAudioSystem {
    /// Creates a scene audio system around an explicitly initialized engine.
    #[must_use]
    pub fn new(engine: AudioEngine) -> Self {
        Self {
            engine,
            clips: AudioClipCache::new(),
            active: HashMap::new(),
        }
    }

    /// Loads and caches encoded audio bytes under a validated project URI.
    pub fn load_clip(&mut self, uri: AssetUri, encoded: &[u8]) -> Result<(), AudioError> {
        self.clips.load(uri, encoded).map(|_| ())
    }

    /// Loads every asset in a verified package into this system.
    ///
    /// Callers should prepare a new system and publish it only after this method
    /// succeeds when package replacement must be all-or-nothing.
    pub(crate) fn load_package(
        &mut self,
        package: &super::RuntimeAudioPackage,
    ) -> Result<(), super::RuntimeAudioPackageError> {
        for uri in package.audio_uris() {
            package.load_clip(self, uri)?;
        }
        Ok(())
    }

    /// Evicts a decoded clip. Active voices retain their own shared clip data.
    pub fn unload_clip(
        &mut self,
        uri: &AssetUri,
    ) -> Option<std::sync::Arc<z_ideal_audio::AudioClip>> {
        self.clips.remove(uri)
    }

    /// Synchronizes all scene emitters with active voices.
    ///
    /// Missing clips and per-entity playback failures are returned as
    /// diagnostics so one invalid emitter does not prevent other emitters
    /// from being processed.
    pub fn sync(&mut self, world: &World) -> Vec<RuntimeAudioDiagnostic> {
        let entities = world.entities_with::<AudioEmitter>();
        let mut diagnostics = Vec::new();
        let mut desired = HashMap::with_capacity(entities.len());
        let listener = match listener_pose(world) {
            Ok(listener) => listener,
            Err(diagnostic) => {
                diagnostics.push(diagnostic);
                None
            }
        };

        for entity in entities {
            let Some(emitter) = world.get::<AudioEmitter>(entity) else {
                continue;
            };
            let uri = match AssetUri::new(emitter.clip_uri.clone()) {
                Ok(uri) => uri,
                Err(_) => {
                    diagnostics.push(RuntimeAudioDiagnostic::InvalidUri {
                        entity,
                        uri: emitter.clip_uri.clone(),
                    });
                    continue;
                }
            };
            let settings = AudioPlaybackSettings {
                gain: emitter.gain,
                pitch: emitter.pitch,
                looping: emitter.looping,
            };
            let spatial = if emitter.spatial {
                let Some(listener) = listener else {
                    diagnostics.push(RuntimeAudioDiagnostic::MissingListener { entity });
                    continue;
                };
                match spatial_settings(world, entity, emitter, listener) {
                    Ok(spatial) => spatial,
                    Err(diagnostic) => {
                        diagnostics.push(diagnostic);
                        continue;
                    }
                }
            } else {
                AudioSpatialSettings::default()
            };
            let key = PlaybackKey {
                uri: uri.clone(),
                settings,
            };
            desired.insert(entity, key.clone());

            if let Some(active) = self.active.get_mut(&entity)
                && active.key == key
            {
                if active.spatial != spatial {
                    match self.engine.set_spatial_settings(active.voice, spatial) {
                        Ok(true) => active.spatial = spatial,
                        // A completed one-shot voice is no longer in the mixer;
                        // keep the emitter's one-shot lifecycle without restarting it.
                        Ok(false) => active.spatial = spatial,
                        Err(source) => {
                            diagnostics.push(RuntimeAudioDiagnostic::Playback { entity, source });
                        }
                    }
                }
                continue;
            }
            if let Some(active) = self.active.remove(&entity)
                && let Err(source) = self.engine.stop(active.voice)
            {
                diagnostics.push(RuntimeAudioDiagnostic::Playback { entity, source });
            }
            let Some(clip) = self.clips.get(&uri) else {
                diagnostics.push(RuntimeAudioDiagnostic::MissingClip { entity, uri });
                continue;
            };
            match self.engine.play_spatial(clip, settings, spatial) {
                Ok(voice) => {
                    self.active.insert(
                        entity,
                        ActiveEmitter {
                            key,
                            voice,
                            spatial,
                        },
                    );
                }
                Err(source) => {
                    diagnostics.push(RuntimeAudioDiagnostic::Playback { entity, source })
                }
            }
        }

        let removed: Vec<_> = self
            .active
            .keys()
            .filter(|entity| !desired.contains_key(entity))
            .copied()
            .collect();
        for entity in removed {
            if let Some(active) = self.active.remove(&entity)
                && let Err(source) = self.engine.stop(active.voice)
            {
                diagnostics.push(RuntimeAudioDiagnostic::Playback { entity, source });
            }
        }
        diagnostics
    }

    /// Stops all scene voices and releases the native audio device.
    pub fn shutdown(&mut self) -> Result<(), AudioError> {
        self.active.clear();
        self.engine.shutdown()
    }

    /// Number of emitter voices currently owned by this system.
    #[must_use]
    pub fn active_voice_count(&self) -> usize {
        self.active.len()
    }
}

#[cfg(test)]
mod tests {
    use super::{RuntimeAudioDiagnostic, RuntimeAudioSystem};
    use z_ideal_assets::AssetUri;
    use z_ideal_audio::AudioEngine;
    use z_ideal_math::{Transform, Vec3};
    use z_ideal_scene::{AudioEmitter, AudioListener, World};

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

    fn world_with_emitter(uri: &str) -> (World, z_ideal_scene::Entity) {
        let mut world = World::new();
        world
            .register_component::<AudioEmitter>()
            .expect("register emitter");
        world
            .register_component::<AudioListener>()
            .expect("register listener");
        world
            .register_component::<Transform>()
            .expect("register transform");
        let listener = world.spawn().expect("spawn listener");
        world
            .insert(listener, AudioListener::default())
            .expect("insert listener");
        world
            .insert(listener, Transform::default())
            .expect("insert listener transform");
        let entity = world.spawn().expect("spawn emitter");
        world
            .insert(entity, Transform::default())
            .expect("insert transform");
        world
            .insert(entity, AudioEmitter::new(uri).expect("valid emitter"))
            .expect("insert emitter");
        (world, entity)
    }

    #[test]
    fn emitter_sync_starts_reuses_replaces_and_stops_voices() {
        let mut system = RuntimeAudioSystem::new(AudioEngine::open_null().expect("null backend"));
        let uri = AssetUri::new("audio/test.wav").expect("URI");
        system
            .load_clip(uri, &pcm16_wav(&[1000; 64]))
            .expect("load clip");
        let (mut world, entity) = world_with_emitter("audio/test.wav");

        assert!(system.sync(&world).is_empty());
        assert_eq!(system.active_voice_count(), 1);
        let first_voice = system.active.get(&entity).expect("active voice").voice;
        assert!(
            system.sync(&world).is_empty(),
            "unchanged emitter must reuse voice"
        );
        assert_eq!(system.active_voice_count(), 1);
        assert_eq!(
            system.active.get(&entity).expect("reused voice").voice,
            first_voice
        );

        world.get_mut::<AudioEmitter>(entity).expect("emitter").gain = 0.5;
        assert!(
            system.sync(&world).is_empty(),
            "changed settings restart voice"
        );
        assert_eq!(system.active_voice_count(), 1);
        assert_ne!(
            system.active.get(&entity).expect("restarted voice").voice,
            first_voice
        );

        world
            .remove::<AudioEmitter>(entity)
            .expect("remove emitter");
        assert!(system.sync(&world).is_empty());
        assert_eq!(system.active_voice_count(), 0);
        system.shutdown().expect("shutdown");
    }

    #[test]
    fn spatial_emitter_uses_first_active_listener_and_tracks_world_transform() {
        let mut system = RuntimeAudioSystem::new(AudioEngine::open_null().expect("null backend"));
        system
            .load_clip(
                AssetUri::new("audio/test.wav").expect("URI"),
                &pcm16_wav(&[1000; 256]),
            )
            .expect("load clip");
        let (mut world, entity) = world_with_emitter("audio/test.wav");
        let listeners = world.entities_with::<AudioListener>();
        let first_listener = listeners[0];
        let second_listener = world.spawn().expect("spawn second listener");
        world
            .insert(
                second_listener,
                Transform::new(
                    Vec3::new(9.0, 0.0, 0.0),
                    z_ideal_math::Quat::IDENTITY,
                    Vec3::ONE,
                )
                .expect("second listener transform"),
            )
            .expect("insert second listener transform");
        world
            .insert(second_listener, AudioListener::default())
            .expect("insert second listener");
        let parent = world.spawn().expect("spawn emitter parent");
        world
            .insert(
                parent,
                Transform::new(
                    Vec3::new(2.0, 0.0, 0.0),
                    z_ideal_math::Quat::IDENTITY,
                    Vec3::ONE,
                )
                .expect("parent transform"),
            )
            .expect("insert parent transform");
        world
            .set_parent(entity, Some(parent))
            .expect("parent emitter");
        world
            .get_mut::<AudioEmitter>(entity)
            .expect("emitter")
            .max_distance = 11.0;
        world
            .get_mut::<Transform>(entity)
            .expect("emitter transform")
            .set_translation(Vec3::new(8.0, 0.0, 0.0))
            .expect("move emitter locally");

        assert!(system.sync(&world).is_empty());
        let active = system.active.get(&entity).expect("spatial voice");
        let first_voice = active.voice;
        assert!((active.spatial.attenuation_gain - 0.1).abs() < 1.0e-5);
        assert!((active.spatial.pan - 1.0).abs() < 1.0e-5);
        assert_eq!(
            world.entities_with::<AudioListener>()[0],
            first_listener,
            "lowest entity slot is the deterministic listener"
        );

        world
            .get_mut::<AudioListener>(first_listener)
            .expect("first listener")
            .active = false;
        assert!(system.sync(&world).is_empty());
        let active = system
            .active
            .get(&entity)
            .expect("voice with second listener");
        assert!((active.spatial.attenuation_gain - 1.0).abs() < 1.0e-5);
        assert!((active.spatial.pan - 1.0).abs() < 1.0e-5);
        world
            .get_mut::<AudioListener>(first_listener)
            .expect("first listener")
            .active = true;
        world
            .get_mut::<Transform>(first_listener)
            .expect("first listener transform")
            .set_rotation(z_ideal_math::Quat::from_rotation_y(
                std::f32::consts::FRAC_PI_2,
            ))
            .expect("rotate listener");
        assert!(system.sync(&world).is_empty());
        assert!(
            system
                .active
                .get(&entity)
                .expect("rotated listener voice")
                .spatial
                .pan
                .abs()
                < 1.0e-5
        );
        world
            .get_mut::<Transform>(first_listener)
            .expect("first listener transform")
            .set_rotation(z_ideal_math::Quat::IDENTITY)
            .expect("reset listener rotation");

        world
            .get_mut::<Transform>(parent)
            .expect("parent transform")
            .set_translation(Vec3::ZERO)
            .expect("move parent");
        world
            .get_mut::<Transform>(entity)
            .expect("emitter transform")
            .set_translation(Vec3::new(0.0, 0.0, -10.0))
            .expect("move emitter in front of listener");
        assert!(system.sync(&world).is_empty());
        let active = system.active.get(&entity).expect("updated spatial voice");
        assert_eq!(
            active.voice, first_voice,
            "movement must not restart playback"
        );
        assert!((active.spatial.pan).abs() < 1.0e-5);
        assert!((active.spatial.attenuation_gain - 0.1).abs() < 1.0e-5);
        system.shutdown().expect("shutdown");
    }

    #[test]
    fn spatial_emitter_requires_active_listener_but_non_spatial_does_not() {
        let mut system = RuntimeAudioSystem::new(AudioEngine::open_null().expect("null backend"));
        system
            .load_clip(
                AssetUri::new("audio/test.wav").expect("URI"),
                &pcm16_wav(&[1000; 64]),
            )
            .expect("load clip");
        let mut world = World::new();
        world
            .register_component::<AudioEmitter>()
            .expect("emitter registration");
        world
            .register_component::<AudioListener>()
            .expect("listener registration");
        world
            .register_component::<Transform>()
            .expect("transform registration");
        let entity = world.spawn().expect("spawn emitter");
        world
            .insert(entity, Transform::default())
            .expect("insert transform");
        world
            .insert(
                entity,
                AudioEmitter::new("audio/test.wav").expect("emitter"),
            )
            .expect("insert emitter");

        let diagnostics = system.sync(&world);
        assert!(matches!(
            diagnostics.as_slice(),
            [RuntimeAudioDiagnostic::MissingListener { entity: missing }] if *missing == entity
        ));
        assert_eq!(system.active_voice_count(), 0);

        world
            .get_mut::<AudioEmitter>(entity)
            .expect("emitter")
            .spatial = false;
        assert!(system.sync(&world).is_empty());
        assert_eq!(system.active_voice_count(), 1);
        system.shutdown().expect("shutdown");
    }

    #[test]
    fn runtime_simulation_automatically_syncs_audio_and_surfaces_diagnostics() {
        use crate::{RuntimeSimulation, RuntimeSimulationConfig};
        use std::time::Duration;

        let mut simulation =
            RuntimeSimulation::new(RuntimeSimulationConfig::default()).expect("runtime simulation");
        simulation
            .set_audio_engine(AudioEngine::open_null().expect("null backend"))
            .expect("install audio engine");
        let listener = simulation.world_mut().spawn().expect("spawn listener");
        simulation
            .world_mut()
            .insert(listener, AudioListener::default())
            .expect("insert listener");
        let entity = simulation.world_mut().spawn().expect("spawn emitter");
        simulation
            .world_mut()
            .insert(
                entity,
                AudioEmitter::new("audio/missing.wav").expect("valid emitter"),
            )
            .expect("insert emitter");
        let report = simulation.advance(Duration::ZERO).expect("advance frame");
        assert_eq!(report.audio_diagnostics.len(), 1);
        assert!(report.audio_diagnostics[0].contains("not loaded"));

        simulation
            .load_audio_clip(
                AssetUri::new("audio/missing.wav").expect("URI"),
                &pcm16_wav(&[1000; 64]),
            )
            .expect("load clip");
        let report = simulation.advance(Duration::ZERO).expect("advance frame");
        assert!(report.audio_diagnostics.is_empty());
        assert_eq!(simulation.audio_active_voice_count(), 1);
        simulation
            .world_mut()
            .remove::<AudioEmitter>(entity)
            .expect("remove emitter");
        simulation
            .advance(Duration::ZERO)
            .expect("advance removal frame");
        assert_eq!(simulation.audio_active_voice_count(), 0);
        let _ = simulation.shutdown();
    }

    #[test]
    fn missing_clip_is_reported_and_does_not_block_other_emitters() {
        let mut system = RuntimeAudioSystem::new(AudioEngine::open_null().expect("null backend"));
        let mut world = World::new();
        world
            .register_component::<AudioEmitter>()
            .expect("register emitter");
        world
            .register_component::<AudioListener>()
            .expect("register listener");
        let listener = world.spawn().expect("spawn listener");
        world
            .insert(listener, AudioListener::default())
            .expect("insert listener");
        let missing = world.spawn().expect("spawn missing");
        world
            .insert(
                missing,
                AudioEmitter::new("audio/missing.wav").expect("emitter"),
            )
            .expect("insert");
        let valid = world.spawn().expect("spawn valid");
        world
            .insert(
                valid,
                AudioEmitter::new("audio/valid.wav").expect("emitter"),
            )
            .expect("insert");
        system
            .load_clip(
                AssetUri::new("audio/valid.wav").expect("URI"),
                &pcm16_wav(&[1000; 64]),
            )
            .expect("load");
        let diagnostics = system.sync(&world);
        assert_eq!(diagnostics.len(), 1);
        assert!(
            matches!(diagnostics[0], RuntimeAudioDiagnostic::MissingClip { entity, .. } if entity == missing)
        );
        assert_eq!(system.active_voice_count(), 1);
        system.shutdown().expect("shutdown");
    }
}
