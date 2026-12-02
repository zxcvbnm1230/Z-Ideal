//! Owned PCM audio resources and a miniaudio playback device.
//!
//! The device callback never waits for the control thread. If mixer access is
//! contended or poisoned, it emits silence for that buffer. Clips own immutable
//! interleaved samples and may be shared between voices.
#![forbid(unsafe_code)]

use std::{
    collections::HashMap,
    sync::{Arc, Mutex, TryLockError},
};

use maudio::{
    audio::sample_rate::SampleRate,
    backend::Backend,
    context::{Context, ContextBuilder},
    data_source::sources::decoder::{DecoderBuilder, DecoderOps},
    device::{
        Device, DeviceOps,
        device_builder::{DeviceBuilder, DeviceBuilderOps},
    },
};
use thiserror::Error;
use z_ideal_assets::AssetUri;

/// Stable package identifier for diagnostics and tooling.
pub const CRATE_NAME: &str = "z-ideal-audio";
/// Default playback sample rate.
pub const DEFAULT_SAMPLE_RATE: u32 = 48_000;
/// Initial mixer output channel count.
pub const OUTPUT_CHANNELS: u32 = 2;
/// Maximum decoded PCM samples retained by one clip.
pub const MAX_AUDIO_CLIP_SAMPLES: usize = 16 * 1024 * 1024;
/// Maximum encoded audio payload accepted by the in-memory decoder.
pub const MAX_ENCODED_AUDIO_BYTES: usize = 64 * 1024 * 1024;
/// Maximum simultaneous voices in one engine.
pub const MAX_AUDIO_VOICES: usize = 256;

/// Immutable interleaved floating-point PCM audio.
#[derive(Debug, Clone)]
pub struct AudioClip {
    samples: Arc<[f32]>,
    channels: u32,
    sample_rate: u32,
}

impl AudioClip {
    /// Decodes an encoded audio asset to bounded, immutable stereo PCM.
    ///
    /// The decoder converts supported source formats to 48 kHz floating-point
    /// stereo. Both encoded input size and decoded sample count are bounded;
    /// decoding is performed synchronously and should run on an asset-loading
    /// thread, never from the playback callback.
    pub fn decode(encoded: &[u8]) -> Result<Self, AudioError> {
        if encoded.is_empty() {
            return Err(AudioError::InvalidEncodedAudio);
        }
        if encoded.len() > MAX_ENCODED_AUDIO_BYTES {
            return Err(AudioError::EncodedAudioTooLarge);
        }
        let mut config = DecoderBuilder::new_f32();
        config.channels(OUTPUT_CHANNELS);
        config.sample_rate(SampleRate::Sr48000);
        let mut decoder = config
            .copy_memory(encoded.to_vec())
            .map_err(|_| AudioError::InvalidEncodedAudio)?;
        let frame_count = usize::try_from(
            decoder
                .length_pcm()
                .map_err(|_| AudioError::InvalidEncodedAudio)?,
        )
        .map_err(|_| AudioError::InvalidEncodedAudio)?;
        let max_frames = MAX_AUDIO_CLIP_SAMPLES / OUTPUT_CHANNELS as usize;
        if frame_count == 0 || frame_count > max_frames {
            return Err(AudioError::InvalidEncodedAudio);
        }
        let mut samples = Vec::with_capacity(frame_count * OUTPUT_CHANNELS as usize);
        let mut chunk = vec![0.0_f32; 4096 * OUTPUT_CHANNELS as usize];
        let mut remaining_frames = frame_count;
        while remaining_frames > 0 {
            let chunk_frames = remaining_frames.min(4096);
            let chunk_samples = chunk_frames
                .checked_mul(OUTPUT_CHANNELS as usize)
                .ok_or(AudioError::InvalidEncodedAudio)?;
            let decoded = decoder
                .read_pcm_frames_into(&mut chunk[..chunk_samples])
                .map_err(|_| AudioError::InvalidEncodedAudio)?;
            if decoded == 0 || decoded > chunk_frames {
                return Err(AudioError::InvalidEncodedAudio);
            }
            let sample_count = decoded
                .checked_mul(OUTPUT_CHANNELS as usize)
                .ok_or(AudioError::InvalidEncodedAudio)?;
            samples.extend_from_slice(&chunk[..sample_count]);
            remaining_frames = remaining_frames
                .checked_sub(decoded)
                .ok_or(AudioError::InvalidEncodedAudio)?;
        }
        Self::new(samples, OUTPUT_CHANNELS, DEFAULT_SAMPLE_RATE)
            .map_err(|_| AudioError::InvalidEncodedAudio)
    }

    /// Creates a clip from interleaved PCM samples.
    ///
    /// One or two channels are supported. Empty clips, invalid sample rates,
    /// incomplete frames, and non-finite samples are rejected.
    pub fn new(
        samples: impl Into<Arc<[f32]>>,
        channels: u32,
        sample_rate: u32,
    ) -> Result<Self, AudioError> {
        let samples = samples.into();
        if !(1..=2).contains(&channels)
            || !(8_000..=192_000).contains(&sample_rate)
            || samples.is_empty()
            || samples.len() > MAX_AUDIO_CLIP_SAMPLES
            || samples.len() % channels as usize != 0
            || samples.iter().any(|sample| !sample.is_finite())
        {
            return Err(AudioError::InvalidClip);
        }
        Ok(Self {
            samples,
            channels,
            sample_rate,
        })
    }

    /// Number of source frames.
    #[must_use]
    pub fn frame_count(&self) -> usize {
        self.samples.len() / self.channels as usize
    }

    /// Source channel count (mono or stereo).
    #[must_use]
    pub const fn channels(&self) -> u32 {
        self.channels
    }

    /// Source sample rate in Hz.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    fn stereo_frame(&self, frame: usize) -> (f32, f32) {
        let base = frame * self.channels as usize;
        if self.channels == 1 {
            let sample = self.samples[base];
            (sample, sample)
        } else {
            (self.samples[base], self.samples[base + 1])
        }
    }
}

/// Cache of decoded clips keyed by validated project-relative asset URI.
///
/// Cache ownership is separate from voice ownership: active voices retain an
/// `Arc` even after an entry is explicitly evicted. Replacing changed source
/// data requires an explicit `remove` before loading it again.
#[derive(Debug, Default)]
pub struct AudioClipCache {
    entries: HashMap<AssetUri, Arc<AudioClip>>,
}

impl AudioClipCache {
    /// Creates an empty decoded-clip cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// Returns a shared decoded clip when the URI is already cached.
    #[must_use]
    pub fn get(&self, uri: &AssetUri) -> Option<Arc<AudioClip>> {
        self.entries.get(uri).cloned()
    }

    /// Decodes and caches an asset, or returns the existing cached value.
    pub fn load(&mut self, uri: AssetUri, encoded: &[u8]) -> Result<Arc<AudioClip>, AudioError> {
        if let Some(clip) = self.entries.get(&uri) {
            return Ok(Arc::clone(clip));
        }
        let clip = Arc::new(AudioClip::decode(encoded)?);
        self.entries.insert(uri, Arc::clone(&clip));
        Ok(clip)
    }

    /// Evicts the cache's reference without invalidating active voice handles.
    pub fn remove(&mut self, uri: &AssetUri) -> Option<Arc<AudioClip>> {
        self.entries.remove(uri)
    }

    /// Removes all cache entries; outstanding voice handles remain valid.
    pub fn clear(&mut self) {
        self.entries.clear();
    }

    /// Number of decoded clips currently owned by the cache.
    #[must_use]
    pub fn len(&self) -> usize {
        self.entries.len()
    }

    /// Whether the cache contains no decoded clips.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.entries.is_empty()
    }
}

/// Stable identifier for a voice owned by an AudioEngine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct AudioVoiceId(u64);

impl AudioVoiceId {
    /// Returns the opaque numeric identifier.
    #[must_use]
    pub const fn get(self) -> u64 {
        self.0
    }
}

/// Playback options for one voice.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioPlaybackSettings {
    /// Linear amplitude multiplier, constrained to the range 0..=4.
    pub gain: f32,
    /// Playback-rate multiplier, constrained to the range 0.25..=4.
    pub pitch: f32,
    /// Whether playback wraps to the beginning when the clip ends.
    pub looping: bool,
}

impl Default for AudioPlaybackSettings {
    fn default() -> Self {
        Self {
            gain: 1.0,
            pitch: 1.0,
            looping: false,
        }
    }
}

/// Per-voice spatial attenuation and listener-relative stereo balance.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AudioSpatialSettings {
    /// Linear distance attenuation multiplier in the range 0..=1.
    pub attenuation_gain: f32,
    /// Listener-right stereo balance in the range -1 (left) to 1 (right).
    pub pan: f32,
}

impl Default for AudioSpatialSettings {
    fn default() -> Self {
        Self {
            attenuation_gain: 1.0,
            pan: 0.0,
        }
    }
}

/// Audio subsystem failures.
#[derive(Debug, Error)]
pub enum AudioError {
    /// Clip data is malformed or outside supported limits.
    #[error("audio clip must contain finite mono/stereo PCM at 8–192 kHz with complete frames")]
    InvalidClip,
    /// Encoded input exceeds the decoder input limit.
    #[error("encoded audio exceeds the {MAX_ENCODED_AUDIO_BYTES}-byte input limit")]
    EncodedAudioTooLarge,
    /// The encoded audio could not be decoded into a supported clip.
    #[error("encoded audio is empty, malformed, or exceeds the decoded PCM limit")]
    InvalidEncodedAudio,
    /// Playback gain is invalid.
    #[error("audio gain must be finite and between 0 and 4")]
    InvalidGain,
    /// Playback pitch is invalid.
    #[error("audio pitch must be finite and between 0.25 and 4")]
    InvalidPitch,
    /// Spatial attenuation or pan is invalid.
    #[error("audio spatial attenuation must be finite in 0..=1 and pan finite in -1..=1")]
    InvalidSpatialSettings,
    /// Voice identifier space is exhausted.
    #[error("audio voice identifier space is exhausted")]
    VoiceIdExhausted,
    /// The engine has reached its simultaneous voice limit.
    #[error("audio engine voice limit ({MAX_AUDIO_VOICES}) has been reached")]
    VoiceLimitReached,
    /// Mixer state was poisoned by a panic on a control thread.
    #[error("audio mixer state is unavailable because its lock was poisoned")]
    MixerUnavailable,
    /// The native device has already been shut down.
    #[error("audio playback device is not running")]
    DeviceNotRunning,
    /// Native audio backend failed.
    #[error("native audio backend error: {0:?}")]
    Backend(maudio::MaudioError),
}

impl From<maudio::MaudioError> for AudioError {
    fn from(error: maudio::MaudioError) -> Self {
        Self::Backend(error)
    }
}

#[derive(Debug)]
struct Voice {
    id: AudioVoiceId,
    clip: Arc<AudioClip>,
    cursor: f64,
    gain: f32,
    pitch: f32,
    looping: bool,
    spatial: AudioSpatialSettings,
}

#[derive(Debug, Default)]
struct Mixer {
    voices: Vec<Voice>,
}

impl Mixer {
    fn render(&mut self, output: &mut [f32], output_rate: u32) {
        output.fill(0.0);
        if output_rate == 0 {
            return;
        }
        let frame_count = output.len() / OUTPUT_CHANNELS as usize;
        for voice in &mut self.voices {
            let clip_frames = voice.clip.frame_count();
            let step =
                f64::from(voice.clip.sample_rate) / f64::from(output_rate) * f64::from(voice.pitch);
            for output_frame in 0..frame_count {
                if voice.cursor.floor() as usize >= clip_frames {
                    if voice.looping {
                        voice.cursor %= clip_frames as f64;
                    } else {
                        break;
                    }
                }
                let source_frame = voice.cursor.floor() as usize;
                let next_frame = if source_frame + 1 < clip_frames {
                    source_frame + 1
                } else if voice.looping {
                    0
                } else {
                    source_frame
                };
                let fraction = (voice.cursor - source_frame as f64) as f32;
                let (left_a, right_a) = voice.clip.stereo_frame(source_frame);
                let (left_b, right_b) = voice.clip.stereo_frame(next_frame);
                let base = output_frame * OUTPUT_CHANNELS as usize;
                let spatial_gain = voice.gain * voice.spatial.attenuation_gain;
                let left_pan = if voice.spatial.pan > 0.0 {
                    1.0 - voice.spatial.pan
                } else {
                    1.0
                };
                let right_pan = if voice.spatial.pan < 0.0 {
                    1.0 + voice.spatial.pan
                } else {
                    1.0
                };
                output[base] += (left_a + (left_b - left_a) * fraction) * spatial_gain * left_pan;
                output[base + 1] +=
                    (right_a + (right_b - right_a) * fraction) * spatial_gain * right_pan;
                voice.cursor += step;
            }
        }
        self.voices
            .retain(|voice| voice.looping || voice.cursor < voice.clip.frame_count() as f64);
        for sample in output {
            *sample = sample.clamp(-1.0, 1.0);
        }
    }
}

/// Owns the native playback device and its callback mixer.
///
/// Initialization is explicit. Backend failure is returned to the caller and
/// does not affect unrelated engine systems. The device is stopped before
/// mixer state is released by shutdown; dropping the engine also uses
/// maudio's RAII device cleanup.
pub struct AudioEngine {
    device: Option<Device<f32>>,
    _context: Option<Context>,
    mixer: Arc<Mutex<Mixer>>,
    sample_rate: u32,
    next_voice_id: u64,
}

impl AudioEngine {
    /// Opens and starts the system's default playback device.
    pub fn open_default() -> Result<Self, AudioError> {
        Self::open_with_context(None)
    }

    fn open_with_context(context: Option<Context>) -> Result<Self, AudioError> {
        let mixer = Arc::new(Mutex::new(Mixer::default()));
        let callback_mixer = Arc::clone(&mixer);
        let mut initial_builder = DeviceBuilder::playback();
        let mut config = initial_builder.f32();
        config.playback_channels(OUTPUT_CHANNELS);
        config.sample_rate(SampleRate::Sr48000);
        if let Some(context_ref) = context.as_ref() {
            config.context(context_ref);
        }
        let mut device =
            config.with_callback(move |_device, output| match callback_mixer.try_lock() {
                Ok(mut state) => state.render(output, DEFAULT_SAMPLE_RATE),
                Err(TryLockError::WouldBlock | TryLockError::Poisoned(_)) => output.fill(0.0),
            })?;
        device.device_start()?;
        Ok(Self {
            device: Some(device),
            _context: context,
            mixer,
            sample_rate: DEFAULT_SAMPLE_RATE,
            next_voice_id: 1,
        })
    }

    /// Starts a clip and returns its engine-local voice identifier.
    pub fn play(
        &mut self,
        clip: Arc<AudioClip>,
        settings: AudioPlaybackSettings,
    ) -> Result<AudioVoiceId, AudioError> {
        self.play_spatial(clip, settings, AudioSpatialSettings::default())
    }

    /// Starts a clip with initial listener-relative attenuation and pan.
    pub fn play_spatial(
        &mut self,
        clip: Arc<AudioClip>,
        settings: AudioPlaybackSettings,
        spatial: AudioSpatialSettings,
    ) -> Result<AudioVoiceId, AudioError> {
        if self.device.is_none() {
            return Err(AudioError::DeviceNotRunning);
        }
        if !settings.gain.is_finite() || !(0.0..=4.0).contains(&settings.gain) {
            return Err(AudioError::InvalidGain);
        }
        if !settings.pitch.is_finite() || !(0.25..=4.0).contains(&settings.pitch) {
            return Err(AudioError::InvalidPitch);
        }
        Self::validate_spatial(spatial)?;
        let mut mixer = self
            .mixer
            .lock()
            .map_err(|_| AudioError::MixerUnavailable)?;
        if mixer.voices.len() >= MAX_AUDIO_VOICES {
            return Err(AudioError::VoiceLimitReached);
        }
        let id = AudioVoiceId(self.next_voice_id);
        let next_voice_id = self
            .next_voice_id
            .checked_add(1)
            .ok_or(AudioError::VoiceIdExhausted)?;
        mixer.voices.push(Voice {
            id,
            clip,
            cursor: 0.0,
            gain: settings.gain,
            pitch: settings.pitch,
            looping: settings.looping,
            spatial,
        });
        self.next_voice_id = next_voice_id;
        Ok(id)
    }

    fn validate_spatial(spatial: AudioSpatialSettings) -> Result<(), AudioError> {
        if !spatial.attenuation_gain.is_finite()
            || !(0.0..=1.0).contains(&spatial.attenuation_gain)
            || !spatial.pan.is_finite()
            || !(-1.0..=1.0).contains(&spatial.pan)
        {
            return Err(AudioError::InvalidSpatialSettings);
        }
        Ok(())
    }

    /// Updates attenuation and pan without restarting the voice.
    pub fn set_spatial_settings(
        &mut self,
        voice: AudioVoiceId,
        spatial: AudioSpatialSettings,
    ) -> Result<bool, AudioError> {
        if self.device.is_none() {
            return Err(AudioError::DeviceNotRunning);
        }
        Self::validate_spatial(spatial)?;
        let mut mixer = self
            .mixer
            .lock()
            .map_err(|_| AudioError::MixerUnavailable)?;
        if let Some(active) = mixer.voices.iter_mut().find(|active| active.id == voice) {
            active.spatial = spatial;
            Ok(true)
        } else {
            Ok(false)
        }
    }

    /// Stops a voice. Returns true only when that voice was active.
    pub fn stop(&mut self, voice: AudioVoiceId) -> Result<bool, AudioError> {
        if self.device.is_none() {
            return Err(AudioError::DeviceNotRunning);
        }
        let mut mixer = self
            .mixer
            .lock()
            .map_err(|_| AudioError::MixerUnavailable)?;
        let before = mixer.voices.len();
        mixer.voices.retain(|active| active.id != voice);
        Ok(mixer.voices.len() != before)
    }

    /// Returns whether the native device is currently started.
    #[must_use]
    pub fn is_running(&self) -> bool {
        self.device
            .as_ref()
            .is_some_and(|device| device.is_started())
    }

    /// Configured output sample rate.
    #[must_use]
    pub const fn sample_rate(&self) -> u32 {
        self.sample_rate
    }

    /// Stops and releases the native device. Repeated calls are harmless.
    pub fn shutdown(&mut self) -> Result<(), AudioError> {
        if let Some(device) = self.device.as_mut() {
            device.device_stop()?;
        }
        self.device = None;
        self._context = None;
        self.mixer
            .lock()
            .map_err(|_| AudioError::MixerUnavailable)?
            .voices
            .clear();
        Ok(())
    }

    /// Opens the miniaudio Null backend for headless execution and tests.
    ///
    /// The Null backend runs the normal callback and mixer lifecycle but does
    /// not produce audible output. It is useful for dedicated servers and
    /// deterministic runtime integration tests.
    pub fn open_null() -> Result<Self, AudioError> {
        let mut context_builder = ContextBuilder::new();
        context_builder.preferred_backends([Backend::Null]);
        let context = context_builder.build()?;
        Self::open_with_context(Some(context))
    }
}

#[cfg(test)]
mod tests {
    use super::{
        AudioClip, AudioEngine, AudioError, AudioPlaybackSettings, DEFAULT_SAMPLE_RATE, Mixer,
    };
    use std::sync::Arc;

    fn pcm16_wav(samples: &[i16], channels: u16, sample_rate: u32) -> Vec<u8> {
        let data_bytes = std::mem::size_of_val(samples) as u32;
        let mut wav = Vec::with_capacity(44 + data_bytes as usize);
        wav.extend_from_slice(b"RIFF");
        wav.extend_from_slice(&(36 + data_bytes).to_le_bytes());
        wav.extend_from_slice(b"WAVEfmt ");
        wav.extend_from_slice(&16_u32.to_le_bytes());
        wav.extend_from_slice(&1_u16.to_le_bytes());
        wav.extend_from_slice(&channels.to_le_bytes());
        wav.extend_from_slice(&sample_rate.to_le_bytes());
        let byte_rate = sample_rate * u32::from(channels) * 2;
        wav.extend_from_slice(&byte_rate.to_le_bytes());
        wav.extend_from_slice(&(channels * 2).to_le_bytes());
        wav.extend_from_slice(&16_u16.to_le_bytes());
        wav.extend_from_slice(b"data");
        wav.extend_from_slice(&data_bytes.to_le_bytes());
        for sample in samples {
            wav.extend_from_slice(&sample.to_le_bytes());
        }
        wav
    }

    #[test]
    fn decoder_converts_pcm_wav_to_stereo_float() {
        let wav = pcm16_wav(&[i16::MAX, 0, i16::MIN, 0], 2, 48_000);
        let clip = AudioClip::decode(&wav).expect("valid PCM WAV should decode");
        assert_eq!(clip.channels(), 2);
        assert_eq!(clip.sample_rate(), 48_000);
        assert_eq!(clip.frame_count(), 2);
        assert!(clip.samples[0] > 0.99);
        assert!(clip.samples[2] < -0.99);
    }

    #[test]
    fn decoded_clip_cache_shares_values_and_evicts_explicitly() {
        use z_ideal_assets::AssetUri;
        let uri = AssetUri::new("audio/short.wav").expect("valid URI");
        let wav = pcm16_wav(&[i16::MAX, i16::MIN], 1, 48_000);
        let mut cache = super::AudioClipCache::new();
        let first = cache.load(uri.clone(), &wav).expect("decode clip");
        let second = cache
            .load(uri.clone(), b"not a wav")
            .expect("cache hit avoids decode");
        assert!(std::sync::Arc::ptr_eq(&first, &second));
        assert_eq!(cache.len(), 1);
        let evicted = cache.remove(&uri).expect("evict cache entry");
        assert!(std::sync::Arc::ptr_eq(&first, &evicted));
        assert!(cache.is_empty());
        assert_eq!(
            first.frame_count(),
            2,
            "outstanding handles own decoded data"
        );
    }

    #[test]
    fn decoder_rejects_empty_and_malformed_input() {
        assert!(matches!(
            AudioClip::decode(&[]),
            Err(AudioError::InvalidEncodedAudio)
        ));
        assert!(matches!(
            AudioClip::decode(b"not audio"),
            Err(AudioError::InvalidEncodedAudio)
        ));
    }

    #[test]
    fn clip_rejects_malformed_pcm_and_accepts_mono_and_stereo() {
        assert!(matches!(
            AudioClip::new(vec![], 1, 48_000),
            Err(AudioError::InvalidClip)
        ));
        assert!(matches!(
            AudioClip::new(vec![0.0, 1.0, 2.0], 2, 48_000),
            Err(AudioError::InvalidClip)
        ));
        assert!(matches!(
            AudioClip::new(vec![f32::NAN], 1, 48_000),
            Err(AudioError::InvalidClip)
        ));
        assert!(AudioClip::new(vec![0.0, 0.5], 1, 48_000).is_ok());
        assert!(AudioClip::new(vec![0.0, 0.5], 2, 48_000).is_ok());
    }

    #[test]
    fn mixer_duplicates_mono_resamples_and_removes_completed_voice() {
        let clip = Arc::new(AudioClip::new(vec![0.25, 0.5], 1, 24_000).expect("valid mono clip"));
        let mut mixer = Mixer::default();
        mixer.voices.push(super::Voice {
            id: super::AudioVoiceId(1),
            clip,
            cursor: 0.0,
            gain: 1.0,
            pitch: 1.0,
            looping: false,
            spatial: super::AudioSpatialSettings::default(),
        });
        let mut output = [0.0; 8];
        mixer.render(&mut output, DEFAULT_SAMPLE_RATE);
        assert_eq!(output[0], 0.25);
        assert_eq!(output[1], 0.25);
        assert_eq!(output[2], 0.375);
        assert_eq!(output[3], 0.375);
        assert!(mixer.voices.is_empty());
    }

    #[test]
    fn mixer_sums_voices_and_clamps_output() {
        let clip = Arc::new(AudioClip::new(vec![0.75], 1, 48_000).expect("valid clip"));
        let mut mixer = Mixer::default();
        for id in 1..=2 {
            mixer.voices.push(super::Voice {
                id: super::AudioVoiceId(id),
                clip: Arc::clone(&clip),
                cursor: 0.0,
                gain: 1.0,
                pitch: 1.0,
                looping: false,
                spatial: super::AudioSpatialSettings::default(),
            });
        }
        let mut output = [0.0; 2];
        mixer.render(&mut output, 48_000);
        assert_eq!(output, [1.0, 1.0]);
    }

    #[test]
    fn mixer_applies_spatial_attenuation_and_listener_relative_pan() {
        let clip = Arc::new(AudioClip::new(vec![1.0; 4], 1, 48_000).expect("valid clip"));
        let mut mixer = Mixer::default();
        mixer.voices.push(super::Voice {
            id: super::AudioVoiceId(1),
            clip,
            cursor: 0.0,
            gain: 1.0,
            pitch: 1.0,
            looping: true,
            spatial: super::AudioSpatialSettings {
                attenuation_gain: 0.5,
                pan: 1.0,
            },
        });
        let mut output = [0.0; 4];
        mixer.render(&mut output, 48_000);
        assert_eq!(output, [0.0, 0.5, 0.0, 0.5]);

        mixer.voices[0].spatial.pan = -1.0;
        mixer.voices[0].spatial.attenuation_gain = 0.25;
        mixer.render(&mut output, 48_000);
        assert_eq!(output, [0.25, 0.0, 0.25, 0.0]);
    }

    #[test]
    fn engine_updates_spatial_settings_without_restarting_voice() {
        let mut engine = AudioEngine::open_null().expect("null backend");
        let clip = Arc::new(AudioClip::new(vec![0.25; 32], 1, 48_000).expect("valid clip"));
        let voice = engine
            .play(
                clip,
                AudioPlaybackSettings {
                    looping: true,
                    ..AudioPlaybackSettings::default()
                },
            )
            .expect("start voice");
        let spatial = super::AudioSpatialSettings {
            attenuation_gain: 0.4,
            pan: -0.75,
        };
        assert!(
            engine
                .set_spatial_settings(voice, spatial)
                .expect("update spatial")
        );
        assert_eq!(
            engine.mixer.lock().expect("mixer lock").voices[0].spatial,
            spatial
        );
        assert!(matches!(
            engine.set_spatial_settings(
                voice,
                super::AudioSpatialSettings {
                    attenuation_gain: 1.5,
                    pan: 0.0
                }
            ),
            Err(AudioError::InvalidSpatialSettings)
        ));
        assert!(engine.stop(voice).expect("stop voice"));
        engine.shutdown().expect("shutdown");
    }

    #[test]
    #[ignore = "requires an available native audio output device and plays a one-second test tone"]
    fn native_default_device_smoke_test() {
        use std::time::Duration;

        let mut engine = AudioEngine::open_default().expect("native output device should open");
        assert!(engine.is_running(), "native device should be started");
        let samples: Vec<_> = (0..DEFAULT_SAMPLE_RATE / 2)
            .map(|index| {
                let phase =
                    std::f32::consts::TAU * 440.0 * index as f32 / DEFAULT_SAMPLE_RATE as f32;
                phase.sin() * 0.1
            })
            .collect();
        let clip = Arc::new(AudioClip::new(samples, 1, DEFAULT_SAMPLE_RATE).expect("test tone"));
        let voice = engine
            .play(
                clip,
                AudioPlaybackSettings {
                    gain: 1.0,
                    pitch: 1.0,
                    looping: true,
                },
            )
            .expect("native voice should start");
        std::thread::sleep(Duration::from_secs(1));
        assert!(engine.stop(voice).expect("native voice should stop"));
        engine.shutdown().expect("native device should shut down");
        assert!(!engine.is_running());
    }

    #[test]
    fn engine_opens_and_shuts_down_null_backend() {
        let mut engine = AudioEngine::open_null().expect("null backend should open");
        assert!(engine.is_running());
        let clip = Arc::new(AudioClip::new(vec![0.1; 64], 1, 48_000).expect("valid clip"));
        let voice = engine
            .play(
                clip,
                AudioPlaybackSettings {
                    looping: true,
                    ..AudioPlaybackSettings::default()
                },
            )
            .expect("voice should start");
        assert!(engine.stop(voice).expect("voice stop should work"));
        assert!(!engine.stop(voice).expect("second stop should be harmless"));
        engine.shutdown().expect("device should shut down");
        assert!(!engine.is_running());
        engine.shutdown().expect("shutdown should be idempotent");
    }

    #[test]
    fn engine_enforces_simultaneous_voice_limit() {
        let mut engine = AudioEngine::open_null().expect("null backend should open");
        let clip = Arc::new(AudioClip::new(vec![0.1], 1, 48_000).expect("valid clip"));
        for _ in 0..super::MAX_AUDIO_VOICES {
            engine
                .play(
                    Arc::clone(&clip),
                    AudioPlaybackSettings {
                        gain: 1.0,
                        pitch: 1.0,
                        looping: true,
                    },
                )
                .expect("voice within limit");
        }
        assert!(matches!(
            engine.play(clip, AudioPlaybackSettings::default()),
            Err(AudioError::VoiceLimitReached)
        ));
        engine.shutdown().expect("device should shut down");
    }

    #[test]
    fn playback_rejects_use_after_shutdown() {
        let mut engine = AudioEngine::open_null().expect("null backend should open");
        engine.shutdown().expect("device should shut down");
        let clip = Arc::new(AudioClip::new(vec![0.1; 16], 1, 48_000).expect("valid clip"));
        assert!(matches!(
            engine.play(clip, AudioPlaybackSettings::default()),
            Err(AudioError::DeviceNotRunning)
        ));
    }

    #[test]
    fn playback_rejects_invalid_gain() {
        let mut engine = AudioEngine::open_null().expect("null backend should open");
        let clip = Arc::new(AudioClip::new(vec![0.1; 16], 1, 48_000).expect("valid clip"));
        assert!(matches!(
            engine.play(
                Arc::clone(&clip),
                AudioPlaybackSettings {
                    gain: f32::INFINITY,
                    pitch: 1.0,
                    looping: false
                }
            ),
            Err(AudioError::InvalidGain)
        ));
        assert!(matches!(
            engine.play(
                clip,
                AudioPlaybackSettings {
                    gain: 1.0,
                    pitch: f32::NAN,
                    looping: false
                }
            ),
            Err(AudioError::InvalidPitch)
        ));
        engine.shutdown().expect("device should shut down");
    }
}
