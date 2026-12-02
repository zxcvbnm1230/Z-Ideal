# Z Ideal audio

The audio crate owns the miniaudio playback device, immutable PCM clips, voice
handles, and the initial software mixer. It is independent of the editor and
does not initialize a device implicitly.

## Playback lifecycle

Call AudioEngine::open_default explicitly. Device initialization errors are
returned as AudioError::Backend and do not prevent unrelated engine systems
from starting. AudioEngine::shutdown stops and releases the native device;
dropping AudioEngine also releases it through maudio's RAII device wrapper.

AudioClip owns immutable interleaved f32 PCM. The initial PCM constructor accepts
mono or stereo data at 8–192 kHz, rejects empty, incomplete, or non-finite input,
and is capped at 16,777,216 samples (64 MiB of f32 data). AudioClip::decode
uses maudio's in-memory decoder and converts supported encoded sources to
48 kHz stereo f32. Encoded input is capped at 64 MiB and decoded PCM remains
subject to the sample cap. Decode work is synchronous and belongs on an asset
loading thread, not the audio callback.

AudioClipCache keys immutable decoded clips by validated AssetUri. Repeated
loads share the same Arc; source replacement is explicit through remove before
loading the updated bytes. Eviction only drops the cache's reference, so active
voices keep their clip alive until playback ends or the voice is stopped.
AudioEngine::open_null explicitly selects maudio's Null backend for headless
execution and tests; it runs the regular callback but produces no audible
output.

AudioEngine::play shares a clip through Arc and returns an engine-local
AudioVoiceId. Voice gain
is linear in 0..=4, pitch is constrained to 0.25..=4 and applied by linear
resampling, and looping is explicit. stop returns whether a voice was active.
The engine limits simultaneous playback to 256 voices. Output is mixed as
stereo f32 and clamped to [-1, 1].

The audio callback uses try_lock and never waits for the control thread. If the
mixer is busy or poisoned, that callback buffer is silent. This avoids blocking
the real-time callback but can produce a short silent buffer under control-side
contention. Control-side play/stop calls may wait briefly for a callback to
finish. AudioEngine is owned by the caller; thread-safe sharing of the engine
itself is not promised.

## Native-device validation

The regular audio tests use maudio's Null backend and run in CI. A separate
ignored native-device smoke test opens the host's default output, plays a quiet
440 Hz tone for approximately 150 ms, stops the voice, and shuts down the
native device. Run it manually on a machine with an available output device:

```sh
cargo test -p z-ideal-audio tests::native_default_device_smoke_test -- --ignored --exact
```

The smoke test validates native device/voice lifecycle but cannot verify
speaker wiring or perceived output automatically; listen for the short tone
when running it interactively. The native-platform workflow runs this smoke test
on its Windows and macOS runners, in addition to the regular audio crate and
workspace suites. Hosted-runner success validates device initialization and
voice lifecycle, not physical speaker output.

## Native dependency

The workspace pins maudio 0.1.16, a Rust wrapper around miniaudio. The audio
runtime uses its low-level device and decoder APIs with the project-owned mixer.
The release ships pre-generated bindings documented as tested for x86_64 Linux,
Windows, x86_64 macOS, and Apple Silicon macOS. The project enables the
Vorbis feature for OGG decoding and does not enable build-time binding generation. This phase validates Linux locally and uses the
GitHub CI matrix for Windows and Apple Silicon, plus the native-device workflow
for Windows and Intel macOS.

## Current limitations

- z-ideal-assets provides AudioImporter, AudioBuildPipeline, and
  AudioBuildManifest. The editor executable exposes cook-audio to discover
  supported sources and transactionally cook a versioned package with
  per-source FNV-1a fingerprints. RuntimeAudioPackage::open_cooked validates
  the manifest and verifies each source before decoding. The fingerprint is
  non-cryptographic and does not establish package authenticity.
- RuntimeAudioPackage also retains the directory-discovery API for development
  workflows without a cooked manifest. Both paths enforce bounded reads and
  reject symlinks and out-of-package paths.
- AudioEmitter and AudioListener are serializable scene components and are
  editable in the graphical inspector. RuntimeSimulation synchronizes emitters
  after an audio engine is explicitly installed.
- Spatial emitters use world transforms, Euclidean world-space distance,
  linear attenuation between min/max distance, and listener-right linear
  stereo balance. The first active listener by ascending entity slot is chosen
  deterministically. No active listener means spatial emitters remain silent
  and produce diagnostics; non-spatial emitters do not require a listener.
- Doppler, occlusion, reverb zones, and multi-listener mixing are not
  implemented.
- The native default-device lifecycle smoke test passed locally on Linux with
  an active audio sink and in the Windows 2025 / macOS 15 Intel native-platform
  CI matrix (run 46793860077, commit e25de5a), including device startup, voice
  playback, stop, and shutdown. Hosted-runner success does not verify physical
  speaker audibility; an interactive listening check is still required.
