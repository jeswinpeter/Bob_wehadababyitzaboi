# Audio Distress & Help Detection Module (`audio/`)

A local, privacy-first audio monitoring module that detects spoken help phrases, non-speech distress sounds, and voice-cancellation commands in real time—without ever saving or transmitting raw audio or speech transcripts.

It implements PRD requirements **AD-1** (multi-language help-phrase detection), **AD-2** (strict privacy and metadata-only logging), **AD-3** (non-speech distress sound classification), and **AD-5** (pending alert confirmation timer with voice cancellation).

---

## 1. What Has Been Built

The `audio/` package provides a complete, modular, offline-capable audio pipeline:

- **In-memory audio capture (`capture.py`)**: Streams live 16 kHz mono `float32` microphone audio into a fixed-size circular `RingBuffer` in RAM (plus a `WavAudioReader` for offline testing).
- **Voice activity & keyword spotting (`kws.py`)**: Gates audio chunks with local Silero VAD (or an RMS energy fallback), runs offline streaming ASR (Vosk or sherpa-onnx), and matches configurable multi-language help phrases and cancel phrases.
- **Distress sound detection (`distress.py`)**: Classifies 0.975-second sliding windows using a local ONNX YAMNet model to detect `impact`, `scream`, `glass_break`, and temporally smoothed `prolonged_cry`.
- **Thread-safe event bus & strict schema (`events.py`)**: Routes `AudioEvent` objects containing only `event_type`, `confidence`, `timestamp`, and `model_version`.
- **Pending alert state machine (`alert_state.py`)**: Starts a configurable confirmation countdown (`15.0s` by default) when a distress or help event occurs, escalating unless cancelled by a voice command such as `"I'm fine"`.
- **Integrated pipeline & CLI (`pipeline.py`)**: Wires all components together, loads JSON configuration (`audio_config.json`), enforces AD-2 event sanitization/JSONL logging, and exposes both a Python API (`AudioPipeline`) and a CLI (`python -m audio.pipeline`).

---

## 2. How the Audio Module Works

### High-Level Architecture

```text
Microphone (sounddevice) or Offline .wav (WavAudioReader)
   │  16 kHz mono float32, 512 samples/chunk (~32 ms)
   │
   ├──► RingBuffer (RAM only, fixed capacity, overwrites oldest samples)
   │       │
   │       └──► Every 8,000 samples (0.5 s), read latest 15,600 samples (0.975 s)
   │               └──► YAMNetDistressDetector (AD-3: impact, scream, glass_break, prolonged_cry)
   │
   └──► Every 512-sample chunk
           └──► SileroVAD ──(speech?)──► Vosk / sherpa-onnx ASR ──► KeywordSpotter
                                                                      (AD-1 help_phrase, AD-5 voice_cancel)
                                                                            │
                                                                            ▼
                                                                        EventBus
                                                                   ┌────────┴────────┐
                                                                   ▼                 ▼
                                                             AlertManager     PrivacyEventLogger
                                                      (PENDING -> CANCELLED   (AD-2 JSONL: 4 metadata
                                                           or ESCALATED)           fields only)
```

### Step-by-Step Working

1. **Audio Capture & Circular RAM Buffer**
   - Audio is sampled at **16,000 Hz**, **mono**, **`float32`**, in chunks of **512 samples** (~32 ms).
   - `MicAudioStream` opens a non-blocking `sounddevice.InputStream` whose callback writes incoming samples into `RingBuffer` (default capacity: `3.0` seconds = `48,000` samples) and passes the chunk to a bounded processing queue (`maxsize=256`).
   - Because `RingBuffer` is a fixed-size circular buffer in RAM, old audio is automatically overwritten. In live mic mode, `run_microphone()` calls `process_chunk(..., write_to_ring_buffer=False)` because the mic callback already wrote the chunk to `RingBuffer`.

2. **Speech Gating & Keyword Spotting (AD-1 & AD-5)**
   - Every 512-sample chunk is passed to `KeywordSpotter.process_chunk()`.
   - First, `SileroVAD` (ONNX Runtime, CPU) checks whether the chunk contains speech (probability `>= vad_threshold`, default `0.5`).
   - If non-speech chunks occur consecutively for `silence_reset_chunks` (default `15`), the ASR recognizer is reset so stale partial text does not carry over across pauses.
   - When speech is detected, the chunk is fed to the configured offline recognizer (`VoskRecognizer` or `SherpaOnnxRecognizer`).
   - If the recognizer returns a transcript with confidence `>= kws_min_confidence` (default `0.6`), `normalize_text()` strips punctuation and lowercases the text, then checks for exact phrase boundary matches against:
     - `help_phrases` (grouped by language, e.g., English `"help"`, `"help me"`, and Hindi `"bachao"`, `"madad"`).
     - `cancel_phrases` (e.g., `"i'm fine"`, `"i'm okay"`, `"false alarm"`).
   - Subject to `kws_cooldown_seconds` (default `3.0s`), matching emits `AudioEventType.HELP_PHRASE` or `AudioEventType.VOICE_CANCEL` onto `EventBus` and resets the recognizer.

3. **Non-Speech Distress Sound Detection (AD-3)**
   - `AudioPipeline.process_chunk()` counts incoming samples in `_samples_since_yamnet`.
   - Once at least `yamnet_hop_samples` (`8,000` samples = 0.5 s) have arrived **and** `RingBuffer` holds at least `15,600` samples (`0.975s` at 16 kHz), it reads the latest `15,600` samples and calls `YAMNetDistressDetector.process_window()`.
   - `YAMNetONNXClassifier` runs `yamnet.onnx` on CPU and produces 521 AudioSet class probabilities (averaging across frames if the model outputs multiple frames).
   - Each distress category takes the maximum score across its mapped AudioSet class indices (loaded from `yamnet_class_map.csv` if provided, or `DEFAULT_AUDIOSET_CLASS_MAP`):
     - **Immediate triggers** (`impact`, `scream`, `glass_break`): Emitted immediately when `score >= threshold` and outside `distress_cooldown_seconds` (`3.0s`).
     - **Temporally smoothed trigger** (`prolonged_cry`): A single cry frame does not fire an alert. Instead, each hit above threshold (`0.45`) is recorded with its timestamp. An event is emitted only when at least `cry_min_hits` (`4`) hits occur within a sliding `cry_window_seconds` (`10.0s`) window; the emitted confidence is the average confidence of those hits, after which the hit queue is cleared.

4. **Event Routing & Privacy Guarantees (AD-2)**
   - All detectors publish `AudioEvent` objects to the thread-safe `EventBus`.
   - `AudioEvent` is frozen and strictly limited to four fields: `event_type`, `confidence` (validated in `[0.0, 1.0]`), `timestamp`, and `model_version`.
   - When `events_log_path` is configured, `PrivacyEventLogger` subscribes to `"*"` on `EventBus`, runs `sanitize_event_dict()` to strip any unexpected keys, and appends one compact JSON line per event.
   - **No raw audio waveforms, `.wav` recordings, or speech transcripts are ever persisted or attached to events.**

5. **Pending Alert State Machine & Voice Cancellation (AD-5)**
   - `AudioPipeline` subscribes `help_phrase`, `impact`, `scream`, `prolonged_cry`, and `glass_break` to `AlertManager.create_pending_alert()`.
   - Creating a pending alert puts a `PendingAlert` in `AlertStatus.PENDING` and starts a daemon `threading.Timer` for `confirmation_window_s` (default `15.0s`).
   - **Escalation**: If the timer expires while the alert is still `PENDING`, its status becomes `AlertStatus.ESCALATED` and `on_escalate(alert)` is invoked.
   - **Voice cancellation**: `AlertManager` subscribes to `voice_cancel` on `EventBus`. When a `voice_cancel` event arrives with `confidence >= min_cancel_confidence` (`0.6`), all active `PENDING` timers are cancelled, those alerts transition to `AlertStatus.CANCELLED`, and `on_cancel(alert)` is invoked.

---

## 3. Description of Each Python File in `audio/`

| File | Role | Key Components & Responsibilities |
| :--- | :--- | :--- |
| [`__init__.py`](file:///c:/Users/alant/OneDrive/Documents/PROJECT/Bob_wehadababyitzaboi/audio/__init__.py) | Package exports | Exposes the public API (`AlertManager`, `AlertStatus`, `PendingAlert`, `AudioEvent`, `AudioEventType`, `EventBus`, `RingBuffer`, `MicAudioStream`, `WavAudioReader`, `DistressConfig`, `YAMNetDistressDetector`, `KeywordConfig`, `KeywordSpotter`, `SileroVAD`) via `__all__`. |
| [`capture.py`](file:///c:/Users/alant/OneDrive/Documents/PROJECT/Bob_wehadababyitzaboi/audio/capture.py) | Audio capture & RAM buffer | **`RingBuffer`**: Thread-safe 1D `float32` circular buffer in RAM (`write`, `read_latest`, `clear`) that overwrites old audio.<br>**`MicAudioStream`**: Non-blocking live microphone capture via `sounddevice` (16 kHz mono `float32`) that writes chunks to `RingBuffer` and invokes an optional `on_chunk` callback; clears buffer on `stop()`.<br>**`WavAudioReader`**: Offline `.wav` reader (for testing/benchmarking only) that converts 8/16/32-bit PCM and multi-channel audio to mono `float32` at 16 kHz and yields fixed-size chunks. |
| [`events.py`](file:///c:/Users/alant/OneDrive/Documents/PROJECT/Bob_wehadababyitzaboi/audio/events.py) | Event schema & pub/sub bus | **`AudioEventType`**: Enum of supported event types (`help_phrase`, `voice_cancel`, `impact`, `scream`, `prolonged_cry`, `glass_break`).<br>**`AudioEvent`**: Immutable dataclass holding only `event_type`, `confidence`, `timestamp`, and `model_version` (enforces AD-2).<br>**`EventBus`**: Thread-safe in-process pub/sub bus supporting per-type or wildcard (`"*"`) callbacks and bounded `queue.Queue` consumers (drops oldest item on overflow to keep real-time flow bounded). |
| [`kws.py`](file:///c:/Users/alant/OneDrive/Documents/PROJECT/Bob_wehadababyitzaboi/audio/kws.py) | VAD & keyword spotting | **`normalize_text()`**: Normalizes punctuation/casing for phrase matching.<br>**`VoiceActivityDetector` / `SileroVAD` / `EnergyVAD`**: Protocol, ONNX Silero VAD v5 implementation (maintains `(2, 1, 128)` recurrent state), and lightweight RMS energy fallback for offline tests.<br>**`SpeechRecognizer` / `VoskRecognizer` / `SherpaOnnxRecognizer`**: Protocol and offline ASR backends for Vosk (`KaldiRecognizer`) and sherpa-onnx (`OnlineRecognizer.from_transducer`).<br>**`KeywordConfig` & `KeywordSpotter`**: Gates chunks with VAD, resets ASR after `silence_reset_chunks` of silence, matches multi-language `help_phrases` and `cancel_phrases`, enforces confidence/cooldown, and publishes `help_phrase` / `voice_cancel` events. |
| [`distress.py`](file:///c:/Users/alant/OneDrive/Documents/PROJECT/Bob_wehadababyitzaboi/audio/distress.py) | Non-speech distress detection | **`SoundClassifier` & `YAMNetONNXClassifier`**: Protocol and ONNX Runtime wrapper for `yamnet.onnx` (`15,600`-sample / 0.975 s windows at 16 kHz, 521 AudioSet classes).<br>**`load_yamnet_class_map()`**: Parses `yamnet_class_map.csv` by keyword to map AudioSet indices to `impact`, `scream`, `prolonged_cry`, and `glass_break` (falls back to `DEFAULT_AUDIOSET_CLASS_MAP`).<br>**`DistressConfig` & `YAMNetDistressDetector`**: Scores audio windows, applies per-category thresholds and cooldowns, and implements sliding-window hit counting (`cry_min_hits` within `cry_window_seconds`) for `prolonged_cry`. |
| [`alert_state.py`](file:///c:/Users/alant/OneDrive/Documents/PROJECT/Bob_wehadababyitzaboi/audio/alert_state.py) | Pending alert state machine | **`AlertStatus`**: Enum (`PENDING`, `CANCELLED`, `ESCALATED`).<br>**`PendingAlert`**: Dataclass tracking `alert_id`, `source_event_type`, `confidence`, `created_at`, `expires_at`, `status`, `resolved_at`, and `cancel_confidence`.<br>**`AlertManager`**: Creates `PENDING` alerts with `threading.Timer` countdowns, escalates on timeout (`on_escalate`), cancels all active `PENDING` alerts when a valid `voice_cancel` event arrives (`on_cancel`), and exposes `get_alert()`, `get_pending_alerts()`, and `shutdown()`. |
| [`pipeline.py`](file:///c:/Users/alant/OneDrive/Documents/PROJECT/Bob_wehadababyitzaboi/audio/pipeline.py) | End-to-end orchestrator & CLI | **`AudioPipelineConfig`**: Dataclass with JSON load/save (`from_json`, `to_json`) for all sample rate, buffer, VAD, ASR, YAMNet, alert, mic, and logging settings.<br>**`sanitize_event_dict()` & `PrivacyEventLogger`**: Enforces AD-2 by stripping all keys except the 4 allowed metadata fields and writing JSONL.<br>**`AudioPipeline`**: Connects `RingBuffer`, VAD, ASR, `KeywordSpotter`, `YAMNetDistressDetector`, `EventBus`, `AlertManager`, and `PrivacyEventLogger`; provides `process_chunk()`, `process_wav()`, `run_microphone()`, and `stop()`.<br>**`_parse_args()` & `main()`**: CLI entry point supporting `--config`, model path overrides, `--wav`, `--device`, `--duration`, and `--events-log`. |

---

## 4. Setup & Installation

### 1. Install Dependencies

```powershell
pip install -r requirements-audio.txt
```

(`requirements-audio.txt` includes `sounddevice>=0.4.6`, `onnxruntime>=1.17.0`, `sherpa-onnx>=1.10.0`, and `vosk>=0.3.45`.)

### 2. Install Local Models

Place downloaded models in a local `models/audio/` folder (never uploaded or committed):

1. **Silero VAD (ONNX)** — download `silero_vad.onnx` from the official Silero VAD repository (`snakers4/silero-vad`).
2. **Local ASR / Keyword Spotting (choose one):**
   - **Vosk (recommended for easy multi-language setup):** download a small language model (e.g., `vosk-model-small-en-us-0.15` or `vosk-model-small-hi-0.22`) from [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models) and extract it under `models/audio/`.
   - **sherpa-onnx:** download a streaming Zipformer/Transducer model (`tokens.txt`, `encoder.onnx`, `decoder.onnx`, `joiner.onnx`).
3. **YAMNet (ONNX)** — export or download `yamnet.onnx` (16 kHz mono input, 521 AudioSet classes) and optionally `yamnet_class_map.csv`.

### 3. Verify Microphone Setup

List available audio input devices:

```powershell
python -c "import sounddevice as sd; print(sd.query_devices())"
```

- Ensure your input device supports **16,000 Hz mono** capture (PortAudio handles resampling on most drivers).
- Use `--device <index_or_name>` or `"mic_device"` in `audio_config.json` to select a specific microphone.

---

## 5. Configuration (`audio_config.json`)

If `audio_config.json` is present in the working directory, `python -m audio.pipeline` loads it automatically unless `--config` points elsewhere. Key fields include:

- **Audio & Buffering**: `sample_rate` (`16000`), `chunk_samples` (`512`), `ring_buffer_seconds` (`3.0`), `yamnet_hop_samples` (`8000`).
- **VAD & KWS**: `vad_model_path`, `vad_threshold` (`0.5`), `asr_backend` (`"vosk"` or `"sherpa-onnx"`), `vosk_model_dir` (or `sherpa_*` paths), `help_phrases`, `cancel_phrases`, `kws_min_confidence` (`0.6`), `kws_cooldown_seconds` (`3.0`), `silence_reset_chunks` (`15`).
- **Distress Detection**: `yamnet_model_path`, `yamnet_class_map_path`, `distress_thresholds` (`impact`: `0.55`, `scream`: `0.5`, `prolonged_cry`: `0.45`, `glass_break`: `0.55`), `distress_cooldown_seconds` (`3.0`), `cry_window_seconds` (`10.0`), `cry_min_hits` (`4`).
- **Alert & Logging**: `confirmation_window_s` (`15.0`), `min_cancel_confidence` (`0.6`), `mic_device` (`null`), `events_log_path` (`"outputs/audio_events.jsonl"`).

---

## 6. Running the Module

**Live microphone mode (using `audio_config.json`):**
```powershell
python -m audio.pipeline --config audio_config.json
```

**Live microphone mode via CLI flags:**
```powershell
python -m audio.pipeline `
  --vad-model models/audio/silero_vad.onnx `
  --asr-backend vosk `
  --vosk-model models/audio/vosk-model-small-en-us-0.15 `
  --yamnet-model models/audio/yamnet.onnx `
  --events-log outputs/audio_events.jsonl
```

**Offline `.wav` evaluation mode (for testing only):**
```powershell
python -m audio.pipeline --config audio_config.json --wav sample_audio.wav
```

---

## 7. Running Tests

Unit tests in `tests/test_audio.py` and `tests/test_audio_pipeline.py` verify the ring buffer, event bus, keyword spotting, distress temporal smoothing, alert cancellation/escalation, and pipeline privacy guarantees offline:

```powershell
python -m unittest discover -s tests -v
```
