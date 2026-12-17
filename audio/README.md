# Audio Distress & Help Detection (`audio/`)

A local, privacy-first audio module that detects spoken help phrases (e.g., `"help"`, `"bachao"`), distress sounds (`impact`, `scream`, `glass_break`, `prolonged_cry`), and voice-cancellation commands (e.g., `"I'm fine"`) in real time. No raw audio or speech transcripts are ever saved or sent externally.

---

## 1. Setup & Installation

### System Requirements (by OS)

- **Windows:** No extra system packages needed (`sounddevice` includes PortAudio). Make sure microphone access is enabled in **Settings → Privacy & security → Microphone**.
- **macOS:** No extra system packages needed for standard Python wheels (if `sounddevice` fails to load PortAudio, run `brew install portaudio`). Grant microphone access to your terminal/IDE in **System Settings → Privacy & Security → Microphone**.
- **Linux (Ubuntu/Debian):** Install PortAudio before installing Python packages:
  ```bash
  sudo apt update && sudo apt install -y libportaudio2
  ```

### Install Python Dependencies

From the project root, create (if you haven't already) and activate the virtual environment:

- **Linux / macOS:**
  ```bash
  python3 -m venv .venv
  source .venv/bin/activate
  ```
- **Windows (PowerShell):**
  ```powershell
  python -m venv .venv
  .venv\Scripts\Activate.ps1
  ```
- **Windows (Command Prompt):**
  ```cmd
  python -m venv .venv
  .venv\Scripts\activate.bat
  ```

Then install the audio dependencies:

```bash
pip install -r requirements-audio.txt
```

*(Installs `sounddevice`, `onnxruntime`, `vosk`, and `sherpa-onnx`.)*

---

## 2. Download Local Models

Create a `models/audio/` folder in the project root and place the downloaded models inside it:

1. **Silero VAD (`silero_vad.onnx`)**
   - Download from the official repository: [snakers4/silero-vad](https://github.com/snakers4/silero-vad) (located at `src/silero_vad/data/silero_vad.onnx` in the repo).
   - Save as: `models/audio/silero_vad.onnx`

2. **Speech Recognition / Keyword Spotting (choose one):**
   - **Vosk (recommended):** Download a small model (e.g., `vosk-model-small-en-us-0.15` or `vosk-model-small-hi-0.22`) from [alphacephei.com/vosk/models](https://alphacephei.com/vosk/models) and extract it to `models/audio/`.
   - **sherpa-onnx (optional alternative to Vosk):** On the [sherpa-onnx online transducer models](https://k2-fsa.github.io/sherpa/onnx/pretrained_models/online-transducer/zipformer-transducer-models.html) page, pick a streaming English model (for example, `sherpa-onnx-streaming-zipformer-en-2023-06-26` or the smaller `20M` variant), download its `.tar.bz2` archive from the `wget` / GitHub Release link on that page, and extract it into `models/audio/` (e.g., `tar xvf sherpa-onnx-streaming-zipformer-en-2023-06-26.tar.bz2 -C models/audio/`). Inside the extracted folder you will find `tokens.txt` and the `encoder*.onnx`, `decoder*.onnx`, and `joiner*.onnx` files. To use it instead of Vosk, set `"asr_backend": "sherpa-onnx"` in `audio_config.json` and add `"sherpa_tokens"`, `"sherpa_encoder"`, `"sherpa_decoder"`, and `"sherpa_joiner"` pointing to those extracted files.

3. **YAMNet (`yamnet.onnx` + optional `yamnet_class_map.csv`)**
   - Download `YamNet.onnx` from [Hugging Face (qualcomm/YamNet)](https://huggingface.co/qualcomm/YamNet/resolve/35315a46c166fea8375769e0b57e874cb0769bc0/YamNet.onnx) and save it as `models/audio/yamnet.onnx`.
   - Download the AudioSet class map from [GitHub (tensorflow/models)](https://raw.githubusercontent.com/tensorflow/models/master/research/audioset/yamnet/yamnet_class_map.csv) and save it as `models/audio/yamnet_class_map.csv`.

---

## 3. Check Your Microphone

List available audio devices:

```bash
python -c "import sounddevice as sd; print(sd.query_devices())"
```

If you want to use a specific mic, pass `--device <index_or_name>` on the CLI or set `"mic_device"` in `audio_config.json`.

---

## 4. Run

**Live microphone (using `audio_config.json`):**
```bash
python -m audio.pipeline --config audio_config.json
```

**Offline `.wav` test:**
```bash
python -m audio.pipeline --config audio_config.json --wav path/to/sample.wav
```

Events are logged as sanitized JSON lines (only `event_type`, `confidence`, `timestamp`, and `model_version`) to `outputs/audio_events.jsonl`. You can customize phrases, thresholds, and alert countdowns in `audio_config.json`.

---

## 5. Run Tests

```bash
python -m unittest discover -s tests -v
```
