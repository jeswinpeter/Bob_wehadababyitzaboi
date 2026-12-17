"""Local Voice Activity Detection (Silero VAD) and Keyword Spotting (PRD AD-1, AD-5).

Supports configurable help phrases across languages (AD-1) and voice cancel
phrases such as "I'm fine" for pending alerts (AD-5), without storing raw audio.
"""

from __future__ import annotations

import json
import re
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from audio.events import AudioEvent, AudioEventType, EventBus

_PUNCT_RE = re.compile(r"[^\w\s']")


def normalize_text(text: str) -> str:
    """Lowercase and normalize punctuation/whitespace for phrase matching."""
    cleaned = _PUNCT_RE.sub(" ", text.lower())
    return " ".join(cleaned.split())


class VoiceActivityDetector(Protocol):
    """Protocol for frame-level voice activity detection."""

    def is_speech(self, chunk: np.ndarray) -> bool:
        """Return True if the audio chunk contains speech."""
        ...


class EnergyVAD:
    """Lightweight RMS energy VAD fallback for offline testing without ONNX."""

    def __init__(self, rms_threshold: float = 0.015) -> None:
        self.rms_threshold = rms_threshold

    def is_speech(self, chunk: np.ndarray) -> bool:
        if chunk.size == 0:
            return False
        rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float32))))
        return rms >= self.rms_threshold


class SileroVAD:
    """Local Silero VAD using ONNX Runtime (16 kHz mono float32)."""

    def __init__(
        self,
        model_path: Path | str,
        sample_rate: int = 16_000,
        threshold: float = 0.5,
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for SileroVAD. "
                "Install it with: pip install onnxruntime"
            ) from exc

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"Silero VAD ONNX model not found: {self.model_path}")

        self.sample_rate = sample_rate
        self.threshold = threshold
        self._session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        # Silero VAD v5 state tensor shape: (2, 1, 128) and 64-sample context at 16 kHz
        self._state = np.zeros((2, 1, 128), dtype=np.float32)
        self._sr = np.array(sample_rate, dtype=np.int64)
        self._context_size = 64 if sample_rate == 16_000 else 32
        self._context = np.zeros((1, self._context_size), dtype=np.float32)

    def reset_states(self) -> None:
        """Reset recurrent VAD state."""
        self._state.fill(0.0)
        self._context.fill(0.0)

    def is_speech(self, chunk: np.ndarray) -> bool:
        """Run Silero VAD on a 512-sample (at 16 kHz) float32 chunk."""
        audio = np.asarray(chunk, dtype=np.float32).reshape(1, -1)
        if audio.shape[1] == 0:
            return False
        model_input = np.concatenate([self._context, audio], axis=1)
        ort_inputs = {
            "input": model_input,
            "state": self._state,
            "sr": self._sr,
        }
        out, new_state = self._session.run(None, ort_inputs)
        self._state = new_state
        self._context = model_input[:, -self._context_size :]
        prob = float(np.squeeze(out))
        return prob >= self.threshold


class SpeechRecognizer(Protocol):
    """Protocol for local streaming or utterance-based speech recognition."""

    model_version: str

    def accept_waveform(self, chunk: np.ndarray) -> tuple[str, float] | None:
        """Feed 16 kHz float32 audio; return (transcript, confidence) when ready."""
        ...

    def reset(self) -> None:
        """Reset recognizer state after an utterance."""
        ...


class VoskRecognizer:
    """Offline Vosk speech recognizer backend (supports many languages)."""

    def __init__(self, model_dir: Path | str, sample_rate: int = 16_000) -> None:
        try:
            from vosk import KaldiRecognizer, Model
        except ImportError as exc:
            raise ImportError(
                "vosk is required for VoskRecognizer. Install it with: pip install vosk"
            ) from exc

        model_path = Path(model_dir)
        if not model_path.exists():
            raise FileNotFoundError(f"Vosk model directory not found: {model_path}")

        self.model_version = f"vosk-{model_path.name}"
        self._model = Model(str(model_path))
        self._recognizer = KaldiRecognizer(self._model, sample_rate)
        self._recognizer.SetWords(True)

    def accept_waveform(self, chunk: np.ndarray) -> tuple[str, float] | None:
        pcm16 = np.clip(chunk * 32767.0, -32768.0, 32767.0).astype(np.int16).tobytes()
        is_final = self._recognizer.AcceptWaveform(pcm16)
        raw = self._recognizer.Result() if is_final else self._recognizer.PartialResult()
        return self._parse_vosk_json(raw, is_final=is_final)

    def finalize(self) -> tuple[str, float] | None:
        """Flush buffered audio and return the final Vosk recognition result."""
        return self._parse_vosk_json(self._recognizer.FinalResult(), is_final=True)

    @staticmethod
    def _parse_vosk_json(raw: str, *, is_final: bool) -> tuple[str, float] | None:
        data: dict[str, Any] = json.loads(raw)
        text = data.get("text") or data.get("partial") or ""
        if not text:
            return None

        words = data.get("result") or []
        if words:
            conf = float(np.mean([float(w.get("conf", 0.85)) for w in words]))
        else:
            conf = 0.75 if not is_final else 0.85
        return text, min(max(conf, 0.0), 1.0)

    def reset(self) -> None:
        self._recognizer.Reset()


class SherpaOnnxRecognizer:
    """Offline sherpa-onnx streaming recognizer backend."""

    def __init__(
        self,
        tokens: Path | str,
        encoder: Path | str,
        decoder: Path | str,
        joiner: Path | str,
        sample_rate: int = 16_000,
        model_version: str = "sherpa-onnx-transducer",
    ) -> None:
        try:
            import sherpa_onnx
        except ImportError as exc:
            raise ImportError(
                "sherpa-onnx is required for SherpaOnnxRecognizer. "
                "Install it with: pip install sherpa-onnx"
            ) from exc

        self.model_version = model_version
        self.sample_rate = sample_rate
        self._recognizer = sherpa_onnx.OnlineRecognizer.from_transducer(
            tokens=str(tokens),
            encoder=str(encoder),
            decoder=str(decoder),
            joiner=str(joiner),
            num_threads=2,
            sample_rate=sample_rate,
            feature_dim=80,
        )
        self._stream = self._recognizer.create_stream()

    def accept_waveform(self, chunk: np.ndarray) -> tuple[str, float] | None:
        audio = np.asarray(chunk, dtype=np.float32).reshape(-1)
        self._stream.accept_waveform(self.sample_rate, audio)
        while self._recognizer.is_ready(self._stream):
            self._recognizer.decode_stream(self._stream)
        text = self._recognizer.get_result(self._stream).strip()
        if not text:
            return None
        return text, 0.85

    def reset(self) -> None:
        self._stream = self._recognizer.create_stream()


@dataclass
class KeywordConfig:
    """Configurable help phrases (AD-1) and voice cancel phrases (AD-5)."""

    help_phrases: dict[str, list[str]] = field(
        default_factory=lambda: {
            "en": ["help", "help me", "call for help", "somebody help"],
            "hi": ["bachao", "madad", "madad karo"],
        }
    )
    cancel_phrases: list[str] = field(
        default_factory=lambda: [
            "i'm fine",
            "im fine",
            "i am fine",
            "i'm okay",
            "i am okay",
            "false alarm",
        ]
    )
    min_confidence: float = 0.6
    cooldown_seconds: float = 3.0
    silence_reset_chunks: int = 15
    pre_speech_chunks: int = 10


class KeywordSpotter:
    """Gates audio with VAD, runs local ASR/KWS, and emits AD-1 / AD-5 events."""

    def __init__(
        self,
        vad: VoiceActivityDetector,
        recognizer: SpeechRecognizer,
        event_bus: EventBus,
        config: KeywordConfig | None = None,
    ) -> None:
        self.vad = vad
        self.recognizer = recognizer
        self.event_bus = event_bus
        self.config = config or KeywordConfig()
        self._silence_count = 0
        self._in_speech = False
        self._pre_roll: deque[np.ndarray] = deque(
            maxlen=max(0, self.config.pre_speech_chunks)
        )
        self._last_emitted: dict[str, float] = {}

    def _matches_any(self, transcript: str, phrases: list[str]) -> bool:
        norm_text = f" {normalize_text(transcript)} "
        if not norm_text.strip():
            return False
        for phrase in phrases:
            norm_phrase = normalize_text(phrase)
            if norm_phrase and f" {norm_phrase} " in norm_text:
                return True
        return False

    def _can_emit(self, key: str, now: float) -> bool:
        last = self._last_emitted.get(key)
        if last is not None and (now - last) < self.config.cooldown_seconds:
            return False
        self._last_emitted[key] = now
        return True

    def _handle_result(
        self, result: tuple[str, float] | None, now: float
    ) -> list[AudioEvent]:
        if result is None:
            return []

        transcript, confidence = result
        if confidence < self.config.min_confidence:
            return []

        emitted: list[AudioEvent] = []
        all_help = [p for phrases in self.config.help_phrases.values() for p in phrases]
        if self._matches_any(transcript, all_help) and self._can_emit(
            AudioEventType.HELP_PHRASE.value, now
        ):
            event = AudioEvent(
                event_type=AudioEventType.HELP_PHRASE.value,
                confidence=confidence,
                timestamp=now,
                model_version=self.recognizer.model_version,
            )
            self.event_bus.publish(event)
            emitted.append(event)
            self.recognizer.reset()
            self._in_speech = False
            self._silence_count = 0

        if self._matches_any(transcript, self.config.cancel_phrases) and self._can_emit(
            AudioEventType.VOICE_CANCEL.value, now
        ):
            event = AudioEvent(
                event_type=AudioEventType.VOICE_CANCEL.value,
                confidence=confidence,
                timestamp=now,
                model_version=self.recognizer.model_version,
            )
            self.event_bus.publish(event)
            emitted.append(event)
            self.recognizer.reset()
            self._in_speech = False
            self._silence_count = 0

        return emitted

    def _finalize_and_reset(self, now: float) -> list[AudioEvent]:
        emitted: list[AudioEvent] = []
        finalize_fn = getattr(self.recognizer, "finalize", None)
        if callable(finalize_fn):
            emitted.extend(self._handle_result(finalize_fn(), now))
        self.recognizer.reset()
        self._in_speech = False
        self._silence_count = 0
        return emitted

    def flush(self, timestamp: float | None = None) -> list[AudioEvent]:
        """Finalize any in-progress utterance (e.g. at end of a WAV file)."""
        if not self._in_speech:
            return []
        now = time.time() if timestamp is None else timestamp
        return self._finalize_and_reset(now)

    def process_chunk(self, chunk: np.ndarray, timestamp: float | None = None) -> list[AudioEvent]:
        """Process a 16 kHz mono float32 chunk and publish any matched events."""
        now = time.time() if timestamp is None else timestamp
        if self.vad.is_speech(chunk):
            emitted: list[AudioEvent] = []
            if not self._in_speech:
                while self._pre_roll:
                    pre_chunk = self._pre_roll.popleft()
                    emitted.extend(
                        self._handle_result(self.recognizer.accept_waveform(pre_chunk), now)
                    )
            self._in_speech = True
            self._silence_count = 0
            emitted.extend(self._handle_result(self.recognizer.accept_waveform(chunk), now))
            return emitted

        if not self._in_speech:
            self._pre_roll.append(chunk)
            return []

        # Feed trailing silence chunks during hangover so ASR can finalize the utterance.
        self._silence_count += 1
        emitted = self._handle_result(self.recognizer.accept_waveform(chunk), now)
        if self._in_speech and self._silence_count >= self.config.silence_reset_chunks:
            emitted.extend(self._finalize_and_reset(now))
        return emitted
