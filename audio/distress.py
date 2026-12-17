"""Local distress sound detection with ONNX YAMNet + temporal smoothing (PRD AD-3).

Detects impact, scream, prolonged cry, and glass break locally without storing
or transmitting raw audio.
"""

from __future__ import annotations

import csv
import time
from collections import deque
from dataclasses import dataclass, field
from pathlib import Path
from typing import Protocol

import numpy as np

from audio.events import AudioEvent, AudioEventType, EventBus

YAMNET_INPUT_SAMPLES = 15_600  # 0.975s at 16 kHz

# Default AudioSet 521-class indices used by standard YAMNet exports.
DEFAULT_AUDIOSET_CLASS_MAP: dict[str, tuple[int, ...]] = {
    AudioEventType.SCREAM.value: (11,),
    AudioEventType.PROLONGED_CRY.value: (19, 20, 21),
    AudioEventType.GLASS_BREAK.value: (436, 437, 441),
    AudioEventType.IMPACT.value: (424, 425, 468),
}

_LABEL_KEYWORDS: dict[str, tuple[str, ...]] = {
    AudioEventType.SCREAM.value: ("scream", "shriek"),
    AudioEventType.PROLONGED_CRY.value: ("crying", "sobbing", "whimper"),
    AudioEventType.GLASS_BREAK.value: ("glass", "shatter"),
    AudioEventType.IMPACT.value: ("thump", "thud", "bang", "slam", "whack"),
}


class SoundClassifier(Protocol):
    """Protocol for audio event classifiers returning class scores."""

    model_version: str

    def predict(self, window: np.ndarray) -> np.ndarray:
        """Return 1D class probabilities for a 16 kHz mono float32 window."""
        ...


class YAMNetONNXClassifier:
    """Local YAMNet sound-event classifier running on ONNX Runtime."""

    def __init__(
        self,
        model_path: Path | str,
        model_version: str = "yamnet-onnx-v1",
    ) -> None:
        try:
            import onnxruntime as ort
        except ImportError as exc:
            raise ImportError(
                "onnxruntime is required for YAMNetONNXClassifier. "
                "Install it with: pip install onnxruntime"
            ) from exc

        self.model_path = Path(model_path)
        if not self.model_path.exists():
            raise FileNotFoundError(f"YAMNet ONNX model not found: {self.model_path}")

        self.model_version = model_version
        self._session = ort.InferenceSession(
            str(self.model_path),
            providers=["CPUExecutionProvider"],
        )
        input_info = self._session.get_inputs()[0]
        self._input_name = input_info.name
        self._input_shape = input_info.shape
        self._scores_output_idx = self._find_scores_output_index()

    def _find_scores_output_index(self) -> int:
        outputs = self._session.get_outputs()
        for idx, out in enumerate(outputs):
            if out.name.lower() in {"scores", "class_scores"}:
                return idx
        for idx, out in enumerate(outputs):
            shape = out.shape
            if shape and shape[-1] == 521:
                return idx
        return 0

    def predict(self, window: np.ndarray) -> np.ndarray:
        """Score a 1D 16 kHz float32 audio window and return mean class probabilities."""
        audio = np.asarray(window, dtype=np.float32).reshape(-1)
        if audio.shape[0] < YAMNET_INPUT_SAMPLES:
            padded = np.zeros(YAMNET_INPUT_SAMPLES, dtype=np.float32)
            padded[-audio.shape[0] :] = audio
            audio = padded
        elif audio.shape[0] > YAMNET_INPUT_SAMPLES:
            audio = audio[-YAMNET_INPUT_SAMPLES:]

        if len(self._input_shape) == 4:
            model_input = _waveform_to_log_mel_patch(audio)[np.newaxis, np.newaxis, :, :]
        elif len(self._input_shape) == 2:
            model_input = audio[np.newaxis, :]
        else:
            model_input = audio

        outputs = self._session.run(None, {self._input_name: model_input})
        scores = np.asarray(outputs[self._scores_output_idx], dtype=np.float32)
        if scores.ndim > 1:
            scores = scores.mean(axis=0)
        return scores


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 1127.0 * np.log(1.0 + np.asarray(hz, dtype=np.float64) / 700.0)


def _yamnet_mel_filterbank(
    num_mel_bins: int = 64,
    num_spectrogram_bins: int = 257,
    sample_rate: int = 16_000,
    lower_edge_hertz: float = 125.0,
    upper_edge_hertz: float = 7_500.0,
) -> np.ndarray:
    """Build YAMNet's linear-to-mel weighting matrix (num_spectrogram_bins, num_mel_bins)."""
    nyquist_hertz = sample_rate / 2.0
    linear_frequencies = np.linspace(0.0, nyquist_hertz, num_spectrogram_bins)
    spectrogram_bins_mel = _hz_to_mel(linear_frequencies)[:, np.newaxis]

    band_edges_mel = np.linspace(
        _hz_to_mel(lower_edge_hertz),
        _hz_to_mel(upper_edge_hertz),
        num_mel_bins + 2,
    )
    lower_edge_mel = band_edges_mel[:-2][np.newaxis, :]
    center_mel = band_edges_mel[1:-1][np.newaxis, :]
    upper_edge_mel = band_edges_mel[2:][np.newaxis, :]

    lower_slopes = (spectrogram_bins_mel - lower_edge_mel) / (center_mel - lower_edge_mel)
    upper_slopes = (upper_edge_mel - spectrogram_bins_mel) / (upper_edge_mel - center_mel)
    mel_weights = np.maximum(0.0, np.minimum(lower_slopes, upper_slopes))
    mel_weights[0, :] = 0.0
    return mel_weights.astype(np.float32)


_YAMNET_HANN_WINDOW = (0.5 - 0.5 * np.cos(2.0 * np.pi * np.arange(400) / 400.0)).astype(
    np.float32
)
_YAMNET_MEL_MATRIX = _yamnet_mel_filterbank()


def _waveform_to_log_mel_patch(audio: np.ndarray) -> np.ndarray:
    """Convert 15,600-sample 16 kHz mono float32 audio into a (96, 64) log-mel patch."""
    win_length = 400
    hop_length = 160
    num_frames = 96
    required_samples = win_length + (num_frames - 1) * hop_length  # 15,600
    if audio.shape[0] < required_samples:
        padded = np.zeros(required_samples, dtype=np.float32)
        padded[-audio.shape[0] :] = audio
        audio = padded

    # Stride-free framing for 96 windows of 400 samples at hop 160
    frame_starts = np.arange(num_frames)[:, np.newaxis] * hop_length
    indices = frame_starts + np.arange(win_length)[np.newaxis, :]
    frames = audio[indices] * _YAMNET_HANN_WINDOW[np.newaxis, :]

    magnitude = np.abs(np.fft.rfft(frames, n=512, axis=-1)).astype(np.float32)
    mel_spec = magnitude @ _YAMNET_MEL_MATRIX
    return np.log(mel_spec + 0.001).astype(np.float32)


def load_yamnet_class_map(csv_path: Path | str) -> dict[str, tuple[int, ...]]:
    """Build distress-category index mapping from a yamnet_class_map.csv file."""
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"YAMNet class map not found: {path}")

    grouped: dict[str, list[int]] = {k: [] for k in _LABEL_KEYWORDS}
    with path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            idx = int(row["index"])
            name = row["display_name"].lower()
            for event_type, keywords in _LABEL_KEYWORDS.items():
                if any(kw in name for kw in keywords):
                    grouped[event_type].append(idx)

    return {k: tuple(v) for k, v in grouped.items()}


@dataclass
class DistressConfig:
    """Thresholds and temporal smoothing settings for AD-3."""

    thresholds: dict[str, float] = field(
        default_factory=lambda: {
            AudioEventType.IMPACT.value: 0.55,
            AudioEventType.SCREAM.value: 0.50,
            AudioEventType.PROLONGED_CRY.value: 0.45,
            AudioEventType.GLASS_BREAK.value: 0.55,
        }
    )
    cooldown_seconds: float = 3.0
    cry_window_seconds: float = 10.0
    cry_min_hits: int = 4


class YAMNetDistressDetector:
    """Runs sound classification with temporal smoothing and emits AD-3 events."""

    def __init__(
        self,
        classifier: SoundClassifier,
        event_bus: EventBus,
        class_map: dict[str, tuple[int, ...]] | None = None,
        config: DistressConfig | None = None,
    ) -> None:
        self.classifier = classifier
        self.event_bus = event_bus
        self.class_map = class_map or DEFAULT_AUDIOSET_CLASS_MAP
        self.config = config or DistressConfig()
        self._last_emitted: dict[str, float] = {}
        self._cry_hits: deque[tuple[float, float]] = deque()

    def _category_score(self, scores: np.ndarray, event_type: str) -> float:
        indices = self.class_map.get(event_type, ())
        valid = [i for i in indices if 0 <= i < scores.shape[0]]
        if not valid:
            return 0.0
        return float(np.max(scores[valid]))

    def _can_emit(self, event_type: str, now: float) -> bool:
        last = self._last_emitted.get(event_type)
        if last is not None and (now - last) < self.config.cooldown_seconds:
            return False
        self._last_emitted[event_type] = now
        return True

    def process_window(
        self,
        window: np.ndarray,
        timestamp: float | None = None,
    ) -> list[AudioEvent]:
        """Classify one audio window and emit any triggered distress events."""
        now = time.time() if timestamp is None else timestamp
        scores = self.classifier.predict(window)
        emitted: list[AudioEvent] = []

        for event_type in (
            AudioEventType.IMPACT.value,
            AudioEventType.SCREAM.value,
            AudioEventType.GLASS_BREAK.value,
        ):
            score = self._category_score(scores, event_type)
            threshold = self.config.thresholds.get(event_type, 0.5)
            if score >= threshold and self._can_emit(event_type, now):
                event = AudioEvent(
                    event_type=event_type,
                    confidence=min(max(score, 0.0), 1.0),
                    timestamp=now,
                    model_version=self.classifier.model_version,
                )
                self.event_bus.publish(event)
                emitted.append(event)

        cry_type = AudioEventType.PROLONGED_CRY.value
        cry_score = self._category_score(scores, cry_type)
        cry_threshold = self.config.thresholds.get(cry_type, 0.45)

        cutoff = now - self.config.cry_window_seconds
        while self._cry_hits and self._cry_hits[0][0] < cutoff:
            self._cry_hits.popleft()

        if cry_score >= cry_threshold:
            self._cry_hits.append((now, cry_score))

        if len(self._cry_hits) >= self.config.cry_min_hits and self._can_emit(cry_type, now):
            avg_conf = float(np.mean([conf for _, conf in self._cry_hits]))
            event = AudioEvent(
                event_type=cry_type,
                confidence=min(max(avg_conf, 0.0), 1.0),
                timestamp=now,
                model_version=self.classifier.model_version,
            )
            self.event_bus.publish(event)
            emitted.append(event)
            self._cry_hits.clear()

        return emitted
