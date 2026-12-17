"""Integrated real-time and offline audio distress & help detection pipeline.

Connects MicAudioStream, RingBuffer, SileroVAD, KeywordSpotter,
YAMNetDistressDetector, EventBus, and AlertManager while strictly enforcing
AD-2 (no raw audio or speech transcripts stored or transmitted).
"""

from __future__ import annotations

import argparse
import json
import queue
import signal
import sys
import threading
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from audio.alert_state import AlertManager, PendingAlert
from audio.capture import DEFAULT_SAMPLE_RATE, MicAudioStream, RingBuffer, WavAudioReader
from audio.distress import (
    YAMNET_INPUT_SAMPLES,
    DistressConfig,
    SoundClassifier,
    YAMNetDistressDetector,
    YAMNetONNXClassifier,
    load_yamnet_class_map,
)
from audio.events import AudioEvent, AudioEventType, EventBus
from audio.kws import (
    KeywordConfig,
    KeywordSpotter,
    SherpaOnnxRecognizer,
    SileroVAD,
    SpeechRecognizer,
    VoiceActivityDetector,
    VoskRecognizer,
)

ALERT_TRIGGER_EVENTS: tuple[str, ...] = (
    AudioEventType.HELP_PHRASE.value,
    AudioEventType.IMPACT.value,
    AudioEventType.SCREAM.value,
    AudioEventType.PROLONGED_CRY.value,
    AudioEventType.GLASS_BREAK.value,
)

ALLOWED_EVENT_KEYS: frozenset[str] = frozenset(
    {"event_type", "confidence", "timestamp", "model_version"}
)


class PipelineConfigError(RuntimeError):
    """Raised when required model files or pipeline configuration are invalid."""


class MicrophoneUnavailableError(RuntimeError):
    """Raised when the microphone cannot be opened or is unavailable."""


@dataclass
class AudioPipelineConfig:
    """Configurable thresholds, languages, model paths, and alert timers."""

    sample_rate: int = DEFAULT_SAMPLE_RATE
    chunk_samples: int = 512
    ring_buffer_seconds: float = 3.0
    yamnet_hop_samples: int = 8_000

    # VAD & KWS settings (AD-1, AD-5)
    vad_model_path: str | None = None
    vad_threshold: float = 0.5
    asr_backend: str = "vosk"  # "vosk" or "sherpa-onnx"
    vosk_model_dir: str | None = None
    sherpa_tokens: str | None = None
    sherpa_encoder: str | None = None
    sherpa_decoder: str | None = None
    sherpa_joiner: str | None = None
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
    kws_min_confidence: float = 0.6
    kws_cooldown_seconds: float = 3.0
    silence_reset_chunks: int = 15

    # Distress sound settings (AD-3)
    yamnet_model_path: str | None = None
    yamnet_class_map_path: str | None = None
    distress_thresholds: dict[str, float] = field(
        default_factory=lambda: {
            AudioEventType.IMPACT.value: 0.55,
            AudioEventType.SCREAM.value: 0.50,
            AudioEventType.PROLONGED_CRY.value: 0.45,
            AudioEventType.GLASS_BREAK.value: 0.55,
        }
    )
    distress_cooldown_seconds: float = 3.0
    cry_window_seconds: float = 10.0
    cry_min_hits: int = 4

    # Alert state machine settings (AD-5)
    confirmation_window_s: float = 15.0
    min_cancel_confidence: float = 0.6

    # Optional mic & metadata-only event log (AD-2)
    mic_device: int | str | None = None
    events_log_path: str | None = None

    @classmethod
    def from_json(cls, path: Path | str) -> AudioPipelineConfig:
        """Load pipeline configuration from a JSON file."""
        cfg_path = Path(path)
        if not cfg_path.exists():
            raise PipelineConfigError(f"Configuration file not found: {cfg_path}")
        raw = json.loads(cfg_path.read_text(encoding="utf-8"))
        return cls(**raw)

    def to_json(self, path: Path | str) -> None:
        """Save pipeline configuration to a JSON file."""
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")


def sanitize_event_dict(event: AudioEvent) -> dict[str, Any]:
    """Enforce AD-2: strip everything except event_type, confidence, timestamp, model_version."""
    raw = event.to_dict()
    return {k: raw[k] for k in ALLOWED_EVENT_KEYS if k in raw}


class PrivacyEventLogger:
    """Appends AD-2 compliant event metadata (never audio or transcripts) to JSONL."""

    def __init__(self, log_path: Path | str) -> None:
        self.log_path = Path(log_path)
        self.log_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def log(self, event: AudioEvent) -> None:
        payload = sanitize_event_dict(event)
        line = json.dumps(payload, separators=(",", ":"))
        with self._lock, self.log_path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")


class AudioPipeline:
    """End-to-end local audio distress & help detection pipeline."""

    def __init__(
        self,
        config: AudioPipelineConfig,
        *,
        vad: VoiceActivityDetector | None = None,
        recognizer: SpeechRecognizer | None = None,
        classifier: SoundClassifier | None = None,
        event_bus: EventBus | None = None,
        on_escalate: Callable[[PendingAlert], None] | None = None,
        on_cancel: Callable[[PendingAlert], None] | None = None,
    ) -> None:
        self.config = config
        self.event_bus = event_bus or EventBus()

        capacity_samples = max(
            YAMNET_INPUT_SAMPLES,
            int(round(config.ring_buffer_seconds * config.sample_rate)),
        )
        self.ring_buffer = RingBuffer(capacity_samples=capacity_samples)

        self.vad = vad if vad is not None else self._build_vad(config)
        self.recognizer = recognizer if recognizer is not None else self._build_recognizer(config)
        self.classifier = classifier if classifier is not None else self._build_classifier(config)

        kws_cfg = KeywordConfig(
            help_phrases=config.help_phrases,
            cancel_phrases=config.cancel_phrases,
            min_confidence=config.kws_min_confidence,
            cooldown_seconds=config.kws_cooldown_seconds,
            silence_reset_chunks=config.silence_reset_chunks,
        )
        self.kws = KeywordSpotter(
            vad=self.vad,
            recognizer=self.recognizer,
            event_bus=self.event_bus,
            config=kws_cfg,
        )

        class_map = None
        if config.yamnet_class_map_path:
            try:
                class_map = load_yamnet_class_map(config.yamnet_class_map_path)
            except FileNotFoundError as exc:
                raise PipelineConfigError(str(exc)) from exc

        distress_cfg = DistressConfig(
            thresholds=config.distress_thresholds,
            cooldown_seconds=config.distress_cooldown_seconds,
            cry_window_seconds=config.cry_window_seconds,
            cry_min_hits=config.cry_min_hits,
        )
        self.distress_detector = YAMNetDistressDetector(
            classifier=self.classifier,
            event_bus=self.event_bus,
            class_map=class_map,
            config=distress_cfg,
        )

        self.alert_manager = AlertManager(
            confirmation_window_s=config.confirmation_window_s,
            min_cancel_confidence=config.min_cancel_confidence,
            event_bus=self.event_bus,
            on_escalate=on_escalate,
            on_cancel=on_cancel,
        )

        self._event_logger = (
            PrivacyEventLogger(config.events_log_path) if config.events_log_path else None
        )
        if self._event_logger is not None:
            self.event_bus.subscribe("*", self._event_logger.log)

        for trigger_type in ALERT_TRIGGER_EVENTS:
            self.event_bus.subscribe(trigger_type, self._on_trigger_event)

        self._samples_since_yamnet = 0
        self._stop_event = threading.Event()
        self._chunk_queue: queue.Queue[tuple[np.ndarray, float]] = queue.Queue(maxsize=256)

    @staticmethod
    def _build_vad(config: AudioPipelineConfig) -> SileroVAD:
        if not config.vad_model_path:
            raise PipelineConfigError(
                "vad_model_path is required when no custom VAD is provided."
            )
        try:
            return SileroVAD(
                model_path=config.vad_model_path,
                sample_rate=config.sample_rate,
                threshold=config.vad_threshold,
            )
        except (FileNotFoundError, ImportError) as exc:
            raise PipelineConfigError(f"Failed to initialize SileroVAD: {exc}") from exc

    @staticmethod
    def _build_recognizer(config: AudioPipelineConfig) -> SpeechRecognizer:
        backend = config.asr_backend.lower()
        try:
            if backend == "vosk":
                if not config.vosk_model_dir:
                    raise PipelineConfigError(
                        "vosk_model_dir is required for asr_backend='vosk'."
                    )
                return VoskRecognizer(
                    model_dir=config.vosk_model_dir,
                    sample_rate=config.sample_rate,
                )
            if backend == "sherpa-onnx":
                required = (
                    config.sherpa_tokens,
                    config.sherpa_encoder,
                    config.sherpa_decoder,
                    config.sherpa_joiner,
                )
                if not all(required):
                    raise PipelineConfigError(
                        "sherpa_tokens, sherpa_encoder, sherpa_decoder, and sherpa_joiner "
                        "are required for asr_backend='sherpa-onnx'."
                    )
                return SherpaOnnxRecognizer(
                    tokens=config.sherpa_tokens,  # type: ignore[arg-type]
                    encoder=config.sherpa_encoder,  # type: ignore[arg-type]
                    decoder=config.sherpa_decoder,  # type: ignore[arg-type]
                    joiner=config.sherpa_joiner,  # type: ignore[arg-type]
                    sample_rate=config.sample_rate,
                )
        except (FileNotFoundError, ImportError) as exc:
            raise PipelineConfigError(f"Failed to initialize {backend} recognizer: {exc}") from exc

        raise PipelineConfigError(
            f"Unsupported asr_backend: {config.asr_backend!r}. Use 'vosk' or 'sherpa-onnx'."
        )

    @staticmethod
    def _build_classifier(config: AudioPipelineConfig) -> YAMNetONNXClassifier:
        if not config.yamnet_model_path:
            raise PipelineConfigError(
                "yamnet_model_path is required when no custom SoundClassifier is provided."
            )
        try:
            return YAMNetONNXClassifier(model_path=config.yamnet_model_path)
        except (FileNotFoundError, ImportError) as exc:
            raise PipelineConfigError(f"Failed to initialize YAMNet classifier: {exc}") from exc

    def _on_trigger_event(self, event: AudioEvent) -> None:
        self.alert_manager.create_pending_alert(
            source_event_type=event.event_type,
            confidence=event.confidence,
            now=event.timestamp,
        )

    def process_chunk(
        self,
        chunk: np.ndarray,
        timestamp: float | None = None,
        *,
        write_to_ring_buffer: bool = True,
    ) -> list[AudioEvent]:
        """Process a single 16 kHz mono float32 chunk through KWS and distress detection."""
        now = time.time() if timestamp is None else timestamp
        mono = np.asarray(chunk, dtype=np.float32).reshape(-1)
        if write_to_ring_buffer:
            self.ring_buffer.write(mono)

        emitted: list[AudioEvent] = []
        emitted.extend(self.kws.process_chunk(mono, timestamp=now))

        self._samples_since_yamnet += mono.shape[0]
        if (
            self._samples_since_yamnet >= self.config.yamnet_hop_samples
            and self.ring_buffer.available >= YAMNET_INPUT_SAMPLES
        ):
            self._samples_since_yamnet = 0
            window = self.ring_buffer.read_latest(YAMNET_INPUT_SAMPLES)
            emitted.extend(self.distress_detector.process_window(window, timestamp=now))

        return emitted

    def process_wav(self, wav_path: Path | str, start_time: float | None = None) -> list[AudioEvent]:
        """Run the full pipeline offline on a .wav file (for testing/evaluation only)."""
        reader = WavAudioReader(
            wav_path=wav_path,
            target_sample_rate=self.config.sample_rate,
            chunk_samples=self.config.chunk_samples,
        )
        t0 = time.time() if start_time is None else start_time
        chunk_dt = self.config.chunk_samples / float(self.config.sample_rate)
        all_events: list[AudioEvent] = []
        last_ts = t0

        try:
            for idx, chunk in enumerate(reader.iter_chunks()):
                last_ts = t0 + idx * chunk_dt
                all_events.extend(self.process_chunk(chunk, timestamp=last_ts))
            all_events.extend(self.kws.flush(timestamp=last_ts))
        finally:
            self.ring_buffer.clear()

        return all_events

    def run_microphone(self, duration_seconds: float | None = None) -> None:
        """Stream live microphone audio into RAM and run real-time detection."""
        self._stop_event.clear()

        def _enqueue_chunk(chunk: np.ndarray) -> None:
            ts = time.time()
            try:
                self._chunk_queue.put_nowait((chunk, ts))
            except queue.Full:
                try:
                    self._chunk_queue.get_nowait()
                    self._chunk_queue.put_nowait((chunk, ts))
                except queue.Empty:
                    pass

        mic = MicAudioStream(
            ring_buffer=self.ring_buffer,
            sample_rate=self.config.sample_rate,
            chunk_samples=self.config.chunk_samples,
            device=self.config.mic_device,
            on_chunk=_enqueue_chunk,
        )

        try:
            mic.start()
        except Exception as exc:
            raise MicrophoneUnavailableError(
                f"Unable to open microphone (device={self.config.mic_device!r}): {exc}"
            ) from exc

        deadline = None if duration_seconds is None else (time.monotonic() + duration_seconds)
        try:
            while not self._stop_event.is_set():
                if deadline is not None and time.monotonic() >= deadline:
                    break
                try:
                    chunk, ts = self._chunk_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                self.process_chunk(chunk, timestamp=ts, write_to_ring_buffer=False)
        finally:
            mic.stop()
            self.ring_buffer.clear()

    def stop(self) -> None:
        """Signal the microphone loop to stop and cancel pending escalation timers."""
        self._stop_event.set()
        self.alert_manager.shutdown()


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run local privacy-first audio distress & help detection."
    )
    parser.add_argument(
        "--config",
        type=Path,
        nargs="?",
        const=Path("audio_config.json"),
        default=None,
        help="Path to JSON config file (defaults to audio_config.json if present).",
    )
    parser.add_argument("--vad-model", type=str, default=None, help="Path to silero_vad.onnx.")
    parser.add_argument(
        "--asr-backend",
        choices=["vosk", "sherpa-onnx"],
        default=None,
        help="Local ASR/KWS backend.",
    )
    parser.add_argument("--vosk-model", type=str, default=None, help="Path to Vosk model dir.")
    parser.add_argument("--yamnet-model", type=str, default=None, help="Path to yamnet.onnx.")
    parser.add_argument("--yamnet-map", type=str, default=None, help="Path to yamnet_class_map.csv.")
    parser.add_argument("--wav", type=Path, default=None, help="Optional .wav file for offline test.")
    parser.add_argument("--device", type=str, default=None, help="Optional mic device index/name.")
    parser.add_argument("--duration", type=float, default=None, help="Optional run duration in seconds.")
    parser.add_argument(
        "--events-log",
        type=str,
        default=None,
        help="Optional JSONL path for AD-2 metadata-only event logging.",
    )
    parser.add_argument(
        "--verbose",
        action="store_true",
        help="Print AD-2-safe runtime diagnostics (VAD state, RMS level).",
    )
    return parser.parse_args()


def main() -> int:
    args = _parse_args()
    try:
        config_path = args.config
        if config_path is None and Path("audio_config.json").exists():
            config_path = Path("audio_config.json")
        cfg = AudioPipelineConfig.from_json(config_path) if config_path else AudioPipelineConfig()
        if args.vad_model:
            cfg.vad_model_path = args.vad_model
        if args.asr_backend:
            cfg.asr_backend = args.asr_backend
        if args.vosk_model:
            cfg.vosk_model_dir = args.vosk_model
        if args.yamnet_model:
            cfg.yamnet_model_path = args.yamnet_model
        if args.yamnet_map:
            cfg.yamnet_class_map_path = args.yamnet_map
        if args.device is not None:
            cfg.mic_device = int(args.device) if args.device.isdigit() else args.device
        if args.events_log:
            cfg.events_log_path = args.events_log

        def _print_event(ev: AudioEvent) -> None:
            print(f"[EVENT] {json.dumps(sanitize_event_dict(ev))}", flush=True)
            if ev.event_type in ALERT_TRIGGER_EVENTS:
                print(
                    f"[PENDING] Triggered by {ev.event_type} — say \"I'm fine\" within "
                    f"{cfg.confirmation_window_s:.0f}s to cancel.",
                    flush=True,
                )

        def _on_escalate(alert: PendingAlert) -> None:
            print(
                f"[ESCALATED] alert={alert.alert_id} source={alert.source_event_type} "
                f"conf={alert.confidence:.2f}",
                flush=True,
            )

        def _on_cancel(alert: PendingAlert) -> None:
            print(
                f"[CANCELLED] alert={alert.alert_id} source={alert.source_event_type}",
                flush=True,
            )

        pipeline = AudioPipeline(cfg, on_escalate=_on_escalate, on_cancel=_on_cancel)
        pipeline.event_bus.subscribe("*", _print_event)

        if args.verbose:
            orig_process_chunk = pipeline.process_chunk
            last_diag = [0.0]
            prev_in_speech = [False]

            def _verbose_process_chunk(
                chunk: np.ndarray,
                timestamp: float | None = None,
                *,
                write_to_ring_buffer: bool = True,
            ) -> list[AudioEvent]:
                events = orig_process_chunk(
                    chunk, timestamp=timestamp, write_to_ring_buffer=write_to_ring_buffer
                )
                now = time.monotonic()
                in_speech = pipeline.kws._in_speech
                if in_speech != prev_in_speech[0]:
                    prev_in_speech[0] = in_speech
                    print(f"[DIAG] vad_active={in_speech}", flush=True)
                if now - last_diag[0] >= 2.0:
                    last_diag[0] = now
                    rms = float(np.sqrt(np.mean(np.square(chunk, dtype=np.float32))))
                    print(f"[DIAG] mic_rms={rms:.5f} vad_active={in_speech}", flush=True)
                return events

            pipeline.process_chunk = _verbose_process_chunk  # type: ignore[method-assign]

        if args.wav is not None:
            events = pipeline.process_wav(args.wav)
            print(
                f"[WAV] Processed {args.wav} -> {len(events)} event(s) emitted.",
                flush=True,
            )
            pipeline.stop()
            return 0

        def _handle_sigint(signum: int, frame: Any) -> None:
            del signum, frame
            pipeline.stop()

        signal.signal(signal.SIGINT, _handle_sigint)
        print(
            "[MIC] Listening... Say a help phrase (e.g. \"help me\") or press Ctrl+C to stop.",
            flush=True,
        )
        pipeline.run_microphone(duration_seconds=args.duration)
        pipeline.stop()
        return 0
    except (PipelineConfigError, MicrophoneUnavailableError, FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
