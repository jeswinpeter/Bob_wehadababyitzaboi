"""End-to-end offline tests for AudioPipeline (AD-1, AD-2, AD-3, AD-5)."""

from __future__ import annotations

import json
import tempfile
import time
import unittest
import wave
from pathlib import Path

import numpy as np

from audio.alert_state import AlertStatus
from audio.kws import EnergyVAD
from audio.pipeline import (
    ALLOWED_EVENT_KEYS,
    AudioPipeline,
    AudioPipelineConfig,
    MicrophoneUnavailableError,
    PipelineConfigError,
)


class _ScriptedRecognizer:
    """Deterministic local ASR mock returning scripted (transcript, confidence) pairs."""

    def __init__(self, script: list[tuple[str, float] | None]) -> None:
        self.model_version = "scripted-asr-v1"
        self._script = list(script)

    def accept_waveform(self, chunk: np.ndarray) -> tuple[str, float] | None:
        del chunk
        if not self._script:
            return None
        return self._script.pop(0)

    def reset(self) -> None:
        pass


class _ScriptedClassifier:
    """Deterministic YAMNet mock returning scripted AudioSet score vectors."""

    def __init__(self, frames: list[dict[int, float]]) -> None:
        self.model_version = "scripted-yamnet-v1"
        self._frames = list(frames)

    def predict(self, window: np.ndarray) -> np.ndarray:
        del window
        scores = np.zeros(521, dtype=np.float32)
        if self._frames:
            for idx, val in self._frames.pop(0).items():
                scores[idx] = val
        return scores


def _write_test_wav(path: Path, samples: np.ndarray, sample_rate: int = 16_000) -> None:
    pcm = np.clip(samples * 32767.0, -32768.0, 32767.0).astype(np.int16)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm.tobytes())


class TestAudioPipelineEndToEnd(unittest.TestCase):
    def test_ad1_multilang_help_creates_pending_and_ad5_cancels(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            log_path = Path(tmpdir) / "events.jsonl"
            cfg = AudioPipelineConfig(
                help_phrases={
                    "en": ["help me"],
                    "hi": ["bachao"],
                    "es": ["ayuda"],
                },
                confirmation_window_s=1.0,
                kws_cooldown_seconds=0.5,
                events_log_path=str(log_path),
            )
            rec = _ScriptedRecognizer(
                [
                    ("por favor ayuda", 0.92),  # triggers Spanish help phrase -> PENDING
                    ("i'm fine", 0.90),         # cancels PENDING alert
                ]
            )
            pipeline = AudioPipeline(
                cfg,
                vad=EnergyVAD(rms_threshold=0.01),
                recognizer=rec,
                classifier=_ScriptedClassifier([]),
            )
            try:
                speech = np.full(512, 0.2, dtype=np.float32)
                pipeline.process_chunk(speech, timestamp=100.0)

                pending = pipeline.alert_manager.get_pending_alerts()
                self.assertEqual(len(pending), 1)
                alert = pending[0]
                self.assertEqual(alert.source_event_type, "help_phrase")
                self.assertEqual(alert.status, AlertStatus.PENDING)

                pipeline.process_chunk(speech, timestamp=100.6)
                self.assertEqual(alert.status, AlertStatus.CANCELLED)
                self.assertEqual(pipeline.alert_manager.get_pending_alerts(), [])

                # AD-2: persisted JSONL contains ONLY allowed metadata keys (no transcript/audio)
                lines = log_path.read_text(encoding="utf-8").strip().splitlines()
                self.assertEqual(len(lines), 2)
                for line in lines:
                    obj = json.loads(line)
                    self.assertEqual(set(obj.keys()), set(ALLOWED_EVENT_KEYS))
                    self.assertNotIn("ayuda", line)
                    self.assertNotIn("i'm fine", line)
            finally:
                pipeline.stop()

    def test_ad5_no_voice_cancel_after_escalation(self) -> None:
        cfg = AudioPipelineConfig(
            confirmation_window_s=0.1,
            kws_cooldown_seconds=0.0,
        )
        rec = _ScriptedRecognizer(
            [
                ("bachao", 0.95),    # Hindi help phrase
                ("i'm fine", 0.95),  # arrives too late (after escalation)
            ]
        )
        escalated_ids: list[str] = []
        pipeline = AudioPipeline(
            cfg,
            vad=EnergyVAD(rms_threshold=0.01),
            recognizer=rec,
            classifier=_ScriptedClassifier([]),
            on_escalate=lambda a: escalated_ids.append(a.alert_id),
        )
        try:
            speech = np.full(512, 0.2, dtype=np.float32)
            pipeline.process_chunk(speech, timestamp=10.0)
            time.sleep(0.2)

            self.assertEqual(len(escalated_ids), 1)
            alert = pipeline.alert_manager.get_alert(escalated_ids[0])
            assert alert is not None
            self.assertEqual(alert.status, AlertStatus.ESCALATED)

            # Voice cancel after escalation must NOT revert ESCALATED -> CANCELLED
            pipeline.process_chunk(speech, timestamp=10.25)
            self.assertEqual(alert.status, AlertStatus.ESCALATED)
        finally:
            pipeline.stop()

    def test_ad3_all_distress_sounds_via_wav_and_false_positives(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "distress_sim.wav"
            # 5.0 seconds at 16 kHz -> 80,000 samples (plenty of hops after 15,600 fill)
            audio = np.full(80_000, 0.2, dtype=np.float32)
            _write_test_wav(wav_path, audio)

            # Scripted classifier windows:
            # 0: below-threshold noise (false-positive check)
            # 1: impact
            # 2: scream
            # 3: glass_break
            # 4..7: 4 sustained cry hits -> triggers prolonged_cry
            clf = _ScriptedClassifier(
                [
                    {424: 0.20, 19: 0.15},  # false positive: too low
                    {424: 0.80},             # impact
                    {11: 0.85},              # scream
                    {436: 0.85},             # glass_break
                    {19: 0.70},              # cry 1
                    {19: 0.72},              # cry 2
                    {19: 0.74},              # cry 3
                    {19: 0.76},              # cry 4 -> prolonged_cry
                ]
            )
            # Non-help speech + low-confidence cancel must be ignored (false positives)
            rec = _ScriptedRecognizer(
                [
                    ("the weather is nice today", 0.95),
                    ("i'm fine", 0.25),
                ]
            )
            cfg = AudioPipelineConfig(
                confirmation_window_s=5.0,
                cry_min_hits=4,
                cry_window_seconds=10.0,
                yamnet_hop_samples=8_000,
                distress_cooldown_seconds=0.1,
            )
            pipeline = AudioPipeline(
                cfg,
                vad=EnergyVAD(rms_threshold=0.01),
                recognizer=rec,
                classifier=clf,
            )
            try:
                events = pipeline.process_wav(wav_path, start_time=1000.0)
                types = [e.event_type for e in events]
                self.assertEqual(types, ["impact", "scream", "glass_break", "prolonged_cry"])
                self.assertEqual(len(pipeline.alert_manager.get_pending_alerts()), 4)
                # Ring buffer must be cleared after offline WAV processing (AD-2)
                self.assertEqual(pipeline.ring_buffer.available, 0)
            finally:
                pipeline.stop()

    def test_false_positive_brief_cry_and_silence_gated_by_vad(self) -> None:
        cfg = AudioPipelineConfig(cry_min_hits=4, yamnet_hop_samples=8_000)
        rec = _ScriptedRecognizer([("help me", 0.99)])
        clf = _ScriptedClassifier([{19: 0.80}, {19: 0.10}])
        pipeline = AudioPipeline(
            cfg,
            vad=EnergyVAD(rms_threshold=0.05),
            recognizer=rec,
            classifier=clf,
        )
        try:
            # Silence should be gated by VAD so recognizer is never even triggered
            silence = np.zeros(16_000, dtype=np.float32)
            events = []
            for i in range(0, silence.shape[0], 512):
                events.extend(pipeline.process_chunk(silence[i : i + 512], timestamp=1.0 + i / 16_000))
            self.assertEqual(events, [])
            self.assertEqual(pipeline.alert_manager.get_pending_alerts(), [])
        finally:
            pipeline.stop()

    def test_missing_models_and_unavailable_microphone_errors(self) -> None:
        with self.assertRaises(PipelineConfigError):
            AudioPipeline(AudioPipelineConfig(vad_model_path="nonexistent_vad.onnx"))

        cfg = AudioPipelineConfig(mic_device=9999)
        pipeline = AudioPipeline(
            cfg,
            vad=EnergyVAD(),
            recognizer=_ScriptedRecognizer([]),
            classifier=_ScriptedClassifier([]),
        )
        try:
            with self.assertRaises(MicrophoneUnavailableError):
                pipeline.run_microphone(duration_seconds=0.1)
        finally:
            pipeline.stop()


if __name__ == "__main__":
    unittest.main()
