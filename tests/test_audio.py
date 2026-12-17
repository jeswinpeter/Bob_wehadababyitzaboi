"""Offline unit tests for the audio distress and help detection package."""

from __future__ import annotations

import tempfile
import time
import unittest
import wave
from pathlib import Path

import numpy as np

from audio.alert_state import AlertManager, AlertStatus
from audio.capture import RingBuffer, WavAudioReader
from audio.distress import DistressConfig, YAMNetDistressDetector
from audio.events import AudioEvent, AudioEventType, EventBus
from audio.kws import EnergyVAD, KeywordConfig, KeywordSpotter


class _MockRecognizer:
    def __init__(self, responses: list[tuple[str, float] | None]) -> None:
        self.model_version = "mock-kws-v1"
        self._responses = list(responses)
        self.reset_calls = 0

    def accept_waveform(self, chunk: np.ndarray) -> tuple[str, float] | None:
        del chunk
        if not self._responses:
            return None
        return self._responses.pop(0)

    def reset(self) -> None:
        self.reset_calls += 1


class _MockSoundClassifier:
    def __init__(self, score_sequence: list[dict[int, float]]) -> None:
        self.model_version = "mock-yamnet-v1"
        self._seq = list(score_sequence)

    def predict(self, window: np.ndarray) -> np.ndarray:
        del window
        scores = np.zeros(521, dtype=np.float32)
        if self._seq:
            mapping = self._seq.pop(0)
            for idx, val in mapping.items():
                scores[idx] = val
        return scores


class TestAudioModule(unittest.TestCase):
    def test_event_bus_and_privacy_schema(self) -> None:
        bus = EventBus()
        q = bus.create_queue()
        seen: list[AudioEvent] = []
        bus.subscribe(AudioEventType.HELP_PHRASE.value, seen.append)

        ev = AudioEvent(
            event_type=AudioEventType.HELP_PHRASE.value,
            confidence=0.92,
            timestamp=1000.0,
            model_version="test-v1",
        )
        bus.publish(ev)

        self.assertEqual(len(seen), 1)
        self.assertEqual(q.get_nowait(), ev)
        self.assertEqual(
            set(ev.to_dict().keys()),
            {"event_type", "confidence", "timestamp", "model_version"},
        )

    def test_ring_buffer_overwrite_and_wav_reader(self) -> None:
        rb = RingBuffer(capacity_samples=4)
        rb.write(np.array([1.0, 2.0, 3.0], dtype=np.float32))
        rb.write(np.array([4.0, 5.0], dtype=np.float32))
        np.testing.assert_allclose(rb.read_latest(4), [2.0, 3.0, 4.0, 5.0])

        with tempfile.TemporaryDirectory() as tmpdir:
            wav_path = Path(tmpdir) / "tone.wav"
            samples = (np.sin(np.linspace(0, 10, 1600)) * 16000).astype(np.int16)
            with wave.open(str(wav_path), "wb") as wf:
                wf.setnchannels(1)
                wf.setsampwidth(2)
                wf.setframerate(16_000)
                wf.writeframes(samples.tobytes())

            reader = WavAudioReader(wav_path, target_sample_rate=16_000, chunk_samples=512)
            rb2 = RingBuffer(capacity_samples=2048)
            chunks = list(reader.iter_chunks(ring_buffer=rb2))
            self.assertEqual(len(chunks), 4)
            self.assertEqual(rb2.available, 2048)

    def test_keyword_spotter_help_and_cancel(self) -> None:
        bus = EventBus()
        vad = EnergyVAD(rms_threshold=0.01)
        rec = _MockRecognizer(
            [
                ("please help me now", 0.91),
                ("no i'm fine thank you", 0.88),
            ]
        )
        kws = KeywordSpotter(
            vad=vad,
            recognizer=rec,
            event_bus=bus,
            config=KeywordConfig(cooldown_seconds=1.0),
        )
        speech_chunk = np.full(512, 0.1, dtype=np.float32)

        ev1 = kws.process_chunk(speech_chunk, timestamp=10.0)
        self.assertEqual([e.event_type for e in ev1], [AudioEventType.HELP_PHRASE.value])

        ev2 = kws.process_chunk(speech_chunk, timestamp=12.0)
        self.assertEqual([e.event_type for e in ev2], [AudioEventType.VOICE_CANCEL.value])

    def test_distress_detector_and_prolonged_cry(self) -> None:
        bus = EventBus()
        clf = _MockSoundClassifier(
            [
                {11: 0.82},  # scream
                {19: 0.70},  # cry hit 1
                {19: 0.75},  # cry hit 2
                {19: 0.72},  # cry hit 3
                {19: 0.80},  # cry hit 4 -> triggers prolonged_cry
            ]
        )
        detector = YAMNetDistressDetector(
            classifier=clf,
            event_bus=bus,
            config=DistressConfig(cry_min_hits=4, cry_window_seconds=10.0),
        )
        win = np.zeros(15_600, dtype=np.float32)

        first = detector.process_window(win, timestamp=1.0)
        self.assertEqual([e.event_type for e in first], [AudioEventType.SCREAM.value])

        for t in (2.0, 3.0, 4.0):
            self.assertEqual(detector.process_window(win, timestamp=t), [])

        fifth = detector.process_window(win, timestamp=5.0)
        self.assertEqual([e.event_type for e in fifth], [AudioEventType.PROLONGED_CRY.value])

    def test_alert_manager_voice_cancel_and_escalation(self) -> None:
        bus = EventBus()
        escalated: list[str] = []
        cancelled: list[str] = []
        mgr = AlertManager(
            confirmation_window_s=0.15,
            event_bus=bus,
            on_escalate=lambda a: escalated.append(a.alert_id),
            on_cancel=lambda a: cancelled.append(a.alert_id),
        )

        a1 = mgr.create_pending_alert("help_phrase", 0.9)
        bus.publish(
            AudioEvent(
                event_type=AudioEventType.VOICE_CANCEL.value,
                confidence=0.95,
                model_version="mock-kws-v1",
            )
        )
        self.assertEqual(a1.status, AlertStatus.CANCELLED)
        self.assertEqual(cancelled, [a1.alert_id])

        a2 = mgr.create_pending_alert("impact", 0.85)
        time.sleep(0.25)
        self.assertEqual(a2.status, AlertStatus.ESCALATED)
        self.assertEqual(escalated, [a2.alert_id])
        mgr.shutdown()

    def test_keyword_spotter_hangover_and_finalize(self) -> None:
        class _FinalizeRecognizer:
            model_version = "mock-finalize-v1"

            def __init__(self) -> None:
                self.chunks_seen = 0
                self.finalized = False

            def accept_waveform(self, chunk: np.ndarray) -> tuple[str, float] | None:
                del chunk
                self.chunks_seen += 1
                return None

            def finalize(self) -> tuple[str, float] | None:
                self.finalized = True
                return ("help me", 0.9) if self.chunks_seen >= 2 else None

            def reset(self) -> None:
                self.chunks_seen = 0

        bus = EventBus()
        vad = EnergyVAD(rms_threshold=0.05)
        rec = _FinalizeRecognizer()
        kws = KeywordSpotter(
            vad=vad,
            recognizer=rec,
            event_bus=bus,
            config=KeywordConfig(silence_reset_chunks=2, cooldown_seconds=0.0),
        )
        silence = np.zeros(512, dtype=np.float32)
        speech = np.full(512, 0.2, dtype=np.float32)

        # Leading silence is still gated by VAD
        self.assertEqual(kws.process_chunk(silence, timestamp=1.0), [])
        self.assertEqual(rec.chunks_seen, 0)

        # Speech chunk enters _in_speech, then 2 hangover silence chunks finalize & emit
        self.assertEqual(kws.process_chunk(speech, timestamp=1.1), [])
        self.assertEqual(kws.process_chunk(silence, timestamp=1.2), [])
        ev = kws.process_chunk(silence, timestamp=1.3)
        self.assertTrue(rec.finalized)
        self.assertEqual([e.event_type for e in ev], [AudioEventType.HELP_PHRASE.value])

        # Flush at EOF also finalizes an in-progress utterance
        rec.finalized = False
        kws.process_chunk(speech, timestamp=2.0)
        kws.process_chunk(speech, timestamp=2.1)
        flushed = kws.flush(timestamp=2.2)
        self.assertTrue(rec.finalized)
        self.assertEqual([e.event_type for e in flushed], [AudioEventType.HELP_PHRASE.value])


if __name__ == "__main__":
    unittest.main()
