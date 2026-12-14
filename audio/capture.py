"""In-memory audio capture and ring buffer (PRD AD-2).

Audio is kept strictly in RAM inside a fixed-size circular buffer and overwritten
automatically. Includes a WavAudioReader strictly for offline testing/evaluation.
"""

from __future__ import annotations

import threading
import wave
from collections.abc import Callable, Iterator
from pathlib import Path
from typing import Any

import numpy as np

DEFAULT_SAMPLE_RATE = 16_000


class RingBuffer:
    """Thread-safe fixed-capacity 1D float32 circular audio buffer in RAM."""

    def __init__(self, capacity_samples: int) -> None:
        if capacity_samples <= 0:
            raise ValueError("capacity_samples must be positive")
        self._capacity = capacity_samples
        self._buffer = np.zeros(capacity_samples, dtype=np.float32)
        self._write_pos = 0
        self._filled = 0
        self._lock = threading.RLock()

    @property
    def capacity(self) -> int:
        """Maximum number of samples held in RAM."""
        return self._capacity

    @property
    def available(self) -> int:
        """Number of valid samples currently in the buffer."""
        with self._lock:
            return self._filled

    def write(self, samples: np.ndarray) -> None:
        """Append 1D float32 samples, overwriting the oldest samples if full."""
        data = np.asarray(samples, dtype=np.float32).reshape(-1)
        n = data.shape[0]
        if n == 0:
            return

        with self._lock:
            if n >= self._capacity:
                self._buffer[:] = data[-self._capacity :]
                self._write_pos = 0
                self._filled = self._capacity
                return

            first_part = min(n, self._capacity - self._write_pos)
            self._buffer[self._write_pos : self._write_pos + first_part] = data[:first_part]
            remainder = n - first_part
            if remainder > 0:
                self._buffer[:remainder] = data[first_part:]

            self._write_pos = (self._write_pos + n) % self._capacity
            self._filled = min(self._capacity, self._filled + n)

    def read_latest(self, num_samples: int) -> np.ndarray:
        """Return a copy of the most recent `num_samples` (zero-padded left if fewer)."""
        if num_samples <= 0:
            raise ValueError("num_samples must be positive")

        with self._lock:
            count = min(num_samples, self._filled)
            out = np.zeros(num_samples, dtype=np.float32)
            if count == 0:
                return out

            start = (self._write_pos - count) % self._capacity
            if start + count <= self._capacity:
                out[-count:] = self._buffer[start : start + count]
            else:
                first_part = self._capacity - start
                out[-count : -count + first_part] = self._buffer[start:]
                out[-count + first_part :] = self._buffer[: count - first_part]
            return out

    def clear(self) -> None:
        """Zero out and reset the in-memory buffer."""
        with self._lock:
            self._buffer.fill(0.0)
            self._write_pos = 0
            self._filled = 0


class MicAudioStream:
    """Live microphone stream backed by sounddevice (optional dependency)."""

    def __init__(
        self,
        ring_buffer: RingBuffer,
        sample_rate: int = DEFAULT_SAMPLE_RATE,
        chunk_samples: int = 512,
        device: int | str | None = None,
        on_chunk: Callable[[np.ndarray], None] | None = None,
    ) -> None:
        self.ring_buffer = ring_buffer
        self.sample_rate = sample_rate
        self.chunk_samples = chunk_samples
        self.device = device
        self.on_chunk = on_chunk
        self._stream: Any = None

    def start(self) -> None:
        """Open and start the non-blocking microphone input stream."""
        try:
            import sounddevice as sd
        except ImportError as exc:
            raise ImportError(
                "sounddevice is required for live microphone capture. "
                "Install it with: pip install sounddevice"
            ) from exc

        def _callback(indata: np.ndarray, frames: int, time_info: Any, status: Any) -> None:
            del frames, time_info, status
            mono = np.asarray(indata[:, 0], dtype=np.float32).copy()
            self.ring_buffer.write(mono)
            if self.on_chunk is not None:
                self.on_chunk(mono)

        self._stream = sd.InputStream(
            samplerate=self.sample_rate,
            channels=1,
            dtype="float32",
            blocksize=self.chunk_samples,
            device=self.device,
            callback=_callback,
        )
        self._stream.start()

    def stop(self) -> None:
        """Stop and close the microphone stream and clear the buffer."""
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self.ring_buffer.clear()

    def __enter__(self) -> MicAudioStream:
        self.start()
        return self

    def __exit__(self, *args: object) -> None:
        self.stop()


class WavAudioReader:
    """Offline .wav chunk reader for testing and benchmarking only."""

    def __init__(
        self,
        wav_path: Path | str,
        target_sample_rate: int = DEFAULT_SAMPLE_RATE,
        chunk_samples: int = 512,
    ) -> None:
        self.wav_path = Path(wav_path)
        if not self.wav_path.exists():
            raise FileNotFoundError(f"WAV file not found: {self.wav_path}")
        self.target_sample_rate = target_sample_rate
        self.chunk_samples = chunk_samples

    def load_mono_float32(self) -> np.ndarray:
        """Load WAV file into normalized mono float32 samples at target_sample_rate."""
        with wave.open(str(self.wav_path), "rb") as wf:
            n_channels = wf.getnchannels()
            sampwidth = wf.getsampwidth()
            src_rate = wf.getframerate()
            raw = wf.readframes(wf.getnframes())

        if sampwidth == 2:
            audio = np.frombuffer(raw, dtype=np.int16).astype(np.float32) / 32768.0
        elif sampwidth == 4:
            audio = np.frombuffer(raw, dtype=np.int32).astype(np.float32) / 2147483648.0
        elif sampwidth == 1:
            audio = (np.frombuffer(raw, dtype=np.uint8).astype(np.float32) - 128.0) / 128.0
        else:
            raise ValueError(f"Unsupported WAV sample width: {sampwidth} bytes")

        if n_channels > 1:
            audio = audio.reshape(-1, n_channels).mean(axis=1)

        if src_rate != self.target_sample_rate and audio.size > 0:
            duration = audio.shape[0] / float(src_rate)
            target_len = max(1, int(round(duration * self.target_sample_rate)))
            x_old = np.linspace(0.0, 1.0, num=audio.shape[0], endpoint=False)
            x_new = np.linspace(0.0, 1.0, num=target_len, endpoint=False)
            audio = np.interp(x_new, x_old, audio).astype(np.float32)

        return audio

    def iter_chunks(self, ring_buffer: RingBuffer | None = None) -> Iterator[np.ndarray]:
        """Yield fixed-size float32 chunks, optionally writing into a RingBuffer."""
        audio = self.load_mono_float32()
        for start in range(0, audio.shape[0], self.chunk_samples):
            chunk = audio[start : start + self.chunk_samples]
            if chunk.shape[0] < self.chunk_samples:
                padded = np.zeros(self.chunk_samples, dtype=np.float32)
                padded[: chunk.shape[0]] = chunk
                chunk = padded
            if ring_buffer is not None:
                ring_buffer.write(chunk)
            yield chunk
