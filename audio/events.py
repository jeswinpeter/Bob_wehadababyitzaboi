"""Audio event schema and in-process event bus (PRD AD-2).

Only structured metadata (event_type, confidence, timestamp, model_version) is
ever stored or emitted; raw audio waveforms are never attached to events.
"""

from __future__ import annotations

import queue
import threading
import time
from dataclasses import asdict, dataclass, field
from enum import Enum
from typing import Any, Callable


class AudioEventType(str, Enum):
    """Supported audio event types for AD-1, AD-3, and AD-5."""

    HELP_PHRASE = "help_phrase"
    VOICE_CANCEL = "voice_cancel"
    IMPACT = "impact"
    SCREAM = "scream"
    PROLONGED_CRY = "prolonged_cry"
    GLASS_BREAK = "glass_break"


@dataclass(frozen=True)
class AudioEvent:
    """Privacy-preserving audio detection event (AD-2).

    Contains only event type, confidence, timestamp, and model_version.
    """

    event_type: str
    confidence: float
    timestamp: float = field(default_factory=time.time)
    model_version: str = "unknown"

    def __post_init__(self) -> None:
        if not 0.0 <= self.confidence <= 1.0:
            raise ValueError(f"confidence must be in [0.0, 1.0], got {self.confidence}")

    def to_dict(self) -> dict[str, Any]:
        """Serialize event metadata to a JSON-safe dictionary."""
        return asdict(self)


EventHandler = Callable[[AudioEvent], None]


class EventBus:
    """Thread-safe in-process pub/sub bus with optional queue consumers."""

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subscribers: dict[str, list[EventHandler]] = {}
        self._queues: list[queue.Queue[AudioEvent]] = []

    def subscribe(self, event_type: str, handler: EventHandler) -> None:
        """Register a callback for a specific event_type or '*' for all events."""
        with self._lock:
            handlers = self._subscribers.setdefault(event_type, [])
            if handler not in handlers:
                handlers.append(handler)

    def unsubscribe(self, event_type: str, handler: EventHandler) -> None:
        """Remove a previously registered callback."""
        with self._lock:
            handlers = self._subscribers.get(event_type)
            if handlers and handler in handlers:
                handlers.remove(handler)

    def create_queue(self, maxsize: int = 256) -> queue.Queue[AudioEvent]:
        """Create and attach a thread-safe Queue that receives all published events."""
        q: queue.Queue[AudioEvent] = queue.Queue(maxsize=maxsize)
        with self._lock:
            self._queues.append(q)
        return q

    def publish(self, event: AudioEvent) -> None:
        """Publish an AudioEvent to matching subscribers and attached queues."""
        with self._lock:
            handlers = list(self._subscribers.get(event.event_type, []))
            handlers.extend(self._subscribers.get("*", []))
            queues = list(self._queues)

        for handler in handlers:
            handler(event)

        for q in queues:
            try:
                q.put_nowait(event)
            except queue.Full:
                # Drop oldest item if consumer is lagging to keep real-time flow bounded.
                try:
                    q.get_nowait()
                    q.put_nowait(event)
                except queue.Empty:
                    pass
