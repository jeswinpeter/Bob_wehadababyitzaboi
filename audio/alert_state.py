"""Pending alert state machine with voice cancellation (PRD AD-5, FD-2, FD-5)."""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass
from enum import Enum
from typing import Callable

from audio.events import AudioEvent, AudioEventType, EventBus


class AlertStatus(str, Enum):
    """Lifecycle states for a pending emergency/distress alert."""

    PENDING = "PENDING"
    CANCELLED = "CANCELLED"
    ESCALATED = "ESCALATED"


@dataclass
class PendingAlert:
    """Represents an alert awaiting confirmation or voice cancellation."""

    alert_id: str
    source_event_type: str
    confidence: float
    created_at: float
    expires_at: float
    status: AlertStatus = AlertStatus.PENDING
    resolved_at: float | None = None
    cancel_confidence: float | None = None


AlertCallback = Callable[[PendingAlert], None]


class AlertManager:
    """Manages PENDING -> CANCELLED / ESCALATED transitions with timers."""

    def __init__(
        self,
        confirmation_window_s: float = 15.0,
        min_cancel_confidence: float = 0.6,
        event_bus: EventBus | None = None,
        on_escalate: AlertCallback | None = None,
        on_cancel: AlertCallback | None = None,
    ) -> None:
        if confirmation_window_s <= 0:
            raise ValueError("confirmation_window_s must be positive")
        self.confirmation_window_s = confirmation_window_s
        self.min_cancel_confidence = min_cancel_confidence
        self._on_escalate = on_escalate
        self._on_cancel = on_cancel

        self._lock = threading.RLock()
        self._alerts: dict[str, PendingAlert] = {}
        self._timers: dict[str, threading.Timer] = {}

        if event_bus is not None:
            event_bus.subscribe(AudioEventType.VOICE_CANCEL.value, self.handle_voice_cancel)

    def create_pending_alert(
        self,
        source_event_type: str,
        confidence: float,
        now: float | None = None,
    ) -> PendingAlert:
        """Create a PENDING alert and schedule escalation after confirmation_window_s."""
        created = time.time() if now is None else now
        alert_id = uuid.uuid4().hex[:12]
        alert = PendingAlert(
            alert_id=alert_id,
            source_event_type=source_event_type,
            confidence=confidence,
            created_at=created,
            expires_at=created + self.confirmation_window_s,
        )

        timer = threading.Timer(self.confirmation_window_s, self._escalate, args=(alert_id,))
        timer.daemon = True

        with self._lock:
            self._alerts[alert_id] = alert
            self._timers[alert_id] = timer

        timer.start()
        return alert

    def _escalate(self, alert_id: str) -> None:
        callback_alert: PendingAlert | None = None
        with self._lock:
            alert = self._alerts.get(alert_id)
            if alert is None or alert.status != AlertStatus.PENDING:
                return
            alert.status = AlertStatus.ESCALATED
            alert.resolved_at = time.time()
            self._timers.pop(alert_id, None)
            callback_alert = alert

        if callback_alert is not None and self._on_escalate is not None:
            self._on_escalate(callback_alert)

    def handle_voice_cancel(self, event: AudioEvent) -> list[PendingAlert]:
        """Cancel all active PENDING alerts when a valid VOICE_CANCEL event arrives."""
        if event.event_type != AudioEventType.VOICE_CANCEL.value:
            return []
        if event.confidence < self.min_cancel_confidence:
            return []

        cancelled: list[PendingAlert] = []
        with self._lock:
            for alert_id, alert in self._alerts.items():
                if alert.status != AlertStatus.PENDING:
                    continue
                timer = self._timers.pop(alert_id, None)
                if timer is not None:
                    timer.cancel()
                alert.status = AlertStatus.CANCELLED
                alert.resolved_at = event.timestamp
                alert.cancel_confidence = event.confidence
                cancelled.append(alert)

        if self._on_cancel is not None:
            for alert in cancelled:
                self._on_cancel(alert)
        return cancelled

    def get_alert(self, alert_id: str) -> PendingAlert | None:
        """Return a specific alert by ID."""
        with self._lock:
            return self._alerts.get(alert_id)

    def get_pending_alerts(self) -> list[PendingAlert]:
        """Return all currently PENDING alerts."""
        with self._lock:
            return [a for a in self._alerts.values() if a.status == AlertStatus.PENDING]

    def shutdown(self) -> None:
        """Cancel all background escalation timers."""
        with self._lock:
            for timer in self._timers.values():
                timer.cancel()
            self._timers.clear()
