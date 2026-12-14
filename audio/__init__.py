"""Privacy-first local audio distress and help detection package."""

from audio.alert_state import AlertManager, AlertStatus, PendingAlert
from audio.capture import MicAudioStream, RingBuffer, WavAudioReader
from audio.distress import DistressConfig, YAMNetDistressDetector
from audio.events import AudioEvent, AudioEventType, EventBus
from audio.kws import KeywordConfig, KeywordSpotter, SileroVAD

__all__ = [
    "AlertManager",
    "AlertStatus",
    "AudioEvent",
    "AudioEventType",
    "DistressConfig",
    "EventBus",
    "KeywordConfig",
    "KeywordSpotter",
    "MicAudioStream",
    "PendingAlert",
    "RingBuffer",
    "SileroVAD",
    "WavAudioReader",
    "YAMNetDistressDetector",
]
