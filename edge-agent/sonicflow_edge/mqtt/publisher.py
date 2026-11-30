"""
SONICFLOW Edge Agent — Device-Scoped MQTT QoS 1 Publisher, Bounded Offline Buffer,
and Raw-Media Privacy Firewall.

Implements PRD §6.5, §12.3, §13.1, §15.1, TC-022:
- Enforces device-scoped topics:
  - Telemetry: sonicflow/v1/{stationId}/{zoneId}/{deviceId}/telemetry
  - Status:    sonicflow/v1/{stationId}/{zoneId}/{deviceId}/status
- Rejects cross-device topic publishing (FR-026).
- Enforces 32 KB payload ceiling and zero raw audio/video media bytes (TC-022).
- Maintains a bounded ring buffer while offline; sends oldest retained events first
  on reconnection; increments droppedWindowCount if capacity is exceeded.
"""

from __future__ import annotations

from collections import deque
import json
from typing import Any, Callable

from backend.schemas.validator import validate_device_heartbeat, validate_feature_observation

MAX_PAYLOAD_BYTES = 32 * 1024  # 32 KB ceiling per PRD §13.1
FORBIDDEN_RAW_MEDIA_KEYS = frozenset(
    {
        "rawAudio",
        "rawVideo",
        "pcmSamples",
        "waveformBytes",
        "videoFrames",
        "jpegBase64",
        "pngBase64",
        "wavBytes",
        "mp4Bytes",
        "speechTranscript",
        "faceEmbedding",
    }
)


class PrivacyAndTopicFirewallError(ValueError):
    """Raised when an outgoing MQTT event violates privacy, size, or device-topic scope rules."""


def assert_no_raw_media_in_payload(obj: Any, path: str = "$") -> None:
    """
    Network privacy audit guardrail (PRD §15.1, TC-022):
    Recursively verify that no raw audio/video bytes, base64 frame blobs, speech transcripts,
    or face embeddings exist in an outgoing cloud payload.
    """
    if isinstance(obj, (bytes, bytearray)):
        raise PrivacyAndTopicFirewallError(f"Raw binary bytes prohibited in cloud telemetry at {path}")
    if isinstance(obj, str) and len(obj) > 256:
        raise PrivacyAndTopicFirewallError(
            f"Oversized string ({len(obj)} chars) prohibited in compact telemetry at {path}"
        )
    if isinstance(obj, dict):
        for k, v in obj.items():
            if k in FORBIDDEN_RAW_MEDIA_KEYS:
                raise PrivacyAndTopicFirewallError(f"Prohibited privacy-sensitive field {k!r} at {path}.{k}")
            assert_no_raw_media_in_payload(v, f"{path}.{k}")
    elif isinstance(obj, list):
        if len(obj) > 64:
            raise PrivacyAndTopicFirewallError(
                f"Array length {len(obj)} exceeds compact feature maximum (64) at {path}"
            )
        for idx, item in enumerate(obj):
            assert_no_raw_media_in_payload(item, f"{path}[{idx}]")


class EdgeMqttPublisher:
    """
    Device-scoped MQTT QoS 1 publisher with bounded offline ring buffer and
    pluggable transport callback (AWS IoT Core mTLS client or local SQS/Lambda sink).
    """

    def __init__(
        self,
        station_id: str,
        zone_id: str,
        device_id: str,
        max_offline_buffer_size: int = 24,
        transport_callback: Callable[[str, dict[str, Any], int], None] | None = None,
    ) -> None:
        self.station_id = station_id
        self.zone_id = zone_id
        self.device_id = device_id
        self.client_id = f"sonicflow-{station_id}-{device_id}"
        self.telemetry_topic = f"sonicflow/v1/{station_id}/{zone_id}/{device_id}/telemetry"
        self.status_topic = f"sonicflow/v1/{station_id}/{zone_id}/{device_id}/status"
        self.max_offline_buffer_size = max_offline_buffer_size
        self._offline_queue: deque[tuple[str, dict[str, Any]]] = deque()
        self.dropped_window_count = 0
        self.is_connected = True
        self.published_history: list[dict[str, Any]] = []
        self._transport_callback = transport_callback

    def verify_topic_scope(self, topic: str, payload: dict[str, Any]) -> None:
        """Enforce device-scoped IoT certificate policy (PRD §12.3, FR-026)."""
        if "+" in topic or "#" in topic:
            raise PrivacyAndTopicFirewallError(f"Wildcard topic publish denied by policy: {topic}")
        if topic not in (self.telemetry_topic, self.status_topic):
            raise PrivacyAndTopicFirewallError(
                f"Device {self.device_id!r} cannot publish to unauthorized topic {topic!r}"
            )
        if (
            payload.get("deviceId") != self.device_id
            or payload.get("stationId") != self.station_id
            or payload.get("zoneId") != self.zone_id
        ):
            raise PrivacyAndTopicFirewallError(
                "Payload stationId/zoneId/deviceId does not match device certificate identity"
            )

    def _validate_and_serialize(self, topic: str, payload: dict[str, Any]) -> bytes:
        self.verify_topic_scope(topic, payload)
        assert_no_raw_media_in_payload(payload)

        if topic == self.telemetry_topic:
            validate_feature_observation(payload)
        else:
            validate_device_heartbeat(payload)

        encoded = json.dumps(payload, separators=(",", ":")).encode("utf-8")
        if len(encoded) > MAX_PAYLOAD_BYTES:
            raise PrivacyAndTopicFirewallError(
                f"Payload size {len(encoded)} bytes exceeds 32 KB limit ({MAX_PAYLOAD_BYTES} bytes)"
            )
        return encoded

    def _enqueue_offline(self, topic: str, payload: dict[str, Any]) -> None:
        if len(self._offline_queue) >= self.max_offline_buffer_size:
            self._offline_queue.popleft()
            self.dropped_window_count += 1
        self._offline_queue.append((topic, payload))

    def publish_telemetry(self, observation: dict[str, Any]) -> dict[str, Any]:
        """Publish a FEATURE_OBSERVATION event with QoS 1 (or buffer locally if offline)."""
        encoded = self._validate_and_serialize(self.telemetry_topic, observation)
        if not self.is_connected:
            self._enqueue_offline(self.telemetry_topic, observation)
            return {
                "published": False,
                "bufferedOffline": True,
                "topic": self.telemetry_topic,
                "qos": 1,
                "payloadBytes": len(encoded),
                "offlineQueueSize": len(self._offline_queue),
                "droppedWindowCount": self.dropped_window_count,
            }

        self.flush_offline_buffer()
        if self._transport_callback:
            self._transport_callback(self.telemetry_topic, observation, 1)

        rec = {
            "published": True,
            "bufferedOffline": False,
            "topic": self.telemetry_topic,
            "qos": 1,
            "payloadBytes": len(encoded),
            "observationId": observation["observationId"],
            "sequenceNo": observation["sequenceNo"],
        }
        self.published_history.append(rec)
        return rec

    def publish_heartbeat(self, heartbeat: dict[str, Any]) -> dict[str, Any]:
        """Publish a DEVICE_HEARTBEAT event to /status with QoS 1."""
        encoded = self._validate_and_serialize(self.status_topic, heartbeat)
        if not self.is_connected:
            self._enqueue_offline(self.status_topic, heartbeat)
            return {
                "published": False,
                "bufferedOffline": True,
                "topic": self.status_topic,
                "qos": 1,
                "payloadBytes": len(encoded),
            }

        self.flush_offline_buffer()
        if self._transport_callback:
            self._transport_callback(self.status_topic, heartbeat, 1)

        rec = {
            "published": True,
            "bufferedOffline": False,
            "topic": self.status_topic,
            "qos": 1,
            "payloadBytes": len(encoded),
            "heartbeatId": heartbeat["heartbeatId"],
        }
        self.published_history.append(rec)
        return rec

    def flush_offline_buffer(self) -> list[dict[str, Any]]:
        """On reconnection, send oldest retained events first (PRD §6.5)."""
        if not self.is_connected:
            return []
        flushed: list[dict[str, Any]] = []
        while self._offline_queue:
            topic, payload = self._offline_queue.popleft()
            encoded = self._validate_and_serialize(topic, payload)
            if self._transport_callback:
                self._transport_callback(topic, payload, 1)
            rec = {
                "published": True,
                "flushedFromOfflineBuffer": True,
                "topic": topic,
                "qos": 1,
                "payloadBytes": len(encoded),
                "sequenceNo": payload.get("sequenceNo") or payload.get("heartbeatSequenceNo"),
            }
            self.published_history.append(rec)
            flushed.append(rec)
        return flushed
