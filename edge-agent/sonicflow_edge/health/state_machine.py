"""
SONICFLOW Edge Agent — Lifecycle State Machine & Device Heartbeat Builder.

Implements PRD §6.4, §12.4:
Allowed state transitions:
- STOPPED   -> STARTING
- STARTING  -> READY, ERROR
- READY     -> CAPTURING, STOPPED
- CAPTURING -> DEGRADED, STOPPING, ERROR
- DEGRADED  -> CAPTURING, STOPPING, ERROR
- STOPPING  -> STOPPED, ERROR
- ERROR     -> STARTING
"""

from __future__ import annotations

from datetime import datetime, timezone
from typing import Any

from backend.schemas.validator import format_heartbeat_id, validate_device_heartbeat

ALLOWED_EDGE_TRANSITIONS: dict[str, set[str]] = {
    "STOPPED": {"STARTING"},
    "STARTING": {"READY", "ERROR"},
    "READY": {"CAPTURING", "STOPPED"},
    "CAPTURING": {"CAPTURING", "DEGRADED", "STOPPING", "ERROR"},
    "DEGRADED": {"DEGRADED", "CAPTURING", "STOPPING", "ERROR"},
    "STOPPING": {"STOPPED", "ERROR"},
    "ERROR": {"STARTING"},
}


class EdgeAgentStateMachine:
    """Enforces PRD §6.4 edge agent state transitions and emits validated DEVICE_HEARTBEAT events."""

    def __init__(
        self,
        device_id: str,
        station_id: str,
        zone_id: str,
        boot_id: str = "boot-01",
        edge_software_version: str = "edge-1.0.0",
    ) -> None:
        self.device_id = device_id
        self.station_id = station_id
        self.zone_id = zone_id
        self.boot_id = boot_id
        self.edge_software_version = edge_software_version
        self.state = "STOPPED"
        self.heartbeat_sequence_no = 0
        self.audio_present = True
        self.video_present = True
        self.last_feature_sequence_no: int | None = None

    def transition_to(self, next_state: str) -> str:
        allowed = ALLOWED_EDGE_TRANSITIONS.get(self.state, set())
        if next_state not in allowed:
            raise ValueError(f"INVALID_EDGE_STATE_TRANSITION: Cannot transition from {self.state} to {next_state}")
        self.state = next_state
        return self.state

    def build_heartbeat(self, status_at: str | None = None) -> dict[str, Any]:
        """Build and validate a deterministic DEVICE_HEARTBEAT event (PRD §12.4)."""
        self.heartbeat_sequence_no += 1
        ts = status_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        hb = {
            "schemaVersion": "1.0",
            "eventType": "DEVICE_HEARTBEAT",
            "heartbeatId": format_heartbeat_id(self.device_id, self.boot_id, self.heartbeat_sequence_no),
            "deviceId": self.device_id,
            "stationId": self.station_id,
            "zoneId": self.zone_id,
            "bootId": self.boot_id,
            "heartbeatSequenceNo": self.heartbeat_sequence_no,
            "statusAt": ts,
            "agentState": self.state,
            "audioPresent": bool(self.audio_present),
            "videoPresent": bool(self.video_present),
            "lastFeatureSequenceNo": self.last_feature_sequence_no,
            "edgeSoftwareVersion": self.edge_software_version,
        }
        validate_device_heartbeat(hb)
        return hb
