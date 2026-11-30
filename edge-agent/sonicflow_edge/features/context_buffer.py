"""
SONICFLOW Edge Agent — Six-Window Ordered Temporal Context Builder.

Implements PRD §6.3, §9.1, FR-007, TC-001, TC-004:
- Maintains a bounded ring buffer of up to 6 consecutive, non-overlapping 5-second windows.
- Never zero-fills missing windows: if a gap is detected between consecutive windows,
  resets the contiguous buffer and enters WARMING_UP / DEGRADED state until 6 consecutive
  windows are re-established.
- Emits no FEATURE_OBSERVATION during warm-up (< 6 consecutive windows).
- Validates every assembled observation with `validate_feature_observation`.
"""

from __future__ import annotations

from collections import deque
from typing import Any

from backend.schemas.validator import (
    MULTIMODAL_MAX_SYNC_ERROR_MS,
    format_observation_id,
    parse_iso_utc,
    validate_feature_observation,
)


class SixWindowContextBuilder:
    """
    Assembles 6 consecutive five-second feature windows into a schema-validated
    FEATURE_OBSERVATION event.
    """

    def __init__(
        self,
        station_id: str,
        zone_id: str,
        device_id: str,
        session_id: str,
        device_software_version: str = "edge-1.0.0",
        model_feature_version: str = "fusion-v1",
    ) -> None:
        self.station_id = station_id
        self.zone_id = zone_id
        self.device_id = device_id
        self.session_id = session_id
        self.device_software_version = device_software_version
        self.model_feature_version = model_feature_version
        self._buffer: deque[dict[str, Any]] = deque(maxlen=6)
        self._sequence_no = 0
        self.missing_window_gap_count = 0

    @property
    def is_warming_up(self) -> bool:
        return len(self._buffer) < 6

    @property
    def buffered_window_count(self) -> int:
        return len(self._buffer)

    @property
    def last_sequence_no(self) -> int | None:
        return self._sequence_no if self._sequence_no >= 6 else None

    def append_window(self, window_obj: dict[str, Any]) -> tuple[str, dict[str, Any] | None]:
        """
        Append a completed 5.0-second window object to the context buffer.
        Returns:
          - status: "WARMING_UP" | "GAP_DETECTED_RESET" | "READY"
          - observation_event: validated FEATURE_OBSERVATION dict when 6 consecutive windows exist, else None.
        """
        ws = parse_iso_utc(window_obj["windowStart"])
        we = parse_iso_utc(window_obj["windowEnd"])
        if abs((we - ws).total_seconds() - 5.0) > 1e-3:
            raise ValueError("Window duration must be exactly 5.0 seconds")

        gap_detected = False
        if len(self._buffer) > 0:
            prev_we = parse_iso_utc(self._buffer[-1]["windowEnd"])
            gap_sec = (ws - prev_we).total_seconds()
            if abs(gap_sec) > 1e-3:
                # Missing or non-consecutive window! Never zero-fill; reset contiguous chain (TC-004).
                self._buffer.clear()
                self.missing_window_gap_count += 1
                gap_detected = True

        self._buffer.append(window_obj)
        self._sequence_no += 1

        if len(self._buffer) < 6:
            status = "GAP_DETECTED_RESET" if gap_detected else "WARMING_UP"
            return status, None

        windows_list = list(self._buffer)
        newest = windows_list[5]
        max_sync = max(int(w["syncErrorMs"]) for w in windows_list)

        # Determine edge modeCandidate based on local sensor quality and sync error
        all_mic = all(bool(w["audio"]["quality"]["microphonePresent"]) for w in windows_list)
        all_cam = all(bool(w["vision"]["quality"]["cameraPresent"]) for w in windows_list)
        all_good_q = all(w["windowQuality"] == "GOOD" for w in windows_list)

        if all_mic and all_cam and all_good_q and max_sync <= MULTIMODAL_MAX_SYNC_ERROR_MS:
            mode_candidate = "MULTIMODAL"
        elif all_cam:
            mode_candidate = "VISION_ONLY"
        elif all_mic:
            mode_candidate = "AUDIO_STATUS_ONLY"
        else:
            mode_candidate = "NO_PREDICTION"

        observation = {
            "schemaVersion": "1.0",
            "eventType": "FEATURE_OBSERVATION",
            "featureSchemaVersion": "fusion-features-v1",
            "modelFeatureVersion": self.model_feature_version,
            "observationId": format_observation_id(self.device_id, self.session_id, self._sequence_no),
            "stationId": self.station_id,
            "zoneId": self.zone_id,
            "deviceId": self.device_id,
            "sessionId": self.session_id,
            "sequenceNo": self._sequence_no,
            "windowStart": newest["windowStart"],
            "windowEnd": newest["windowEnd"],
            "syncErrorMs": max_sync,
            "modeCandidate": mode_candidate,
            "windowFeatures": windows_list,
            "deviceSoftwareVersion": self.device_software_version,
        }

        validate_feature_observation(observation)
        return "READY", observation
