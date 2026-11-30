"""
SONICFLOW Edge Agent — Top-Level Replay & Live Monitoring Runner.

Orchestrates:
- Sensor capture (REPLAY or LIVE mode)
- Audio feature extraction (`EdgeAudioFeatureExtractor`)
- Visual feature extraction (`EdgeVisionFeatureExtractor`)
- 5-second window synchronization (`align_and_build_five_second_window`)
- 6-window temporal context assembly (`SixWindowContextBuilder`)
- Edge state machine (`EdgeAgentStateMachine`)
- Device-scoped MQTT QoS 1 publishing (`EdgeMqttPublisher`)
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json
from typing import Any, Callable

import numpy as np

from backend.schemas.validator import REPO_ROOT
from sonicflow_edge.audio.pipeline import EXPECTED_SAMPLES_5S, TARGET_SAMPLE_RATE, EdgeAudioFeatureExtractor
from sonicflow_edge.features.context_buffer import SixWindowContextBuilder
from sonicflow_edge.health.state_machine import EdgeAgentStateMachine
from sonicflow_edge.mqtt.publisher import EdgeMqttPublisher
from sonicflow_edge.sync.window_aligner import align_and_build_five_second_window
from sonicflow_edge.vision.pipeline import DetectionBox, EdgeVisionFeatureExtractor


def load_zone_config(station_id: str, zone_id: str) -> dict[str, Any]:
    cfg_path = REPO_ROOT / "edge-agent" / "config" / "station_zones.json"
    cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    for st in cfg.get("stations", []):
        if st["stationId"] == station_id:
            for z in st.get("zones", []):
                if z["zoneId"] == zone_id:
                    return z
    raise KeyError(f"Zone {station_id}/{zone_id} not found in station_zones.json")


class SonicFlowEdgeAgent:
    """
    Complete Python 3.11+ Edge Agent runtime supporting REPLAY and LIVE capture modes.
    """

    def __init__(
        self,
        station_id: str = "demo-station-01",
        zone_id: str = "platform-east",
        device_id: str = "edge-01",
        session_id: str = "session-edge-001",
        mode: str = "REPLAY",
        transport_callback: Callable[[str, dict[str, Any], int], None] | None = None,
    ) -> None:
        self.station_id = station_id
        self.zone_id = zone_id
        self.device_id = device_id
        self.session_id = session_id
        self.mode = mode  # "REPLAY" or "LIVE"
        self.zone_config = load_zone_config(station_id, zone_id)

        self.state_machine = EdgeAgentStateMachine(
            device_id=device_id,
            station_id=station_id,
            zone_id=zone_id,
        )
        self.audio_extractor = EdgeAudioFeatureExtractor()
        self.vision_extractor = EdgeVisionFeatureExtractor(self.zone_config)
        self.context_builder = SixWindowContextBuilder(
            station_id=station_id,
            zone_id=zone_id,
            device_id=device_id,
            session_id=session_id,
        )
        self.publisher = EdgeMqttPublisher(
            station_id=station_id,
            zone_id=zone_id,
            device_id=device_id,
            transport_callback=transport_callback,
        )

    def start_session(self) -> dict[str, Any]:
        """Transition STOPPED -> STARTING -> READY -> CAPTURING and emit initial heartbeat."""
        self.state_machine.transition_to("STARTING")
        self.vision_extractor.reset_session()
        self.state_machine.transition_to("READY")
        self.state_machine.transition_to("CAPTURING")
        hb = self.state_machine.build_heartbeat()
        pub_res = self.publisher.publish_heartbeat(hb)
        return {"agentState": self.state_machine.state, "heartbeat": hb, "publishResult": pub_res}

    def process_five_second_capture(
        self,
        window_start: str,
        window_end: str,
        audio_waveform: np.ndarray | None,
        sampled_frames_detections: list[tuple[float, list[DetectionBox]]],
        audio_capture_start_sec: float = 0.0,
        video_capture_start_sec: float = 0.05,
        source_sample_rate: int = TARGET_SAMPLE_RATE,
        microphone_present: bool = True,
        camera_present: bool = True,
    ) -> dict[str, Any]:
        """
        Process one 5.0-second synchronized capture window locally, update the 6-window
        context buffer, and publish compact telemetry to MQTT when 6 consecutive windows exist.
        """
        self.state_machine.audio_present = microphone_present
        self.state_machine.video_present = camera_present

        aud_feat = self.audio_extractor.extract_window_audio_features(
            waveform=audio_waveform,
            source_sample_rate=source_sample_rate,
            microphone_present=microphone_present,
        )
        vis_feat = self.vision_extractor.extract_window_vision_features(
            sampled_frames_detections=sampled_frames_detections,
            camera_present=camera_present,
        )

        win_obj = align_and_build_five_second_window(
            window_start=window_start,
            window_end=window_end,
            audio_features=aud_feat,
            vision_features=vis_feat,
            audio_capture_start_sec=audio_capture_start_sec,
            video_capture_start_sec=video_capture_start_sec,
        )

        if win_obj["windowQuality"] != "GOOD" and self.state_machine.state == "CAPTURING":
            self.state_machine.transition_to("DEGRADED")
        elif win_obj["windowQuality"] == "GOOD" and self.state_machine.state == "DEGRADED":
            self.state_machine.transition_to("CAPTURING")

        buf_status, observation = self.context_builder.append_window(win_obj)
        if observation is None:
            return {
                "bufferStatus": buf_status,
                "bufferedWindows": self.context_builder.buffered_window_count,
                "agentState": self.state_machine.state,
                "telemetryPublished": False,
                "observation": None,
            }

        self.state_machine.last_feature_sequence_no = observation["sequenceNo"]
        pub_res = self.publisher.publish_telemetry(observation)
        return {
            "bufferStatus": buf_status,
            "bufferedWindows": self.context_builder.buffered_window_count,
            "agentState": self.state_machine.state,
            "telemetryPublished": pub_res["published"],
            "publishResult": pub_res,
            "observation": observation,
        }

    def stop_session(self) -> dict[str, Any]:
        """Flush telemetry queue and transition CAPTURING/DEGRADED -> STOPPING -> STOPPED."""
        self.state_machine.transition_to("STOPPING")
        flushed = self.publisher.flush_offline_buffer()
        self.vision_extractor.reset_session()
        self.state_machine.transition_to("STOPPED")
        hb = self.state_machine.build_heartbeat()
        self.publisher.publish_heartbeat(hb)
        return {"agentState": self.state_machine.state, "flushedEvents": len(flushed), "heartbeat": hb}
