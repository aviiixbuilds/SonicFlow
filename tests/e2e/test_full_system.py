"""
SONICFLOW — Full End-to-End Integration Test (Edge Agent -> MQTT Publisher -> SQS Event ->
Inference Lambda -> DynamoDB Storage -> Cognito JWT Login -> All API Gateway Routes).
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
import json

import numpy as np

from backend.api_lambda.handler import api_lambda_handler
from backend.inference_lambda.handler import lambda_handler
from backend.inference_lambda.storage import SonicFlowStorage
from sonicflow_edge.agent import SonicFlowEdgeAgent
from sonicflow_edge.audio.pipeline import EXPECTED_SAMPLES_5S
from sonicflow_edge.vision.pipeline import DetectionBox


def test_complete_edge_to_sqs_to_lambda_to_api_e2e_chain() -> None:
    """
    Verify the complete SONICFLOW operational chain:
    1. Python Edge Agent starts session, emits DEVICE_HEARTBEAT to /status topic.
    2. Edge Agent captures 6 consecutive five-second audio + visual windows locally
       and publishes a schema-valid FEATURE_OBSERVATION to /telemetry topic.
    3. Both MQTT messages enter the SQS Standard queue event source and are processed
       by Inference Lambda (`lambda_handler`).
    4. Operator logs in via `POST /v1/auth/login`, receives a signed Cognito-compatible JWT,
       and queries `/v1/stations`, `/zones`, `/state`, `/observations`, `/devices/{id}/health`,
       `/sessions/{id}`, `/system/health`, and `/evaluation/report`.
    """
    storage = SonicFlowStorage(persist_path=None)
    sqs_buffer: list[dict] = []

    def mqtt_to_sqs_bridge(topic: str, payload: dict, qos: int) -> None:
        assert qos == 1
        sqs_buffer.append(
            {
                "messageId": f"sqs-msg-{len(sqs_buffer) + 1:04d}",
                "attributes": {"ApproximateReceiveCount": "1"},
                "body": json.dumps(payload),
            }
        )

    agent = SonicFlowEdgeAgent(
        station_id="demo-station-01",
        zone_id="platform-east",
        device_id="edge-01",
        session_id="session-e2e-001",
        transport_callback=mqtt_to_sqs_bridge,
    )
    agent.start_session()
    assert len(sqs_buffer) == 1  # Initial DEVICE_HEARTBEAT

    rng = np.random.default_rng(2026)
    base_dt = datetime(2026, 11, 30, 14, 0, 0, tzinfo=timezone.utc)
    wave = rng.normal(0.0, 0.12, size=(EXPECTED_SAMPLES_5S,))
    frames = [
        (
            round(f / 3.0, 4),
            [
                DetectionBox(0.25 + 0.01 * f, 0.35, 0.29 + 0.01 * f, 0.45, 0.88),
                DetectionBox(0.45 + 0.01 * f, 0.50, 0.49 + 0.01 * f, 0.60, 0.84),
            ],
        )
        for f in range(15)
    ]

    for w_idx in range(6):
        ws = (base_dt + timedelta(seconds=5 * w_idx)).strftime("%Y-%m-%dT%H:%M:%SZ")
        we = (base_dt + timedelta(seconds=5 * (w_idx + 1))).strftime("%Y-%m-%dT%H:%M:%SZ")
        agent.process_five_second_capture(
            window_start=ws,
            window_end=we,
            audio_waveform=wave,
            sampled_frames_detections=frames,
            audio_capture_start_sec=0.0,
            video_capture_start_sec=0.04,
        )

    assert len(sqs_buffer) == 2  # 1 DEVICE_HEARTBEAT + 1 FEATURE_OBSERVATION (at window 6)

    # Deliver SQS batch to Inference Lambda
    inf_res = lambda_handler({"Records": sqs_buffer}, storage=storage)
    assert inf_res["batchItemFailures"] == []
    assert inf_res["processedCount"] == 2

    # Authenticate operator via POST /v1/auth/login
    login_resp = api_lambda_handler(
        {
            "rawPath": "/v1/auth/login",
            "body": json.dumps({"email": "supervisor@sonicflow.in"}),
            "requestContext": {"http": {"method": "POST", "path": "/v1/auth/login"}},
        },
        storage=storage,
    )
    assert login_resp["statusCode"] == 200
    token = json.loads(login_resp["body"])["accessToken"]
    headers = {"Authorization": f"Bearer {token}"}

    # Verify all read routes return persisted records
    for path in (
        "/v1/stations",
        "/v1/stations/demo-station-01/zones",
        "/v1/stations/demo-station-01/zones/platform-east/state",
        "/v1/stations/demo-station-01/zones/platform-east/observations",
        "/v1/devices/edge-01/health",
        "/v1/sessions/session-e2e-001",
        "/v1/system/health",
        "/v1/evaluation/report",
    ):
        resp = api_lambda_handler(
            {
                "rawPath": path,
                "headers": headers,
                "requestContext": {"http": {"method": "GET", "path": path}},
            },
            storage=storage,
        )
        assert resp["statusCode"] == 200, f"GET {path} failed with {resp['statusCode']}: {resp['body']}"

    state_body = json.loads(
        api_lambda_handler(
            {
                "rawPath": "/v1/stations/demo-station-01/zones/platform-east/state",
                "headers": headers,
                "requestContext": {
                    "http": {"method": "GET", "path": "/v1/stations/demo-station-01/zones/platform-east/state"}
                },
            },
            storage=storage,
        )["body"]
    )
    assert state_body["observationId"] == "edge-01:session-e2e-001:000006"
    assert state_body["prediction"]["forecastMode"] == "MULTIMODAL"
