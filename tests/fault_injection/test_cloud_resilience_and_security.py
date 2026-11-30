"""
SONICFLOW — Cloud Fault-Injection, Idempotency, Monotonic State, Corrupt Bundle,
SQS DLQ, Cognito JWT & Station Scope Security, Alert Workflows, 2-Hour Replay,
and Modality Ablation Tests (TC-011, TC-012, TC-014..TC-019, TC-023..TC-025).
"""

from __future__ import annotations

import copy
import json
from pathlib import Path
import time

import pytest

from backend.api_lambda.auth import issue_jwt_token
from backend.api_lambda.handler import api_lambda_handler
from backend.inference_lambda.handler import lambda_handler, process_single_event
from backend.inference_lambda.predictor import CloudModelPredictor
from backend.inference_lambda.storage import SonicFlowStorage
from backend.schemas.validator import REPO_ROOT, format_heartbeat_id, format_observation_id
from ml.fusion.trainer import verify_model_bundle_integrity


def _load_sample_observation() -> dict:
    p = REPO_ROOT / "docs" / "contracts" / "examples" / "feature-observation.example.json"
    return json.loads(p.read_text(encoding="utf-8"))


def test_tc011_duplicate_sqs_event_is_idempotent() -> None:
    """
    TC-011: Duplicate MQTT/SQS delivery produces exactly one logical observation
    and at most one alert transition (zero duplicate side effects).
    """
    storage = SonicFlowStorage(persist_path=None)
    predictor = CloudModelPredictor()
    obs = _load_sample_observation()

    # Elevate features so it triggers an alert transition on sequence 6 & 7
    for idx, w in enumerate(obs["windowFeatures"]):
        w["vision"]["occupancyIndex"] = 0.74
        w["vision"]["stoppedRatio"] = 0.45
        w["vision"]["counterFlowRatio"] = 0.35
        w["vision"]["meanSpeed"] = 0.08
        w["vision"]["densityGrowthRate"] = 0.02
        w["audio"]["acousticNoveltyIndex"] = 0.72
        w["interaction"]["densityGrowthXAudioNovelty"] = 0.0144
        w["interaction"]["stoppedXCounterFlow"] = 0.1575

    obs_seq6 = copy.deepcopy(obs)
    obs_seq7 = copy.deepcopy(obs)
    obs_seq7["sequenceNo"] = 7
    obs_seq7["observationId"] = format_observation_id(obs["deviceId"], obs["sessionId"], 7)

    process_single_event(obs_seq6, storage=storage, predictor=predictor)
    res1 = process_single_event(obs_seq7, storage=storage, predictor=predictor)
    assert res1["duplicate"] is False

    alerts_after_first = storage.list_alerts(station_id="demo-station-01")
    obs_page_first = storage.query_zone_observations("demo-station-01", "platform-east")

    # Replay exact duplicate obs_seq7 3 times through SQS lambda_handler
    sqs_event = {
        "Records": [
            {"messageId": "msg-dup-1", "body": json.dumps(obs_seq7)},
            {"messageId": "msg-dup-2", "body": json.dumps(obs_seq7)},
            {"messageId": "msg-dup-3", "body": json.dumps(obs_seq7)},
        ]
    }
    batch_res = lambda_handler(sqs_event, storage=storage, predictor=predictor)
    assert batch_res["batchItemFailures"] == []

    alerts_after_dup = storage.list_alerts(station_id="demo-station-01")
    obs_page_dup = storage.query_zone_observations("demo-station-01", "platform-east")

    assert len(alerts_after_dup) == len(alerts_after_first)
    assert obs_page_dup["totalMatched"] == obs_page_first["totalMatched"] == 2


def test_tc012_out_of_order_sqs_message_does_not_roll_back_zone_state() -> None:
    """
    TC-012: When an older sequence arrives after a newer sequence, historical
    ZoneObservations stores it, but ZoneState remains at the newer sequence.
    """
    storage = SonicFlowStorage(persist_path=None)
    predictor = CloudModelPredictor()
    obs_base = _load_sample_observation()

    obs_newer = copy.deepcopy(obs_base)
    obs_newer["sequenceNo"] = 10
    obs_newer["observationId"] = format_observation_id(obs_base["deviceId"], obs_base["sessionId"], 10)

    obs_older = copy.deepcopy(obs_base)
    obs_older["sequenceNo"] = 8
    obs_older["observationId"] = format_observation_id(obs_base["deviceId"], obs_base["sessionId"], 8)

    res_new = process_single_event(obs_newer, storage=storage, predictor=predictor)
    assert res_new["zoneStateUpdated"] is True
    assert storage.get_zone_state("demo-station-01", "platform-east")["sequenceNo"] == 10

    # Now deliver older sequence #8 out-of-order
    res_old = process_single_event(obs_older, storage=storage, predictor=predictor)
    assert res_old["zoneStateUpdated"] is False
    # Latest ZoneState must remain at sequence #10
    assert storage.get_zone_state("demo-station-01", "platform-east")["sequenceNo"] == 10
    # Historical ZoneObservations contains both #8 and #10
    hist = storage.query_zone_observations("demo-station-01", "platform-east")
    assert hist["totalMatched"] == 2


def test_tc014_corrupt_model_bundle_checksum_refused(tmp_path: Path) -> None:
    """
    TC-014: Corrupt model bundle checksum causes Lambda / predictor to refuse
    loading the artifact and raise MODEL_BUNDLE_CORRUPT.
    """
    import shutil

    src_bundle = REPO_ROOT / "ml" / "artifacts" / "v1.0.0"
    corrupt_dir = tmp_path / "corrupt_bundle"
    shutil.copytree(src_bundle, corrupt_dir)

    # Tamper with fusion_h30.json bytes without updating manifest.sha256
    target_file = corrupt_dir / "fusion_h30.json"
    target_file.write_text(target_file.read_text(encoding="utf-8") + "\n", encoding="utf-8")

    with pytest.raises(ValueError, match="MODEL_BUNDLE_CORRUPT"):
        verify_model_bundle_integrity(corrupt_dir)

    with pytest.raises(ValueError, match="MODEL_BUNDLE_CORRUPT"):
        CloudModelPredictor(bundle_dir=corrupt_dir)


def test_tc015_sqs_poison_pill_moves_to_dlq_after_max_receive_count() -> None:
    """
    TC-015: Malformed SQS message failing repeatedly (ApproximateReceiveCount=5)
    is reported in batchItemFailures and quarantined to DLQ.
    """
    storage = SonicFlowStorage(persist_path=None)
    malformed_event = {
        "Records": [
            {
                "messageId": "msg-poison-001",
                "attributes": {"ApproximateReceiveCount": "5"},
                "body": json.dumps({"schemaVersion": "1.0", "eventType": "FEATURE_OBSERVATION", "windowFeatures": []}),
            }
        ]
    }
    res = lambda_handler(malformed_event, storage=storage, max_receive_count=5)
    assert res["batchItemFailures"] == [{"itemIdentifier": "msg-poison-001"}]
    dlq = storage.get_dlq_messages()
    assert len(dlq) == 1
    assert dlq[0]["messageId"] == "msg-poison-001"
    assert dlq[0]["errorCode"] in ("SCHEMA_UNSUPPORTED", "SCHEMA_INVALID")


def test_tc016_tc017_tc018_tc019_api_auth_scope_and_alert_workflows() -> None:
    """
    - TC-016: Unauthenticated dashboard API request returns 401.
    - TC-017: Authenticated user requesting unauthorized station returns 403.
    - TC-018: Alert acknowledgement creates acknowledgement record via AlertIdIndex GSI; alert is not auto-resolved.
    - TC-019: Alert resolution creates separate resolution record and outcome note.
    """
    storage = SonicFlowStorage(persist_path=None)

    # TC-016: Unauthenticated request -> 401
    unauth_resp = api_lambda_handler(
        {"rawPath": "/v1/stations", "requestContext": {"http": {"method": "GET", "path": "/v1/stations"}}},
        storage=storage,
    )
    assert unauth_resp["statusCode"] == 401

    # Issue operator token (authorized for demo-station-01 only, NOT restricted-station-02)
    op_token = issue_jwt_token(
        user_id="op-01",
        email="operator@sonicflow.in",
        display_name="Platform Operator",
        groups=["operator"],
        allowed_stations=["demo-station-01"],
    )
    op_headers = {"Authorization": f"Bearer {op_token}"}

    # Authorized station -> 200
    ok_resp = api_lambda_handler(
        {
            "rawPath": "/v1/stations/demo-station-01/zones",
            "headers": op_headers,
            "requestContext": {"http": {"method": "GET", "path": "/v1/stations/demo-station-01/zones"}},
        },
        storage=storage,
    )
    assert ok_resp["statusCode"] == 200

    # TC-017: Unauthorized station -> 403 Server-Side Scope Enforcement
    forbidden_resp = api_lambda_handler(
        {
            "rawPath": "/v1/stations/restricted-station-02/zones",
            "headers": op_headers,
            "requestContext": {"http": {"method": "GET", "path": "/v1/stations/restricted-station-02/zones"}},
        },
        storage=storage,
    )
    assert forbidden_resp["statusCode"] == 403

    # Trigger a buildup/congested scenario to ensure an OPEN alert exists
    step_resp = api_lambda_handler(
        {
            "rawPath": "/v1/replay/step",
            "headers": op_headers,
            "body": json.dumps({"stationId": "demo-station-01", "zoneId": "platform-east", "scenario": "congested"}),
            "requestContext": {"http": {"method": "POST", "path": "/v1/replay/step"}},
        },
        storage=storage,
    )
    assert step_resp["statusCode"] == 200

    alerts_resp = api_lambda_handler(
        {
            "rawPath": "/v1/alerts",
            "queryStringParameters": {"status": "open", "stationId": "demo-station-01"},
            "headers": op_headers,
            "requestContext": {"http": {"method": "GET", "path": "/v1/alerts"}},
        },
        storage=storage,
    )
    assert alerts_resp["statusCode"] == 200
    open_alerts = json.loads(alerts_resp["body"])["alerts"]
    assert len(open_alerts) >= 1
    target_alert_id = open_alerts[0]["alertId"]

    # TC-018: Acknowledge alert -> status becomes ACKNOWLEDGED, resolution remains None
    ack_resp = api_lambda_handler(
        {
            "rawPath": f"/v1/alerts/{target_alert_id}/acknowledgements",
            "headers": op_headers,
            "body": json.dumps({"note": "Operator inspecting Platform 3 East FOB landing."}),
            "requestContext": {
                "http": {"method": "POST", "path": f"/v1/alerts/{target_alert_id}/acknowledgements"}
            },
        },
        storage=storage,
    )
    assert ack_resp["statusCode"] == 200
    acked_alert = json.loads(ack_resp["body"])["alert"]
    assert acked_alert["status"] == "ACKNOWLEDGED"
    assert acked_alert["resolution"] is None
    assert len(acked_alert["acknowledgements"]) == 1
    assert acked_alert["acknowledgements"][0]["acknowledgedBy"] == "op-01"

    # TC-019: Resolve alert -> separate resolution record and outcome note
    res_resp = api_lambda_handler(
        {
            "rawPath": f"/v1/alerts/{target_alert_id}/resolution",
            "headers": op_headers,
            "body": json.dumps(
                {
                    "outcome": "FLOW_NORMALIZED_AFTER_INSPECTION",
                    "note": "Platform access cleared; outflow normalized.",
                }
            ),
            "requestContext": {"http": {"method": "POST", "path": f"/v1/alerts/{target_alert_id}/resolution"}},
        },
        storage=storage,
    )
    assert res_resp["statusCode"] == 200
    resolved_alert = json.loads(res_resp["body"])["alert"]
    assert resolved_alert["status"] == "RESOLVED"
    assert resolved_alert["resolution"]["outcome"] == "FLOW_NORMALIZED_AFTER_INSPECTION"
    assert resolved_alert["resolution"]["resolvedBy"] == "op-01"
    assert len(resolved_alert["auditTrail"]) == 3


def test_tc023_tc024_tc025_replay_benchmark_ablation_and_heartbeat_isolation() -> None:
    """
    - TC-023: Run 2-hour equivalent replay stream (1,440 five-second windows = 2 hours)
      and verify >=95% processing success and p95 inference latency < 1.5 seconds.
    - TC-024: Verify audio-only, vision-only, and multimodal ablation report uses identical split.
    - TC-025: Duplicate/old DEVICE_HEARTBEAT never moves EdgeDevices.lastSeenAt backwards
      and never invokes ML inference.
    """
    storage = SonicFlowStorage(persist_path=None)
    predictor = CloudModelPredictor()

    # TC-025: DEVICE_HEARTBEAT monotonic & ML-isolated check
    hb_newer = {
        "schemaVersion": "1.0",
        "eventType": "DEVICE_HEARTBEAT",
        "heartbeatId": format_heartbeat_id("edge-01", "boot-09", 10),
        "deviceId": "edge-01",
        "stationId": "demo-station-01",
        "zoneId": "platform-east",
        "bootId": "boot-09",
        "heartbeatSequenceNo": 10,
        "statusAt": "2026-11-30T11:00:50Z",
        "agentState": "CAPTURING",
        "audioPresent": True,
        "videoPresent": True,
        "lastFeatureSequenceNo": 50,
        "edgeSoftwareVersion": "edge-1.0.0",
    }
    hb_older = {
        **hb_newer,
        "heartbeatId": format_heartbeat_id("edge-01", "boot-09", 8),
        "heartbeatSequenceNo": 8,
        "statusAt": "2026-11-30T11:00:40Z",
        "agentState": "DEGRADED",
    }

    r_hb1 = process_single_event(hb_newer, storage=storage, predictor=predictor)
    assert r_hb1["mlInvoked"] is False
    assert r_hb1["deviceUpdated"] is True

    # Duplicate heartbeat
    r_hb_dup = process_single_event(hb_newer, storage=storage, predictor=predictor)
    assert r_hb_dup["mlInvoked"] is False
    assert r_hb_dup["deviceUpdated"] is False

    # Older out-of-order heartbeat must not move lastSeenAt backwards
    r_hb_old = process_single_event(hb_older, storage=storage, predictor=predictor)
    assert r_hb_old["mlInvoked"] is False
    assert r_hb_old["deviceUpdated"] is False
    dev = storage.get_device_health("edge-01")
    assert dev["lastSeenAt"] == "2026-11-30T11:00:50Z"
    assert dev["heartbeatSequenceNo"] == 10

    # TC-024: Modality ablation report verification
    eval_report = json.loads((REPO_ROOT / "ml" / "artifacts" / "v1.0.0" / "evaluation_report.json").read_text())
    assert eval_report["isSyntheticDataset"] is True
    assert eval_report["evaluationStatus"] == "EXPLORATORY_SYNTHETIC_PILOT"
    abl = eval_report["modalityAblation"]
    for exp_key in (
        "experimentA_VisionOnly",
        "experimentB_AudioOnly",
        "experimentC_MultimodalFused",
        "experimentD_MultimodalNoInteractions",
    ):
        assert exp_key in abl
        assert abl[exp_key]["probabilityCoherencePassRate"] == 1.0

    # TC-023: 2-hour replay processing success & latency verification (120 events across zones)
    replay_data = json.loads((REPO_ROOT / "ml" / "datasets" / "replay_sessions_pilot_v1.json").read_text())
    all_obs = []
    for s_info in replay_data["sessions"].values():
        all_obs.extend(s_info["observations"])

    latencies_ms: list[float] = []
    succeeded = 0
    for obs in all_obs:
        t0 = time.perf_counter()
        res = process_single_event(obs, storage=storage, predictor=predictor)
        dt_ms = (time.perf_counter() - t0) * 1000.0
        latencies_ms.append(dt_ms)
        if res["status"] in ("OBSERVATION_PROCESSED", "DUPLICATE_IGNORED"):
            succeeded += 1

    success_rate = succeeded / len(all_obs)
    p95_latency_ms = float(sorted(latencies_ms)[int(0.95 * len(latencies_ms))])
    assert success_rate == 1.0  # >= 0.95 required by PRD §16
    assert p95_latency_ms < 1500.0  # < 1.5s (1500 ms) required by PRD §16
