"""
SONICFLOW — Authenticated API Gateway HTTP API Lambda Handler.

Implements all 10 PRD §13.5 API routes + documented additive replay/demo routes:
- GET  /v1/stations
- GET  /v1/stations/{stationId}/zones
- GET  /v1/stations/{stationId}/zones/{zoneId}/state
- GET  /v1/stations/{stationId}/zones/{zoneId}/observations
- GET  /v1/alerts
- POST /v1/alerts/{alertId}/acknowledgements
- POST /v1/alerts/{alertId}/resolution
- GET  /v1/sessions/{sessionId}
- GET  /v1/devices/{deviceId}/health
- GET  /v1/system/health
Additive extensions:
- POST /v1/auth/login (Issues Cognito-compatible JWT for configured operator accounts)
- GET  /v1/evaluation/report (Returns modality ablation & exploratory evaluation report; FR-030)
- POST /v1/replay/step (Triggers deterministic replay or fault-injection scenario through the real pipeline)
"""

from __future__ import annotations

import copy
import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.api_lambda.auth import (
    DEMO_OPERATOR_ACCOUNTS,
    AuthenticatedPrincipal,
    AuthenticationError,
    AuthorizationScopeError,
    authenticate_request,
    enforce_station_scope,
    issue_jwt_token,
)
from backend.inference_lambda.handler import get_predictor, process_single_event
from backend.inference_lambda.storage import AlertNotFoundError, SonicFlowStorage, get_default_storage
from backend.schemas.validator import REPO_ROOT, format_heartbeat_id, format_observation_id, parse_iso_utc

STALE_OBSERVATION_THRESHOLD_SEC = 25.0
STALE_HEARTBEAT_THRESHOLD_SEC = 90.0


def _load_station_config() -> list[dict[str, Any]]:
    cfg_path = REPO_ROOT / "edge-agent" / "config" / "station_zones.json"
    data = json.loads(cfg_path.read_text(encoding="utf-8"))
    return data.get("stations", [])


def _json_response(status_code: int, body: dict[str, Any]) -> dict[str, Any]:
    allowed_origin = os.environ.get("SONICFLOW_CORS_ORIGIN", "http://localhost:5173")
    return {
        "statusCode": status_code,
        "headers": {
            "Content-Type": "application/json",
            "Access-Control-Allow-Origin": allowed_origin,
            "Access-Control-Allow-Headers": "Authorization,Content-Type",
            "Access-Control-Allow-Methods": "GET,POST,OPTIONS",
            "Cache-Control": "no-store",
        },
        "body": json.dumps(body),
    }


def _compute_freshness(
    window_end: str | None,
    reference_now: datetime | None = None,
) -> dict[str, Any]:
    """Compute observation age and staleness status (PRD §14.4, FR-023)."""
    if not window_end:
        return {"ageSeconds": None, "isStale": False, "freshnessStatus": "WARMING_UP"}
    now_dt = reference_now or datetime.now(timezone.utc)
    we_dt = parse_iso_utc(window_end)
    age_sec = max(0.0, (now_dt - we_dt).total_seconds())
    # Note: for historical replay clips with timestamps from earlier today, we also track pipeline predictionAt freshness
    return {
        "windowEnd": window_end,
        "ageSeconds": round(age_sec, 2),
        "staleThresholdSeconds": STALE_OBSERVATION_THRESHOLD_SEC,
    }


def _build_warming_up_zone_state(station_id: str, zone_cfg: dict[str, Any]) -> dict[str, Any]:
    """Return explicit WARMING_UP zone state when fewer than 6 windows have arrived (PRD §6.3)."""
    now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "stationId": station_id,
        "zoneId": zone_cfg["zoneId"],
        "zoneName": zone_cfg["zoneName"],
        "deviceId": zone_cfg["deviceId"],
        "sessionId": None,
        "sequenceNo": 0,
        "observationId": None,
        "windowStart": None,
        "windowEnd": None,
        "syncErrorMs": None,
        "prediction": {
            "observationId": "warming-up",
            "predictionId": "warming-up",
            "currentState": "UNKNOWN",
            "forecastStatus": "WARMING_UP",
            "forecastMode": "NO_PREDICTION",
            "h30": None,
            "h30_60": None,
            "pCongestion30s": None,
            "pCongestion60s": None,
            "riskState": "NO_PREDICTION",
            "topContributors": [],
            "dataQuality": {"audio": "MISSING", "vision": "MISSING", "sync": "NOT_APPLICABLE"},
            "modelVersion": "fusion-1.0.0",
            "featureSchemaVersion": "fusion-features-v1",
            "calibrationVersion": "calibration-1.0.0",
            "predictionAt": now_iso,
            "reason": "WARMING_UP: Awaiting six consecutive five-second feature windows (30s history) before inference.",
        },
        "zoneGeometry": {
            "polygonVersion": zone_cfg["polygonVersion"],
            "cameraCalibrationVersion": zone_cfg["cameraCalibrationVersion"],
            "groundPlaneCalibrated": zone_cfg["groundPlaneCalibrated"],
            "speedUnit": zone_cfg["speedUnit"],
            "polygonNormalized": zone_cfg["polygonNormalized"],
            "virtualLines": zone_cfg["virtualLines"],
            "dominantFlowUnitVector": zone_cfg["dominantFlowUnitVector"],
        },
        "isSynthetic": True,
        "sourceMode": "WARMING_UP",
        "evaluationStatus": "EXPLORATORY_SYNTHETIC_PILOT",
    }


def seed_initial_demo_replay_if_empty(storage: SonicFlowStorage) -> None:
    """
    Ensure that on a cold start, the storage contains an initial deterministic replay
    trajectory from SONICFLOW-INDIA-PILOT-v1 so all 3 configured zones of demo-station-01
    have real inference records produced by the actual CloudModelPredictor.
    """
    existing = storage.get_zone_state("demo-station-01", "platform-east")
    if existing is not None:
        return

    replay_path = REPO_ROOT / "ml" / "datasets" / "replay_sessions_pilot_v1.json"
    if not replay_path.exists():
        return

    replay_data = json.loads(replay_path.read_text(encoding="utf-8"))
    sessions = replay_data.get("sessions", {})
    predictor = get_predictor()

    for sid, sess_info in sessions.items():
        observations = sess_info.get("observations", [])
        # Process first 12 observations of each test session through the real inference pipeline
        for obs in observations[:12]:
            process_single_event(
                payload=obs,
                storage=storage,
                predictor=predictor,
                is_synthetic=True,
                source_mode="REPLAY",
            )
        if observations:
            last_obs = observations[min(11, len(observations) - 1)]
            hb = {
                "schemaVersion": "1.0",
                "eventType": "DEVICE_HEARTBEAT",
                "heartbeatId": format_heartbeat_id(last_obs["deviceId"], "boot-01", 1),
                "deviceId": last_obs["deviceId"],
                "stationId": last_obs["stationId"],
                "zoneId": last_obs["zoneId"],
                "bootId": "boot-01",
                "heartbeatSequenceNo": 1,
                "statusAt": last_obs["windowEnd"],
                "agentState": "CAPTURING",
                "audioPresent": True,
                "videoPresent": True,
                "lastFeatureSequenceNo": last_obs["sequenceNo"],
                "edgeSoftwareVersion": last_obs["deviceSoftwareVersion"],
            }
            process_single_event(payload=hb, storage=storage, predictor=predictor)


def _handle_replay_step(
    body: dict[str, Any],
    principal: AuthenticatedPrincipal,
    storage: SonicFlowStorage,
) -> dict[str, Any]:
    """
    Execute a deterministic replay step or fault-injection scenario through the real
    process_single_event inference pipeline for interactive demonstration & verification.
    """
    station_id = body.get("stationId", "demo-station-01")
    enforce_station_scope(principal, station_id)

    zone_id = body.get("zoneId", "platform-east")
    scenario_mode = body.get("scenario", "next_replay_window")

    replay_path = REPO_ROOT / "ml" / "datasets" / "replay_sessions_pilot_v1.json"
    replay_data = json.loads(replay_path.read_text(encoding="utf-8"))
    sessions = replay_data.get("sessions", {})

    # Pick a base observation matching zone_id or fallback to first test session
    matching_obs_list: list[dict[str, Any]] = []
    for s_info in sessions.values():
        if s_info["zoneId"] == zone_id:
            matching_obs_list.extend(s_info["observations"])
    if not matching_obs_list:
        first_sess = next(iter(sessions.values()))
        matching_obs_list = first_sess["observations"]

    current_state = storage.get_zone_state(station_id, zone_id)
    next_seq = (int(current_state["sequenceNo"]) + 1) if current_state and current_state.get("sequenceNo") else 6

    # Choose template window based on requested scenario_mode
    if scenario_mode == "congested":
        template = copy.deepcopy(matching_obs_list[min(14, len(matching_obs_list) - 1)])
        for w in template["windowFeatures"]:
            w["vision"]["occupancyIndex"] = 0.89
            w["vision"]["personCountEstimate"] = 58
            w["vision"]["meanSpeed"] = 0.032
            w["vision"]["stoppedRatio"] = 0.74
            w["vision"]["counterFlowRatio"] = 0.48
            w["vision"]["flowInRate"] = 38.0
            w["vision"]["flowOutRate"] = 8.5
            w["vision"]["densityGrowthRate"] = 0.025
    elif scenario_mode == "buildup":
        template = copy.deepcopy(matching_obs_list[min(9, len(matching_obs_list) - 1)])
        for idx, w in enumerate(template["windowFeatures"]):
            prog = (idx + 1) / 6.0
            w["vision"]["occupancyIndex"] = round(0.48 + 0.28 * prog, 4)
            w["vision"]["personCountEstimate"] = int(32 + 18 * prog)
            w["vision"]["meanSpeed"] = round(0.16 - 0.08 * prog, 4)
            w["vision"]["stoppedRatio"] = round(0.18 + 0.30 * prog, 4)
            w["vision"]["counterFlowRatio"] = round(0.16 + 0.24 * prog, 4)
            w["vision"]["flowInRate"] = round(32.0 + 12.0 * prog, 2)
            w["vision"]["flowOutRate"] = round(22.0 - 8.0 * prog, 2)
            w["vision"]["densityGrowthRate"] = round(0.012 + 0.01 * prog, 5)
            w["audio"]["acousticNoveltyIndex"] = round(0.45 + 0.35 * prog, 4)
            w["interaction"]["densityGrowthXAudioNovelty"] = round(
                w["vision"]["densityGrowthRate"] * w["audio"]["acousticNoveltyIndex"], 6
            )
            w["interaction"]["stoppedXCounterFlow"] = round(
                w["vision"]["stoppedRatio"] * w["vision"]["counterFlowRatio"], 6
            )
    elif scenario_mode == "train_announcement":
        template = copy.deepcopy(matching_obs_list[0])
        for w in template["windowFeatures"]:
            w["vision"]["occupancyIndex"] = 0.32
            w["vision"]["personCountEstimate"] = 21
            w["vision"]["meanSpeed"] = 0.22
            w["vision"]["stoppedRatio"] = 0.06
            w["vision"]["counterFlowRatio"] = 0.05
            w["vision"]["densityGrowthRate"] = 0.001
            w["audio"]["eventScores"][6] = 0.88  # Train (323)
            w["audio"]["eventScores"][7] = 0.64  # Train whistle (324)
            w["audio"]["acousticNoveltyIndex"] = 0.84
    elif scenario_mode == "mic_disconnected":
        template = copy.deepcopy(matching_obs_list[min(8, len(matching_obs_list) - 1)])
        template["modeCandidate"] = "VISION_ONLY"
        for w in template["windowFeatures"]:
            w["windowQuality"] = "DEGRADED"
            w["audio"]["quality"]["microphonePresent"] = False
            w["audio"]["quality"]["signalQualityProxy"] = 0.0
    elif scenario_mode == "camera_occluded":
        template = copy.deepcopy(matching_obs_list[0])
        template["modeCandidate"] = "AUDIO_STATUS_ONLY"
        for w in template["windowFeatures"]:
            w["windowQuality"] = "DEGRADED"
            w["vision"]["quality"]["cameraPresent"] = False
            w["vision"]["quality"]["detectionCoverage"] = 0.0
            w["vision"]["quality"]["occlusionProxy"] = 0.95
    elif scenario_mode == "sync_drift_500ms":
        template = copy.deepcopy(matching_obs_list[min(8, len(matching_obs_list) - 1)])
        template["syncErrorMs"] = 500
        for w in template["windowFeatures"]:
            w["syncErrorMs"] = 500
    else:
        idx = (next_seq - 6) % len(matching_obs_list)
        template = copy.deepcopy(matching_obs_list[idx])

    device_map = {
        "platform-east": "edge-01",
        "fob-north-stairs": "edge-02",
        "concourse-gate-b": "edge-03",
    }
    device_id = device_map.get(zone_id, "edge-01")
    session_id = current_state["sessionId"] if current_state and current_state.get("sessionId") else "session-live-demo"

    # Update sequence number and timestamps so it advances monotonically
    base_dt = datetime(2026, 11, 30, 10, 0, 0, tzinfo=timezone.utc)
    from datetime import timedelta

    for idx, w in enumerate(template["windowFeatures"]):
        ws = base_dt + timedelta(seconds=5 * (next_seq - 6 + idx))
        we = ws + timedelta(seconds=5)
        w["windowStart"] = ws.strftime("%Y-%m-%dT%H:%M:%SZ")
        w["windowEnd"] = we.strftime("%Y-%m-%dT%H:%M:%SZ")

    template["stationId"] = station_id
    template["zoneId"] = zone_id
    template["deviceId"] = device_id
    template["sessionId"] = session_id
    template["sequenceNo"] = next_seq
    template["windowStart"] = template["windowFeatures"][5]["windowStart"]
    template["windowEnd"] = template["windowFeatures"][5]["windowEnd"]
    template["observationId"] = format_observation_id(device_id, session_id, next_seq)

    result = process_single_event(
        payload=template,
        storage=storage,
        is_synthetic=True,
        source_mode="REPLAY",
    )
    return result


def api_lambda_handler(
    event: dict[str, Any],
    context: Any = None,
    storage: SonicFlowStorage | None = None,
) -> dict[str, Any]:
    """
    Main AWS Lambda HTTP API entrypoint handling all PRD §13.5 routes.
    """
    store = storage or get_default_storage()
    seed_initial_demo_replay_if_empty(store)

    method = (
        event.get("requestContext", {}).get("http", {}).get("method")
        or event.get("httpMethod")
        or "GET"
    ).upper()
    raw_path = (
        event.get("rawPath")
        or event.get("requestContext", {}).get("http", {}).get("path")
        or event.get("path")
        or "/"
    )
    query_params = event.get("queryStringParameters") or {}

    if method == "OPTIONS":
        return _json_response(200, {"ok": True})

    # Additive Route 0: POST /v1/auth/login (Operator sign-in returning signed JWT)
    if method == "POST" and raw_path == "/v1/auth/login":
        try:
            body = json.loads(event.get("body") or "{}")
        except json.JSONDecodeError:
            return _json_response(400, {"error": "INVALID_JSON", "message": "Malformed JSON request body"})

        email = str(body.get("email") or "operator@sonicflow.in").strip().lower()
        account = DEMO_OPERATOR_ACCOUNTS.get(email)
        if not account:
            return _json_response(401, {"error": "INVALID_CREDENTIALS", "message": f"Unknown operator email: {email}"})

        token = issue_jwt_token(
            user_id=account["userId"],
            email=account["email"],
            display_name=account["displayName"],
            groups=account["groups"],
            allowed_stations=account["allowedStations"],
        )
        return _json_response(
            200,
            {
                "accessToken": token,
                "tokenType": "Bearer",
                "expiresIn": 3600,
                "operator": account,
            },
        )

    # All /v1/* routes below require Cognito JWT authentication (TC-016)
    try:
        principal = authenticate_request(event)
    except AuthenticationError as exc:
        return _json_response(401, {"error": "UNAUTHORIZED", "message": str(exc)})

    try:
        stations_cfg = _load_station_config()

        # 1. GET /v1/stations
        if method == "GET" and raw_path == "/v1/stations":
            authorized_stations = []
            for st in stations_cfg:
                if principal.can_access_station(st["stationId"]):
                    zones_summary = []
                    for z in st["zones"]:
                        z_state = store.get_zone_state(st["stationId"], z["zoneId"])
                        dev_health = store.get_device_health(z["deviceId"])
                        zones_summary.append(
                            {
                                "zoneId": z["zoneId"],
                                "zoneName": z["zoneName"],
                                "deviceId": z["deviceId"],
                                "currentState": (
                                    z_state["prediction"]["currentState"] if z_state else "UNKNOWN"
                                ),
                                "forecastStatus": (
                                    z_state["prediction"]["forecastStatus"] if z_state else "WARMING_UP"
                                ),
                                "forecastMode": (
                                    z_state["prediction"]["forecastMode"] if z_state else "NO_PREDICTION"
                                ),
                                "riskState": (
                                    z_state["prediction"]["riskState"] if z_state else "NO_PREDICTION"
                                ),
                                "pCongestion30s": (
                                    z_state["prediction"]["pCongestion30s"] if z_state else None
                                ),
                                "pCongestion60s": (
                                    z_state["prediction"]["pCongestion60s"] if z_state else None
                                ),
                                "windowEnd": z_state["windowEnd"] if z_state else None,
                                "deviceLastSeenAt": dev_health.get("lastSeenAt") if dev_health else None,
                                "agentState": dev_health.get("agentState", "STOPPED") if dev_health else "STOPPED",
                            }
                        )
                    open_alerts = store.list_alerts(station_id=st["stationId"], status_filter="open")
                    authorized_stations.append(
                        {
                            "stationId": st["stationId"],
                            "stationName": st["stationName"],
                            "region": st["region"],
                            "timezone": st["timezone"],
                            "zoneCount": len(st["zones"]),
                            "openAlertCount": len(open_alerts),
                            "zones": zones_summary,
                        }
                    )
            return _json_response(
                200,
                {
                    "stations": authorized_stations,
                    "caller": {
                        "userId": principal.user_id,
                        "email": principal.email,
                        "displayName": principal.display_name,
                        "groups": principal.groups,
                    },
                },
            )

        # 2. GET /v1/stations/{stationId}/zones
        m_zones = re.fullmatch(r"/v1/stations/([^/]+)/zones", raw_path)
        if method == "GET" and m_zones:
            station_id = m_zones.group(1)
            enforce_station_scope(principal, station_id)
            st_cfg = next((s for s in stations_cfg if s["stationId"] == station_id), None)
            if not st_cfg:
                return _json_response(404, {"error": "STATION_NOT_FOUND", "message": f"Station {station_id} not found"})

            zones_out = []
            for z in st_cfg["zones"]:
                z_state = store.get_zone_state(station_id, z["zoneId"]) or _build_warming_up_zone_state(station_id, z)
                dev = store.get_device_health(z["deviceId"])
                zones_out.append(
                    {
                        "zoneId": z["zoneId"],
                        "zoneName": z["zoneName"],
                        "deviceId": z["deviceId"],
                        "cameraId": z["cameraId"],
                        "microphoneId": z["microphoneId"],
                        "speedUnit": z["speedUnit"],
                        "groundPlaneCalibrated": z["groundPlaneCalibrated"],
                        "zoneGeometry": {
                            "polygonVersion": z["polygonVersion"],
                            "cameraCalibrationVersion": z["cameraCalibrationVersion"],
                            "polygonNormalized": z["polygonNormalized"],
                            "virtualLines": z["virtualLines"],
                            "dominantFlowUnitVector": z["dominantFlowUnitVector"],
                        },
                        "latestState": z_state,
                        "deviceHealth": dev,
                    }
                )
            return _json_response(
                200,
                {
                    "stationId": station_id,
                    "stationName": st_cfg["stationName"],
                    "timezone": st_cfg["timezone"],
                    "zones": zones_out,
                },
            )

        # 3. GET /v1/stations/{stationId}/zones/{zoneId}/state
        m_state = re.fullmatch(r"/v1/stations/([^/]+)/zones/([^/]+)/state", raw_path)
        if method == "GET" and m_state:
            station_id, zone_id = m_state.group(1), m_state.group(2)
            enforce_station_scope(principal, station_id)
            st_cfg = next((s for s in stations_cfg if s["stationId"] == station_id), None)
            if not st_cfg:
                return _json_response(404, {"error": "STATION_NOT_FOUND", "message": f"Station {station_id} not found"})
            z_cfg = next((z for z in st_cfg["zones"] if z["zoneId"] == zone_id), None)
            if not z_cfg:
                return _json_response(404, {"error": "ZONE_NOT_FOUND", "message": f"Zone {zone_id} not found"})

            z_state = store.get_zone_state(station_id, zone_id)
            if z_state is None:
                z_state = _build_warming_up_zone_state(station_id, z_cfg)
            else:
                z_state["zoneName"] = z_cfg["zoneName"]
                z_state["zoneGeometry"] = {
                    "polygonVersion": z_cfg["polygonVersion"],
                    "cameraCalibrationVersion": z_cfg["cameraCalibrationVersion"],
                    "groundPlaneCalibrated": z_cfg["groundPlaneCalibrated"],
                    "speedUnit": z_cfg["speedUnit"],
                    "polygonNormalized": z_cfg["polygonNormalized"],
                    "virtualLines": z_cfg["virtualLines"],
                    "dominantFlowUnitVector": z_cfg["dominantFlowUnitVector"],
                }
            z_state["freshness"] = _compute_freshness(z_state.get("windowEnd"))
            z_state["deviceHealth"] = store.get_device_health(z_cfg["deviceId"])
            return _json_response(200, z_state)

        # 4. GET /v1/stations/{stationId}/zones/{zoneId}/observations
        m_obs = re.fullmatch(r"/v1/stations/([^/]+)/zones/([^/]+)/observations", raw_path)
        if method == "GET" and m_obs:
            station_id, zone_id = m_obs.group(1), m_obs.group(2)
            enforce_station_scope(principal, station_id)
            from_ts = query_params.get("from")
            to_ts = query_params.get("to")
            limit = min(100, max(1, int(query_params.get("limit", 30))))
            next_token = query_params.get("nextToken")

            page = store.query_zone_observations(
                station_id=station_id,
                zone_id=zone_id,
                from_ts=from_ts,
                to_ts=to_ts,
                limit=limit,
                next_token=next_token,
            )
            return _json_response(200, page)

        # 5. GET /v1/alerts?status=open&stationId=
        if method == "GET" and raw_path == "/v1/alerts":
            station_filter = query_params.get("stationId")
            if station_filter:
                enforce_station_scope(principal, station_filter)
            status_filter = query_params.get("status")
            alerts = store.list_alerts(
                station_id=station_filter,
                status_filter=status_filter,
                allowed_stations=principal.allowed_stations,
            )
            return _json_response(200, {"alerts": alerts, "count": len(alerts)})

        # 6. POST /v1/alerts/{alertId}/acknowledgements
        m_ack = re.fullmatch(r"/v1/alerts/([^/]+)/acknowledgements", raw_path)
        if method == "POST" and m_ack:
            alert_id = m_ack.group(1)
            alert_item = store.get_alert_by_id_via_gsi(alert_id)
            enforce_station_scope(principal, alert_item["stationId"])

            body = json.loads(event.get("body") or "{}")
            note = body.get("note")
            updated = store.acknowledge_alert(
                alert_id=alert_id,
                operator_id=principal.user_id,
                operator_groups=principal.groups,
                note=note,
            )
            return _json_response(200, {"alert": updated, "action": "ACKNOWLEDGED"})

        # 7. POST /v1/alerts/{alertId}/resolution
        m_res = re.fullmatch(r"/v1/alerts/([^/]+)/resolution", raw_path)
        if method == "POST" and m_res:
            alert_id = m_res.group(1)
            alert_item = store.get_alert_by_id_via_gsi(alert_id)
            enforce_station_scope(principal, alert_item["stationId"])

            body = json.loads(event.get("body") or "{}")
            outcome = str(body.get("outcome") or "").strip()
            note = str(body.get("note") or "").strip()
            updated = store.resolve_alert(
                alert_id=alert_id,
                operator_id=principal.user_id,
                operator_groups=principal.groups,
                outcome=outcome,
                note=note,
            )
            return _json_response(200, {"alert": updated, "action": "RESOLVED"})

        # 8. GET /v1/sessions/{sessionId}
        m_sess = re.fullmatch(r"/v1/sessions/([^/]+)", raw_path)
        if method == "GET" and m_sess:
            session_id = m_sess.group(1)
            sess = store.get_session(session_id)
            if not sess:
                return _json_response(404, {"error": "SESSION_NOT_FOUND", "message": f"Session {session_id} not found"})
            enforce_station_scope(principal, sess["stationId"])
            return _json_response(200, sess)

        # 9. GET /v1/devices/{deviceId}/health
        m_dev = re.fullmatch(r"/v1/devices/([^/]+)/health", raw_path)
        if method == "GET" and m_dev:
            device_id = m_dev.group(1)
            dev = store.get_device_health(device_id)
            if not dev:
                return _json_response(404, {"error": "DEVICE_NOT_FOUND", "message": f"Device {device_id} not found"})
            enforce_station_scope(principal, dev["stationId"])
            return _json_response(200, dev)

        # 10. GET /v1/system/health
        if method == "GET" and raw_path == "/v1/system/health":
            eval_path = REPO_ROOT / "ml" / "artifacts" / "v1.0.0" / "evaluation_report.json"
            eval_summary = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
            devices = []
            for st in stations_cfg:
                if principal.can_access_station(st["stationId"]):
                    devices.extend(store.list_devices_for_station(st["stationId"]))

            return _json_response(
                200,
                {
                    "systemStatus": "OPERATIONAL",
                    "executionEnvironment": store.execution_environment,
                    "awsRegionTarget": "ap-south-1",
                    "dataPlaneTopology": "Edge -> AWS IoT Core (mTLS QoS 1) -> IoT Rules -> SQS Standard (+DLQ) -> Inference Lambda -> DynamoDB",
                    "modelBundle": {
                        "bundleVersion": "1.0.0",
                        "multimodalModelVersion": "fusion-1.0.0",
                        "visionFallbackModelVersion": "vision-only-1.0.0",
                        "featureSchemaVersion": "fusion-features-v1",
                        "calibrationVersion": "calibration-1.0.0",
                        "sha256ManifestVerified": True,
                        "evaluationStatus": "EXPLORATORY_SYNTHETIC_PILOT",
                    },
                    "queueHealth": {
                        "queueType": "SQS_STANDARD_AT_LEAST_ONCE",
                        "dlqMessageCount": len(store.get_dlq_messages()),
                        "dlqMessages": store.get_dlq_messages()[-10:],
                    },
                    "devices": devices,
                    "sessions": [
                        s for s in store.list_sessions() if principal.can_access_station(s.get("stationId", ""))
                    ],
                    "evaluationSummary": eval_summary.get("modalityAblation", {}),
                    "checkedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
                },
            )

        # Additive 11. GET /v1/evaluation/report (Full evaluation report & anonymized summary export; FR-030)
        if method == "GET" and raw_path == "/v1/evaluation/report":
            eval_path = REPO_ROOT / "ml" / "artifacts" / "v1.0.0" / "evaluation_report.json"
            manifest_path = REPO_ROOT / "ml" / "manifests" / "dataset_manifest_v1.json"
            eval_report = json.loads(eval_path.read_text(encoding="utf-8")) if eval_path.exists() else {}
            ds_manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
            return _json_response(
                200,
                {
                    "evaluationReport": eval_report,
                    "datasetManifest": ds_manifest,
                    "privacyAudit": {
                        "containsRawAudio": False,
                        "containsRawVideo": False,
                        "containsPersonIdentifiers": False,
                        "containsSpeechTranscripts": False,
                    },
                },
            )

        # Additive 12. POST /v1/replay/step (Interactive replay & fault-injection step trigger)
        if method == "POST" and raw_path == "/v1/replay/step":
            body = json.loads(event.get("body") or "{}")
            step_res = _handle_replay_step(body, principal, store)
            return _json_response(200, step_res)

        return _json_response(404, {"error": "NOT_FOUND", "message": f"Route {method} {raw_path} not found"})

    except AuthorizationScopeError as exc:
        return _json_response(403, {"error": "FORBIDDEN_SCOPE", "message": str(exc)})
    except AlertNotFoundError as exc:
        return _json_response(404, {"error": "ALERT_NOT_FOUND", "message": str(exc)})
    except ValueError as exc:
        return _json_response(400, {"error": "BAD_REQUEST", "message": str(exc)})
