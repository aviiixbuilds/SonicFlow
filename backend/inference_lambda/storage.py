"""
SONICFLOW — DynamoDB & Local-Compatible Storage Engine.

Implements the 5 logical tables and key access patterns from PRD §13.6:
1. ZoneObservations: PK = ZONE#{stationId}#{zoneId}, SK = OBS#{windowEnd}#{sequenceNo:06d}
   - Conditional put on observationId idempotency (no duplicate observations/alerts).
   - Includes ttlEpochSeconds (asynchronous prototype TTL; not immediate deletion).
2. ZoneState: PK = ZONE#{stationId}#{zoneId}
   - Conditional monotonic update: only updates if incoming sequenceNo (within same session)
     or windowEnd (across sessions) is newer than stored state.
3. ZoneAlerts: PK = ZONE#{stationId}#{zoneId}, SK = ALERT#{createdAt}#{alertId}
   - GSI AlertIdIndex: PK = alertId (O(1) lookup for POST /v1/alerts/{alertId}/acknowledgements
     and /resolution without table scans).
   - Separate audited acknowledgement and resolution actions.
4. EdgeDevices: PK = DEVICE#{deviceId}
   - Conditional monotonic update on (statusAt, heartbeatSequenceNo).
5. Sessions: PK = SESSION#{sessionId}
"""

from __future__ import annotations

import copy
from decimal import Decimal
import json
import logging
import os
import threading
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from backend.schemas.validator import REPO_ROOT, parse_iso_utc

logger = logging.getLogger("sonicflow.storage")


def _to_ddb_decimals(obj: Any) -> Any:
    """Recursively convert Python floats to Decimal for boto3 DynamoDB serialization."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return obj
    if isinstance(obj, float):
        return Decimal(str(round(obj, 6)))
    if isinstance(obj, int):
        return obj
    if isinstance(obj, list):
        return [_to_ddb_decimals(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _to_ddb_decimals(v) for k, v in obj.items()}
    return obj


def _from_ddb_decimals(obj: Any) -> Any:
    """Recursively convert boto3 DynamoDB Decimal objects back to int/float."""
    if isinstance(obj, Decimal):
        if obj == int(obj):
            return int(obj)
        return float(obj)
    if isinstance(obj, list):
        return [_from_ddb_decimals(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _from_ddb_decimals(v) for k, v in obj.items()}
    return obj


class DuplicateEventError(Exception):
    """Raised when an observationId or heartbeatId has already been processed."""


class StaleStateUpdateIgnored(Exception):
    """Raised internally when an out-of-order event is older than current ZoneState or EdgeDevices."""


class AlertNotFoundError(KeyError):
    """Raised when an alertId is not found in AlertIdIndex."""


def _is_newer_observation(
    incoming_session: str,
    incoming_seq: int,
    incoming_window_end: str,
    stored_session: str | None,
    stored_seq: int | None,
    stored_window_end: str | None,
) -> bool:
    """
    Determine whether an incoming observation is strictly newer than stored ZoneState (PRD §12.6):
    - Within the same sessionId: incoming sequenceNo must be > stored sequenceNo.
    - Across different sessionIds: incoming windowEnd timestamp must be > stored windowEnd
      (or equal timestamp with higher sequenceNo).
    """
    if stored_session is None or stored_seq is None or stored_window_end is None:
        return True
    if incoming_session == stored_session:
        return int(incoming_seq) > int(stored_seq)
    inc_dt = parse_iso_utc(incoming_window_end)
    sto_dt = parse_iso_utc(stored_window_end)
    if inc_dt > sto_dt:
        return True
    if inc_dt == sto_dt:
        return int(incoming_seq) > int(stored_seq)
    return False


def _is_newer_heartbeat(
    incoming_boot: str,
    incoming_seq: int,
    incoming_status_at: str,
    stored_boot: str | None,
    stored_seq: int | None,
    stored_status_at: str | None,
) -> bool:
    """Determine whether an incoming DEVICE_HEARTBEAT is newer than stored EdgeDevices state."""
    if stored_boot is None or stored_seq is None or stored_status_at is None:
        return True
    if incoming_boot == stored_boot:
        return int(incoming_seq) > int(stored_seq)
    inc_dt = parse_iso_utc(incoming_status_at)
    sto_dt = parse_iso_utc(stored_status_at)
    if inc_dt > sto_dt:
        return True
    if inc_dt == sto_dt:
        return int(incoming_seq) > int(stored_seq)
    return False


class SonicFlowStorage:
    """
    Thread-safe storage engine implementing SONICFLOW's 5 DynamoDB tables,
    idempotency conditions, monotonic projections, and AlertIdIndex GSI.
    Supports both in-memory/file-backed local verification and AWS DynamoDB via boto3.
    """

    def __init__(self, persist_path: Path | None = None) -> None:
        self._lock = threading.RLock()
        self._persist_path = persist_path
        self.execution_environment = os.environ.get("SONICFLOW_EXECUTION_ENV", "LOCAL_EMULATED_PIPELINE")

        # Keyed by observationId for O(1) idempotency check, plus PK -> SK -> item
        self._observations_by_id: dict[str, dict[str, Any]] = {}
        self._zone_observations: dict[str, dict[str, dict[str, Any]]] = {}

        # PK = ZONE#{stationId}#{zoneId} -> latest ZoneState item
        self._zone_state: dict[str, dict[str, Any]] = {}

        # PK = ZONE#{stationId}#{zoneId} -> SK = ALERT#{createdAt}#{alertId} -> item
        self._zone_alerts: dict[str, dict[str, dict[str, Any]]] = {}
        # GSI AlertIdIndex: PK = alertId -> (base_pk, base_sk)
        self._alert_id_index: dict[str, tuple[str, str]] = {}

        # PK = DEVICE#{deviceId} -> item
        self._edge_devices: dict[str, dict[str, Any]] = {}
        self._heartbeats_by_id: set[str] = set()

        # PK = SESSION#{sessionId} -> item
        self._sessions: dict[str, dict[str, Any]] = {}

        # Dead-letter queue capture for fault-injection and observability inspection (TC-015)
        self._dlq_messages: list[dict[str, Any]] = []

        # Optional live AWS DynamoDB table bindings when SONICFLOW_EXECUTION_ENV == "AWS_CLOUD"
        self._ddb_tables: dict[str, Any] = {}
        if self.execution_environment == "AWS_CLOUD" and os.environ.get("ZONE_OBSERVATIONS_TABLE"):
            try:
                import boto3

                ddb = boto3.resource("dynamodb", region_name=os.environ.get("AWS_REGION", "ap-south-1"))
                self._ddb_tables = {
                    "obs": ddb.Table(os.environ["ZONE_OBSERVATIONS_TABLE"]),
                    "state": ddb.Table(os.environ["ZONE_STATE_TABLE"]),
                    "alerts": ddb.Table(os.environ["ZONE_ALERTS_TABLE"]),
                    "devices": ddb.Table(os.environ["EDGE_DEVICES_TABLE"]),
                    "sessions": ddb.Table(os.environ["SESSIONS_TABLE"]),
                }
            except Exception as exc:
                logger.warning("DynamoDB table initialization deferred: %s", exc)

        self._seed_configured_stations_and_devices()
        if self._persist_path and self._persist_path.exists():
            self._load_from_disk()

    def _ddb_put(self, table_key: str, item: dict[str, Any], condition_expr: str | None = None) -> None:
        tbl = self._ddb_tables.get(table_key)
        if tbl is None:
            return
        try:
            kwargs: dict[str, Any] = {"Item": _to_ddb_decimals(item)}
            if condition_expr:
                kwargs["ConditionExpression"] = condition_expr
            tbl.put_item(**kwargs)
        except Exception as exc:
            logger.warning("DynamoDB put_item on %s notice: %s", table_key, exc)

    def _seed_configured_stations_and_devices(self) -> None:
        cfg_path = REPO_ROOT / "edge-agent" / "config" / "station_zones.json"
        if not cfg_path.exists():
            return
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
        for station in cfg.get("stations", []):
            station_id = station["stationId"]
            for zone in station.get("zones", []):
                zone_id = zone["zoneId"]
                device_id = zone["deviceId"]
                dev_pk = f"DEVICE#{device_id}"
                if dev_pk not in self._edge_devices:
                    self._edge_devices[dev_pk] = {
                        "PK": dev_pk,
                        "deviceId": device_id,
                        "stationId": station_id,
                        "zoneId": zone_id,
                        "zoneName": zone["zoneName"],
                        "cameraId": zone["cameraId"],
                        "microphoneId": zone["microphoneId"],
                        "bootId": None,
                        "heartbeatSequenceNo": None,
                        "lastSeenAt": None,
                        "agentState": "STOPPED",
                        "audioPresent": True,
                        "videoPresent": True,
                        "lastFeatureSequenceNo": None,
                        "edgeSoftwareVersion": "edge-1.0.0",
                        "certificateMetadataRef": f"arn:aws:iot:ap-south-1:cert/sonicflow-{station_id}-{device_id}",
                    }

    def _save_to_disk(self) -> None:
        if not self._persist_path:
            return
        self._persist_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "observations_by_id": self._observations_by_id,
            "zone_observations": self._zone_observations,
            "zone_state": self._zone_state,
            "zone_alerts": self._zone_alerts,
            "alert_id_index": {k: list(v) for k, v in self._alert_id_index.items()},
            "edge_devices": self._edge_devices,
            "heartbeats_by_id": sorted(self._heartbeats_by_id),
            "sessions": self._sessions,
            "dlq_messages": self._dlq_messages,
        }
        tmp = self._persist_path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload), encoding="utf-8")
        tmp.replace(self._persist_path)

    def _load_from_disk(self) -> None:
        if not self._persist_path or not self._persist_path.exists():
            return
        try:
            data = json.loads(self._persist_path.read_text(encoding="utf-8"))
            self._observations_by_id = data.get("observations_by_id", {})
            self._zone_observations = data.get("zone_observations", {})
            self._zone_state = data.get("zone_state", {})
            self._zone_alerts = data.get("zone_alerts", {})
            self._alert_id_index = {k: (v[0], v[1]) for k, v in data.get("alert_id_index", {}).items()}
            self._edge_devices.update(data.get("edge_devices", {}))
            self._heartbeats_by_id = set(data.get("heartbeats_by_id", []))
            self._sessions = data.get("sessions", {})
            self._dlq_messages = data.get("dlq_messages", [])
        except Exception:
            pass

    def has_observation(self, observation_id: str) -> bool:
        with self._lock:
            return observation_id in self._observations_by_id

    def get_observation_by_id(self, observation_id: str) -> dict[str, Any] | None:
        with self._lock:
            item = self._observations_by_id.get(observation_id)
            return copy.deepcopy(item) if item else None

    def put_zone_observation_idempotent(
        self,
        observation: dict[str, Any],
        prediction: dict[str, Any],
        is_synthetic: bool = True,
        source_mode: str = "REPLAY",
    ) -> bool:
        """
        Conditionally put an immutable observation record into ZoneObservations.
        Returns True if newly inserted, or False if observationId already existed (idempotent duplicate).
        """
        with self._lock:
            obs_id = observation["observationId"]
            if obs_id in self._observations_by_id:
                return False

            station_id = observation["stationId"]
            zone_id = observation["zoneId"]
            seq_no = int(observation["sequenceNo"])
            win_end = observation["windowEnd"]

            pk = f"ZONE#{station_id}#{zone_id}"
            sk = f"OBS#{win_end}#{seq_no:06d}"
            ttl_epoch = int(time.time()) + 7 * 86400  # 7-day prototype TTL (asynchronous deletion)

            w5 = observation["windowFeatures"][5]
            record = {
                "PK": pk,
                "SK": sk,
                "observationId": obs_id,
                "stationId": station_id,
                "zoneId": zone_id,
                "deviceId": observation["deviceId"],
                "sessionId": observation["sessionId"],
                "sequenceNo": seq_no,
                "windowStart": observation["windowStart"],
                "windowEnd": win_end,
                "syncErrorMs": observation["syncErrorMs"],
                "modeCandidate": observation["modeCandidate"],
                "deviceSoftwareVersion": observation["deviceSoftwareVersion"],
                "latestWindowSummary": {
                    "vision": w5["vision"],
                    "audio": {
                        "eventScores": w5["audio"]["eventScores"],
                        "acousticNoveltyIndex": w5["audio"]["acousticNoveltyIndex"],
                        "spectralAndEnergy": w5["audio"]["spectralAndEnergy"],
                        "quality": w5["audio"]["quality"],
                    },
                    "interaction": w5["interaction"],
                },
                "prediction": copy.deepcopy(prediction),
                "isSynthetic": is_synthetic,
                "sourceMode": source_mode,
                "ttlEpochSeconds": ttl_epoch,
            }

            self._observations_by_id[obs_id] = record
            self._zone_observations.setdefault(pk, {})[sk] = record
            self._ddb_put("obs", record, condition_expr="attribute_not_exists(PK) AND attribute_not_exists(SK)")
            self._save_to_disk()
            return True

    def update_zone_state_monotonic(
        self,
        observation: dict[str, Any],
        prediction: dict[str, Any],
        consecutive_watch_windows: int,
        consecutive_clear_windows: int,
        is_synthetic: bool = True,
        source_mode: str = "REPLAY",
    ) -> tuple[bool, dict[str, Any]]:
        """
        Conditionally update ZoneState only when the incoming event is strictly newer
        than the stored ZoneState (PRD §12.6, TC-012).
        Returns (was_updated, current_zone_state).
        """
        with self._lock:
            station_id = observation["stationId"]
            zone_id = observation["zoneId"]
            pk = f"ZONE#{station_id}#{zone_id}"

            existing = self._zone_state.get(pk)
            is_newer = _is_newer_observation(
                incoming_session=observation["sessionId"],
                incoming_seq=int(observation["sequenceNo"]),
                incoming_window_end=observation["windowEnd"],
                stored_session=existing.get("sessionId") if existing else None,
                stored_seq=existing.get("sequenceNo") if existing else None,
                stored_window_end=existing.get("windowEnd") if existing else None,
            )

            if not is_newer and existing is not None:
                return False, copy.deepcopy(existing)

            w5 = observation["windowFeatures"][5]
            new_state = {
                "PK": pk,
                "stationId": station_id,
                "zoneId": zone_id,
                "deviceId": observation["deviceId"],
                "sessionId": observation["sessionId"],
                "sequenceNo": int(observation["sequenceNo"]),
                "observationId": observation["observationId"],
                "windowStart": observation["windowStart"],
                "windowEnd": observation["windowEnd"],
                "syncErrorMs": observation["syncErrorMs"],
                "prediction": copy.deepcopy(prediction),
                "latestFeatures": {
                    "vision": copy.deepcopy(w5["vision"]),
                    "audio": {
                        "eventScores": copy.deepcopy(w5["audio"]["eventScores"]),
                        "acousticNoveltyIndex": w5["audio"]["acousticNoveltyIndex"],
                        "spectralAndEnergy": copy.deepcopy(w5["audio"]["spectralAndEnergy"]),
                        "embeddingVariation": copy.deepcopy(w5["audio"]["embeddingVariation"]),
                        "quality": copy.deepcopy(w5["audio"]["quality"]),
                    },
                    "interaction": copy.deepcopy(w5["interaction"]),
                },
                "windowHistorySummary": [
                    {
                        "windowStart": w["windowStart"],
                        "windowEnd": w["windowEnd"],
                        "occupancyIndex": w["vision"]["occupancyIndex"],
                        "personCountEstimate": w["vision"]["personCountEstimate"],
                        "meanSpeed": w["vision"]["meanSpeed"],
                        "stoppedRatio": w["vision"]["stoppedRatio"],
                        "counterFlowRatio": w["vision"]["counterFlowRatio"],
                        "flowInRate": w["vision"]["flowInRate"],
                        "flowOutRate": w["vision"]["flowOutRate"],
                        "densityGrowthRate": w["vision"]["densityGrowthRate"],
                        "acousticNoveltyIndex": w["audio"]["acousticNoveltyIndex"],
                        "crowdEventScore": w["audio"]["eventScores"][4],
                        "trainEventScore": w["audio"]["eventScores"][6],
                    }
                    for w in observation["windowFeatures"]
                ],
                "consecutiveWatchWindows": consecutive_watch_windows,
                "consecutiveClearWindows": consecutive_clear_windows,
                "isSynthetic": is_synthetic,
                "sourceMode": source_mode,
                "evaluationStatus": "EXPLORATORY_SYNTHETIC_PILOT" if is_synthetic else "CONTROLLED_SESSION_EVAL",
                "updatedAt": prediction["predictionAt"],
            }
            self._zone_state[pk] = new_state
            self._ddb_put("state", new_state)
            self._save_to_disk()
            return True, copy.deepcopy(new_state)

    def get_zone_state(self, station_id: str, zone_id: str) -> dict[str, Any] | None:
        with self._lock:
            pk = f"ZONE#{station_id}#{zone_id}"
            st = self._zone_state.get(pk)
            return copy.deepcopy(st) if st else None

    def query_zone_observations(
        self,
        station_id: str,
        zone_id: str,
        from_ts: str | None = None,
        to_ts: str | None = None,
        limit: int = 50,
        next_token: str | None = None,
    ) -> dict[str, Any]:
        """Query bounded time-range observation history with pagination (PRD §13.5)."""
        with self._lock:
            pk = f"ZONE#{station_id}#{zone_id}"
            items = list(self._zone_observations.get(pk, {}).values())
            items.sort(key=lambda r: (r["windowEnd"], r["sequenceNo"]))

            if from_ts:
                dt_from = parse_iso_utc(from_ts)
                items = [r for r in items if parse_iso_utc(r["windowEnd"]) >= dt_from]
            if to_ts:
                dt_to = parse_iso_utc(to_ts)
                items = [r for r in items if parse_iso_utc(r["windowEnd"]) <= dt_to]

            start_idx = int(next_token) if next_token and next_token.isdigit() else 0
            page = items[start_idx : start_idx + limit]
            new_next_token = str(start_idx + limit) if (start_idx + limit) < len(items) else None

            return {
                "stationId": station_id,
                "zoneId": zone_id,
                "items": copy.deepcopy(page),
                "count": len(page),
                "totalMatched": len(items),
                "nextToken": new_next_token,
            }

    def create_or_transition_alert_idempotent(
        self,
        station_id: str,
        zone_id: str,
        observation_id: str,
        prediction: dict[str, Any],
        prior_risk_state: str,
        new_risk_state: str,
        advisory_recommendation: str,
        is_synthetic: bool = True,
    ) -> dict[str, Any] | None:
        """
        Create an alert record in ZoneAlerts and index it in AlertIdIndex (GSI).
        Idempotent on observationId so duplicate replays never create duplicate alerts (TC-011).
        """
        if new_risk_state not in ("WATCH", "ESCALATING", "REVIEW_REQUIRED", "CURRENTLY_CONGESTED"):
            return None
        if new_risk_state == prior_risk_state:
            return None

        with self._lock:
            alert_id = f"alert-{station_id}-{zone_id}-{observation_id.replace(':', '-')}"
            if alert_id in self._alert_id_index:
                base_pk, base_sk = self._alert_id_index[alert_id]
                return copy.deepcopy(self._zone_alerts[base_pk][base_sk])

            created_at = prediction["predictionAt"]
            pk = f"ZONE#{station_id}#{zone_id}"
            sk = f"ALERT#{created_at}#{alert_id}"

            alert_item = {
                "PK": pk,
                "SK": sk,
                "alertId": alert_id,
                "stationId": station_id,
                "zoneId": zone_id,
                "observationId": observation_id,
                "createdAt": created_at,
                "status": "OPEN",  # OPEN | ACKNOWLEDGED | RESOLVED
                "priorRiskState": prior_risk_state,
                "riskState": new_risk_state,
                "currentState": prediction["currentState"],
                "forecastMode": prediction["forecastMode"],
                "pCongestion30s": prediction["pCongestion30s"],
                "pCongestion60s": prediction["pCongestion60s"],
                "topContributors": copy.deepcopy(prediction["topContributors"]),
                "modelVersion": prediction["modelVersion"],
                "advisoryRecommendation": advisory_recommendation,
                "isSynthetic": is_synthetic,
                "acknowledgements": [],
                "resolution": None,
                "auditTrail": [
                    {
                        "action": "ALERT_OPENED",
                        "actorId": "system:inference-lambda",
                        "timestamp": created_at,
                        "priorStatus": None,
                        "newStatus": "OPEN",
                        "note": f"State transition {prior_risk_state} -> {new_risk_state} ({advisory_recommendation})",
                    }
                ],
            }

            self._zone_alerts.setdefault(pk, {})[sk] = alert_item
            self._alert_id_index[alert_id] = (pk, sk)
            self._ddb_put("alerts", alert_item, condition_expr="attribute_not_exists(PK) AND attribute_not_exists(SK)")
            self._save_to_disk()
            return copy.deepcopy(alert_item)

    def get_alert_by_id_via_gsi(self, alert_id: str) -> dict[str, Any]:
        """
        Look up an alert in O(1) using the AlertIdIndex GSI (PK = alertId) without a table scan (Part 4.3).
        """
        with self._lock:
            if alert_id not in self._alert_id_index:
                raise AlertNotFoundError(f"Alert {alert_id!r} not found in AlertIdIndex")
            pk, sk = self._alert_id_index[alert_id]
            return copy.deepcopy(self._zone_alerts[pk][sk])

    def acknowledge_alert(
        self,
        alert_id: str,
        operator_id: str,
        operator_groups: list[str],
        note: str | None = None,
    ) -> dict[str, Any]:
        """
        Record an operator acknowledgement on an alert (PRD §14.3, TC-018).
        Acknowledgement NEVER auto-resolves the alert or changes resolution state.
        """
        with self._lock:
            if alert_id not in self._alert_id_index:
                raise AlertNotFoundError(f"Alert {alert_id!r} not found")
            pk, sk = self._alert_id_index[alert_id]
            item = self._zone_alerts[pk][sk]

            if item["status"] == "RESOLVED":
                raise ValueError("Cannot acknowledge an already RESOLVED alert")

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            prior_status = item["status"]
            item["status"] = "ACKNOWLEDGED"

            ack_record = {
                "acknowledgedBy": operator_id,
                "operatorGroups": operator_groups,
                "acknowledgedAt": now_iso,
                "note": (note or "Operator acknowledged alert for zone inspection.").strip(),
            }
            item["acknowledgements"].append(ack_record)
            item["auditTrail"].append(
                {
                    "action": "OPERATOR_ACKNOWLEDGED",
                    "actorId": operator_id,
                    "timestamp": now_iso,
                    "priorStatus": prior_status,
                    "newStatus": "ACKNOWLEDGED",
                    "note": ack_record["note"],
                }
            )
            self._save_to_disk()
            return copy.deepcopy(item)

    def resolve_alert(
        self,
        alert_id: str,
        operator_id: str,
        operator_groups: list[str],
        outcome: str,
        note: str,
    ) -> dict[str, Any]:
        """
        Resolve an alert as a distinct audited action separate from acknowledgement (PRD §14.3, TC-019).
        Requires a non-empty outcome and operator note.
        """
        if not outcome or not outcome.strip():
            raise ValueError("Resolution outcome is required")
        if not note or not note.strip():
            raise ValueError("Resolution outcome note is required")

        with self._lock:
            if alert_id not in self._alert_id_index:
                raise AlertNotFoundError(f"Alert {alert_id!r} not found")
            pk, sk = self._alert_id_index[alert_id]
            item = self._zone_alerts[pk][sk]

            now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
            prior_status = item["status"]
            item["status"] = "RESOLVED"

            res_record = {
                "resolvedBy": operator_id,
                "operatorGroups": operator_groups,
                "resolvedAt": now_iso,
                "outcome": outcome.strip(),
                "note": note.strip(),
            }
            item["resolution"] = res_record
            item["auditTrail"].append(
                {
                    "action": "OPERATOR_RESOLVED",
                    "actorId": operator_id,
                    "timestamp": now_iso,
                    "priorStatus": prior_status,
                    "newStatus": "RESOLVED",
                    "outcome": res_record["outcome"],
                    "note": res_record["note"],
                }
            )
            self._save_to_disk()
            return copy.deepcopy(item)

    def list_alerts(
        self,
        station_id: str | None = None,
        status_filter: str | None = None,
        allowed_stations: set[str] | None = None,
    ) -> list[dict[str, Any]]:
        """List alerts filtered by stationId, status ('open' matches OPEN and ACKNOWLEDGED), and caller scope."""
        with self._lock:
            results: list[dict[str, Any]] = []
            for pk, sk_map in self._zone_alerts.items():
                for item in sk_map.values():
                    if allowed_stations is not None and item["stationId"] not in allowed_stations:
                        continue
                    if station_id and item["stationId"] != station_id:
                        continue
                    if status_filter:
                        sf = status_filter.lower()
                        if sf == "open" and item["status"] not in ("OPEN", "ACKNOWLEDGED"):
                            continue
                        elif sf in ("acknowledged", "resolved") and item["status"].lower() != sf:
                            continue
                    results.append(copy.deepcopy(item))
            results.sort(key=lambda a: a["createdAt"], reverse=True)
            return results

    def update_device_heartbeat_monotonic(self, heartbeat: dict[str, Any]) -> tuple[bool, dict[str, Any]]:
        """
        Process a DEVICE_HEARTBEAT event idempotently and monotonically (PRD §12.4, TC-025).
        Never invokes ML inference.
        Returns (was_updated, current_device_record).
        """
        with self._lock:
            hb_id = heartbeat["heartbeatId"]
            device_id = heartbeat["deviceId"]
            pk = f"DEVICE#{device_id}"
            existing = self._edge_devices.get(pk)

            if hb_id in self._heartbeats_by_id and existing is not None:
                return False, copy.deepcopy(existing)

            self._heartbeats_by_id.add(hb_id)

            is_newer = _is_newer_heartbeat(
                incoming_boot=heartbeat["bootId"],
                incoming_seq=int(heartbeat["heartbeatSequenceNo"]),
                incoming_status_at=heartbeat["statusAt"],
                stored_boot=existing.get("bootId") if existing else None,
                stored_seq=existing.get("heartbeatSequenceNo") if existing else None,
                stored_status_at=existing.get("lastSeenAt") if existing else None,
            )

            if not is_newer and existing is not None:
                return False, copy.deepcopy(existing)

            updated = {
                **(existing or {}),
                "PK": pk,
                "deviceId": device_id,
                "stationId": heartbeat["stationId"],
                "zoneId": heartbeat["zoneId"],
                "bootId": heartbeat["bootId"],
                "heartbeatSequenceNo": int(heartbeat["heartbeatSequenceNo"]),
                "lastHeartbeatId": hb_id,
                "lastSeenAt": heartbeat["statusAt"],
                "agentState": heartbeat["agentState"],
                "audioPresent": bool(heartbeat["audioPresent"]),
                "videoPresent": bool(heartbeat["videoPresent"]),
                "lastFeatureSequenceNo": heartbeat["lastFeatureSequenceNo"],
                "edgeSoftwareVersion": heartbeat["edgeSoftwareVersion"],
            }
            self._edge_devices[pk] = updated
            self._ddb_put("devices", updated)
            self._save_to_disk()
            return True, copy.deepcopy(updated)

    def get_device_health(self, device_id: str) -> dict[str, Any] | None:
        with self._lock:
            pk = f"DEVICE#{device_id}"
            item = self._edge_devices.get(pk)
            return copy.deepcopy(item) if item else None

    def list_devices_for_station(self, station_id: str) -> list[dict[str, Any]]:
        with self._lock:
            return [
                copy.deepcopy(d)
                for d in self._edge_devices.values()
                if d.get("stationId") == station_id
            ]

    def upsert_session(self, session_meta: dict[str, Any]) -> dict[str, Any]:
        with self._lock:
            sid = session_meta["sessionId"]
            pk = f"SESSION#{sid}"
            rec = {**self._sessions.get(pk, {}), **session_meta, "PK": pk}
            self._sessions[pk] = rec
            self._save_to_disk()
            return copy.deepcopy(rec)

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        with self._lock:
            pk = f"SESSION#{session_id}"
            rec = self._sessions.get(pk)
            return copy.deepcopy(rec) if rec else None

    def list_sessions(self) -> list[dict[str, Any]]:
        with self._lock:
            return [copy.deepcopy(v) for v in self._sessions.values()]

    def record_dlq_message(self, message_id: str, error_code: str, sanitized_reason: str) -> dict[str, Any]:
        """Record a dead-letter queue quarantine entry after maxReceiveCount failures (TC-015)."""
        with self._lock:
            entry = {
                "messageId": message_id,
                "errorCode": error_code,
                "sanitizedReason": sanitized_reason,
                "quarantinedAt": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            }
            self._dlq_messages.append(entry)
            self._save_to_disk()
            return copy.deepcopy(entry)

    def get_dlq_messages(self) -> list[dict[str, Any]]:
        with self._lock:
            return copy.deepcopy(self._dlq_messages)


_DEFAULT_STORAGE: SonicFlowStorage | None = None


def get_default_storage() -> SonicFlowStorage:
    global _DEFAULT_STORAGE
    if _DEFAULT_STORAGE is None:
        if os.environ.get("AWS_LAMBDA_FUNCTION_NAME") or os.environ.get("SONICFLOW_EXECUTION_ENV") == "AWS_CLOUD":
            db_file = Path("/tmp/.sonicflow_local_state.json")
        else:
            db_file = REPO_ROOT / ".sonicflow_local_state.json"
        _DEFAULT_STORAGE = SonicFlowStorage(persist_path=db_file)
    return _DEFAULT_STORAGE
