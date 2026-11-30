"""
SONICFLOW — SQS Event Dispatcher & Inference Lambda Handler.

Implements PRD §12.4, §12.5, §12.6:
- Consumes batches from Amazon SQS Standard queue with ReportBatchItemFailures.
- Dispatches by eventType:
  - DEVICE_HEARTBEAT -> validates schema, conditionally updates EdgeDevices (never invokes ML).
  - FEATURE_OBSERVATION -> validates schema & semantics, checks idempotency on ZoneObservations,
    runs CloudModelPredictor, conditionally updates ZoneState (monotonic sequence/timestamp),
    and creates/transitions ZoneAlerts idempotently.
- Tracks message retry count (ApproximateReceiveCount); quarantines poison-pill messages
  to DLQ after maxReceiveCount (default 5) with a sanitized error reason (TC-015).
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from backend.inference_lambda.predictor import CloudModelPredictor
from backend.inference_lambda.storage import SonicFlowStorage, get_default_storage
from backend.schemas.validator import (
    ContractValidationError,
    validate_device_heartbeat,
    validate_feature_observation,
)

logger = logging.getLogger("sonicflow.inference_lambda")
logger.setLevel(logging.INFO)

_CACHED_PREDICTOR: CloudModelPredictor | None = None


def get_predictor(bundle_dir: Path | None = None) -> CloudModelPredictor:
    global _CACHED_PREDICTOR
    if bundle_dir is not None:
        return CloudModelPredictor(bundle_dir=bundle_dir)
    if _CACHED_PREDICTOR is None:
        _CACHED_PREDICTOR = CloudModelPredictor()
    return _CACHED_PREDICTOR


def process_single_event(
    payload: dict[str, Any],
    storage: SonicFlowStorage | None = None,
    predictor: CloudModelPredictor | None = None,
    bundle_dir: Path | None = None,
    is_synthetic: bool = True,
    source_mode: str = "REPLAY",
) -> dict[str, Any]:
    """
    Process a single decoded IoT/SQS JSON message (either DEVICE_HEARTBEAT or FEATURE_OBSERVATION).
    """
    store = storage or get_default_storage()
    if not isinstance(payload, dict):
        raise ContractValidationError("SCHEMA_INVALID", "Event payload must be a JSON object")

    event_type = payload.get("eventType")

    # Path 1: DEVICE_HEARTBEAT (never invokes ML model! PRD §12.4, TC-025)
    if event_type == "DEVICE_HEARTBEAT":
        validate_device_heartbeat(payload)
        was_updated, device_record = store.update_device_heartbeat_monotonic(payload)
        return {
            "status": "HEARTBEAT_PROCESSED",
            "eventType": "DEVICE_HEARTBEAT",
            "heartbeatId": payload["heartbeatId"],
            "deviceUpdated": was_updated,
            "mlInvoked": False,
            "device": device_record,
        }

    # Path 2: FEATURE_OBSERVATION
    if event_type == "FEATURE_OBSERVATION":
        validate_feature_observation(payload)
        obs_id = payload["observationId"]

        # Idempotency check: if observationId already processed, return stored result with zero side effects (TC-011)
        existing_obs = store.get_observation_by_id(obs_id)
        if existing_obs is not None:
            return {
                "status": "DUPLICATE_IGNORED",
                "eventType": "FEATURE_OBSERVATION",
                "observationId": obs_id,
                "duplicate": True,
                "zoneStateUpdated": False,
                "alertCreated": False,
                "prediction": existing_obs["prediction"],
            }

        pred_engine = predictor or get_predictor(bundle_dir=bundle_dir)
        prior_zone_state = store.get_zone_state(payload["stationId"], payload["zoneId"])
        prior_risk = (
            prior_zone_state["prediction"]["riskState"]
            if prior_zone_state and "prediction" in prior_zone_state
            else "NORMAL"
        )

        prediction, watch_wins, clear_wins, advisory = pred_engine.predict(
            observation=payload,
            prior_zone_state=prior_zone_state,
        )

        # 1. Immutable idempotent put to ZoneObservations
        inserted = store.put_zone_observation_idempotent(
            observation=payload,
            prediction=prediction,
            is_synthetic=is_synthetic,
            source_mode=source_mode,
        )
        if not inserted:
            existing_obs = store.get_observation_by_id(obs_id)
            return {
                "status": "DUPLICATE_IGNORED",
                "eventType": "FEATURE_OBSERVATION",
                "observationId": obs_id,
                "duplicate": True,
                "zoneStateUpdated": False,
                "alertCreated": False,
                "prediction": existing_obs["prediction"] if existing_obs else prediction,
            }

        # 2. Conditional monotonic update to ZoneState (rejects older out-of-order sequence/window from rolling back state — TC-012)
        state_updated, current_zone_state = store.update_zone_state_monotonic(
            observation=payload,
            prediction=prediction,
            consecutive_watch_windows=watch_wins,
            consecutive_clear_windows=clear_wins,
            is_synthetic=is_synthetic,
            source_mode=source_mode,
        )

        # 3. Create alert transition only if this event actually advanced ZoneState
        alert_record = None
        if state_updated:
            alert_record = store.create_or_transition_alert_idempotent(
                station_id=payload["stationId"],
                zone_id=payload["zoneId"],
                observation_id=obs_id,
                prediction=prediction,
                prior_risk_state=prior_risk,
                new_risk_state=prediction["riskState"],
                advisory_recommendation=advisory,
                is_synthetic=is_synthetic,
            )

        # 4. Keep session record up to date
        store.upsert_session(
            {
                "sessionId": payload["sessionId"],
                "stationId": payload["stationId"],
                "zoneId": payload["zoneId"],
                "deviceId": payload["deviceId"],
                "sourceMode": source_mode,
                "isSynthetic": is_synthetic,
                "lastSequenceNo": int(payload["sequenceNo"]),
                "lastWindowEnd": payload["windowEnd"],
                "deviceSoftwareVersion": payload["deviceSoftwareVersion"],
                "modelVersion": prediction["modelVersion"],
            }
        )

        return {
            "status": "OBSERVATION_PROCESSED",
            "eventType": "FEATURE_OBSERVATION",
            "observationId": obs_id,
            "duplicate": False,
            "zoneStateUpdated": state_updated,
            "alertCreated": alert_record is not None,
            "alert": alert_record,
            "prediction": prediction,
            "zoneState": current_zone_state,
        }

    raise ContractValidationError("UNSUPPORTED_EVENT_TYPE", f"Unsupported eventType: {event_type!r}")


def lambda_handler(
    event: dict[str, Any],
    context: Any = None,
    storage: SonicFlowStorage | None = None,
    predictor: CloudModelPredictor | None = None,
    bundle_dir: Path | None = None,
    max_receive_count: int = 5,
) -> dict[str, Any]:
    """
    AWS Lambda SQS event-source handler implementing ReportBatchItemFailures (PRD §12.6).
    """
    store = storage or get_default_storage()
    records = event.get("Records", [])
    batch_item_failures: list[dict[str, str]] = []
    processed_results: list[dict[str, Any]] = []

    for rec in records:
        msg_id = rec.get("messageId", "unknown-msg-id")
        attrs = rec.get("attributes", {})
        receive_count = int(attrs.get("ApproximateReceiveCount", 1))
        raw_body = rec.get("body", "{}")

        try:
            payload = json.loads(raw_body) if isinstance(raw_body, str) else raw_body
            res = process_single_event(
                payload=payload,
                storage=store,
                predictor=predictor,
                bundle_dir=bundle_dir,
            )
            processed_results.append(res)
        except ContractValidationError as exc:
            logger.warning("Contract validation failed for messageId=%s: %s", msg_id, exc)
            if receive_count >= max_receive_count:
                store.record_dlq_message(msg_id, exc.code, exc.message)
            batch_item_failures.append({"itemIdentifier": msg_id})
        except Exception as exc:
            logger.error("Inference processing error for messageId=%s: %s", msg_id, exc)
            if receive_count >= max_receive_count:
                store.record_dlq_message(msg_id, "PROCESSING_ERROR", str(exc)[:240])
            batch_item_failures.append({"itemIdentifier": msg_id})

    return {
        "batchItemFailures": batch_item_failures,
        "processedCount": len(processed_results),
        "results": processed_results,
    }
