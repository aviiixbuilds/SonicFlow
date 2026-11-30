"""
SONICFLOW — Authoritative Contract & Semantic Validation Engine.

Validates:
1. FEATURE_OBSERVATION events against docs/contracts/schemas/feature-observation.schema.json + semantic rules.
2. DEVICE_HEARTBEAT events against docs/contracts/schemas/device-heartbeat.schema.json + semantic rules.
3. Prediction responses against docs/contracts/schemas/prediction-response.schema.json + semantic rules.
"""

from __future__ import annotations

import json
import math
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import jsonschema

REPO_ROOT = Path(__file__).resolve().parents[2]
CONTRACTS_DIR = REPO_ROOT / "docs" / "contracts"
SCHEMAS_DIR = CONTRACTS_DIR / "schemas"

FROZEN_AUDIO_ONTOLOGY = [
    {"name": "Walk, footsteps", "yamnetClassIndex": 48},
    {"name": "Cheering", "yamnetClassIndex": 61},
    {"name": "Applause", "yamnetClassIndex": 62},
    {"name": "Chatter", "yamnetClassIndex": 63},
    {"name": "Crowd", "yamnetClassIndex": 64},
    {"name": "Hubbub, speech noise, speech babble", "yamnetClassIndex": 65},
    {"name": "Train", "yamnetClassIndex": 323},
    {"name": "Train whistle", "yamnetClassIndex": 324},
]

SUPPORTED_SCHEMA_VERSION = "1.0"
SUPPORTED_FEATURE_SCHEMA_VERSION = "fusion-features-v1"
MULTIMODAL_MAX_SYNC_ERROR_MS = 250
HAZARD_FORMULA_TOLERANCE = 1e-6


class ContractValidationError(ValueError):
    """Raised when an event or response violates JSON Schema or semantic contract rules."""

    def __init__(self, code: str, message: str) -> None:
        super().__init__(f"[{code}] {message}")
        self.code = code
        self.message = message


def _load_schema(filename: str) -> dict[str, Any]:
    path = SCHEMAS_DIR / filename
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


_FEATURE_OBS_VALIDATOR = jsonschema.Draft202012Validator(_load_schema("feature-observation.schema.json"))
_HEARTBEAT_VALIDATOR = jsonschema.Draft202012Validator(_load_schema("device-heartbeat.schema.json"))
_PREDICTION_VALIDATOR = jsonschema.Draft202012Validator(_load_schema("prediction-response.schema.json"))


def parse_iso_utc(ts_str: str) -> datetime:
    """Parse an ISO-8601 UTC timestamp string into a timezone-aware UTC datetime."""
    if not isinstance(ts_str, str) or not ts_str:
        raise ContractValidationError("INVALID_TIMESTAMP", f"Timestamp must be a non-empty string, got {ts_str!r}")
    normalized = ts_str.replace("Z", "+00:00") if ts_str.endswith("Z") else ts_str
    try:
        dt = datetime.fromisoformat(normalized)
    except ValueError as exc:
        raise ContractValidationError("INVALID_TIMESTAMP", f"Malformed ISO-8601 timestamp: {ts_str!r}") from exc
    if dt.tzinfo is None:
        raise ContractValidationError("INVALID_TIMESTAMP", f"Timestamp must include timezone offset or Z: {ts_str!r}")
    return dt.astimezone(timezone.utc)


def assert_all_numbers_finite(obj: Any, path: str = "$") -> None:
    """Recursively verify that every int/float in a payload is finite (no NaN, Inf, -Inf)."""
    if isinstance(obj, bool) or obj is None or isinstance(obj, str):
        return
    if isinstance(obj, (int, float)):
        if not math.isfinite(obj):
            raise ContractValidationError("NON_FINITE_NUMBER", f"Non-finite number {obj!r} at {path}")
        return
    if isinstance(obj, list):
        for idx, item in enumerate(obj):
            assert_all_numbers_finite(item, f"{path}[{idx}]")
        return
    if isinstance(obj, dict):
        for k, v in obj.items():
            assert_all_numbers_finite(v, f"{path}.{k}")


def compute_cumulative_hazards(h30: float, h30_60: float) -> tuple[float, float]:
    """
    Compute coherent cumulative 30s and 60s congestion-onset probabilities from conditional hazards.
      pCongestion30s = h30
      pCongestion60s = h30 + (1 - h30) * h30_60
    """
    if not (isinstance(h30, (int, float)) and isinstance(h30_60, (int, float))):
        raise ContractValidationError("INVALID_HAZARD_INPUT", "h30 and h30_60 must be numeric")
    if not (math.isfinite(h30) and math.isfinite(h30_60)):
        raise ContractValidationError("NON_FINITE_NUMBER", "h30 and h30_60 must be finite")
    if not (0.0 <= h30 <= 1.0 and 0.0 <= h30_60 <= 1.0):
        raise ContractValidationError("HAZARD_OUT_OF_RANGE", f"h30 ({h30}) and h30_60 ({h30_60}) must be in [0, 1]")
    p30 = float(h30)
    p60 = float(h30 + (1.0 - h30) * h30_60)
    # Clamp numerical floating point rounding to [p30, 1.0]
    p60 = min(1.0, max(p30, p60))
    return round(p30, 6), round(p60, 6)


def format_observation_id(device_id: str, session_id: str, sequence_no: int) -> str:
    """Return deterministic observationId: {deviceId}:{sessionId}:{sequenceNo:06d}."""
    return f"{device_id}:{session_id}:{sequence_no:06d}"


def format_heartbeat_id(device_id: str, boot_id: str, heartbeat_sequence_no: int) -> str:
    """Return deterministic heartbeatId: {deviceId}:{bootId}:{heartbeatSequenceNo:06d}."""
    return f"{device_id}:{boot_id}:{heartbeat_sequence_no:06d}"


def validate_feature_observation(payload: dict[str, Any]) -> None:
    """
    Validate a FEATURE_OBSERVATION event against both JSON Schema Draft 2020-12
    and SONICFLOW runtime semantic rules.
    """
    if not isinstance(payload, dict):
        raise ContractValidationError("SCHEMA_INVALID", "Payload must be a JSON object")

    # 1. Explicit version checks before full schema pass so we emit SCHEMA_UNSUPPORTED when needed
    if payload.get("schemaVersion") != SUPPORTED_SCHEMA_VERSION:
        raise ContractValidationError(
            "SCHEMA_UNSUPPORTED",
            f"Unsupported schemaVersion: {payload.get('schemaVersion')!r} (expected {SUPPORTED_SCHEMA_VERSION!r})",
        )
    if payload.get("featureSchemaVersion") != SUPPORTED_FEATURE_SCHEMA_VERSION:
        raise ContractValidationError(
            "SCHEMA_UNSUPPORTED",
            f"Unsupported featureSchemaVersion: {payload.get('featureSchemaVersion')!r} "
            f"(expected {SUPPORTED_FEATURE_SCHEMA_VERSION!r})",
        )

    # 2. Finite numbers check first (JSON Schema in Python may fail or behave inconsistently on NaN/Inf)
    assert_all_numbers_finite(payload)

    # 3. JSON Schema structural & dimension validation
    errors = sorted(_FEATURE_OBS_VALIDATOR.iter_errors(payload), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        loc = ".".join(str(p) for p in first.path) or "$"
        raise ContractValidationError("SCHEMA_INVALID", f"At {loc}: {first.message}")

    # 4. Deterministic observationId check
    expected_obs_id = format_observation_id(
        payload["deviceId"], payload["sessionId"], int(payload["sequenceNo"])
    )
    if payload["observationId"] != expected_obs_id:
        raise ContractValidationError(
            "INVALID_OBSERVATION_ID",
            f"observationId {payload['observationId']!r} does not match deterministic format {expected_obs_id!r}",
        )

    # 5. Six consecutive, non-overlapping 5.0-second windows ordered oldest-to-newest
    windows = payload["windowFeatures"]
    if len(windows) != 6:
        raise ContractValidationError("WINDOW_COUNT_INVALID", f"Expected 6 windows, got {len(windows)}")

    parsed_bounds: list[tuple[datetime, datetime]] = []
    for idx, win in enumerate(windows):
        ws = parse_iso_utc(win["windowStart"])
        we = parse_iso_utc(win["windowEnd"])
        duration = (we - ws).total_seconds()
        if abs(duration - 5.0) > 1e-3:
            raise ContractValidationError(
                "WINDOW_DURATION_INVALID",
                f"Window {idx} duration must be exactly 5.0s, got {duration:.3f}s",
            )
        if idx > 0:
            prev_end = parsed_bounds[idx - 1][1]
            gap = (ws - prev_end).total_seconds()
            if abs(gap) > 1e-3:
                raise ContractValidationError(
                    "WINDOWS_NOT_CONSECUTIVE",
                    f"Window {idx} start ({win['windowStart']}) does not equal Window {idx - 1} end "
                    f"({windows[idx - 1]['windowEnd']}); gap={gap:.3f}s",
                )
        parsed_bounds.append((ws, we))

    # 6. Top-level envelope windowStart/windowEnd must match newest window (windowFeatures[5])
    env_start = parse_iso_utc(payload["windowStart"])
    env_end = parse_iso_utc(payload["windowEnd"])
    newest_start, newest_end = parsed_bounds[5]
    if env_start != newest_start or env_end != newest_end:
        raise ContractValidationError(
            "ENVELOPE_TIMESTAMP_MISMATCH",
            f"Envelope timestamps ({payload['windowStart']}..{payload['windowEnd']}) must match "
            f"newest window [5] ({windows[5]['windowStart']}..{windows[5]['windowEnd']})",
        )


def validate_device_heartbeat(payload: dict[str, Any]) -> None:
    """Validate a DEVICE_HEARTBEAT event against JSON Schema and deterministic ID semantics."""
    if not isinstance(payload, dict):
        raise ContractValidationError("SCHEMA_INVALID", "Heartbeat payload must be a JSON object")

    if payload.get("schemaVersion") != SUPPORTED_SCHEMA_VERSION:
        raise ContractValidationError(
            "SCHEMA_UNSUPPORTED",
            f"Unsupported schemaVersion: {payload.get('schemaVersion')!r}",
        )

    assert_all_numbers_finite(payload)

    errors = sorted(_HEARTBEAT_VALIDATOR.iter_errors(payload), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        loc = ".".join(str(p) for p in first.path) or "$"
        raise ContractValidationError("SCHEMA_INVALID", f"At {loc}: {first.message}")

    parse_iso_utc(payload["statusAt"])

    expected_hb_id = format_heartbeat_id(
        payload["deviceId"], payload["bootId"], int(payload["heartbeatSequenceNo"])
    )
    if payload["heartbeatId"] != expected_hb_id:
        raise ContractValidationError(
            "INVALID_HEARTBEAT_ID",
            f"heartbeatId {payload['heartbeatId']!r} does not match deterministic format {expected_hb_id!r}",
        )


def validate_prediction_response(payload: dict[str, Any], enforce_formula: bool = True) -> None:
    """
    Validate a prediction response against JSON Schema Draft 2020-12 and conditional hazard rules.
    """
    if not isinstance(payload, dict):
        raise ContractValidationError("SCHEMA_INVALID", "Prediction response must be a JSON object")

    assert_all_numbers_finite(payload)

    errors = sorted(_PREDICTION_VALIDATOR.iter_errors(payload), key=lambda e: list(e.path))
    if errors:
        first = errors[0]
        loc = ".".join(str(p) for p in first.path) or "$"
        raise ContractValidationError("SCHEMA_INVALID", f"At {loc}: {first.message}")

    parse_iso_utc(payload["predictionAt"])

    current_state = payload["currentState"]
    forecast_status = payload["forecastStatus"]
    forecast_mode = payload["forecastMode"]
    h30 = payload["h30"]
    h30_60 = payload["h30_60"]
    p30 = payload["pCongestion30s"]
    p60 = payload["pCongestion60s"]
    reason = payload.get("reason")

    prob_fields = (h30, h30_60, p30, p60)

    # Rule A: When currentState == CONGESTED, forecastStatus must be CURRENTLY_CONGESTED and probabilities null
    if current_state == "CONGESTED":
        if forecast_status != "CURRENTLY_CONGESTED":
            raise ContractValidationError(
                "CONGESTED_STATUS_MISMATCH",
                f"When currentState is CONGESTED, forecastStatus must be CURRENTLY_CONGESTED, got {forecast_status!r}",
            )
        if any(v is not None for v in prob_fields):
            raise ContractValidationError(
                "CONGESTED_NON_NULL_PROBS",
                "When currentState is CONGESTED, h30, h30_60, pCongestion30s, pCongestion60s must all be null",
            )

    # Rule B: Modes that cannot produce congestion forecasts
    if forecast_mode in ("AUDIO_STATUS_ONLY", "NO_PREDICTION"):
        if any(v is not None for v in prob_fields):
            raise ContractValidationError(
                "MODE_NON_NULL_PROBS",
                f"Mode {forecast_mode} must not return non-null congestion probabilities",
            )
        if not reason or not str(reason).strip():
            raise ContractValidationError(
                "MISSING_REASON",
                f"Mode {forecast_mode} requires a non-empty reason field",
            )

    # Rule C: Non-VALID forecast statuses
    if forecast_status in ("CURRENTLY_CONGESTED", "WARMING_UP", "STALE", "DEGRADED", "NO_PREDICTION"):
        if any(v is not None for v in prob_fields):
            raise ContractValidationError(
                "STATUS_NON_NULL_PROBS",
                f"forecastStatus {forecast_status} requires all four probability fields to be null",
            )
        if not reason or not str(reason).strip():
            raise ContractValidationError(
                "MISSING_REASON",
                f"forecastStatus {forecast_status} requires a non-empty reason field",
            )
        return

    # Rule D: forecastStatus == VALID
    if any(v is None for v in prob_fields):
        raise ContractValidationError(
            "VALID_NULL_PROBS",
            "When forecastStatus is VALID, h30, h30_60, pCongestion30s, and pCongestion60s must all be non-null floats",
        )

    if not (0.0 <= p30 <= p60 <= 1.0 + HAZARD_FORMULA_TOLERANCE):
        raise ContractValidationError(
            "PROBABILITY_COHERENCE_VIOLATION",
            f"Probability coherence 0 <= p30 <= p60 <= 1 violated: p30={p30}, p60={p60}",
        )

    if enforce_formula:
        expected_p30 = float(h30)
        expected_p60 = float(h30 + (1.0 - h30) * h30_60)
        if abs(p30 - expected_p30) > HAZARD_FORMULA_TOLERANCE:
            raise ContractValidationError(
                "HAZARD_FORMULA_MISMATCH",
                f"pCongestion30s ({p30}) != h30 ({expected_p30})",
            )
        if abs(p60 - expected_p60) > HAZARD_FORMULA_TOLERANCE:
            raise ContractValidationError(
                "HAZARD_FORMULA_MISMATCH",
                f"pCongestion60s ({p60}) != h30 + (1 - h30) * h30_60 ({expected_p60:.6f})",
            )
