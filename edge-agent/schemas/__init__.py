"""Edge-agent schema validation re-exporting authoritative contract validators."""

from backend.schemas.validator import (
    FROZEN_AUDIO_ONTOLOGY,
    HAZARD_FORMULA_TOLERANCE,
    MULTIMODAL_MAX_SYNC_ERROR_MS,
    SUPPORTED_FEATURE_SCHEMA_VERSION,
    SUPPORTED_SCHEMA_VERSION,
    ContractValidationError,
    assert_all_numbers_finite,
    compute_cumulative_hazards,
    format_heartbeat_id,
    format_observation_id,
    parse_iso_utc,
    validate_device_heartbeat,
    validate_feature_observation,
    validate_prediction_response,
)

__all__ = [
    "FROZEN_AUDIO_ONTOLOGY",
    "HAZARD_FORMULA_TOLERANCE",
    "MULTIMODAL_MAX_SYNC_ERROR_MS",
    "SUPPORTED_FEATURE_SCHEMA_VERSION",
    "SUPPORTED_SCHEMA_VERSION",
    "ContractValidationError",
    "assert_all_numbers_finite",
    "compute_cumulative_hazards",
    "format_heartbeat_id",
    "format_observation_id",
    "parse_iso_utc",
    "validate_device_heartbeat",
    "validate_feature_observation",
    "validate_prediction_response",
]
