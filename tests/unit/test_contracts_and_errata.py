"""
SONICFLOW — Unit & Contract Tests for Normative Schemas, Errata E-001..E-004,
Hazard Probability Math (TC-020), Already-Congested Null Rules (TC-021),
and Schema Version Enforcement (TC-013).
"""

from __future__ import annotations

import copy
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import pytest

from backend.schemas.validator import (
    REPO_ROOT,
    ContractValidationError,
    compute_cumulative_hazards,
    validate_device_heartbeat,
    validate_feature_observation,
    validate_prediction_response,
)

REF_CONTRACTS_DIR = REPO_ROOT / "docs" / "reference" / "contracts-v2.1"
LOCAL_CONTRACTS_DIR = REPO_ROOT / "docs" / "contracts"


def test_reference_contract_bundle_sha256_integrity() -> None:
    """Verify that docs/reference/contracts-v2.1/ is preserved byte-identically (Part 4.1)."""
    sha_file = REF_CONTRACTS_DIR / "SHA256SUMS"
    assert sha_file.exists()
    lines = [ln.strip() for ln in sha_file.read_text(encoding="utf-8").splitlines() if ln.strip()]
    assert len(lines) == 8
    for ln in lines:
        expected_hash, rel_path = ln.split()
        target = REF_CONTRACTS_DIR / rel_path
        assert target.exists(), f"Missing reference contract file: {rel_path}"
        actual_hash = hashlib.sha256(target.read_bytes()).hexdigest()
        assert actual_hash == expected_hash, f"SHA-256 mismatch on {rel_path}"


def test_erratum_e001_upstream_vs_corrected_prediction_response_example() -> None:
    """
    Verify Erratum E-001:
    - Upstream reference prediction-response.example.json has illustrative pCongestion60s=0.4498
      which passes JSON Schema structure (enforce_formula=False) but fails strict formula equality.
    - Corrected local docs/contracts/examples/prediction-response.example.json has pCongestion60s=0.5998
      and passes strict formula validation.
    """
    upstream = json.loads((REF_CONTRACTS_DIR / "examples" / "prediction-response.example.json").read_text())
    validate_prediction_response(upstream, enforce_formula=False)
    with pytest.raises(ContractValidationError) as exc_info:
        validate_prediction_response(upstream, enforce_formula=True)
    assert exc_info.value.code == "HAZARD_FORMULA_MISMATCH"

    corrected = json.loads((LOCAL_CONTRACTS_DIR / "examples" / "prediction-response.example.json").read_text())
    assert corrected["pCongestion60s"] == 0.5998
    validate_prediction_response(corrected, enforce_formula=True)


def test_feature_observation_and_heartbeat_examples_pass() -> None:
    """Verify official feature-observation and device-heartbeat examples pass full validation."""
    obs = json.loads((LOCAL_CONTRACTS_DIR / "examples" / "feature-observation.example.json").read_text())
    validate_feature_observation(obs)

    hb = json.loads((LOCAL_CONTRACTS_DIR / "examples" / "device-heartbeat.example.json").read_text())
    validate_device_heartbeat(hb)


def test_tc013_unsupported_feature_schema_version_rejected() -> None:
    """TC-013: Unsupported featureSchemaVersion is rejected with SCHEMA_UNSUPPORTED."""
    obs = json.loads((LOCAL_CONTRACTS_DIR / "examples" / "feature-observation.example.json").read_text())
    obs["featureSchemaVersion"] = "fusion-features-v99-unsupported"
    with pytest.raises(ContractValidationError) as exc_info:
        validate_feature_observation(obs)
    assert exc_info.value.code == "SCHEMA_UNSUPPORTED"


def test_nan_and_infinity_rejected_in_observation() -> None:
    """Verify NaN and Infinity values are rejected before inference."""
    obs = json.loads((LOCAL_CONTRACTS_DIR / "examples" / "feature-observation.example.json").read_text())
    bad_nan = copy.deepcopy(obs)
    bad_nan["windowFeatures"][0]["vision"]["meanSpeed"] = float("nan")
    with pytest.raises(ContractValidationError) as exc_info:
        validate_feature_observation(bad_nan)
    assert exc_info.value.code == "NON_FINITE_NUMBER"

    bad_inf = copy.deepcopy(obs)
    bad_inf["windowFeatures"][3]["audio"]["embeddingPca"][0] = float("inf")
    with pytest.raises(ContractValidationError) as exc_info2:
        validate_feature_observation(bad_inf)
    assert exc_info2.value.code == "NON_FINITE_NUMBER"


def test_tc020_hazard_probability_formula_and_random_property() -> None:
    """
    TC-020: p30=0.6, h30_60=0.5 -> p60=0.8 and 0 <= p30 <= p60 <= 1.
    Also property-test 500 random (h30, h30_60) pairs in [0, 1].
    """
    p30, p60 = compute_cumulative_hazards(0.6, 0.5)
    assert abs(p30 - 0.6) <= 1e-6
    assert abs(p60 - 0.8) <= 1e-6
    assert 0.0 <= p30 <= p60 <= 1.0

    rng = np.random.default_rng(42)
    for _ in range(500):
        h1 = float(rng.uniform(0.0, 1.0))
        h2 = float(rng.uniform(0.0, 1.0))
        c30, c60 = compute_cumulative_hazards(h1, h2)
        assert 0.0 <= c30 <= c60 <= 1.0
        assert abs(c30 - h1) <= 1e-6
        assert abs(c60 - (h1 + (1.0 - h1) * h2)) <= 1e-6


def test_tc021_currently_congested_requires_null_probabilities() -> None:
    """
    TC-021: When currentState is CONGESTED, forecastStatus must be CURRENTLY_CONGESTED
    and all four probability fields must be null.
    """
    pred = json.loads((LOCAL_CONTRACTS_DIR / "examples" / "prediction-response.example.json").read_text())
    pred["currentState"] = "CONGESTED"
    pred["forecastStatus"] = "CURRENTLY_CONGESTED"
    pred["riskState"] = "CURRENTLY_CONGESTED"
    pred["h30"] = None
    pred["h30_60"] = None
    pred["pCongestion30s"] = None
    pred["pCongestion60s"] = None
    pred["reason"] = "Zone is already in CONGESTED state; future onset probabilities are null."
    validate_prediction_response(pred)

    # Non-null probability when CONGESTED must fail validation
    bad_pred = copy.deepcopy(pred)
    bad_pred["pCongestion30s"] = 0.5
    with pytest.raises(ContractValidationError) as exc_info:
        validate_prediction_response(bad_pred)
    assert exc_info.value.code == "CONGESTED_NON_NULL_PROBS"
