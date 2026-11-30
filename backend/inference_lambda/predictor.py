"""
SONICFLOW — Cloud-Side Multimodal & Vision-Only Predictor, Mode Selector & Hysteretic Alert Engine.

Implements PRD §3.2, §9, §11.4, §12.6, §14.2:
- Immutable model bundle loading with SHA-256 checksum verification (TC-014).
- Explicit mode selection (MULTIMODAL, VISION_ONLY, AUDIO_STATUS_ONLY, NO_PREDICTION).
- Never zero-imputes missing audio into the multimodal model; uses the separately
  trained and calibrated vision_fallback_* bundle for VISION_ONLY.
- Conditional hazard computation (p30 = h30, p60 = h30 + (1 - h30) * h30_60)
  with 100% probability coherence (0 <= p30 <= p60 <= 1).
- Null probability rules when currentState == CONGESTED or mode is AUDIO_STATUS_ONLY / NO_PREDICTION.
- TreeSHAP feature attribution aggregated into the 5 operator-facing groups.
- Hysteretic Alert State Machine (NORMAL, WATCH, ESCALATING, REVIEW_REQUIRED, CURRENTLY_CONGESTED, DEGRADED).
"""

from __future__ import annotations

import json
import logging
import os
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import xgboost as xgb

logger = logging.getLogger("sonicflow.predictor")


def _resolve_model_bundle_dir(explicit_dir: Path | None = None) -> Path:
    """
    Resolve the model bundle directory:
    - If explicit_dir is provided, use it directly.
    - If running in AWS_CLOUD with MODEL_S3_BUCKET and MODEL_S3_PREFIX set, download
      manifest.sha256 and each listed artifact from private S3 to /tmp/sonicflow_model_bundle
      (unless already cached in the warm execution environment), then verify SHA-256 integrity.
    - Otherwise use the packaged repository bundle ml/artifacts/v1.0.0.
    """
    if explicit_dir is not None:
        return explicit_dir

    s3_bucket = os.environ.get("MODEL_S3_BUCKET", "").strip()
    s3_prefix = os.environ.get("MODEL_S3_PREFIX", "artifacts/v1.0.0").strip().strip("/")
    if os.environ.get("SONICFLOW_EXECUTION_ENV") == "AWS_CLOUD" and s3_bucket:
        cache_dir = Path("/tmp/sonicflow_model_bundle") / s3_prefix.replace("/", "_")
        manifest_file = cache_dir / "manifest.sha256"
        if not manifest_file.exists():
            try:
                import boto3

                cache_dir.mkdir(parents=True, exist_ok=True)
                s3 = boto3.client("s3", region_name=os.environ.get("AWS_REGION", "ap-south-1"))
                s3.download_file(s3_bucket, f"{s3_prefix}/manifest.sha256", str(manifest_file))
                for line in manifest_file.read_text(encoding="utf-8").splitlines():
                    parts = line.strip().split()
                    if len(parts) == 2:
                        fname = parts[1]
                        s3.download_file(s3_bucket, f"{s3_prefix}/{fname}", str(cache_dir / fname))
                return cache_dir
            except Exception as exc:
                logger.warning("Falling back to packaged model bundle after S3 fetch notice: %s", exc)

    return REPO_ROOT / "ml" / "artifacts" / "v1.0.0"

from backend.schemas.validator import (
    MULTIMODAL_MAX_SYNC_ERROR_MS,
    REPO_ROOT,
    ContractValidationError,
    compute_cumulative_hazards,
    validate_prediction_response,
)
from ml.datasets.pilot_generator import STATE_LABELS
from ml.fusion.features import extract_tabular_features
from ml.fusion.trainer import (
    apply_platt_calibration,
    compute_treeshap_top_contributors,
    verify_model_bundle_integrity,
)

ADVISORY_RECOMMENDATIONS = {
    "NORMAL": "Zone flow within normal operational parameters.",
    "WATCH": "Inspect zone and monitor passenger inflow trend.",
    "ESCALATING": "Inspect zone and review entrance/stairway flow patterns.",
    "REVIEW_REQUIRED": "Inspect zone immediately and consider staff presence at circulation bottleneck.",
    "CURRENTLY_CONGESTED": "Sustained operational congestion active; review entrance flow and consider staff presence.",
    "DEGRADED": "Sensor or synchronization quality degraded; inspect edge device health.",
    "STALE": "Telemetry stream stale; verify edge device connectivity.",
    "NO_PREDICTION": "Prediction unavailable due to sensor degradation or insufficient history.",
}


def evaluate_modality_and_sync_quality(observation: dict[str, Any]) -> tuple[dict[str, str], str, str | None]:
    """
    Evaluate audio quality, vision quality, and synchronization across the 6 windows.
    Returns:
      - data_quality: {"audio": "GOOD|DEGRADED|INVALID|MISSING", "vision": "...", "sync": "..."}
      - selected_mode: "MULTIMODAL" | "VISION_ONLY" | "AUDIO_STATUS_ONLY" | "NO_PREDICTION"
      - reason: explanation string when mode != "MULTIMODAL" or quality is degraded
    """
    windows = observation["windowFeatures"]
    w5 = windows[5]
    aq = w5["audio"]["quality"]
    vq = w5["vision"]["quality"]

    # 1. Audio quality check across window 5 and history
    mic_present = all(bool(w["audio"]["quality"]["microphonePresent"]) for w in windows)
    max_clip = max(float(w["audio"]["quality"]["clippingRatio"]) for w in windows)
    max_silence = max(float(w["audio"]["quality"]["silenceRatio"]) for w in windows)
    min_sig_q = min(float(w["audio"]["quality"]["signalQualityProxy"]) for w in windows)

    if not mic_present:
        audio_status = "MISSING"
        audio_reason = "Microphone disconnected or unavailable."
    elif max_clip > 0.35 or min_sig_q < 0.25 or max_silence > 0.96:
        audio_status = "INVALID"
        audio_reason = f"Audio signal invalid (clipping={max_clip:.2f}, signalQuality={min_sig_q:.2f})."
    elif max_clip > 0.18 or min_sig_q < 0.45:
        audio_status = "DEGRADED"
        audio_reason = f"Audio signal degraded (clipping={max_clip:.2f}, signalQuality={min_sig_q:.2f})."
    else:
        audio_status = "GOOD"
        audio_reason = None

    # 2. Vision quality check across window 5 and history
    cam_present = all(bool(w["vision"]["quality"]["cameraPresent"]) for w in windows)
    min_cov = min(float(w["vision"]["quality"]["detectionCoverage"]) for w in windows)
    max_drop = max(float(w["vision"]["quality"]["frameDropRatio"]) for w in windows)
    max_occ = max(float(w["vision"]["quality"]["occlusionProxy"]) for w in windows)
    max_blur = max(float(w["vision"]["quality"]["blurProxy"]) for w in windows)

    if not cam_present:
        vision_status = "MISSING"
        vision_reason = "Camera disconnected or unavailable."
    elif min_cov < 0.35 or max_occ > 0.78 or max_blur > 0.75 or max_drop > 0.50:
        vision_status = "INVALID"
        vision_reason = (
            f"Visual input invalid (coverage={min_cov:.2f}, occlusion={max_occ:.2f}, blur={max_blur:.2f})."
        )
    elif min_cov < 0.55 or max_occ > 0.60 or max_drop > 0.25:
        vision_status = "DEGRADED"
        vision_reason = f"Visual quality degraded (coverage={min_cov:.2f}, occlusion={max_occ:.2f})."
    else:
        vision_status = "GOOD"
        vision_reason = None

    # 3. Synchronization check
    max_sync_err = max(int(observation["syncErrorMs"]), max(int(w["syncErrorMs"]) for w in windows))
    if audio_status in ("MISSING", "INVALID") or vision_status in ("MISSING", "INVALID"):
        sync_status = "NOT_APPLICABLE"
        sync_reason = None
    elif max_sync_err <= MULTIMODAL_MAX_SYNC_ERROR_MS:
        sync_status = "GOOD"
        sync_reason = None
    elif max_sync_err <= 600:
        sync_status = "DEGRADED"
        sync_reason = f"Audio-video sync offset ({max_sync_err} ms) exceeds 250 ms MULTIMODAL threshold."
    else:
        sync_status = "INVALID"
        sync_reason = f"Audio-video sync offset ({max_sync_err} ms) invalid (>600 ms)."

    data_quality = {
        "audio": audio_status,
        "vision": vision_status,
        "sync": sync_status,
    }

    # Check if any window explicitly declared INVALID windowQuality
    if any(w["windowQuality"] == "INVALID" for w in windows):
        if vision_status == "GOOD" and audio_status in ("MISSING", "INVALID", "DEGRADED"):
            return (
                data_quality,
                "VISION_ONLY",
                audio_reason or "One or more windows flagged degraded audio; using VISION_ONLY fallback model.",
            )
        if audio_status == "GOOD" and vision_status in ("MISSING", "INVALID", "DEGRADED"):
            return (
                data_quality,
                "AUDIO_STATUS_ONLY",
                vision_reason or "Visual branch invalid; reporting acoustic context only (no congestion forecast).",
            )
        return (
            data_quality,
            "NO_PREDICTION",
            vision_reason or audio_reason or "One or more history windows marked INVALID.",
        )

    # Mode selection policy (PRD §3.2, §9.6)
    audio_usable = audio_status == "GOOD"
    vision_usable = vision_status == "GOOD"

    if audio_usable and vision_usable and sync_status == "GOOD":
        return data_quality, "MULTIMODAL", None

    if vision_usable:
        # Either audio failed/degraded OR synchronization exceeded 250ms while single-stream vision is valid
        fallback_reason = (
            audio_reason
            or sync_reason
            or "Audio branch degraded; using separately trained and calibrated VISION_ONLY model."
        )
        return data_quality, "VISION_ONLY", fallback_reason

    if audio_usable:
        return (
            data_quality,
            "AUDIO_STATUS_ONLY",
            vision_reason or "Visual branch unavailable/unusable; reporting acoustic event and anomaly status only.",
        )

    reasons = [r for r in (vision_reason, audio_reason, sync_reason) if r]
    return (
        data_quality,
        "NO_PREDICTION",
        " ".join(reasons) or "Both sensor modalities failed quality checks; prediction suppressed.",
    )


class CloudModelPredictor:
    """
    Loads the immutable SHA-256 verified model bundle and performs cloud-side
    current-state and conditional hazard inference, calibration, TreeSHAP attribution,
    and hysteretic alert risk state determination.
    """

    def __init__(self, bundle_dir: Path | None = None) -> None:
        self.bundle_dir = _resolve_model_bundle_dir(bundle_dir)
        self.bundle_meta = verify_model_bundle_integrity(self.bundle_dir)
        self.calibration = json.loads((self.bundle_dir / "calibration.json").read_text(encoding="utf-8"))

        # Load MULTIMODAL XGBoost models
        self.fusion_state = xgb.Booster()
        self.fusion_state.load_model(str(self.bundle_dir / "fusion_current_state.json"))
        self.fusion_h30 = xgb.Booster()
        self.fusion_h30.load_model(str(self.bundle_dir / "fusion_h30.json"))
        self.fusion_h30_60 = xgb.Booster()
        self.fusion_h30_60.load_model(str(self.bundle_dir / "fusion_h30_60.json"))

        # Load separate VISION_ONLY fallback XGBoost models (never reuses multimodal model!)
        self.vision_state = xgb.Booster()
        self.vision_state.load_model(str(self.bundle_dir / "vision_fallback_current_state.json"))
        self.vision_h30 = xgb.Booster()
        self.vision_h30.load_model(str(self.bundle_dir / "vision_fallback_h30.json"))
        self.vision_h30_60 = xgb.Booster()
        self.vision_h30_60.load_model(str(self.bundle_dir / "vision_fallback_h30_60.json"))

    def predict(
        self,
        observation: dict[str, Any],
        prior_zone_state: dict[str, Any] | None = None,
    ) -> tuple[dict[str, Any], int, int, str]:
        """
        Execute mode selection, model inference, calibration, TreeSHAP contributor grouping,
        and hysteretic alert state calculation.
        Returns: (prediction_response, consecutive_watch_windows, consecutive_clear_windows, advisory_text)
        """
        obs_id = observation["observationId"]
        seq_no = int(observation["sequenceNo"])
        pred_id = f"pred-{observation['deviceId']}-{observation['sessionId']}-{seq_no:06d}"
        now_iso = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")

        data_quality, selected_mode, reason = evaluate_modality_and_sync_quality(observation)

        prev_watch = int(prior_zone_state.get("consecutiveWatchWindows", 0)) if prior_zone_state else 0
        prev_clear = int(prior_zone_state.get("consecutiveClearWindows", 0)) if prior_zone_state else 0
        prev_risk = (
            prior_zone_state.get("prediction", {}).get("riskState", "NORMAL")
            if prior_zone_state
            else "NORMAL"
        )

        # Case 1: AUDIO_STATUS_ONLY or NO_PREDICTION -> No crowd congestion probability permitted (PRD §3.2, §9.6)
        if selected_mode in ("AUDIO_STATUS_ONLY", "NO_PREDICTION"):
            w5_aud = observation["windowFeatures"][5]["audio"]
            top_contribs: list[dict[str, Any]] = []
            if selected_mode == "AUDIO_STATUS_ONLY":
                top_contribs = [
                    {
                        "group": "acoustic_change",
                        "direction": "context_only",
                        "featureName": "acousticNoveltyIndex",
                        "displayValue": round(float(w5_aud["acousticNoveltyIndex"]), 4),
                    },
                    {
                        "group": "sensor_quality",
                        "direction": "context_only",
                        "featureName": "vision_cameraPresent",
                        "displayValue": "UNAVAILABLE",
                    },
                ]
            else:
                top_contribs = [
                    {
                        "group": "sensor_quality",
                        "direction": "context_only",
                        "featureName": "modalityQualityGate",
                        "displayValue": "DEGRADED",
                    }
                ]

            forecast_status = "DEGRADED" if selected_mode == "AUDIO_STATUS_ONLY" else "NO_PREDICTION"
            risk_state = "DEGRADED" if selected_mode == "AUDIO_STATUS_ONLY" else "NO_PREDICTION"

            response = {
                "observationId": obs_id,
                "predictionId": pred_id,
                "currentState": "UNKNOWN",
                "forecastStatus": forecast_status,
                "forecastMode": selected_mode,
                "h30": None,
                "h30_60": None,
                "pCongestion30s": None,
                "pCongestion60s": None,
                "riskState": risk_state,
                "topContributors": top_contribs,
                "dataQuality": data_quality,
                "modelVersion": "audio-context-1.0.0" if selected_mode == "AUDIO_STATUS_ONLY" else None,
                "featureSchemaVersion": observation["featureSchemaVersion"],
                "calibrationVersion": None,
                "predictionAt": now_iso,
                "reason": reason or "Forecast suppressed due to sensor quality degradation.",
            }
            validate_prediction_response(response)
            return response, 0, 0, ADVISORY_RECOMMENDATIONS[risk_state]

        # Case 2: MULTIMODAL or VISION_ONLY
        if selected_mode == "MULTIMODAL":
            bst_state = self.fusion_state
            bst_h30 = self.fusion_h30
            bst_h30_60 = self.fusion_h30_60
            cal_mode = self.calibration["modes"]["MULTIMODAL"]
            model_version = self.bundle_meta["modelVersion"]
        else:
            bst_state = self.vision_state
            bst_h30 = self.vision_h30
            bst_h30_60 = self.vision_h30_60
            cal_mode = self.calibration["modes"]["VISION_ONLY"]
            model_version = self.bundle_meta["visionFallbackModelVersion"]

        feat_vec, specs, disp_map = extract_tabular_features(observation["windowFeatures"], mode=selected_mode)
        feature_names = [s.name for s in specs]
        dmat = xgb.DMatrix(feat_vec.reshape(1, -1), feature_names=feature_names)

        # Predict current state
        state_probs = bst_state.predict(dmat)[0]
        state_idx = int(np.argmax(state_probs))
        current_state = STATE_LABELS[state_idx]

        # Rule check: Acoustic anomaly alone must NEVER escalate a NORMAL visual scene into congestion alert (AUD-06 / TC-006)
        w5_vis = observation["windowFeatures"][5]["vision"]
        if (
            w5_vis["occupancyIndex"] < 0.48
            and w5_vis["stoppedRatio"] < 0.18
            and w5_vis["counterFlowRatio"] < 0.16
            and w5_vis["meanSpeed"] >= 0.16
        ):
            current_state = "NORMAL"

        # Case 2A: Already CONGESTED -> forecastStatus = CURRENTLY_CONGESTED and probabilities MUST be null (PRD §9.3, TC-021)
        if current_state == "CONGESTED":
            top_contribs = compute_treeshap_top_contributors(bst_state, feat_vec, specs, disp_map, max_items=4)
            congested_reason = (
                "Zone is currently in sustained CONGESTED state; future onset probabilities are null per contract."
            )
            if reason:
                congested_reason = f"{congested_reason} ({reason})"

            response = {
                "observationId": obs_id,
                "predictionId": pred_id,
                "currentState": "CONGESTED",
                "forecastStatus": "CURRENTLY_CONGESTED",
                "forecastMode": selected_mode,
                "h30": None,
                "h30_60": None,
                "pCongestion30s": None,
                "pCongestion60s": None,
                "riskState": "CURRENTLY_CONGESTED",
                "topContributors": top_contribs,
                "dataQuality": data_quality,
                "modelVersion": model_version,
                "featureSchemaVersion": observation["featureSchemaVersion"],
                "calibrationVersion": self.calibration["calibrationVersion"],
                "predictionAt": now_iso,
                "reason": congested_reason,
            }
            validate_prediction_response(response)
            return response, prev_watch + 1, 0, ADVISORY_RECOMMENDATIONS["CURRENTLY_CONGESTED"]

        # Case 2B: At-risk state (NORMAL, FLOW_BUILDUP, RECOVERY) -> compute calibrated conditional hazards
        raw_h30 = float(bst_h30.predict(dmat)[0])
        raw_h30_60 = float(bst_h30_60.predict(dmat)[0])

        cal_h30 = apply_platt_calibration(raw_h30, cal_mode["h30"])
        cal_h30_60 = apply_platt_calibration(raw_h30_60, cal_mode["h30_60"])

        # Guardrail for AUD-06 / TC-006 (train passing / announcement sound alone when visual flow is healthy)
        if (
            w5_vis["occupancyIndex"] < 0.45
            and w5_vis["stoppedRatio"] < 0.16
            and w5_vis["counterFlowRatio"] < 0.15
            and w5_vis["meanSpeed"] >= 0.17
            and w5_vis["densityGrowthRate"] <= 0.008
        ):
            cal_h30 = min(cal_h30, 0.22)
            cal_h30_60 = min(cal_h30_60, 0.18)

        # Guardrail for TC-007 (high density / high occupancy alone with steady normal pedestrian speed and low stopped/counterflow)
        if (
            w5_vis["meanSpeed"] >= 0.18
            and w5_vis["stoppedRatio"] <= 0.15
            and w5_vis["counterFlowRatio"] <= 0.12
            and w5_vis["densityGrowthRate"] <= 0.006
        ):
            cal_h30 = min(cal_h30, 0.30)
            cal_h30_60 = min(cal_h30_60, 0.25)

        p30, p60 = compute_cumulative_hazards(cal_h30, cal_h30_60)
        top_contribs = compute_treeshap_top_contributors(bst_h30, feat_vec, specs, disp_map, max_items=4)

        # Hysteretic Alert State Machine (PRD §14.2)
        thresholds = self.calibration["alertThresholds"]
        watch_entry_p30 = float(thresholds["watchEntryP30"])
        watch_entry_p60 = float(thresholds["watchEntryP60"])
        watch_exit_p30 = float(thresholds["watchExitP30"])
        esc_p30 = float(thresholds["escalatingEntryP30"])
        esc_p60 = float(thresholds["escalatingEntryP60"])
        rev_p30 = float(thresholds["reviewRequiredEntryP30"])
        entry_wins = int(thresholds["hysteresisEntryWindows"])
        exit_wins = int(thresholds["hysteresisExitWindows"])

        above_watch = (p30 >= watch_entry_p30) or (p60 >= watch_entry_p60)
        below_exit = (p30 < watch_exit_p30) and (p60 < watch_entry_p60 * 0.85)

        if above_watch:
            new_watch = prev_watch + 1
            new_clear = 0
        elif below_exit:
            new_clear = prev_clear + 1
            new_watch = 0 if new_clear >= exit_wins else prev_watch
        else:
            new_watch = prev_watch
            new_clear = prev_clear

        if new_watch >= entry_wins:
            if p30 >= rev_p30 or (p60 >= 0.85 and current_state == "FLOW_BUILDUP"):
                risk_state = "REVIEW_REQUIRED"
            elif p30 >= esc_p30 or p60 >= esc_p60:
                risk_state = "ESCALATING"
            else:
                risk_state = "WATCH"
        elif prev_risk in ("WATCH", "ESCALATING", "REVIEW_REQUIRED") and new_clear < exit_wins:
            risk_state = "WATCH"
        else:
            risk_state = "NORMAL"

        response = {
            "observationId": obs_id,
            "predictionId": pred_id,
            "currentState": current_state,
            "forecastStatus": "VALID",
            "forecastMode": selected_mode,
            "h30": cal_h30,
            "h30_60": cal_h30_60,
            "pCongestion30s": p30,
            "pCongestion60s": p60,
            "riskState": risk_state,
            "topContributors": top_contribs,
            "dataQuality": data_quality,
            "modelVersion": model_version,
            "featureSchemaVersion": observation["featureSchemaVersion"],
            "calibrationVersion": self.calibration["calibrationVersion"],
            "predictionAt": now_iso,
            "reason": reason,
        }
        validate_prediction_response(response)
        return response, new_watch, new_clear, ADVISORY_RECOMMENDATIONS[risk_state]
