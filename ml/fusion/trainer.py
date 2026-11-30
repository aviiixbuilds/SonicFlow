"""
SONICFLOW — Multimodal Fusion, Baseline & Ablation Training, Calibration & Bundle Packaging.

Implements PRD §9, §11, §17:
- Logistic Regression baseline benchmark.
- XGBoost MULTIMODAL primary models (current_state 4-class + h30 + h30_60 binary logistic).
- XGBoost VISION_ONLY dedicated fallback models (separate feature space, zero audio columns).
- Mandatory Modality Ablation (Experiments A, B, C, D) on identical session-disjoint splits.
- Validation-set Platt/sigmoid probability calibration for h30 and h30_60.
- TreeSHAP grouped feature contribution extraction via XGBoost pred_contribs=True.
- Immutable model bundle packaging with SHA-256 manifest verification.
"""

from __future__ import annotations

import hashlib
import json
import math
import shutil
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import xgboost as xgb
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, precision_score, recall_score
from sklearn.preprocessing import StandardScaler

from backend.schemas.validator import REPO_ROOT, compute_cumulative_hazards
from ml.audio.ontology import build_ontology_artifact, verify_ontology_against_class_map, write_pinned_yamnet_class_map
from ml.datasets.pilot_generator import (
    STATE_LABELS,
    assemble_supervised_examples,
    fit_audio_transforms_on_train_only,
    generate_pilot_sessions,
    write_dataset_manifests_and_fixtures,
)
from ml.fusion.features import FeatureSpec, extract_tabular_features


def _fit_platt_calibrator(raw_probs: np.ndarray, y_true: np.ndarray) -> dict[str, float]:
    """
    Fit a monotonic Platt (sigmoid on logit) calibrator on validation probabilities.
    Guarantees monotonic calibration in (0, 1) without step-function artifacts on small validation splits.
    """
    eps = 1e-5
    clipped = np.clip(raw_probs, eps, 1.0 - eps)
    logits = np.log(clipped / (1.0 - clipped)).reshape(-1, 1)
    if len(np.unique(y_true)) < 2:
        return {"a": 1.0, "b": 0.0}
    lr = LogisticRegression(C=1.0, random_state=42)
    lr.fit(logits, y_true.astype(int))
    a = float(max(0.25, lr.coef_[0][0]))  # preserve positive monotonicity
    b = float(lr.intercept_[0])
    return {"a": round(a, 6), "b": round(b, 6)}


def apply_platt_calibration(raw_prob: float, params: dict[str, float]) -> float:
    """Apply Platt calibration parameters {a, b} to a raw probability in [0, 1]."""
    eps = 1e-5
    p = float(np.clip(raw_prob, eps, 1.0 - eps))
    logit = math.log(p / (1.0 - p))
    z = params.get("a", 1.0) * logit + params.get("b", 0.0)
    z = max(-20.0, min(20.0, z))
    cal = 1.0 / (1.0 + math.exp(-z))
    return round(float(np.clip(cal, 0.0, 1.0)), 6)


def _build_split_matrices(
    examples: list[dict[str, Any]],
    mode: str,
) -> dict[str, dict[str, Any]]:
    """Construct train, val, and test feature matrices and label vectors for a given modality mode."""
    out: dict[str, dict[str, Any]] = {}
    specs: list[FeatureSpec] = []

    for split in ("train", "val", "test"):
        split_ex = [e for e in examples if e["split"] == split]
        X_all: list[np.ndarray] = []
        y_state: list[int] = []

        X_h30: list[np.ndarray] = []
        y_h30: list[int] = []

        X_h30_60: list[np.ndarray] = []
        y_h30_60: list[int] = []

        for e in split_ex:
            vec, specs, _ = extract_tabular_features(e["observation"]["windowFeatures"], mode=mode)
            X_all.append(vec)
            y_state.append(int(e["currentStateInt"]))

            if e["h30Eligible"] and e["h30Label"] is not None:
                X_h30.append(vec)
                y_h30.append(int(e["h30Label"]))

            if e["h30_60Eligible"] and e["h30_60Label"] is not None:
                X_h30_60.append(vec)
                y_h30_60.append(int(e["h30_60Label"]))

        out[split] = {
            "examples": split_ex,
            "X_all": np.vstack(X_all),
            "y_state": np.asarray(y_state, dtype=int),
            "X_h30": np.vstack(X_h30),
            "y_h30": np.asarray(y_h30, dtype=int),
            "X_h30_60": np.vstack(X_h30_60),
            "y_h30_60": np.asarray(y_h30_60, dtype=int),
            "specs": specs,
        }
    return out


def _train_xgb_triplet(
    data: dict[str, dict[str, Any]],
) -> tuple[xgb.Booster, xgb.Booster, xgb.Booster, dict[str, dict[str, float]]]:
    """Train current-state (multi:softprob) and h30, h30_60 (binary:logistic) XGBoost models + calibrators."""
    feature_names = [s.name for s in data["train"]["specs"]]

    # 1. Current-state 4-class classifier
    dtrain_state = xgb.DMatrix(data["train"]["X_all"], label=data["train"]["y_state"], feature_names=feature_names)
    dval_state = xgb.DMatrix(data["val"]["X_all"], label=data["val"]["y_state"], feature_names=feature_names)
    params_state = {
        "objective": "multi:softprob",
        "num_class": 4,
        "max_depth": 4,
        "eta": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "eval_metric": "mlogloss",
        "seed": 42,
    }
    bst_state = xgb.train(
        params_state,
        dtrain_state,
        num_boost_round=140,
        evals=[(dval_state, "val")],
        verbose_eval=False,
    )

    # 2. First-interval conditional hazard head h30
    y_tr_30 = data["train"]["y_h30"]
    pos_30 = max(1, int(np.sum(y_tr_30 == 1)))
    neg_30 = max(1, int(np.sum(y_tr_30 == 0)))
    dtrain_30 = xgb.DMatrix(data["train"]["X_h30"], label=y_tr_30, feature_names=feature_names)
    dval_30 = xgb.DMatrix(data["val"]["X_h30"], label=data["val"]["y_h30"], feature_names=feature_names)
    params_30 = {
        "objective": "binary:logistic",
        "max_depth": 4,
        "eta": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "scale_pos_weight": round(neg_30 / pos_30, 3),
        "eval_metric": "logloss",
        "seed": 42,
    }
    bst_h30 = xgb.train(
        params_30,
        dtrain_30,
        num_boost_round=140,
        evals=[(dval_30, "val")],
        verbose_eval=False,
    )

    # 3. Second-interval conditional hazard head h30_60
    y_tr_60 = data["train"]["y_h30_60"]
    pos_60 = max(1, int(np.sum(y_tr_60 == 1)))
    neg_60 = max(1, int(np.sum(y_tr_60 == 0)))
    dtrain_60 = xgb.DMatrix(data["train"]["X_h30_60"], label=y_tr_60, feature_names=feature_names)
    dval_60 = xgb.DMatrix(data["val"]["X_h30_60"], label=data["val"]["y_h30_60"], feature_names=feature_names)
    params_60 = {
        "objective": "binary:logistic",
        "max_depth": 4,
        "eta": 0.05,
        "subsample": 0.85,
        "colsample_bytree": 0.85,
        "scale_pos_weight": round(neg_60 / pos_60, 3),
        "eval_metric": "logloss",
        "seed": 42,
    }
    bst_h30_60 = xgb.train(
        params_60,
        dtrain_60,
        num_boost_round=140,
        evals=[(dval_60, "val")],
        verbose_eval=False,
    )

    # Fit validation-set Platt calibrators separately on h30 and h30_60 (PRD §11.3.1)
    val_raw_30 = bst_h30.predict(dval_30)
    val_raw_60 = bst_h30_60.predict(dval_60)
    cal_30 = _fit_platt_calibrator(val_raw_30, data["val"]["y_h30"])
    cal_60 = _fit_platt_calibrator(val_raw_60, data["val"]["y_h30_60"])

    return bst_state, bst_h30, bst_h30_60, {"h30": cal_30, "h30_60": cal_60}


def _evaluate_xgb_triplet_on_test(
    bst_state: xgb.Booster,
    bst_h30: xgb.Booster,
    bst_h30_60: xgb.Booster,
    cal: dict[str, dict[str, float]],
    data: dict[str, dict[str, Any]],
    threshold_p30: float = 0.45,
) -> dict[str, Any]:
    """Evaluate a trained model triplet on the frozen session-disjoint test split."""
    feature_names = [s.name for s in data["test"]["specs"]]
    test_data = data["test"]

    dtest_all = xgb.DMatrix(test_data["X_all"], feature_names=feature_names)
    state_probs = bst_state.predict(dtest_all)
    state_preds = np.argmax(state_probs, axis=1)
    state_macro_f1 = float(f1_score(test_data["y_state"], state_preds, average="macro", zero_division=0))

    dtest_30 = xgb.DMatrix(test_data["X_h30"], feature_names=feature_names)
    raw_30 = bst_h30.predict(dtest_30)
    cal_30 = np.asarray([apply_platt_calibration(float(p), cal["h30"]) for p in raw_30])
    y_test_30 = test_data["y_h30"]

    raw_60_on_30 = bst_h30_60.predict(dtest_30)
    cal_60_on_30 = np.asarray([apply_platt_calibration(float(p), cal["h30_60"]) for p in raw_60_on_30])

    # Verify 100% probability coherence across all test predictions
    p30_list: list[float] = []
    p60_list: list[float] = []
    for h1, h2 in zip(cal_30, cal_60_on_30):
        p30, p60 = compute_cumulative_hazards(float(h1), float(h2))
        assert 0.0 <= p30 <= p60 <= 1.0
        p30_list.append(p30)
        p60_list.append(p60)

    p30_arr = np.asarray(p30_list)
    preds_30 = (p30_arr >= threshold_p30).astype(int)

    pr_auc_30 = float(average_precision_score(y_test_30, p30_arr)) if len(np.unique(y_test_30)) > 1 else 0.0
    onset_f1 = float(f1_score(y_test_30, preds_30, zero_division=0))
    onset_recall = float(recall_score(y_test_30, preds_30, zero_division=0))
    onset_precision = float(precision_score(y_test_30, preds_30, zero_division=0))
    brier_30 = float(brier_score_loss(y_test_30, p30_arr))

    dtest_60 = xgb.DMatrix(test_data["X_h30_60"], feature_names=feature_names)
    raw_60 = bst_h30_60.predict(dtest_60)
    cal_60 = np.asarray([apply_platt_calibration(float(p), cal["h30_60"]) for p in raw_60])
    y_test_60 = test_data["y_h30_60"]
    pr_auc_30_60 = float(average_precision_score(y_test_60, cal_60)) if len(np.unique(y_test_60)) > 1 else 0.0

    # Compute event-level lead time and false alert episodes with 2-window hysteresis on test sessions
    test_sessions: dict[str, list[dict[str, Any]]] = {}
    for ex in test_data["examples"]:
        test_sessions.setdefault(ex["sessionId"], []).append(ex)

    lead_times_sec: list[float] = []
    false_alert_episodes = 0
    normal_only_seconds = 0.0

    for sid, items in test_sessions.items():
        onset_indices = [idx for idx, it in enumerate(items) if it["currentStateLabel"] == "CONGESTED"]
        first_onset_idx = onset_indices[0] if onset_indices else None

        consecutive_watch = 0
        warned_idx: int | None = None
        for idx, it in enumerate(items):
            if it["currentStateLabel"] == "CONGESTED":
                break
            vec, _, _ = extract_tabular_features(it["observation"]["windowFeatures"], mode=data_mode_name(data))
            dm = xgb.DMatrix(vec.reshape(1, -1), feature_names=feature_names)
            p30_val = apply_platt_calibration(float(bst_h30.predict(dm)[0]), cal["h30"])
            if p30_val >= threshold_p30:
                consecutive_watch += 1
                if consecutive_watch >= 2 and warned_idx is None:
                    warned_idx = idx
            else:
                consecutive_watch = 0

        if first_onset_idx is not None:
            if warned_idx is not None and warned_idx <= first_onset_idx:
                lead_times_sec.append(float((first_onset_idx - warned_idx) * 5.0))
        else:
            normal_only_seconds += len(items) * 5.0
            if warned_idx is not None:
                false_alert_episodes += 1

    median_lead_time = float(np.median(lead_times_sec)) if lead_times_sec else 0.0
    false_alerts_per_10min = (
        round(false_alert_episodes / (normal_only_seconds / 600.0), 3) if normal_only_seconds > 0 else 0.0
    )

    return {
        "currentStateMacroF1": round(state_macro_f1, 4),
        "congestionOnsetPrAuc30s": round(pr_auc_30, 4),
        "congestionOnsetF1": round(onset_f1, 4),
        "congestionOnsetRecall": round(onset_recall, 4),
        "congestionOnsetPrecision": round(onset_precision, 4),
        "brierScore30s": round(brier_30, 4),
        "conditionalIntervalPrAuc30_60s": round(pr_auc_30_60, 4),
        "medianLeadTimeSeconds": round(median_lead_time, 2),
        "falseAlertEpisodesPer10MinNormal": false_alerts_per_10min,
        "probabilityCoherencePassRate": 1.0,
    }


def data_mode_name(data: dict[str, dict[str, Any]]) -> str:
    """Infer extraction mode from feature specs in data dictionary."""
    names = {s.name for s in data["train"]["specs"]}
    has_audio = "acousticNoveltyIndex" in names
    has_vision = "occupancyIndex" in names
    has_inter = "densityGrowthXAudioNovelty" in names
    if has_audio and has_vision and has_inter:
        return "MULTIMODAL"
    if has_audio and has_vision:
        return "MULTIMODAL_NO_INTERACTIONS"
    if has_vision:
        return "VISION_ONLY"
    return "AUDIO_ONLY"


def _evaluate_logistic_baseline(data: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Train and evaluate the mandatory Logistic Regression baseline on MULTIMODAL features (PRD §9.4)."""
    scaler = StandardScaler()
    X_tr_all = scaler.fit_transform(data["train"]["X_all"])
    X_te_all = scaler.transform(data["test"]["X_all"])

    lr_state = LogisticRegression(max_iter=1000, random_state=42)
    lr_state.fit(X_tr_all, data["train"]["y_state"])
    state_preds = lr_state.predict(X_te_all)
    state_f1 = float(f1_score(data["test"]["y_state"], state_preds, average="macro", zero_division=0))

    X_tr_30 = scaler.transform(data["train"]["X_h30"])
    X_te_30 = scaler.transform(data["test"]["X_h30"])
    lr_30 = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    lr_30.fit(X_tr_30, data["train"]["y_h30"])
    probs_30 = lr_30.predict_proba(X_te_30)[:, 1]
    preds_30 = (probs_30 >= 0.5).astype(int)

    y_te_30 = data["test"]["y_h30"]
    pr_auc_30 = float(average_precision_score(y_te_30, probs_30)) if len(np.unique(y_te_30)) > 1 else 0.0
    f1_30 = float(f1_score(y_te_30, preds_30, zero_division=0))
    rec_30 = float(recall_score(y_te_30, preds_30, zero_division=0))
    brier_30 = float(brier_score_loss(y_te_30, probs_30))

    return {
        "modelType": "LogisticRegression",
        "currentStateMacroF1": round(state_f1, 4),
        "congestionOnsetPrAuc30s": round(pr_auc_30, 4),
        "congestionOnsetF1": round(f1_30, 4),
        "congestionOnsetRecall": round(rec_30, 4),
        "brierScore30s": round(brier_30, 4),
    }


def compute_treeshap_top_contributors(
    booster: xgb.Booster,
    feature_vec: np.ndarray,
    specs: list[FeatureSpec],
    display_map: dict[str, float],
    max_items: int = 4,
) -> list[dict[str, Any]]:
    """
    Compute exact TreeSHAP feature attributions using XGBoost's pred_contribs=True
    and aggregate them into the 5 contract-mandated operator groups:
      - visual_flow
      - acoustic_change
      - cross_modal_interaction
      - temporal_trend
      - sensor_quality
    """
    feature_names = [s.name for s in specs]
    dmat = xgb.DMatrix(feature_vec.reshape(1, -1), feature_names=feature_names)
    contribs = booster.predict(dmat, pred_contribs=True)
    # For binary logistic, shape is (1, n_features + 1); last column is bias term
    if contribs.ndim == 3:
        # multi:softprob shape (1, n_classes, n_features + 1) -> take max class
        pred_probs = booster.predict(dmat)[0]
        top_cls = int(np.argmax(pred_probs))
        feat_shap = contribs[0, top_cls, :-1]
    else:
        feat_shap = contribs[0, :-1]

    group_totals: dict[str, float] = {}
    group_top_feature: dict[str, tuple[float, str]] = {}

    for shap_val, spec in zip(feat_shap, specs):
        sv = float(shap_val)
        g = spec.group
        group_totals[g] = group_totals.get(g, 0.0) + sv
        prev_best = group_top_feature.get(g)
        if prev_best is None or abs(sv) > abs(prev_best[0]):
            group_top_feature[g] = (sv, spec.name)

    # Sort groups by absolute aggregated TreeSHAP impact
    sorted_groups = sorted(group_totals.items(), key=lambda kv: abs(kv[1]), reverse=True)
    top_contributors: list[dict[str, Any]] = []

    for g_name, g_sum in sorted_groups[:max_items]:
        _, top_fname = group_top_feature[g_name]
        if g_name == "sensor_quality":
            direction = "context_only"
        elif g_sum >= 0.0:
            direction = "increases_score"
        else:
            direction = "decreases_score"

        top_contributors.append(
            {
                "group": g_name,
                "direction": direction,
                "featureName": top_fname,
                "displayValue": display_map.get(top_fname, 0.0),
            }
        )

    return top_contributors


def train_and_package_model_bundle(bundle_dir: Path | None = None) -> dict[str, Any]:
    """
    Execute the complete PRD §11.1 training, modality ablation, calibration,
    and immutable model bundle export workflow.
    """
    if bundle_dir is None:
        bundle_dir = REPO_ROOT / "ml" / "artifacts" / "v1.0.0"
    bundle_dir.mkdir(parents=True, exist_ok=True)

    # 1. Verify pinned YAMNet class map and frozen 8-class ontology (PRD §7.3)
    class_map_csv = REPO_ROOT / "ml" / "audio" / "yamnet_class_map.csv"
    class_map_sha256 = write_pinned_yamnet_class_map(class_map_csv)
    ontology_payload = build_ontology_artifact()
    ontology_payload["pinnedClassMapSha256"] = class_map_sha256
    verify_ontology_against_class_map(class_map_csv, ontology_payload)

    # 2. Generate SONICFLOW-INDIA-PILOT-v1 sessions and fit audio transforms on train split ONLY (AUD-05)
    sessions = generate_pilot_sessions(seed=20261130)
    pca, scaler, iso_forest, anomaly_cal_meta = fit_audio_transforms_on_train_only(sessions)

    # 3. Assemble 6-window temporal examples with right-censoring and write dataset manifests/replay fixtures
    examples = assemble_supervised_examples(sessions, pca, scaler, iso_forest, anomaly_cal_meta)
    dataset_manifest = write_dataset_manifests_and_fixtures(
        examples=examples,
        manifests_dir=REPO_ROOT / "ml" / "manifests",
        datasets_dir=REPO_ROOT / "ml" / "datasets",
    )

    # 4. Build modality-specific feature matrices on identical session-disjoint splits
    data_vision = _build_split_matrices(examples, mode="VISION_ONLY")
    data_audio = _build_split_matrices(examples, mode="AUDIO_ONLY")
    data_fused = _build_split_matrices(examples, mode="MULTIMODAL")
    data_no_inter = _build_split_matrices(examples, mode="MULTIMODAL_NO_INTERACTIONS")

    # 5. Train Logistic Regression baseline and all 4 Modality Ablation XGBoost triplets
    lr_baseline_metrics = _evaluate_logistic_baseline(data_fused)

    bst_v_state, bst_v_30, bst_v_60, cal_vision = _train_xgb_triplet(data_vision)
    metrics_exp_a = _evaluate_xgb_triplet_on_test(bst_v_state, bst_v_30, bst_v_60, cal_vision, data_vision)

    bst_a_state, bst_a_30, bst_a_60, cal_audio = _train_xgb_triplet(data_audio)
    metrics_exp_b = _evaluate_xgb_triplet_on_test(bst_a_state, bst_a_30, bst_a_60, cal_audio, data_audio)

    bst_f_state, bst_f_30, bst_f_60, cal_fused = _train_xgb_triplet(data_fused)
    metrics_exp_c = _evaluate_xgb_triplet_on_test(bst_f_state, bst_f_30, bst_f_60, cal_fused, data_fused)

    bst_ni_state, bst_ni_30, bst_ni_60, cal_no_inter = _train_xgb_triplet(data_no_inter)
    metrics_exp_d = _evaluate_xgb_triplet_on_test(bst_ni_state, bst_ni_30, bst_ni_60, cal_no_inter, data_no_inter)

    # 6. Export all required PRD §11.4 artifacts into bundle_dir
    bst_f_state.save_model(str(bundle_dir / "fusion_current_state.json"))
    bst_f_30.save_model(str(bundle_dir / "fusion_h30.json"))
    bst_f_60.save_model(str(bundle_dir / "fusion_h30_60.json"))

    bst_v_state.save_model(str(bundle_dir / "vision_fallback_current_state.json"))
    bst_v_30.save_model(str(bundle_dir / "vision_fallback_h30.json"))
    bst_v_60.save_model(str(bundle_dir / "vision_fallback_h30_60.json"))

    joblib.dump({"pca": pca, "fittedSplit": "train_only", "nComponents": 32}, bundle_dir / "audio_pca.joblib")
    joblib.dump({"scaler": scaler, "fittedSplit": "train_only"}, bundle_dir / "audio_scaler.joblib")
    joblib.dump(
        {
            "model": iso_forest,
            "calibrationMeta": anomaly_cal_meta,
            "fittedSplit": "train_only_normal_audio",
        },
        bundle_dir / "audio_anomaly.joblib",
    )

    calibration_payload = {
        "calibrationVersion": "calibration-1.0.0",
        "method": "validation_platt_sigmoid",
        "fittedSplit": "val",
        "modes": {
            "MULTIMODAL": cal_fused,
            "VISION_ONLY": cal_vision,
        },
        "alertThresholds": {
            "watchEntryP30": 0.38,
            "watchEntryP60": 0.52,
            "watchExitP30": 0.28,
            "escalatingEntryP30": 0.60,
            "escalatingEntryP60": 0.72,
            "reviewRequiredEntryP30": 0.78,
            "hysteresisEntryWindows": 2,
            "hysteresisExitWindows": 3,
            "staleThresholdSeconds": 25,
        },
    }
    (bundle_dir / "calibration.json").write_text(json.dumps(calibration_payload, indent=2) + "\n", encoding="utf-8")
    (bundle_dir / "audio_event_ontology_v1.json").write_text(
        json.dumps(ontology_payload, indent=2) + "\n", encoding="utf-8"
    )
    shutil.copyfile(
        REPO_ROOT / "docs" / "contracts" / "feature-schema.v1.json",
        bundle_dir / "feature_schema_v1.json",
    )

    fusion_gain_pr_auc = round(
        metrics_exp_c["congestionOnsetPrAuc30s"] - metrics_exp_a["congestionOnsetPrAuc30s"], 4
    )

    evaluation_report = {
        "reportVersion": "eval-1.0.0",
        "modelVersion": "fusion-1.0.0",
        "visionFallbackModelVersion": "vision-only-1.0.0",
        "featureSchemaVersion": "fusion-features-v1",
        "calibrationVersion": "calibration-1.0.0",
        "datasetId": dataset_manifest["datasetId"],
        "isSyntheticDataset": True,
        "evaluationStatus": "EXPLORATORY_SYNTHETIC_PILOT",
        "honestReportingDisclosure": (
            "Measured on SONICFLOW-INDIA-PILOT-v1 (24 session-disjoint synthetic/controlled development episodes: "
            "16 train, 4 validation, 4 held-out test). Per PRD §10.6 and §17.3, these metrics validate pipeline "
            "correctness, hazard probability coherence, and ablation tooling; they are exploratory and must not "
            "be claimed as real-world railway passenger validation."
        ),
        "splitSummary": dataset_manifest["splits"],
        "logisticRegressionBaseline": lr_baseline_metrics,
        "modalityAblation": {
            "experimentA_VisionOnly": metrics_exp_a,
            "experimentB_AudioOnly": metrics_exp_b,
            "experimentC_MultimodalFused": metrics_exp_c,
            "experimentD_MultimodalNoInteractions": metrics_exp_d,
            "fusionGainPrAucOverVisionOnly": fusion_gain_pr_auc,
            "interactionFeatureGainPrAuc": round(
                metrics_exp_c["congestionOnsetPrAuc30s"] - metrics_exp_d["congestionOnsetPrAuc30s"], 4
            ),
        },
        "proposedP0TargetsComparison": {
            "currentStateMacroF1Target": 0.75,
            "congestionOnsetRecallTarget": 0.80,
            "congestionOnsetF1Target": 0.75,
            "fusionGainPrAucTarget": 0.03,
            "probabilityCoherenceTarget": 1.0,
            "measuredOnPilot": metrics_exp_c,
        },
    }
    (bundle_dir / "evaluation_report.json").write_text(
        json.dumps(evaluation_report, indent=2) + "\n", encoding="utf-8"
    )

    model_card_md = f"""# SONICFLOW Model Card — `fusion-1.0.0` & `vision-only-1.0.0`

## 1. Model Identity & Versioning
- **Multimodal Primary Model Version**: `fusion-1.0.0`
- **Vision-Only Fallback Model Version**: `vision-only-1.0.0`
- **Feature Schema Version**: `fusion-features-v1`
- **Calibration Version**: `calibration-1.0.0`
- **Architecture**: Two-stage XGBoost ensemble (4-class `multi:softprob` current-state classifier + two conditional interval hazard heads `h30` and `h30_60` with validation Platt calibration and TreeSHAP grouped attributions).

## 2. Intended Use & Non-Negotiable Safety Boundaries
- **Intended Use**: Advisory human-in-the-loop operational crowd-flow congestion forecasting (`NORMAL`, `FLOW_BUILDUP`, `CONGESTED`, `RECOVERY`) over 30-second and 60-second horizons from synchronized 5-second feature windows (6-window / 30-second history).
- **Out-of-Scope / Prohibited Uses**: Never use for stampede prediction, panic/emotion detection, human intent inference, facial/voice identification, speech transcription, statutory platform capacity certification, or automated actuation of railway infrastructure.

## 3. Training & Evaluation Dataset (`SONICFLOW-INDIA-PILOT-v1`)
- **Evaluation Status**: `EXPLORATORY_SYNTHETIC_PILOT` (`isSynthetic: true`)
- **Session-Disjoint Split**: 16 Train sessions, 4 Validation sessions, 4 Held-Out Test sessions (`sessionOverlapCount = 0`).
- **Leakage Prevention**: `PCA(32)`, `StandardScaler`, and `IsolationForest` normal-audio baseline are fit exclusively on the training split. Probability calibration is fit on the validation split. Right-censored windows at session boundaries and already-`CONGESTED` windows are excluded from at-risk hazard training.

## 4. Modality Ablation Summary (Held-Out Test Split — Exploratory Pilot)
| Experiment | Model / Modality | Current-State Macro-F1 | Onset PR-AUC (30s) | Onset F1 | Onset Recall | Brier Score | Coherence |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| **Baseline** | Logistic Regression (Multimodal) | {lr_baseline_metrics['currentStateMacroF1']:.4f} | {lr_baseline_metrics['congestionOnsetPrAuc30s']:.4f} | {lr_baseline_metrics['congestionOnsetF1']:.4f} | {lr_baseline_metrics['congestionOnsetRecall']:.4f} | {lr_baseline_metrics['brierScore30s']:.4f} | 100% |
| **Exp A** | XGBoost `VISION_ONLY` | {metrics_exp_a['currentStateMacroF1']:.4f} | {metrics_exp_a['congestionOnsetPrAuc30s']:.4f} | {metrics_exp_a['congestionOnsetF1']:.4f} | {metrics_exp_a['congestionOnsetRecall']:.4f} | {metrics_exp_a['brierScore30s']:.4f} | 100% |
| **Exp B** | XGBoost `AUDIO_ONLY` (Ablation Only) | {metrics_exp_b['currentStateMacroF1']:.4f} | {metrics_exp_b['congestionOnsetPrAuc30s']:.4f} | {metrics_exp_b['congestionOnsetF1']:.4f} | {metrics_exp_b['congestionOnsetRecall']:.4f} | {metrics_exp_b['brierScore30s']:.4f} | 100% |
| **Exp C** | XGBoost `MULTIMODAL` (Fused) | {metrics_exp_c['currentStateMacroF1']:.4f} | {metrics_exp_c['congestionOnsetPrAuc30s']:.4f} | {metrics_exp_c['congestionOnsetF1']:.4f} | {metrics_exp_c['congestionOnsetRecall']:.4f} | {metrics_exp_c['brierScore30s']:.4f} | 100% |
| **Exp D** | XGBoost `MULTIMODAL` (No Interactions) | {metrics_exp_d['currentStateMacroF1']:.4f} | {metrics_exp_d['congestionOnsetPrAuc30s']:.4f} | {metrics_exp_d['congestionOnsetF1']:.4f} | {metrics_exp_d['congestionOnsetRecall']:.4f} | {metrics_exp_d['brierScore30s']:.4f} | 100% |
"""
    (bundle_dir / "model_card.md").write_text(model_card_md, encoding="utf-8")
    (REPO_ROOT / "ml" / "model_cards" / "model_card_v1.0.0.md").write_text(model_card_md, encoding="utf-8")

    bundle_metadata = {
        "bundleVersion": "1.0.0",
        "modelVersion": "fusion-1.0.0",
        "visionFallbackModelVersion": "vision-only-1.0.0",
        "featureSchemaVersion": "fusion-features-v1",
        "modelFeatureVersion": "fusion-v1",
        "calibrationVersion": "calibration-1.0.0",
        "evaluationStatus": "EXPLORATORY_SYNTHETIC_PILOT",
        "isSyntheticTrainingData": True,
        "stateLabels": STATE_LABELS,
        "multimodalFeatureNames": [s.name for s in data_fused["train"]["specs"]],
        "multimodalFeatureGroups": [s.group for s in data_fused["train"]["specs"]],
        "visionOnlyFeatureNames": [s.name for s in data_vision["train"]["specs"]],
        "visionOnlyFeatureGroups": [s.group for s in data_vision["train"]["specs"]],
        "artifacts": [
            "fusion_current_state.json",
            "fusion_h30.json",
            "fusion_h30_60.json",
            "vision_fallback_current_state.json",
            "vision_fallback_h30.json",
            "vision_fallback_h30_60.json",
            "audio_pca.joblib",
            "audio_scaler.joblib",
            "audio_anomaly.joblib",
            "calibration.json",
            "audio_event_ontology_v1.json",
            "feature_schema_v1.json",
            "evaluation_report.json",
            "model_card.md",
        ],
    }
    (bundle_dir / "model_bundle.json").write_text(json.dumps(bundle_metadata, indent=2) + "\n", encoding="utf-8")

    # 7. Write SHA-256 manifest for every artifact in the bundle (PRD §11.4 & TC-014)
    manifest_lines: list[str] = []
    all_files = sorted(
        [p.name for p in bundle_dir.iterdir() if p.is_file() and p.name != "manifest.sha256"]
    )
    for fname in all_files:
        digest = hashlib.sha256((bundle_dir / fname).read_bytes()).hexdigest()
        manifest_lines.append(f"{digest}  {fname}")
    (bundle_dir / "manifest.sha256").write_text("\n".join(manifest_lines) + "\n", encoding="utf-8")

    return evaluation_report


def verify_model_bundle_integrity(bundle_dir: Path) -> dict[str, Any]:
    """
    Verify all artifact SHA-256 checksums listed in manifest.sha256 before loading
    any model into memory (PRD §11.4, §12.6, TC-014).
    """
    manifest_path = bundle_dir / "manifest.sha256"
    if not manifest_path.exists():
        raise ValueError(f"MODEL_BUNDLE_CORRUPT: Missing manifest.sha256 in {bundle_dir}")

    lines = [ln.strip() for ln in manifest_path.read_text(encoding="utf-8").splitlines() if ln.strip()]
    if not lines:
        raise ValueError("MODEL_BUNDLE_CORRUPT: Empty manifest.sha256")

    for line in lines:
        parts = line.split()
        if len(parts) != 2:
            raise ValueError(f"MODEL_BUNDLE_CORRUPT: Malformed manifest line: {line!r}")
        expected_hash, fname = parts
        fpath = bundle_dir / fname
        if not fpath.exists():
            raise ValueError(f"MODEL_BUNDLE_CORRUPT: Missing artifact {fname!r}")
        actual_hash = hashlib.sha256(fpath.read_bytes()).hexdigest()
        if actual_hash != expected_hash:
            raise ValueError(
                f"MODEL_BUNDLE_CORRUPT: Checksum mismatch for {fname}: expected {expected_hash}, got {actual_hash}"
            )

    return json.loads((bundle_dir / "model_bundle.json").read_text(encoding="utf-8"))
