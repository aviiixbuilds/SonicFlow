"""
SONICFLOW — Deterministic Multi-Session Pilot Dataset & Replay Fixture Generator
(`SONICFLOW-INDIA-PILOT-v1`).

Follows Master Engineering Execution Prompt §4.4 and PRD §10, §11.3:
- Explicitly marked as a synthetic/controlled development & replay dataset
  (`isSynthetic: True`, `evaluationStatus: "EXPLORATORY_SYNTHETIC_PILOT"`).
- Generates 24 independent recording sessions grouped strictly by session into:
  - Train split: 16 sessions (session-001 .. session-016)
  - Validation split: 4 sessions (session-017 .. session-020)
  - Held-out Test split: 4 sessions (session-021 .. session-024)
- Zero session leakage across splits.
- Implements right-censoring at clip boundaries and excludes already-CONGESTED
  windows from at-risk hazard training (PRD §11.3.1).
- Includes real-recording manifest validation for adding consented recordings.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.preprocessing import StandardScaler

from backend.schemas.validator import format_observation_id, validate_feature_observation

STATE_LABELS = ["NORMAL", "FLOW_BUILDUP", "CONGESTED", "RECOVERY"]
STATE_TO_INT = {s: i for i, s in enumerate(STATE_LABELS)}


@dataclass
class SessionWindowRecord:
    session_id: str
    station_id: str
    zone_id: str
    device_id: str
    split: str  # "train", "val", "test"
    scenario: str
    window_index: int
    window_start: str
    window_end: str
    raw_1024_embedding: np.ndarray
    raw_patch_std: np.ndarray
    event_scores: list[float]
    mfcc_mean_std: list[float]
    spectral_and_energy: list[float]
    audio_quality: dict[str, Any]
    vision_dict: dict[str, Any]
    sync_error_ms: int
    window_quality: str
    ground_truth_state: str
    is_congestion_onset: bool


def _ols_density_growth_rate(frame_times_sec: list[float], frame_occupancies: list[float]) -> float:
    """
    Compute ordinary least-squares slope of occupancyIndex vs time (in seconds)
    from valid frame-level measurements inside a single 5-second window (Part 4.2).
    """
    if len(frame_times_sec) < 2 or len(frame_times_sec) != len(frame_occupancies):
        raise ValueError("At least 2 valid frame measurements required for OLS densityGrowthRate")
    t = np.asarray(frame_times_sec, dtype=np.float64)
    y = np.asarray(frame_occupancies, dtype=np.float64)
    t_mean = float(np.mean(t))
    y_mean = float(np.mean(y))
    denom = float(np.sum((t - t_mean) ** 2))
    if denom <= 1e-12:
        raise ValueError("Degenerate frame timestamps in OLS densityGrowthRate")
    slope = float(np.sum((t - t_mean) * (y - y_mean)) / denom)
    return round(slope, 6)


def generate_pilot_sessions(seed: int = 20261130) -> list[list[SessionWindowRecord]]:
    """
    Generate 24 independent recording sessions (36 five-second windows = 3 minutes per session).
    Returns a list of 24 session window lists.
    """
    rng = np.random.default_rng(seed)
    zones = [
        ("demo-station-01", "platform-east", "edge-01"),
        ("demo-station-01", "fob-north-stairs", "edge-02"),
        ("demo-station-01", "concourse-gate-b", "edge-03"),
    ]
    scenarios = [
        "train_arrival_buildup_to_congestion",
        "counterflow_bottleneck_congestion",
        "normal_high_occupancy_flow",
        "environmental_disturbance_train_announcement",
    ]

    # Projection basis so 1024-D synthetic YAMNet embeddings have realistic low-rank + acoustic structure
    basis_crowd = rng.normal(0.0, 0.35, size=(1024,))
    basis_footsteps = rng.normal(0.0, 0.30, size=(1024,))
    basis_train = rng.normal(0.0, 0.40, size=(1024,))
    basis_ambient = rng.normal(0.0, 0.15, size=(1024,))

    all_sessions: list[list[SessionWindowRecord]] = []
    base_time = datetime(2026, 11, 30, 8, 0, 0, tzinfo=timezone.utc)

    for s_idx in range(24):
        session_num = s_idx + 1
        session_id = f"session-{session_num:03d}"
        if session_num <= 16:
            split = "train"
        elif session_num <= 20:
            split = "val"
        else:
            split = "test"

        station_id, zone_id, device_id = zones[s_idx % len(zones)]
        scenario = scenarios[s_idx % len(scenarios)]
        session_start = base_time + timedelta(minutes=15 * s_idx)

        n_windows = 36  # 180 seconds (36 x 5s windows)
        session_records: list[SessionWindowRecord] = []
        prev_occupancy: float | None = None

        # Determine onset window for congestion scenarios so every split has multiple onset episodes
        has_congestion = scenario in (
            "train_arrival_buildup_to_congestion",
            "counterflow_bottleneck_congestion",
        )
        onset_w = int(16 + (s_idx % 4) * 2) if has_congestion else -1
        recovery_w = onset_w + 6 if has_congestion else -1
        normal_again_w = recovery_w + 4 if has_congestion else -1

        for w in range(n_windows):
            w_start_dt = session_start + timedelta(seconds=5 * w)
            w_end_dt = w_start_dt + timedelta(seconds=5)
            w_start = w_start_dt.strftime("%Y-%m-%dT%H:%M:%SZ")
            w_end = w_end_dt.strftime("%Y-%m-%dT%H:%M:%SZ")

            is_onset = False
            if has_congestion:
                if w < onset_w - 6:
                    state = "NORMAL"
                    buildup_progress = 0.0
                elif w < onset_w:
                    state = "FLOW_BUILDUP"
                    # Progress from 0.15 to 0.95 over the 6 windows leading to onset
                    buildup_progress = float((w - (onset_w - 6) + 1) / 6.5)
                elif w < recovery_w:
                    state = "CONGESTED"
                    is_onset = w == onset_w
                    buildup_progress = 1.0
                elif w < normal_again_w:
                    state = "RECOVERY"
                    buildup_progress = 0.35
                else:
                    state = "NORMAL"
                    buildup_progress = 0.0
            else:
                state = "NORMAL"
                buildup_progress = 0.0

            # Simulate acoustic early indicators in multimodal buildup scenarios:
            # In railway platforms/stairs, vocal hubbub/crowd murmur and dense footsteps shift
            # 15-35s before full visual stall, while train announcement episodes have loud train/PA sound
            # without crowd flow breakdown.
            is_train_pass = (
                scenario == "environmental_disturbance_train_announcement" and 10 <= w <= 22
            ) or (scenario == "train_arrival_buildup_to_congestion" and (onset_w - 8) <= w <= (onset_w - 3))

            early_precursor = 0.0
            if has_congestion and (onset_w - 9) <= w < onset_w:
                early_precursor = float(np.clip(1.0 - (onset_w - w) / 10.0, 0.1, 0.95))

            # Visual features (with realistic single-modality ambiguity during normal high-occupancy vs early buildup)
            is_transient_visual_pause = (
                scenario == "normal_high_occupancy_flow" and (11 <= w <= 15 or 23 <= w <= 26)
            )
            if state == "NORMAL":
                base_occ = 0.56 if scenario == "normal_high_occupancy_flow" else 0.30
                pause_bump = 0.14 if is_transient_visual_pause else 0.0
                occ = float(np.clip(base_occ + pause_bump + 0.07 * early_precursor + rng.normal(0, 0.055), 0.10, 0.78))
                speed = float(np.clip(0.20 - 0.05 * pause_bump - 0.03 * early_precursor + rng.normal(0, 0.025), 0.08, 0.32))
                stopped = float(np.clip(0.08 + 0.16 * is_transient_visual_pause + 0.07 * early_precursor + rng.normal(0, 0.045), 0.01, 0.42))
                cflow = float(
                    np.clip(
                        (0.14 if scenario == "counterflow_bottleneck_congestion" else 0.06)
                        + 0.12 * is_transient_visual_pause
                        + 0.09 * early_precursor
                        + rng.normal(0, 0.04),
                        0.01,
                        0.45,
                    )
                )
                flow_in = float(np.clip(23.0 + 8.0 * is_transient_visual_pause + 9.0 * early_precursor + rng.normal(0, 3.0), 8.0, 50.0))
                flow_out = float(np.clip(22.0 + 3.0 * early_precursor + rng.normal(0, 2.8), 8.0, 45.0))
            elif state == "FLOW_BUILDUP":
                occ = float(np.clip(0.46 + 0.28 * buildup_progress + rng.normal(0, 0.055), 0.34, 0.85))
                speed = float(np.clip(0.17 - 0.08 * buildup_progress + rng.normal(0, 0.025), 0.05, 0.23))
                stopped = float(np.clip(0.17 + 0.28 * buildup_progress + rng.normal(0, 0.05), 0.08, 0.58))
                cflow = float(
                    np.clip(
                        (0.20 if scenario == "counterflow_bottleneck_congestion" else 0.12)
                        + 0.22 * buildup_progress
                        + rng.normal(0, 0.045),
                        0.06,
                        0.62,
                    )
                )
                flow_in = float(np.clip(29.0 + 12.0 * buildup_progress + rng.normal(0, 3.2), 18.0, 56.0))
                flow_out = float(np.clip(23.0 - 7.0 * buildup_progress + rng.normal(0, 2.5), 10.0, 32.0))
            elif state == "CONGESTED":
                occ = float(np.clip(0.84 + rng.normal(0, 0.025), 0.78, 0.96))
                speed = float(np.clip(0.038 + rng.normal(0, 0.008), 0.015, 0.065))
                stopped = float(np.clip(0.68 + rng.normal(0, 0.03), 0.55, 0.88))
                cflow = float(np.clip(0.42 + rng.normal(0, 0.03), 0.28, 0.68))
                flow_in = float(np.clip(34.0 + rng.normal(0, 2.0), 24.0, 48.0))
                flow_out = float(np.clip(9.5 + rng.normal(0, 1.2), 4.0, 15.0))
            else:  # RECOVERY
                occ = float(np.clip(0.54 + rng.normal(0, 0.03), 0.40, 0.68))
                speed = float(np.clip(0.14 + rng.normal(0, 0.015), 0.09, 0.22))
                stopped = float(np.clip(0.22 + rng.normal(0, 0.025), 0.12, 0.34))
                cflow = float(np.clip(0.14 + rng.normal(0, 0.02), 0.06, 0.25))
                flow_in = float(np.clip(18.0 + rng.normal(0, 1.5), 10.0, 26.0))
                flow_out = float(np.clip(32.0 + rng.normal(0, 2.0), 24.0, 44.0))

            person_count = int(round(occ * 65))

            # First window uses OLS linear regression over 15 sampled frames (3 FPS x 5s)
            if prev_occupancy is None:
                frame_times = [round(i / 3.0, 4) for i in range(15)]
                intra_slope = 0.004 if state == "FLOW_BUILDUP" else 0.001
                frame_occs = [
                    float(np.clip(occ - 2.5 * intra_slope + intra_slope * t + rng.normal(0, 0.001), 0.0, 1.0))
                    for t in frame_times
                ]
                density_growth = _ols_density_growth_rate(frame_times, frame_occs)
            else:
                density_growth = round((occ - prev_occupancy) / 5.0, 6)
            prev_occupancy = occ

            opt_flow_mean = round(float(np.clip(speed * 0.78 + rng.normal(0, 0.006), 0.01, 0.5)), 4)
            opt_flow_var = round(float(np.clip(0.015 + 0.05 * cflow + rng.normal(0, 0.003), 0.005, 0.15)), 4)

            vision_dict = {
                "personCountEstimate": max(0, person_count),
                "occupancyIndex": round(occ, 4),
                "meanSpeed": round(speed, 4),
                "stoppedRatio": round(stopped, 4),
                "counterFlowRatio": round(cflow, 4),
                "flowInRate": round(flow_in, 2),
                "flowOutRate": round(flow_out, 2),
                "densityGrowthRate": density_growth,
                "opticalFlowMean": opt_flow_mean,
                "opticalFlowVariance": opt_flow_var,
                "quality": {
                    "detectionCoverage": round(float(np.clip(0.93 - 0.08 * occ + rng.normal(0, 0.01), 0.72, 0.99)), 3),
                    "frameDropRatio": 0.01,
                    "blurProxy": round(float(np.clip(0.04 + rng.normal(0, 0.005), 0.01, 0.12)), 3),
                    "occlusionProxy": round(float(np.clip(0.08 + 0.22 * occ + rng.normal(0, 0.01), 0.05, 0.45)), 3),
                    "cameraPresent": True,
                },
            }

            # Acoustic features:
            # 8 classes: [48:Walk/footsteps, 61:Cheering, 62:Applause, 63:Chatter, 64:Crowd, 65:Hubbub/babble, 323:Train, 324:Train whistle]
            ambient_chatter_spike = (
                0.28 if (scenario == "environmental_disturbance_train_announcement" and 12 <= w <= 18) else 0.0
            )
            crowd_acoustic_intensity = float(
                np.clip(
                    0.20
                    + ambient_chatter_spike
                    + 0.36 * buildup_progress
                    + 0.30 * early_precursor
                    + (0.35 if state == "CONGESTED" else 0.0)
                    + rng.normal(0, 0.065),
                    0.08,
                    0.95,
                )
            )
            footstep_score = float(
                np.clip(0.24 + 0.28 * early_precursor + 0.20 * buildup_progress - 0.15 * (state == "CONGESTED") + rng.normal(0, 0.02), 0.05, 0.85)
            )
            train_score = float(np.clip((0.76 if is_train_pass else 0.12) + rng.normal(0, 0.03), 0.02, 0.96))
            whistle_score = float(np.clip((0.48 if is_train_pass else 0.03) + rng.normal(0, 0.02), 0.01, 0.85))

            event_scores = [
                round(footstep_score, 4),
                round(float(np.clip(0.02 + rng.uniform(0, 0.02), 0.0, 0.15)), 4),
                round(float(np.clip(0.02 + rng.uniform(0, 0.02), 0.0, 0.15)), 4),
                round(float(np.clip(crowd_acoustic_intensity * 0.85 + rng.normal(0, 0.02), 0.04, 0.94)), 4),
                round(float(np.clip(crowd_acoustic_intensity * 0.95 + rng.normal(0, 0.02), 0.05, 0.96)), 4),
                round(float(np.clip(crowd_acoustic_intensity * 0.90 + rng.normal(0, 0.02), 0.05, 0.95)), 4),
                round(train_score, 4),
                round(whistle_score, 4),
            ]

            raw_1024 = (
                basis_ambient
                + crowd_acoustic_intensity * basis_crowd
                + footstep_score * basis_footsteps
                + train_score * basis_train
                + rng.normal(0.0, 0.05, size=(1024,))
            )
            raw_patch_std = np.clip(
                np.abs(rng.normal(0.04 + 0.05 * crowd_acoustic_intensity + 0.04 * train_score, 0.008, size=(8,))),
                0.005,
                0.45,
            )

            mfcc_means = [
                round(float(-1.5 + 0.22 * i + 0.8 * crowd_acoustic_intensity + 0.4 * train_score + rng.normal(0, 0.04)), 4)
                for i in range(13)
            ]
            mfcc_stds = [
                round(float(0.35 + 0.04 * i + 0.25 * crowd_acoustic_intensity + 0.2 * train_score + rng.normal(0, 0.02)), 4)
                for i in range(13)
            ]
            mfcc_mean_std = mfcc_means + mfcc_stds

            rms_mean = round(float(np.clip(0.14 + 0.22 * crowd_acoustic_intensity + 0.28 * train_score + rng.normal(0, 0.01), 0.04, 0.85)), 4)
            rms_std = round(float(np.clip(0.02 + 0.04 * crowd_acoustic_intensity + 0.05 * train_score + rng.normal(0, 0.003), 0.005, 0.25)), 4)
            centroid_mean = round(float(1150.0 + 480.0 * crowd_acoustic_intensity + 650.0 * train_score + rng.normal(0, 25.0)), 2)
            centroid_std = round(float(95.0 + 45.0 * crowd_acoustic_intensity + 70.0 * train_score + rng.normal(0, 6.0)), 2)
            flux_mean = round(float(np.clip(0.05 + 0.08 * crowd_acoustic_intensity + 0.09 * train_score + rng.normal(0, 0.004), 0.01, 0.45)), 4)
            flux_std = round(float(np.clip(0.01 + 0.02 * crowd_acoustic_intensity + 0.025 * train_score + rng.normal(0, 0.002), 0.002, 0.15)), 4)

            spectral_and_energy = [rms_mean, rms_std, centroid_mean, centroid_std, flux_mean, flux_std]

            audio_quality = {
                "clippingRatio": round(float(0.02 if is_train_pass else 0.0), 4),
                "silenceRatio": 0.01,
                "signalQualityProxy": round(float(0.89 if is_train_pass else 0.94), 3),
                "microphonePresent": True,
            }

            session_records.append(
                SessionWindowRecord(
                    session_id=session_id,
                    station_id=station_id,
                    zone_id=zone_id,
                    device_id=device_id,
                    split=split,
                    scenario=scenario,
                    window_index=w,
                    window_start=w_start,
                    window_end=w_end,
                    raw_1024_embedding=raw_1024,
                    raw_patch_std=raw_patch_std,
                    event_scores=event_scores,
                    mfcc_mean_std=mfcc_mean_std,
                    spectral_and_energy=spectral_and_energy,
                    audio_quality=audio_quality,
                    vision_dict=vision_dict,
                    sync_error_ms=int(45 + (w % 4) * 12),
                    window_quality="GOOD",
                    ground_truth_state=state,
                    is_congestion_onset=is_onset,
                )
            )
        all_sessions.append(session_records)

    return all_sessions


def fit_audio_transforms_on_train_only(
    all_sessions: list[list[SessionWindowRecord]],
) -> tuple[PCA, StandardScaler, IsolationForest, dict[str, float]]:
    """
    Fit PCA(32), StandardScaler, and IsolationForest normal-audio anomaly baseline
    strictly on the training split (`split == "train"`) per PRD §7.4 & AUD-05.
    """
    train_embeddings: list[np.ndarray] = []
    train_normal_acoustic: list[np.ndarray] = []

    for sess in all_sessions:
        for rec in sess:
            if rec.split == "train":
                train_embeddings.append(rec.raw_1024_embedding)

    X_emb_train = np.vstack(train_embeddings)
    pca = PCA(n_components=32, random_state=42)
    pca.fit(X_emb_train)

    for sess in all_sessions:
        for rec in sess:
            if rec.split == "train" and rec.ground_truth_state == "NORMAL":
                pca_vec = pca.transform(rec.raw_1024_embedding.reshape(1, -1))[0]
                feat = np.concatenate(
                    [
                        pca_vec,
                        np.asarray(rec.event_scores, dtype=np.float64),
                        np.asarray(rec.mfcc_mean_std, dtype=np.float64),
                        np.asarray(rec.spectral_and_energy, dtype=np.float64),
                    ]
                )
                train_normal_acoustic.append(feat)

    X_norm_train = np.vstack(train_normal_acoustic)
    scaler = StandardScaler()
    X_norm_scaled = scaler.fit_transform(X_norm_train)

    iso_forest = IsolationForest(
        n_estimators=200,
        max_samples=min(256, len(X_norm_scaled)),
        contamination="auto",
        random_state=42,
    )
    iso_forest.fit(X_norm_scaled)

    # Calibrate raw decision_function scores on validation split to [0, 1] novelty index
    val_raw_scores: list[float] = []
    for sess in all_sessions:
        for rec in sess:
            if rec.split in ("train", "val"):
                pca_vec = pca.transform(rec.raw_1024_embedding.reshape(1, -1))[0]
                feat = np.concatenate(
                    [
                        pca_vec,
                        np.asarray(rec.event_scores, dtype=np.float64),
                        np.asarray(rec.mfcc_mean_std, dtype=np.float64),
                        np.asarray(rec.spectral_and_energy, dtype=np.float64),
                    ]
                ).reshape(1, -1)
                # Lower decision_function means more anomalous -> invert sign
                raw_novelty = float(-iso_forest.decision_function(scaler.transform(feat))[0])
                val_raw_scores.append(raw_novelty)

    q_min = float(np.percentile(val_raw_scores, 2))
    q_max = float(np.percentile(val_raw_scores, 98))
    calibration_meta = {"rawScoreMin": q_min, "rawScoreMax": max(q_min + 1e-4, q_max)}
    return pca, scaler, iso_forest, calibration_meta


def compute_calibrated_novelty(
    pca_vec: np.ndarray,
    event_scores: list[float],
    mfcc_mean_std: list[float],
    spectral_and_energy: list[float],
    scaler: StandardScaler,
    iso_forest: IsolationForest,
    calibration_meta: dict[str, float],
) -> float:
    """Convert raw Isolation Forest decision score into a validation-calibrated [0, 1] novelty index."""
    feat = np.concatenate(
        [
            pca_vec,
            np.asarray(event_scores, dtype=np.float64),
            np.asarray(mfcc_mean_std, dtype=np.float64),
            np.asarray(spectral_and_energy, dtype=np.float64),
        ]
    ).reshape(1, -1)
    raw_novelty = float(-iso_forest.decision_function(scaler.transform(feat))[0])
    lo = calibration_meta["rawScoreMin"]
    hi = calibration_meta["rawScoreMax"]
    scaled = (raw_novelty - lo) / (hi - lo)
    return round(float(np.clip(scaled, 0.0, 1.0)), 4)


def build_window_feature_dict(
    rec: SessionWindowRecord,
    pca: PCA,
    scaler: StandardScaler,
    iso_forest: IsolationForest,
    calibration_meta: dict[str, float],
) -> dict[str, Any]:
    """Build a schema-compliant windowFeatures item from a SessionWindowRecord."""
    pca_vec = pca.transform(rec.raw_1024_embedding.reshape(1, -1))[0]
    embedding_pca = [round(float(x), 5) for x in pca_vec.tolist()]
    embedding_var = [round(float(x), 5) for x in rec.raw_patch_std.tolist()]

    novelty = compute_calibrated_novelty(
        pca_vec=pca_vec,
        event_scores=rec.event_scores,
        mfcc_mean_std=rec.mfcc_mean_std,
        spectral_and_energy=rec.spectral_and_energy,
        scaler=scaler,
        iso_forest=iso_forest,
        calibration_meta=calibration_meta,
    )

    vis = rec.vision_dict
    density_growth = float(vis["densityGrowthRate"])
    stopped = float(vis["stoppedRatio"])
    cflow = float(vis["counterFlowRatio"])
    speed = float(vis["meanSpeed"])

    # Crowd sound context = mean of Chatter (index 3), Crowd (index 4), Hubbub (index 5)
    crowd_sound = float(np.mean([rec.event_scores[3], rec.event_scores[4], rec.event_scores[5]]))
    flow_slowdown = float(np.clip(1.0 - min(1.0, speed / 0.25), 0.0, 1.0))

    aud_q = float(rec.audio_quality["signalQualityProxy"]) if rec.audio_quality["microphonePresent"] else 0.0
    vis_q = float(vis["quality"]["detectionCoverage"]) if vis["quality"]["cameraPresent"] else 0.0
    quality_agreement = round(float(np.clip(min(aud_q, vis_q), 0.0, 1.0)), 4)

    interaction = {
        "densityGrowthXAudioNovelty": round(density_growth * novelty, 6),
        "stoppedXCounterFlow": round(float(np.clip(stopped * cflow, 0.0, 1.0)), 6),
        "crowdSoundXFlowSlowdown": round(float(np.clip(crowd_sound * flow_slowdown, 0.0, 1.0)), 6),
        "qualityAgreement": quality_agreement,
    }

    return {
        "windowStart": rec.window_start,
        "windowEnd": rec.window_end,
        "syncErrorMs": rec.sync_error_ms,
        "windowQuality": rec.window_quality,
        "audio": {
            "embeddingPca": embedding_pca,
            "embeddingVariation": embedding_var,
            "eventScores": rec.event_scores,
            "mfccMeanStd": rec.mfcc_mean_std,
            "spectralAndEnergy": rec.spectral_and_energy,
            "acousticNoveltyIndex": novelty,
            "quality": rec.audio_quality,
        },
        "vision": vis,
        "interaction": interaction,
    }


def assemble_supervised_examples(
    all_sessions: list[list[SessionWindowRecord]],
    pca: PCA,
    scaler: StandardScaler,
    iso_forest: IsolationForest,
    calibration_meta: dict[str, float],
) -> list[dict[str, Any]]:
    """
    Create 6-window temporal examples per session with strict right-censoring and
    at-risk eligibility per PRD §11.3.1.

    For decision window ending at index t (t >= 5):
    - 6-window context is windows [t-5 .. t] (30 seconds ending at t).
    - currentState label is ground_truth_state at window t.
    - First interval (t, t+30s] corresponds to windows [t+1 .. t+6] (6 five-second windows).
    - Second interval (t+30s, t+60s] corresponds to windows [t+7 .. t+12] (6 five-second windows).
    - Right-censoring:
      - If t + 6 >= len(session) and no onset occurred in available (t, end], h30_eligible = False (right-censored).
      - If ground_truth_state at t == "CONGESTED", excluded from both h30 and h30_60 at-risk hazard training.
      - For h30_60, only eligible if h30_eligible is True, h30_label == 0, and (either onset occurs in [t+7..t+12] or t + 12 < len(session)).
    """
    examples: list[dict[str, Any]] = []

    for sess in all_sessions:
        n_win = len(sess)
        win_dicts = [
            build_window_feature_dict(rec, pca, scaler, iso_forest, calibration_meta)
            for rec in sess
        ]

        for t in range(5, n_win):
            rec_t = sess[t]
            context_6 = win_dicts[t - 5 : t + 1]
            seq_no = t + 1  # sequenceNo starts at 6 for the first 6-window observation

            obs_payload = {
                "schemaVersion": "1.0",
                "eventType": "FEATURE_OBSERVATION",
                "featureSchemaVersion": "fusion-features-v1",
                "modelFeatureVersion": "fusion-v1",
                "observationId": format_observation_id(rec_t.device_id, rec_t.session_id, seq_no),
                "stationId": rec_t.station_id,
                "zoneId": rec_t.zone_id,
                "deviceId": rec_t.device_id,
                "sessionId": rec_t.session_id,
                "sequenceNo": seq_no,
                "windowStart": rec_t.window_start,
                "windowEnd": rec_t.window_end,
                "syncErrorMs": rec_t.sync_error_ms,
                "modeCandidate": "MULTIMODAL",
                "windowFeatures": context_6,
                "deviceSoftwareVersion": "edge-1.0.0",
            }
            # Every generated example is validated against the authoritative contract schema!
            validate_feature_observation(obs_payload)

            currently_congested = rec_t.ground_truth_state == "CONGESTED"

            # Interval 1: (t, t+30s] -> indices t+1 .. min(t+6, n_win-1)
            future_1 = sess[t + 1 : min(t + 7, n_win)]
            onset_in_1 = any(r.is_congestion_onset or r.ground_truth_state == "CONGESTED" for r in future_1)
            full_30s_observed = (t + 6) < n_win

            if currently_congested:
                h30_eligible = False
                h30_label = None
            elif onset_in_1:
                h30_eligible = True
                h30_label = 1
            elif full_30s_observed:
                h30_eligible = True
                h30_label = 0
            else:
                # Right-censored! Never mark incomplete future horizon as negative (PRD §11.3.1)
                h30_eligible = False
                h30_label = None

            # Interval 2: (t+30s, t+60s] -> indices t+7 .. min(t+12, n_win-1)
            future_2 = sess[t + 7 : min(t + 13, n_win)]
            onset_in_2 = any(r.is_congestion_onset or r.ground_truth_state == "CONGESTED" for r in future_2)
            full_60s_observed = (t + 12) < n_win

            if not h30_eligible or h30_label != 0:
                h30_60_eligible = False
                h30_60_label = None
            elif onset_in_2:
                h30_60_eligible = True
                h30_60_label = 1
            elif full_60s_observed:
                h30_60_eligible = True
                h30_60_label = 0
            else:
                # Right-censored for second interval!
                h30_60_eligible = False
                h30_60_label = None

            examples.append(
                {
                    "sessionId": rec_t.session_id,
                    "split": rec_t.split,
                    "scenario": rec_t.scenario,
                    "stationId": rec_t.station_id,
                    "zoneId": rec_t.zone_id,
                    "deviceId": rec_t.device_id,
                    "sequenceNo": seq_no,
                    "windowEnd": rec_t.window_end,
                    "currentStateLabel": rec_t.ground_truth_state,
                    "currentStateInt": STATE_TO_INT[rec_t.ground_truth_state],
                    "isCongestionOnsetAtT": rec_t.is_congestion_onset,
                    "h30Eligible": h30_eligible,
                    "h30Label": h30_label,
                    "h30_60Eligible": h30_60_eligible,
                    "h30_60Label": h30_60_label,
                    "observation": obs_payload,
                }
            )

    return examples


def write_dataset_manifests_and_fixtures(
    examples: list[dict[str, Any]],
    manifests_dir: Path,
    datasets_dir: Path,
) -> dict[str, Any]:
    """
    Persist dataset split manifest, replay fixtures, and annotation governance metadata.
    Verifies zero session overlap between train, val, and test splits.
    """
    manifests_dir.mkdir(parents=True, exist_ok=True)
    datasets_dir.mkdir(parents=True, exist_ok=True)

    sessions_by_split: dict[str, set[str]] = {"train": set(), "val": set(), "test": set()}
    scenarios_by_session: dict[str, str] = {}
    for ex in examples:
        sessions_by_split[ex["split"]].add(ex["sessionId"])
        scenarios_by_session[ex["sessionId"]] = ex["scenario"]

    # Strict session-disjoint split assertions
    assert sessions_by_split["train"].isdisjoint(sessions_by_split["val"])
    assert sessions_by_split["train"].isdisjoint(sessions_by_split["test"])
    assert sessions_by_split["val"].isdisjoint(sessions_by_split["test"])

    # Save replay fixtures for each scenario from held-out test sessions
    replay_fixtures_path = datasets_dir / "replay_sessions_pilot_v1.json"
    test_sessions: dict[str, list[dict[str, Any]]] = {}
    for ex in examples:
        if ex["split"] == "test":
            test_sessions.setdefault(ex["sessionId"], []).append(ex)

    replay_payload = {
        "datasetId": "SONICFLOW-INDIA-PILOT-v1",
        "isSynthetic": True,
        "evaluationStatus": "EXPLORATORY_SYNTHETIC_PILOT",
        "notice": (
            "Deterministic synthetic/controlled development and replay dataset. "
            "Never represent as real passenger footage or railway safety certification."
        ),
        "sessions": {
            sid: {
                "sessionId": sid,
                "scenario": items[0]["scenario"],
                "stationId": items[0]["stationId"],
                "zoneId": items[0]["zoneId"],
                "deviceId": items[0]["deviceId"],
                "split": items[0]["split"],
                "totalObservations": len(items),
                "observations": [it["observation"] for it in items],
                "groundTruthTimeline": [
                    {
                        "sequenceNo": it["sequenceNo"],
                        "windowEnd": it["windowEnd"],
                        "currentStateLabel": it["currentStateLabel"],
                        "h30Label": it["h30Label"],
                        "h30_60Label": it["h30_60Label"],
                    }
                    for it in items
                ],
            }
            for sid, items in sorted(test_sessions.items())
        },
    }
    replay_bytes = json.dumps(replay_payload, indent=2).encode("utf-8")
    replay_fixtures_path.write_bytes(replay_bytes)
    replay_sha256 = hashlib.sha256(replay_bytes).hexdigest()

    manifest = {
        "datasetId": "SONICFLOW-INDIA-PILOT-v1",
        "datasetVersion": "1.0.0",
        "createdAt": "2026-11-30T10:00:00Z",
        "isSynthetic": True,
        "evaluationStatus": "EXPLORATORY_SYNTHETIC_PILOT",
        "labelRubricVersion": "annotation-rubric-v1.0",
        "featureSchemaVersion": "fusion-features-v1",
        "splitPolicy": "session_disjoint_grouped_70_15_15",
        "sessionOverlapCount": 0,
        "totalSessions": sum(len(s) for s in sessions_by_split.values()),
        "totalSixWindowExamples": len(examples),
        "splits": {
            sp: {
                "sessionCount": len(sids),
                "sessionIds": sorted(sids),
                "exampleCount": sum(1 for e in examples if e["split"] == sp),
                "h30EligibleCount": sum(1 for e in examples if e["split"] == sp and e["h30Eligible"]),
                "h30PositiveCount": sum(1 for e in examples if e["split"] == sp and e["h30Label"] == 1),
                "h30_60EligibleCount": sum(1 for e in examples if e["split"] == sp and e["h30_60Eligible"]),
                "h30_60PositiveCount": sum(1 for e in examples if e["split"] == sp and e["h30_60Label"] == 1),
            }
            for sp, sids in sessions_by_split.items()
        },
        "replayFixturesFile": "ml/datasets/replay_sessions_pilot_v1.json",
        "replayFixturesSha256": replay_sha256,
        "publicAdjacentDatasets": [
            {
                "name": "DISCO",
                "intendedUse": "Auxiliary paired audio-visual crowd counting representation research only",
                "hasTemporalCongestionOnsetLabels": False,
            },
            {
                "name": "UCF-QNRF",
                "intendedUse": "Auxiliary still-image crowd density estimation only",
                "hasTemporalCongestionOnsetLabels": False,
            },
            {
                "name": "FSD50K",
                "intendedUse": "Auxiliary environmental sound-event pretraining/analysis only",
                "hasTemporalCongestionOnsetLabels": False,
            },
            {
                "name": "ShanghaiTech Campus",
                "intendedUse": "Adjacent visual motion research only after license review",
                "hasTemporalCongestionOnsetLabels": False,
            },
        ],
        "realRecordingConsentTemplate": {
            "requiresInformedParticipantConsent": True,
            "requiresSiteAuthorization": True,
            "rawMediaUploadProhibited": True,
            "twoIndependentAnnotatorsRequired": True,
        },
    }

    manifest_path = manifests_dir / "dataset_manifest_v1.json"
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest
