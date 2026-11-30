"""
SONICFLOW — Deterministic Temporal & Cross-Modal Feature Vector Builder.

Transforms 6 ordered five-second window objects (windowFeatures[0..5]) into
fixed, named tabular feature vectors for:
- MULTIMODAL (Experiment C — Primary Fused Model)
- VISION_ONLY (Experiment A — Dedicated Vision Fallback Model; never touches audio)
- AUDIO_ONLY (Experiment B — Modality Ablation Benchmark)
- MULTIMODAL_NO_INTERACTIONS (Experiment D — Ablation Diagnostic without Cross-Modal Terms)
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np


@dataclass(frozen=True)
class FeatureSpec:
    name: str
    group: str  # One of: visual_flow, acoustic_change, cross_modal_interaction, temporal_trend, sensor_quality


VISION_MOTION_KEYS = [
    "personCountEstimate",
    "occupancyIndex",
    "meanSpeed",
    "stoppedRatio",
    "counterFlowRatio",
    "flowInRate",
    "flowOutRate",
    "densityGrowthRate",
    "opticalFlowMean",
    "opticalFlowVariance",
]

VISION_TREND_KEYS = [
    "occupancyIndex",
    "meanSpeed",
    "stoppedRatio",
    "counterFlowRatio",
    "flowInRate",
    "flowOutRate",
    "densityGrowthRate",
    "opticalFlowMean",
]

VISION_QUALITY_KEYS = [
    "detectionCoverage",
    "frameDropRatio",
    "blurProxy",
    "occlusionProxy",
]

AUDIO_EVENT_NAMES = [
    "walk_footsteps_48",
    "cheering_61",
    "applause_62",
    "chatter_63",
    "crowd_64",
    "hubbub_babble_65",
    "train_323",
    "train_whistle_324",
]

AUDIO_SPECTRAL_NAMES = [
    "rmsMean",
    "rmsStd",
    "centroidMean",
    "centroidStd",
    "fluxMean",
    "fluxStd",
]

AUDIO_QUALITY_KEYS = [
    "clippingRatio",
    "silenceRatio",
    "signalQualityProxy",
]

INTERACTION_KEYS = [
    "densityGrowthXAudioNovelty",
    "stoppedXCounterFlow",
    "crowdSoundXFlowSlowdown",
    "qualityAgreement",
]


def _linear_slope(values: list[float]) -> float:
    """Compute ordinary least-squares slope per 5-second step across 6 windows (t = 0..5)."""
    # For x = [0, 1, 2, 3, 4, 5], mean(x) = 2.5, sum((x - mean(x))^2) = 17.5
    x_centered = (-2.5, -1.5, -0.5, 0.5, 1.5, 2.5)
    num = sum(xc * float(v) for xc, v in zip(x_centered, values))
    return float(num / 17.5)


def _extract_vision_features(windows: list[dict[str, Any]]) -> tuple[list[float], list[FeatureSpec], dict[str, float]]:
    w5_vis = windows[5]["vision"]
    vals: list[float] = []
    specs: list[FeatureSpec] = []
    display_map: dict[str, float] = {}

    # 1. Current window (w5) vision motion features -> visual_flow
    for k in VISION_MOTION_KEYS:
        v = float(w5_vis[k])
        vals.append(v)
        specs.append(FeatureSpec(name=k, group="visual_flow"))
        display_map[k] = round(v, 4)

    # 2. 6-window temporal trend features -> temporal_trend
    for k in VISION_TREND_KEYS:
        series = [float(w["vision"][k]) for w in windows]
        delta = series[5] - series[4]
        mean_val = float(np.mean(series))
        std_val = float(np.std(series))
        slope_val = _linear_slope(series)

        for suffix, stat_v in (
            ("delta5s", delta),
            ("mean30s", mean_val),
            ("std30s", std_val),
            ("slope30s", slope_val),
        ):
            fname = f"{k}_{suffix}"
            vals.append(stat_v)
            specs.append(FeatureSpec(name=fname, group="temporal_trend"))
            display_map[fname] = round(stat_v, 4)

    # 3. Current window (w5) vision quality features -> sensor_quality
    w5_vq = w5_vis["quality"]
    for k in VISION_QUALITY_KEYS:
        v = float(w5_vq[k])
        vals.append(v)
        specs.append(FeatureSpec(name=f"vision_{k}", group="sensor_quality"))
        display_map[f"vision_{k}"] = round(v, 4)

    return vals, specs, display_map


def _extract_audio_features(windows: list[dict[str, Any]]) -> tuple[list[float], list[FeatureSpec], dict[str, float]]:
    w5_aud = windows[5]["audio"]
    vals: list[float] = []
    specs: list[FeatureSpec] = []
    display_map: dict[str, float] = {}

    # 1. PCA32 embeddings
    for i, v in enumerate(w5_aud["embeddingPca"]):
        fv = float(v)
        fname = f"audio_pca_{i:02d}"
        vals.append(fv)
        specs.append(FeatureSpec(name=fname, group="acoustic_change"))
        display_map[fname] = round(fv, 4)

    # 2. Embedding variation (8)
    for i, v in enumerate(w5_aud["embeddingVariation"]):
        fv = float(v)
        fname = f"audio_variation_{i:02d}"
        vals.append(fv)
        specs.append(FeatureSpec(name=fname, group="acoustic_change"))
        display_map[fname] = round(fv, 4)

    # 3. Frozen 8-class YAMNet event scores
    for name, v in zip(AUDIO_EVENT_NAMES, w5_aud["eventScores"]):
        fv = float(v)
        fname = f"event_{name}"
        vals.append(fv)
        specs.append(FeatureSpec(name=fname, group="acoustic_change"))
        display_map[fname] = round(fv, 4)

    # 4. MFCC mean (13) and std (13)
    for i, v in enumerate(w5_aud["mfccMeanStd"]):
        fv = float(v)
        kind = f"mfcc_mean_{i + 1:02d}" if i < 13 else f"mfcc_std_{i - 12:02d}"
        vals.append(fv)
        specs.append(FeatureSpec(name=kind, group="acoustic_change"))
        display_map[kind] = round(fv, 4)

    # 5. Spectral and energy (6)
    for name, v in zip(AUDIO_SPECTRAL_NAMES, w5_aud["spectralAndEnergy"]):
        fv = float(v)
        vals.append(fv)
        specs.append(FeatureSpec(name=name, group="acoustic_change"))
        display_map[name] = round(fv, 4)

    # 6. Calibrated site-relative acousticNoveltyIndex
    nov = float(w5_aud["acousticNoveltyIndex"])
    vals.append(nov)
    specs.append(FeatureSpec(name="acousticNoveltyIndex", group="acoustic_change"))
    display_map["acousticNoveltyIndex"] = round(nov, 4)

    # 7. Audio temporal summary over 6 windows
    novelty_series = [float(w["audio"]["acousticNoveltyIndex"]) for w in windows]
    crowd_sound_series = [
        float(np.mean([w["audio"]["eventScores"][3], w["audio"]["eventScores"][4], w["audio"]["eventScores"][5]]))
        for w in windows
    ]
    footstep_series = [float(w["audio"]["eventScores"][0]) for w in windows]
    train_series = [float(max(w["audio"]["eventScores"][6], w["audio"]["eventScores"][7])) for w in windows]
    rms_series = [float(w["audio"]["spectralAndEnergy"][0]) for w in windows]

    for series_name, series in (
        ("acousticNoveltyIndex", novelty_series),
        ("crowdSoundContext", crowd_sound_series),
        ("footstepsContext", footstep_series),
        ("trainNoiseContext", train_series),
        ("rmsEnergy", rms_series),
    ):
        delta = series[5] - series[4]
        mean_val = float(np.mean(series))
        std_val = float(np.std(series))
        slope_val = _linear_slope(series)
        for suffix, stat_v in (
            ("delta5s", delta),
            ("mean30s", mean_val),
            ("std30s", std_val),
            ("slope30s", slope_val),
        ):
            fname = f"{series_name}_{suffix}"
            vals.append(stat_v)
            specs.append(FeatureSpec(name=fname, group="temporal_trend"))
            display_map[fname] = round(stat_v, 4)

    # 8. Audio quality (3) -> sensor_quality
    w5_aq = w5_aud["quality"]
    for k in AUDIO_QUALITY_KEYS:
        v = float(w5_aq[k])
        vals.append(v)
        specs.append(FeatureSpec(name=f"audio_{k}", group="sensor_quality"))
        display_map[f"audio_{k}"] = round(v, 4)

    return vals, specs, display_map


def _extract_interaction_features(windows: list[dict[str, Any]]) -> tuple[list[float], list[FeatureSpec], dict[str, float]]:
    w5_int = windows[5]["interaction"]
    vals: list[float] = []
    specs: list[FeatureSpec] = []
    display_map: dict[str, float] = {}

    for k in INTERACTION_KEYS:
        v = float(w5_int[k])
        vals.append(v)
        specs.append(FeatureSpec(name=k, group="cross_modal_interaction"))
        display_map[k] = round(v, 5)

    for k in INTERACTION_KEYS:
        series = [float(w["interaction"][k]) for w in windows]
        delta = series[5] - series[4]
        mean_val = float(np.mean(series))
        slope_val = _linear_slope(series)
        for suffix, stat_v in (("delta5s", delta), ("mean30s", mean_val), ("slope30s", slope_val)):
            fname = f"{k}_{suffix}"
            vals.append(stat_v)
            specs.append(FeatureSpec(name=fname, group="cross_modal_interaction"))
            display_map[fname] = round(stat_v, 5)

    return vals, specs, display_map


def extract_tabular_features(
    window_features: list[dict[str, Any]],
    mode: str = "MULTIMODAL",
) -> tuple[np.ndarray, list[FeatureSpec], dict[str, float]]:
    """
    Build a 1-D numpy float64 feature vector, its ordered FeatureSpec metadata,
    and a raw display value dictionary from 6 ordered window feature dicts.

    Supported mode values:
    - "VISION_ONLY" (Experiment A & Runtime VISION_ONLY fallback)
    - "AUDIO_ONLY" (Experiment B)
    - "MULTIMODAL" (Experiment C & Runtime MULTIMODAL primary)
    - "MULTIMODAL_NO_INTERACTIONS" (Experiment D)
    """
    if len(window_features) != 6:
        raise ValueError(f"Expected exactly 6 windowFeatures, got {len(window_features)}")

    if mode == "VISION_ONLY":
        vals, specs, disp = _extract_vision_features(window_features)
        return np.asarray(vals, dtype=np.float64), specs, disp

    if mode == "AUDIO_ONLY":
        vals, specs, disp = _extract_audio_features(window_features)
        return np.asarray(vals, dtype=np.float64), specs, disp

    if mode in ("MULTIMODAL", "MULTIMODAL_NO_INTERACTIONS"):
        v_vals, v_specs, v_disp = _extract_vision_features(window_features)
        a_vals, a_specs, a_disp = _extract_audio_features(window_features)

        vals = list(v_vals) + list(a_vals)
        specs = list(v_specs) + list(a_specs)
        disp = {**v_disp, **a_disp}

        # Include syncErrorMs normalized quality indicator
        sync_ms = float(window_features[5]["syncErrorMs"])
        vals.append(sync_ms)
        specs.append(FeatureSpec(name="syncErrorMs", group="sensor_quality"))
        disp["syncErrorMs"] = round(sync_ms, 1)

        if mode == "MULTIMODAL":
            i_vals, i_specs, i_disp = _extract_interaction_features(window_features)
            vals.extend(i_vals)
            specs.extend(i_specs)
            disp.update(i_disp)

        return np.asarray(vals, dtype=np.float64), specs, disp

    raise ValueError(f"Unsupported feature extraction mode: {mode!r}")
