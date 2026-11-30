"""
SONICFLOW Edge Agent — 5-Second Window Aligner & Cross-Modal Interaction Builder.

Implements PRD §6.3, §9.1, §9.2, TC-002, TC-003:
- Assigns audio segments and sampled video frames to 5.0-second windows by capture timestamp.
- Computes syncErrorMs = abs(audio_capture_start_ms - video_capture_start_ms).
- If syncErrorMs > 250 ms, the window is never eligible for MULTIMODAL mode.
- Computes cross-modal interaction features:
  - densityGrowthXAudioNovelty
  - stoppedXCounterFlow
  - crowdSoundXFlowSlowdown
  - qualityAgreement
"""

from __future__ import annotations

from typing import Any

import numpy as np

from backend.schemas.validator import MULTIMODAL_MAX_SYNC_ERROR_MS, parse_iso_utc


def align_and_build_five_second_window(
    window_start: str,
    window_end: str,
    audio_features: dict[str, Any],
    vision_features: dict[str, Any],
    audio_capture_start_sec: float,
    video_capture_start_sec: float,
) -> dict[str, Any]:
    """
    Synchronize audio and visual 5-second window outputs and build a contract-valid
    windowFeatures item.
    """
    ws_dt = parse_iso_utc(window_start)
    we_dt = parse_iso_utc(window_end)
    duration = (we_dt - ws_dt).total_seconds()
    if abs(duration - 5.0) > 1e-3:
        raise ValueError(f"WINDOW_DURATION_INVALID: Expected 5.0s window, got {duration:.3f}s")

    sync_error_ms = int(round(abs(float(audio_capture_start_sec) - float(video_capture_start_sec)) * 1000.0))

    aq = audio_features["quality"]
    vq = vision_features["quality"]

    audio_ok = (
        bool(aq["microphonePresent"])
        and float(aq["clippingRatio"]) <= 0.25
        and float(aq["signalQualityProxy"]) >= 0.40
    )
    vision_ok = (
        bool(vq["cameraPresent"])
        and float(vq["detectionCoverage"]) >= 0.50
        and float(vq["occlusionProxy"]) <= 0.70
        and float(vq["frameDropRatio"]) <= 0.35
    )

    if audio_ok and vision_ok and sync_error_ms <= MULTIMODAL_MAX_SYNC_ERROR_MS:
        window_quality = "GOOD"
    elif audio_ok or vision_ok:
        window_quality = "DEGRADED"
    else:
        window_quality = "INVALID"

    density_growth = float(vision_features["densityGrowthRate"])
    stopped_ratio = float(vision_features["stoppedRatio"])
    counter_flow = float(vision_features["counterFlowRatio"])
    mean_speed = float(vision_features["meanSpeed"])

    novelty = float(audio_features["acousticNoveltyIndex"])
    ev_scores = audio_features["eventScores"]
    crowd_sound = float(np.mean([ev_scores[3], ev_scores[4], ev_scores[5]]))
    flow_slowdown = float(np.clip(1.0 - min(1.0, mean_speed / 0.25), 0.0, 1.0))

    aud_q_val = float(aq["signalQualityProxy"]) if aq["microphonePresent"] else 0.0
    vis_q_val = float(vq["detectionCoverage"]) if vq["cameraPresent"] else 0.0
    quality_agreement = round(float(np.clip(min(aud_q_val, vis_q_val), 0.0, 1.0)), 4)

    interaction = {
        "densityGrowthXAudioNovelty": round(density_growth * novelty, 6),
        "stoppedXCounterFlow": round(float(np.clip(stopped_ratio * counter_flow, 0.0, 1.0)), 6),
        "crowdSoundXFlowSlowdown": round(float(np.clip(crowd_sound * flow_slowdown, 0.0, 1.0)), 6),
        "qualityAgreement": quality_agreement,
    }

    return {
        "windowStart": window_start,
        "windowEnd": window_end,
        "syncErrorMs": max(0, sync_error_ms),
        "windowQuality": window_quality,
        "audio": audio_features,
        "vision": vision_features,
        "interaction": interaction,
    }
