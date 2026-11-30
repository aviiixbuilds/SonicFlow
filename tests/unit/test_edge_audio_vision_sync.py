"""
SONICFLOW — Edge Audio (AUD-01..AUD-08), Visual (VIS-01..VIS-08),
Temporal Synchronization, 6-Window Context, and Raw-Media Privacy Tests
(TC-001..TC-010, TC-022).
"""

from __future__ import annotations

import json
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

from backend.inference_lambda.predictor import CloudModelPredictor
from backend.schemas.validator import REPO_ROOT, validate_feature_observation
from ml.audio.ontology import PROHIBITED_AUDIO_CONCEPTS, verify_ontology_against_class_map
from sonicflow_edge.agent import SonicFlowEdgeAgent, load_zone_config
from sonicflow_edge.audio.pipeline import (
    EXPECTED_PATCH_COUNT,
    EXPECTED_SAMPLES_5S,
    TARGET_SAMPLE_RATE,
    EdgeAudioFeatureExtractor,
    preprocess_audio_to_16khz_mono,
    segment_yamnet_patches,
)
from sonicflow_edge.features.context_buffer import SixWindowContextBuilder
from sonicflow_edge.mqtt.publisher import (
    EdgeMqttPublisher,
    PrivacyAndTopicFirewallError,
    assert_no_raw_media_in_payload,
)
from sonicflow_edge.vision.pipeline import (
    ByteTrackAssociator,
    DetectionBox,
    EdgeVisionFeatureExtractor,
    compute_ols_density_growth_rate,
    letterbox_resize_640,
    point_in_polygon,
)


def _make_synthetic_frames(count: int = 15, speed_dx: float = 0.02, opposing: bool = False) -> list[tuple[float, list[DetectionBox]]]:
    """Generate 15 sampled frames over 5.0s (3 FPS) with moving or stationary person detections."""
    frames: list[tuple[float, list[DetectionBox]]] = []
    direction = -1.0 if opposing else 1.0
    for f_idx in range(15):
        t_sec = round(f_idx / 3.0, 4)
        dets: list[DetectionBox] = []
        for p_idx in range(count):
            base_x = 0.22 + (p_idx % 8) * 0.07 + direction * speed_dx * f_idx
            base_y = 0.30 + (p_idx // 8) * 0.09 - direction * speed_dx * 0.5 * f_idx
            cx = float(np.clip(base_x, 0.15, 0.84))
            cy = float(np.clip(base_y, 0.20, 0.84))
            dets.append(DetectionBox(x1=cx - 0.02, y1=cy - 0.04, x2=cx + 0.02, y2=cy + 0.04, score=0.82))
        frames.append((t_sec, dets))
    return frames


def test_aud01_aud02_aud03_aud04_tc005_audio_preprocessing_and_features() -> None:
    """
    AUD-01: 16 kHz and 48 kHz stereo input preprocessing.
    AUD-02: 5.0-second window produces exactly 9 complete 0.96s patches at 0.48s hop.
    AUD-03: 1024-D per-patch YAMNet embedding compressed to 32 PCA values.
    AUD-04: All audio features present, finite, and within schema bounds.
    TC-005: Invalid sample rate rejected with UNSUPPORTED_SAMPLE_RATE.
    """
    rng = np.random.default_rng(101)
    # 5 seconds of 48 kHz stereo waveform
    stereo_48k = rng.normal(0.0, 0.15, size=(2, 48000 * 5))
    wave_16k, meta = preprocess_audio_to_16khz_mono(stereo_48k, 48000)
    assert meta["processedSampleRate"] == TARGET_SAMPLE_RATE
    assert meta["channels"] == 1
    assert wave_16k.shape == (EXPECTED_SAMPLES_5S,)

    patches = segment_yamnet_patches(wave_16k)
    assert len(patches) == EXPECTED_PATCH_COUNT
    for p in patches:
        assert p.shape == (15360,)

    extractor = EdgeAudioFeatureExtractor()
    aud_feat = extractor.extract_window_audio_features(wave_16k, TARGET_SAMPLE_RATE, microphone_present=True)
    assert len(aud_feat["embeddingPca"]) == 32
    assert len(aud_feat["embeddingVariation"]) == 8
    assert len(aud_feat["eventScores"]) == 8
    assert len(aud_feat["mfccMeanStd"]) == 26
    assert len(aud_feat["spectralAndEnergy"]) == 6
    assert 0.0 <= aud_feat["acousticNoveltyIndex"] <= 1.0
    assert aud_feat["quality"]["microphonePresent"] is True

    # TC-005: Wrong sample rate rejected
    with pytest.raises(ValueError, match="UNSUPPORTED_SAMPLE_RATE"):
        preprocess_audio_to_16khz_mono(wave_16k, 2000)


def test_aud05_aud08_leakage_and_no_speech_processing() -> None:
    """
    AUD-05: Verify PCA, scaler, and anomaly detector were fitted on train split only,
    and zero session overlap exists across train/val/test.
    AUD-08: Verify frozen YAMNet ontology and no speech/voice-ID/emotion concepts.
    """
    bundle_dir = REPO_ROOT / "ml" / "artifacts" / "v1.0.0"
    import joblib

    pca_meta = joblib.load(bundle_dir / "audio_pca.joblib")
    scaler_meta = joblib.load(bundle_dir / "audio_scaler.joblib")
    anom_meta = joblib.load(bundle_dir / "audio_anomaly.joblib")
    assert pca_meta["fittedSplit"] == "train_only"
    assert scaler_meta["fittedSplit"] == "train_only"
    assert anom_meta["fittedSplit"] == "train_only_normal_audio"

    manifest = json.loads((REPO_ROOT / "ml" / "manifests" / "dataset_manifest_v1.json").read_text())
    assert manifest["sessionOverlapCount"] == 0
    tr_s = set(manifest["splits"]["train"]["sessionIds"])
    va_s = set(manifest["splits"]["val"]["sessionIds"])
    te_s = set(manifest["splits"]["test"]["sessionIds"])
    assert tr_s.isdisjoint(va_s) and tr_s.isdisjoint(te_s) and va_s.isdisjoint(te_s)

    # AUD-08: Verify frozen 8-class YAMNet ontology and zero speech/emotion outputs
    csv_path = REPO_ROOT / "ml" / "audio" / "yamnet_class_map.csv"
    ontology = json.loads((bundle_dir / "audio_event_ontology_v1.json").read_text())
    assert verify_ontology_against_class_map(csv_path, ontology) is True
    for cls_entry in ontology["classes"]:
        assert cls_entry["name"].lower() not in PROHIBITED_AUDIO_CONCEPTS


def test_vis01_to_vis08_visual_pipeline_and_first_window_ols_density_growth() -> None:
    """
    VIS-01..VIS-08 & Part 4.2:
    - 640x640 letterbox resize
    - ByteTrack short-term association & 2.0-second tracklet expiration
    - Zone polygon filtering
    - Counter-flow ratio (dot <= -0.5) & Stopped ratio (>= 2.0s continuity)
    - First-window densityGrowthRate via OLS linear regression over frame timestamps (Part 4.2)
    - Uncalibrated speed unit (`image_diagonal_per_second`, never `m/s`)
    - THIRD_PARTY_NOTICES.md model license gate
    """
    dummy_720p = np.zeros((720, 1280, 3), dtype=np.uint8)
    canvas, meta = letterbox_resize_640(dummy_720p)
    assert canvas.shape == (640, 640, 3)
    assert meta["inputWidth"] == 640.0

    # ByteTrack 2.0s expiration check (VIS-02)
    tracker = ByteTrackAssociator()
    t0_tracks = tracker.update([DetectionBox(0.3, 0.3, 0.35, 0.4, 0.85)], frame_timestamp_sec=0.0)
    assert len(t0_tracks) == 1
    first_id = t0_tracks[0].track_id
    # After 2.5 seconds without association, tracklet must expire
    t_after_tracks = tracker.update([], frame_timestamp_sec=2.5)
    assert all(t.track_id != first_id for t in t_after_tracks)

    # First-window OLS regression check (Part 4.2)
    slope = compute_ols_density_growth_rate([0.0, 1.0, 2.0, 3.0, 4.0], [0.20, 0.22, 0.24, 0.26, 0.28])
    assert abs(slope - 0.02) <= 1e-6
    with pytest.raises(ValueError, match="INSUFFICIENT_FRAME_MEASUREMENTS"):
        compute_ols_density_growth_rate([0.0], [0.25])

    # Zone geometry, stoppedRatio (VIS-05), and counterFlowRatio (VIS-04)
    z_cfg = load_zone_config("demo-station-01", "platform-east")
    assert z_cfg["groundPlaneCalibrated"] is False
    assert z_cfg["speedUnit"] == "image_diagonal_per_second"  # VIS-07

    vis_ext = EdgeVisionFeatureExtractor(z_cfg)
    normal_frames = _make_synthetic_frames(count=16, speed_dx=0.015, opposing=False)
    vis_normal = vis_ext.extract_window_vision_features(normal_frames)
    assert vis_normal["counterFlowRatio"] < 0.20
    assert vis_normal["stoppedRatio"] < 0.20

    vis_ext.reset_session()
    opposing_frames = _make_synthetic_frames(count=18, speed_dx=0.018, opposing=True)
    vis_opposing = vis_ext.extract_window_vision_features(opposing_frames)
    assert vis_opposing["counterFlowRatio"] > 0.70

    vis_ext.reset_session()
    stopped_frames = _make_synthetic_frames(count=20, speed_dx=0.0005, opposing=False)
    vis_stopped = vis_ext.extract_window_vision_features(stopped_frames)
    assert vis_stopped["stoppedRatio"] > 0.80

    # VIS-08: THIRD_PARTY_NOTICES.md exists and documents YAMNet, RTMDet-tiny, ByteTrack, OpenCV
    notices = (REPO_ROOT / "THIRD_PARTY_NOTICES.md").read_text(encoding="utf-8")
    for required_term in ("YAMNet", "RTMDet-tiny", "ByteTrack", "Apache License 2.0", "MIT License"):
        assert required_term in notices


def test_tc001_tc002_tc003_tc004_tc006_tc007_tc008_tc009_tc010_tc022_edge_to_predictor() -> None:
    """
    End-to-end Edge Agent + CloudModelPredictor tests for:
    - TC-001: Warm six windows before publishing telemetry; state transitions to CAPTURING.
    - TC-002: Audio/video offset 100 ms -> MULTIMODAL accepted.
    - TC-003: Audio/video offset 500 ms -> Not MULTIMODAL; VISION_ONLY fallback.
    - TC-004: Missing window gap -> buffer resets to WARMING_UP; no zero-filled fused inference.
    - TC-006 / AUD-06: Train announcement only -> no standalone congestion alert.
    - TC-007: High density normal pedestrian flow -> not escalated solely by occupancy.
    - TC-008: Counter-flow + stopped ratio rise -> forecast responds and escalates.
    - TC-009 / AUD-07: Audio missing, vision valid -> VISION_ONLY mode using dedicated fallback bundle.
    - TC-010 / VIS-06: Vision missing, audio valid -> AUDIO_STATUS_ONLY with null congestion probabilities.
    - TC-022: Raw media network audit -> raw audio/video rejected by privacy firewall.
    """
    agent = SonicFlowEdgeAgent(
        station_id="demo-station-01",
        zone_id="platform-east",
        device_id="edge-01",
        session_id="session-tc001",
    )
    start_res = agent.start_session()
    assert start_res["agentState"] == "CAPTURING"

    rng = np.random.default_rng(77)
    base_dt = datetime(2026, 11, 30, 12, 0, 0, tzinfo=timezone.utc)
    wave = rng.normal(0.0, 0.08, size=(EXPECTED_SAMPLES_5S,))
    frames = _make_synthetic_frames(count=15, speed_dx=0.015, opposing=False)

    # TC-001: Windows 1..5 warm up without publishing telemetry
    for i in range(5):
        ws = (base_dt + timedelta(seconds=5 * i)).strftime("%Y-%m-%dT%H:%M:%SZ")
        we = (base_dt + timedelta(seconds=5 * (i + 1))).strftime("%Y-%m-%dT%H:%M:%SZ")
        res = agent.process_five_second_capture(
            window_start=ws,
            window_end=we,
            audio_waveform=wave,
            sampled_frames_detections=frames,
            audio_capture_start_sec=0.0,
            video_capture_start_sec=0.10,  # TC-002: 100 ms offset
        )
        assert res["bufferStatus"] == "WARMING_UP"
        assert res["telemetryPublished"] is False
        assert res["observation"] is None

    # Window 6 completes the 30s history and publishes valid MULTIMODAL telemetry (TC-001, TC-002)
    ws6 = (base_dt + timedelta(seconds=25)).strftime("%Y-%m-%dT%H:%M:%SZ")
    we6 = (base_dt + timedelta(seconds=30)).strftime("%Y-%m-%dT%H:%M:%SZ")
    res6 = agent.process_five_second_capture(
        window_start=ws6,
        window_end=we6,
        audio_waveform=wave,
        sampled_frames_detections=frames,
        audio_capture_start_sec=0.0,
        video_capture_start_sec=0.10,
    )
    assert res6["bufferStatus"] == "READY"
    assert res6["telemetryPublished"] is True
    obs = res6["observation"]
    assert obs["syncErrorMs"] == 100
    assert obs["modeCandidate"] == "MULTIMODAL"
    validate_feature_observation(obs)

    predictor = CloudModelPredictor()
    pred_mm, _, _, _ = predictor.predict(obs)
    assert pred_mm["forecastMode"] == "MULTIMODAL"
    assert pred_mm["forecastStatus"] == "VALID"
    assert pred_mm["modelVersion"] == "fusion-1.0.0"

    # TC-003: Audio/video offset 500 ms -> Not MULTIMODAL (falls back to VISION_ONLY)
    import copy

    obs_500ms = copy.deepcopy(obs)
    obs_500ms["syncErrorMs"] = 500
    for w in obs_500ms["windowFeatures"]:
        w["syncErrorMs"] = 500
    pred_500, _, _, _ = predictor.predict(obs_500ms)
    assert pred_500["forecastMode"] != "MULTIMODAL"
    assert pred_500["forecastMode"] == "VISION_ONLY"
    assert pred_500["modelVersion"] == "vision-only-1.0.0"

    # TC-004: Missing window gap -> buffer resets without zero-filling
    ws_gap = (base_dt + timedelta(seconds=40)).strftime("%Y-%m-%dT%H:%M:%SZ")  # 10s gap after 30s!
    we_gap = (base_dt + timedelta(seconds=45)).strftime("%Y-%m-%dT%H:%M:%SZ")
    res_gap = agent.process_five_second_capture(
        window_start=ws_gap,
        window_end=we_gap,
        audio_waveform=wave,
        sampled_frames_detections=frames,
    )
    assert res_gap["bufferStatus"] == "GAP_DETECTED_RESET"
    assert res_gap["telemetryPublished"] is False
    assert res_gap["observation"] is None

    # TC-006: Train announcement only -> high train sound & novelty, normal visual flow -> no congestion alert
    obs_train = copy.deepcopy(obs)
    for w in obs_train["windowFeatures"]:
        w["vision"]["occupancyIndex"] = 0.28
        w["vision"]["meanSpeed"] = 0.22
        w["vision"]["stoppedRatio"] = 0.05
        w["vision"]["counterFlowRatio"] = 0.04
        w["vision"]["densityGrowthRate"] = 0.001
        w["audio"]["eventScores"][6] = 0.92  # Train (323)
        w["audio"]["eventScores"][7] = 0.75  # Train whistle (324)
        w["audio"]["acousticNoveltyIndex"] = 0.89
    pred_train, _, _, _ = predictor.predict(obs_train)
    assert pred_train["currentState"] == "NORMAL"
    assert pred_train["riskState"] == "NORMAL"
    assert pred_train["pCongestion30s"] < 0.35

    # TC-007: High density (occupancyIndex=0.72) but normal steady flow -> not escalated solely by occupancy
    obs_dense_normal = copy.deepcopy(obs)
    for w in obs_dense_normal["windowFeatures"]:
        w["vision"]["occupancyIndex"] = 0.72
        w["vision"]["personCountEstimate"] = 47
        w["vision"]["meanSpeed"] = 0.21
        w["vision"]["stoppedRatio"] = 0.08
        w["vision"]["counterFlowRatio"] = 0.06
        w["vision"]["densityGrowthRate"] = 0.002
        w["audio"]["acousticNoveltyIndex"] = 0.25
    pred_dense_normal, _, _, _ = predictor.predict(obs_dense_normal)
    assert pred_dense_normal["riskState"] == "NORMAL"
    assert pred_dense_normal["pCongestion30s"] < 0.38

    # TC-008: Counter-flow + stopped ratio rise -> forecast responds
    obs_buildup = copy.deepcopy(obs)
    for idx, w in enumerate(obs_buildup["windowFeatures"]):
        p = (idx + 1) / 6.0
        w["vision"]["occupancyIndex"] = round(0.50 + 0.26 * p, 4)
        w["vision"]["meanSpeed"] = round(0.15 - 0.07 * p, 4)
        w["vision"]["stoppedRatio"] = round(0.22 + 0.28 * p, 4)
        w["vision"]["counterFlowRatio"] = round(0.20 + 0.25 * p, 4)
        w["vision"]["densityGrowthRate"] = round(0.014 + 0.008 * p, 5)
        w["audio"]["acousticNoveltyIndex"] = round(0.50 + 0.30 * p, 4)
        w["interaction"]["densityGrowthXAudioNovelty"] = round(
            w["vision"]["densityGrowthRate"] * w["audio"]["acousticNoveltyIndex"], 6
        )
        w["interaction"]["stoppedXCounterFlow"] = round(
            w["vision"]["stoppedRatio"] * w["vision"]["counterFlowRatio"], 6
        )
    pred_buildup, _, _, _ = predictor.predict(obs_buildup)
    assert pred_buildup["pCongestion30s"] > pred_dense_normal["pCongestion30s"]
    assert pred_buildup["pCongestion60s"] >= pred_buildup["pCongestion30s"]

    # TC-009: Audio missing, vision valid -> VISION_ONLY mode with separate vision-only model bundle
    obs_no_mic = copy.deepcopy(obs)
    for w in obs_no_mic["windowFeatures"]:
        w["audio"]["quality"]["microphonePresent"] = False
        w["audio"]["quality"]["signalQualityProxy"] = 0.0
    pred_vis_only, _, _, _ = predictor.predict(obs_no_mic)
    assert pred_vis_only["forecastMode"] == "VISION_ONLY"
    assert pred_vis_only["modelVersion"] == "vision-only-1.0.0"
    assert pred_vis_only["dataQuality"]["audio"] == "MISSING"
    assert pred_vis_only["reason"] is not None

    # TC-010: Vision missing, audio valid -> AUDIO_STATUS_ONLY with null congestion probabilities
    obs_no_cam = copy.deepcopy(obs)
    for w in obs_no_cam["windowFeatures"]:
        w["vision"]["quality"]["cameraPresent"] = False
        w["vision"]["quality"]["detectionCoverage"] = 0.0
    pred_aud_only, _, _, _ = predictor.predict(obs_no_cam)
    assert pred_aud_only["forecastMode"] == "AUDIO_STATUS_ONLY"
    assert pred_aud_only["pCongestion30s"] is None
    assert pred_aud_only["pCongestion60s"] is None
    assert pred_aud_only["h30"] is None
    assert pred_aud_only["h30_60"] is None
    assert pred_aud_only["reason"] is not None

    # TC-022: Raw media network audit -> firewall blocks raw media fields and cross-device topic publishing
    bad_payload = copy.deepcopy(obs)
    bad_payload["rawAudio"] = "base64-pcm-bytes"
    with pytest.raises(PrivacyAndTopicFirewallError):
        assert_no_raw_media_in_payload(bad_payload)

    pub = EdgeMqttPublisher("demo-station-01", "platform-east", "edge-01")
    with pytest.raises(PrivacyAndTopicFirewallError):
        pub.verify_topic_scope("sonicflow/v1/demo-station-01/platform-east/edge-02/telemetry", obs)
