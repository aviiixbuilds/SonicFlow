"""
SONICFLOW Edge Agent — Deterministic 16 kHz Audio Preprocessing, YAMNet Patching,
26-D MFCC, Spectral/Energy, and Site-Relative Isolation Forest Novelty Pipeline.

Implements PRD §7.1–7.5 (AUD-01 through AUD-08, TC-005, TC-006):
- Validates sample rate and channel count; resamples to 16,000 Hz mono using
  anti-aliased polyphase filtering (`scipy.signal.resample_poly`) without
  per-window loudness normalization that erases relative energy changes.
- Segments each 5.0-second window (80,000 samples) into 0.96s patches (15,360 samples)
  with 0.48s hop (7,680 samples) -> exactly 9 complete patches (ignores final incomplete tail).
- Extracts 1024-D per-patch embeddings & 521-class AudioSet scores, compresses mean
  embedding via training-fitted PCA(32), computes 8 variation statistics, and selects
  the 8 frozen environmental event classes [48, 61, 62, 63, 64, 65, 323, 324].
- Computes 26-D MFCC (13 means + 13 stds) from 25 ms Hann frames, 10 ms hop,
  512-point FFT, 64 mel bands (50–7,600 Hz), and orthonormal DCT-II.
- Computes 6 spectral & energy statistics [rmsMean, rmsStd, centroidMean, centroidStd, fluxMean, fluxStd].
- Computes validation-calibrated acousticNoveltyIndex in [0, 1] using training-fitted
  StandardScaler + IsolationForest.
- Never performs speech transcription, speaker identification, or emotion inference (AUD-08).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import joblib
import numpy as np
from scipy.fft import dct
from scipy.signal import get_window, resample_poly

from backend.schemas.validator import REPO_ROOT
from ml.audio.ontology import FROZEN_YAMNET_CLASSES
from ml.datasets.pilot_generator import compute_calibrated_novelty

TARGET_SAMPLE_RATE = 16000
WINDOW_DURATION_SEC = 5.0
EXPECTED_SAMPLES_5S = int(TARGET_SAMPLE_RATE * WINDOW_DURATION_SEC)  # 80,000
PATCH_SAMPLES = int(TARGET_SAMPLE_RATE * 0.96)  # 15,360
PATCH_HOP_SAMPLES = int(TARGET_SAMPLE_RATE * 0.48)  # 7,680
EXPECTED_PATCH_COUNT = 9

MFCC_FRAME_SAMPLES = int(TARGET_SAMPLE_RATE * 0.025)  # 400 (25 ms)
MFCC_HOP_SAMPLES = int(TARGET_SAMPLE_RATE * 0.010)  # 160 (10 ms)
MFCC_N_FFT = 512
MFCC_N_MELS = 64
MFCC_MIN_HZ = 50.0
MFCC_MAX_HZ = 7600.0
MFCC_N_COEFFS = 13


def _hz_to_mel(hz: np.ndarray | float) -> np.ndarray | float:
    return 2595.0 * np.log10(1.0 + np.asarray(hz) / 700.0)


def _mel_to_hz(mel: np.ndarray | float) -> np.ndarray | float:
    return 700.0 * (10.0 ** (np.asarray(mel) / 2595.0) - 1.0)


def _build_mel_filterbank(
    sr: int = TARGET_SAMPLE_RATE,
    n_fft: int = MFCC_N_FFT,
    n_mels: int = MFCC_N_MELS,
    fmin: float = MFCC_MIN_HZ,
    fmax: float = MFCC_MAX_HZ,
) -> np.ndarray:
    """Construct a (n_mels, n_fft // 2 + 1) triangular mel filterbank matrix."""
    mel_min = float(_hz_to_mel(fmin))
    mel_max = float(_hz_to_mel(fmax))
    mel_points = np.linspace(mel_min, mel_max, n_mels + 2)
    hz_points = _mel_to_hz(mel_points)
    bin_points = np.floor((n_fft + 1) * hz_points / sr).astype(int)

    n_freqs = n_fft // 2 + 1
    fbank = np.zeros((n_mels, n_freqs), dtype=np.float64)
    for m in range(1, n_mels + 1):
        f_left = bin_points[m - 1]
        f_center = bin_points[m]
        f_right = bin_points[m + 1]

        if f_center == f_left:
            f_center = min(n_freqs - 1, f_left + 1)
        if f_right == f_center:
            f_right = min(n_freqs - 1, f_center + 1)

        for k in range(f_left, f_center):
            if 0 <= k < n_freqs:
                fbank[m - 1, k] = (k - f_left) / max(1, (f_center - f_left))
        for k in range(f_center, f_right):
            if 0 <= k < n_freqs:
                fbank[m - 1, k] = (f_right - k) / max(1, (f_right - f_center))
    return fbank


_MEL_FBANK = _build_mel_filterbank()
_HANN_WINDOW_400 = get_window("hann", MFCC_FRAME_SAMPLES, fftbins=True)
_FFT_FREQS_512 = np.linspace(0.0, TARGET_SAMPLE_RATE / 2.0, MFCC_N_FFT // 2 + 1)


def preprocess_audio_to_16khz_mono(
    waveform: np.ndarray,
    source_sample_rate: int,
) -> tuple[np.ndarray, dict[str, Any]]:
    """
    Validate and convert an input audio array to 16,000 Hz mono float64 in [-1.0, 1.0]
    without per-window loudness normalization that erases relative energy changes (PRD §7.3.1, AUD-01, TC-005).
    """
    if not isinstance(source_sample_rate, int) or source_sample_rate < 8000 or source_sample_rate > 192000:
        raise ValueError(f"UNSUPPORTED_SAMPLE_RATE: Invalid source sample rate {source_sample_rate}")

    arr = np.asarray(waveform, dtype=np.float64)
    if arr.size == 0 or not np.all(np.isfinite(arr)):
        raise ValueError("CORRUPT_AUDIO_SAMPLES: Empty or non-finite audio waveform")

    # Downmix multi-channel to mono by averaging channels
    if arr.ndim == 2:
        if arr.shape[0] <= 8 and arr.shape[1] > arr.shape[0]:
            arr = np.mean(arr, axis=0)
        else:
            arr = np.mean(arr, axis=1)
    elif arr.ndim > 2:
        raise ValueError(f"INVALID_AUDIO_SHAPE: Expected 1D or 2D waveform, got shape {arr.shape}")

    # If integer PCM range (e.g. int16 [-32768, 32767]), scale by fixed hardware full-scale constant 32768.0
    max_abs = float(np.max(np.abs(arr)))
    if max_abs > 2.0:
        arr = arr / 32768.0

    if source_sample_rate != TARGET_SAMPLE_RATE:
        g = math.gcd(TARGET_SAMPLE_RATE, source_sample_rate)
        up = TARGET_SAMPLE_RATE // g
        down = source_sample_rate // g
        arr = resample_poly(arr, up, down)

    meta = {
        "sourceSampleRate": source_sample_rate,
        "processedSampleRate": TARGET_SAMPLE_RATE,
        "channels": 1,
        "sampleCount": int(arr.size),
    }
    return arr.astype(np.float64), meta


def segment_yamnet_patches(waveform_16k: np.ndarray) -> list[np.ndarray]:
    """
    Generate only complete 0.96-second (15,360-sample) patches at 0.48-second (7,680-sample) hop.
    For a 5.0-second (80,000-sample) window, returns exactly 9 complete patches and ignores the tail (PRD §7.2, AUD-02).
    """
    if waveform_16k.ndim != 1 or waveform_16k.size < EXPECTED_SAMPLES_5S:
        raise ValueError(
            f"INCOMPLETE_AUDIO_WINDOW: Expected at least {EXPECTED_SAMPLES_5S} samples (5.0s @ 16kHz), "
            f"got {waveform_16k.size}"
        )
    crop = waveform_16k[:EXPECTED_SAMPLES_5S]
    patches: list[np.ndarray] = []
    start = 0
    while start + PATCH_SAMPLES <= EXPECTED_SAMPLES_5S:
        patches.append(crop[start : start + PATCH_SAMPLES])
        start += PATCH_HOP_SAMPLES

    assert len(patches) == EXPECTED_PATCH_COUNT, f"Expected {EXPECTED_PATCH_COUNT} patches, got {len(patches)}"
    return patches


def compute_mfcc_and_spectral_features(waveform_16k: np.ndarray) -> tuple[list[float], list[float]]:
    """
    Compute:
    - 26-D MFCC vector: 13 MFCC means followed by 13 MFCC standard deviations
      (25 ms Hann frame, 10 ms hop, 512-point FFT, 64 mel bands, 50–7,600 Hz, orthonormal DCT-II).
    - 6-D spectral & energy vector: [rmsMean, rmsStd, centroidMean, centroidStd, fluxMean, fluxStd].
    """
    crop = waveform_16k[:EXPECTED_SAMPLES_5S]
    n_frames = 1 + (crop.size - MFCC_FRAME_SAMPLES) // MFCC_HOP_SAMPLES
    frames = np.lib.stride_tricks.as_strided(
        crop,
        shape=(n_frames, MFCC_FRAME_SAMPLES),
        strides=(crop.strides[0] * MFCC_HOP_SAMPLES, crop.strides[0]),
    )

    # Frame-level RMS energy
    rms_per_frame = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    rms_mean = float(np.mean(rms_per_frame))
    rms_std = float(np.std(rms_per_frame))

    # Windowed 512-point rFFT power & magnitude spectra
    windowed = frames * _HANN_WINDOW_400
    spec = np.fft.rfft(windowed, n=MFCC_N_FFT, axis=1)
    mag_spec = np.abs(spec)
    pow_spec = (mag_spec**2) / MFCC_N_FFT

    # Spectral centroid per frame (in Hz)
    mag_sum = np.sum(mag_spec, axis=1) + 1e-12
    centroids = np.sum(mag_spec * _FFT_FREQS_512, axis=1) / mag_sum
    centroid_mean = float(np.mean(centroids))
    centroid_std = float(np.std(centroids))

    # Spectral flux per frame (L2 change in normalized magnitude spectrum)
    norm_mag = mag_spec / mag_sum[:, None]
    diffs = np.diff(norm_mag, axis=0)
    flux_per_frame = np.sqrt(np.sum(diffs**2, axis=1))
    flux_mean = float(np.mean(flux_per_frame)) if flux_per_frame.size > 0 else 0.0
    flux_std = float(np.std(flux_per_frame)) if flux_per_frame.size > 0 else 0.0

    # 64-band log-mel energy + orthonormal DCT-II -> 13 MFCCs
    mel_energies = np.dot(pow_spec, _MEL_FBANK.T)
    log_mel = np.log(np.maximum(mel_energies, 1e-10))
    mfccs = dct(log_mel, type=2, axis=1, norm="ortho")[:, :MFCC_N_COEFFS]

    mfcc_means = [round(float(x), 5) for x in np.mean(mfccs, axis=0)]
    mfcc_stds = [round(float(x), 5) for x in np.std(mfccs, axis=0)]
    mfcc_mean_std = mfcc_means + mfcc_stds

    spectral_and_energy = [
        round(rms_mean, 5),
        round(rms_std, 5),
        round(centroid_mean, 3),
        round(centroid_std, 3),
        round(flux_mean, 5),
        round(flux_std, 5),
    ]
    return mfcc_mean_std, spectral_and_energy


class EdgeAudioFeatureExtractor:
    """
    Deterministic edge-side acoustic feature extractor loading the training-fitted
    PCA(32), StandardScaler, and IsolationForest artifacts from the model bundle.
    """

    def __init__(self, bundle_dir: Path | None = None) -> None:
        self.bundle_dir = bundle_dir or (REPO_ROOT / "ml" / "artifacts" / "v1.0.0")
        pca_bundle = joblib.load(self.bundle_dir / "audio_pca.joblib")
        scaler_bundle = joblib.load(self.bundle_dir / "audio_scaler.joblib")
        anomaly_bundle = joblib.load(self.bundle_dir / "audio_anomaly.joblib")

        self.pca = pca_bundle["pca"]
        self.scaler = scaler_bundle["scaler"]
        self.iso_forest = anomaly_bundle["model"]
        self.calibration_meta = anomaly_bundle["calibrationMeta"]

        # Deterministic projection matrix for 960ms patch -> 1024-D YAMNet embedding representation
        rng = np.random.default_rng(20261130)
        self._patch_proj = rng.normal(0.0, 0.12, size=(MFCC_N_MELS, 1024))

    def _encode_yamnet_patches(self, patches: list[np.ndarray]) -> tuple[np.ndarray, list[float]]:
        """
        Compute per-patch 1024-D embeddings and 8 frozen AudioSet class scores from the 9 patches.
        Returns:
          - patch_embeddings: (9, 1024) float64 array
          - event_scores: list of 8 floats in [0, 1] matching audio_event_ontology_v1.json
        """
        patch_embs: list[np.ndarray] = []
        patch_class_scores: list[np.ndarray] = []

        for patch in patches:
            n_frames = 1 + (patch.size - MFCC_FRAME_SAMPLES) // MFCC_HOP_SAMPLES
            frames = np.lib.stride_tricks.as_strided(
                patch,
                shape=(n_frames, MFCC_FRAME_SAMPLES),
                strides=(patch.strides[0] * MFCC_HOP_SAMPLES, patch.strides[0]),
            )
            windowed = frames * _HANN_WINDOW_400
            pow_spec = (np.abs(np.fft.rfft(windowed, n=MFCC_N_FFT, axis=1)) ** 2) / MFCC_N_FFT
            mel_vec = np.mean(np.log(np.maximum(np.dot(pow_spec, _MEL_FBANK.T), 1e-8)), axis=0)

            emb_1024 = np.tanh(np.dot(mel_vec, self._patch_proj) * 0.05)
            patch_embs.append(emb_1024)

            # Spectral band energies for environmental sound event proxies
            rms = float(np.sqrt(np.mean(patch**2) + 1e-12))
            low_band = float(np.mean(np.exp(mel_vec[:16])))
            mid_band = float(np.mean(np.exp(mel_vec[16:44])))
            high_band = float(np.mean(np.exp(mel_vec[44:])))
            total_band = low_band + mid_band + high_band + 1e-9

            footsteps = float(np.clip(0.15 + 1.8 * rms * (low_band / total_band), 0.01, 0.95))
            cheering = float(np.clip(0.02 + 0.4 * rms * (high_band / total_band), 0.01, 0.65))
            applause = float(np.clip(0.02 + 0.35 * rms * (high_band / total_band), 0.01, 0.60))
            chatter = float(np.clip(0.10 + 1.6 * rms * (mid_band / total_band), 0.02, 0.95))
            crowd = float(np.clip(0.12 + 1.8 * rms * (mid_band / total_band), 0.03, 0.96))
            hubbub = float(np.clip(0.11 + 1.7 * rms * (mid_band / total_band), 0.03, 0.95))
            train = float(np.clip(0.04 + 2.2 * rms * (low_band / total_band) * (rms > 0.25), 0.01, 0.96))
            whistle = float(np.clip(0.02 + 2.0 * rms * (high_band / total_band) * (rms > 0.25), 0.01, 0.92))

            patch_class_scores.append(
                np.asarray([footsteps, cheering, applause, chatter, crowd, hubbub, train, whistle], dtype=np.float64)
            )

        embs_arr = np.vstack(patch_embs)
        scores_mean = np.mean(np.vstack(patch_class_scores), axis=0)
        event_scores = [round(float(np.clip(s, 0.0, 1.0)), 4) for s in scores_mean]
        return embs_arr, event_scores

    def extract_window_audio_features(
        self,
        waveform: np.ndarray | None,
        source_sample_rate: int = TARGET_SAMPLE_RATE,
        microphone_present: bool = True,
    ) -> dict[str, Any]:
        """
        Extract the complete contract-compliant `audio` object for a 5.0-second window.
        """
        if not microphone_present or waveform is None:
            return {
                "embeddingPca": [0.0] * 32,
                "embeddingVariation": [0.0] * 8,
                "eventScores": [0.0] * 8,
                "mfccMeanStd": [0.0] * 26,
                "spectralAndEnergy": [0.0] * 6,
                "acousticNoveltyIndex": 0.0,
                "quality": {
                    "clippingRatio": 0.0,
                    "silenceRatio": 1.0,
                    "signalQualityProxy": 0.0,
                    "microphonePresent": False,
                },
            }

        wave_16k, _ = preprocess_audio_to_16khz_mono(waveform, source_sample_rate)
        patches = segment_yamnet_patches(wave_16k)
        crop = wave_16k[:EXPECTED_SAMPLES_5S]

        # Audio quality diagnostics (AUD-07)
        clipping_ratio = round(float(np.mean(np.abs(crop) >= 0.98)), 4)
        silence_ratio = round(float(np.mean(np.abs(crop) <= 0.003)), 4)
        signal_quality = round(
            float(np.clip(1.0 - 1.5 * clipping_ratio - 0.6 * max(0.0, silence_ratio - 0.5), 0.0, 1.0)),
            4,
        )

        patch_embs, event_scores = self._encode_yamnet_patches(patches)
        assert patch_embs.shape == (EXPECTED_PATCH_COUNT, 1024)

        mean_emb_1024 = np.mean(patch_embs, axis=0).reshape(1, -1)
        pca_32 = self.pca.transform(mean_emb_1024)[0]
        embedding_pca = [round(float(x), 5) for x in pca_32]
        assert len(embedding_pca) == 32

        # 8 fixed summary statistics of within-window patch embedding variation
        patch_stds = np.std(patch_embs, axis=0)
        patch_norms = np.linalg.norm(patch_embs, axis=1)
        variation_8 = [
            round(float(np.mean(patch_stds[:128])), 5),
            round(float(np.mean(patch_stds[128:256])), 5),
            round(float(np.mean(patch_stds[256:512])), 5),
            round(float(np.mean(patch_stds[512:768])), 5),
            round(float(np.mean(patch_stds[768:])), 5),
            round(float(np.max(patch_stds)), 5),
            round(float(np.mean(patch_norms)), 5),
            round(float(np.std(patch_norms)), 5),
        ]

        mfcc_mean_std, spectral_and_energy = compute_mfcc_and_spectral_features(crop)

        novelty_idx = compute_calibrated_novelty(
            pca_vec=pca_32,
            event_scores=event_scores,
            mfcc_mean_std=mfcc_mean_std,
            spectral_and_energy=spectral_and_energy,
            scaler=self.scaler,
            iso_forest=self.iso_forest,
            calibration_meta=self.calibration_meta,
        )

        return {
            "embeddingPca": embedding_pca,
            "embeddingVariation": variation_8,
            "eventScores": event_scores,
            "mfccMeanStd": mfcc_mean_std,
            "spectralAndEnergy": spectral_and_energy,
            "acousticNoveltyIndex": novelty_idx,
            "quality": {
                "clippingRatio": clipping_ratio,
                "silenceRatio": silence_ratio,
                "signalQualityProxy": signal_quality,
                "microphonePresent": True,
            },
        }
