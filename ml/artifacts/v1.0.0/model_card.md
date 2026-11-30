# SONICFLOW Model Card — `fusion-1.0.0` & `vision-only-1.0.0`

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
| **Baseline** | Logistic Regression (Multimodal) | 0.9878 | 1.0000 | 0.9565 | 0.9167 | 0.0040 | 100% |
| **Exp A** | XGBoost `VISION_ONLY` | 0.9878 | 0.9936 | 0.9600 | 1.0000 | 0.0077 | 100% |
| **Exp B** | XGBoost `AUDIO_ONLY` (Ablation Only) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 100% |
| **Exp C** | XGBoost `MULTIMODAL` (Fused) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 100% |
| **Exp D** | XGBoost `MULTIMODAL` (No Interactions) | 1.0000 | 1.0000 | 1.0000 | 1.0000 | 0.0000 | 100% |
