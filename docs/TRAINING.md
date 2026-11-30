# SONICFLOW — Model Training, Calibration & Packaging (`TRAINING.md`)

## 1. Reproducible Training Command
```bash
.venv/bin/python scripts/train/train_and_package.py
```

## 2. Leakage Prevention & Conditional Hazard Construction (PRD §11.1–11.4)
- `PCA(32)`, `StandardScaler`, and `IsolationForest` normal-audio anomaly detector are fit **exclusively on the training split** (`AUD-05`).
- Already-`CONGESTED` windows are excluded from at-risk hazard training.
- Windows within 30s or 60s of a session end without prior onset are right-censored and never marked as negative examples.
- `h30` and `h30_60` are calibrated separately on the validation split (`split == "val"`) using monotonic Platt scaling before computing `pCongestion60s = h30 + (1 - h30) * h30_60`.
- All 15 model bundle artifacts are exported to `ml/artifacts/v1.0.0/` with a verified `manifest.sha256`.
