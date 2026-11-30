# SONICFLOW — Evaluation Methodology & Modality Ablation (`EVALUATION.md`)

> Machine-readable evaluation report: `ml/artifacts/v1.0.0/evaluation_report.json`.

## 1. Mandatory Modality Ablation (`Experiments A, B, C, D`)
All four modality configurations are trained and evaluated on the identical session-disjoint split (`16 train / 4 val / 4 held-out test sessions` from `SONICFLOW-INDIA-PILOT-v1`):
- **Logistic Regression Baseline**: Linear benchmark on multimodal tabular features.
- **Experiment A (`VISION_ONLY`)**: Visual movement + 6-window temporal trend features only. Exported as the runtime `vision_fallback_*` model bundle.
- **Experiment B (`AUDIO_ONLY`)**: Acoustic embeddings, frozen 8-class event scores, MFCCs, spectral/energy, and novelty features only (ablation comparison only; never used for standalone crowd congestion probabilities in runtime).
- **Experiment C (`MULTIMODAL` Fused)**: Full visual + acoustic + cross-modal interaction features (`densityGrowthXAudioNovelty`, `stoppedXCounterFlow`, `crowdSoundXFlowSlowdown`, `qualityAgreement`).
- **Experiment D (`MULTIMODAL` No Interactions)**: Concatenated visual + acoustic features without cross-modal interaction terms.

## 2. Honest Reporting Disclosure (PRD §10.6 & §17.3)
All metrics in `evaluation_report.json` carry `"isSyntheticDataset": true` and `"evaluationStatus": "EXPLORATORY_SYNTHETIC_PILOT"`.
