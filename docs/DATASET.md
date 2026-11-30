# SONICFLOW — Dataset Governance & Split Discipline (`DATASET.md`)

## 1. Primary Development & Replay Dataset: `SONICFLOW-INDIA-PILOT-v1`
- **Manifest**: `ml/manifests/dataset_manifest_v1.json`
- **Replay Fixtures**: `ml/datasets/replay_sessions_pilot_v1.json`
- **Nature & Disclosure**: Deterministic synthetic/controlled multi-session pilot dataset (`isSynthetic: true`, `evaluationStatus: "EXPLORATORY_SYNTHETIC_PILOT"`). Never presented as real passenger recordings or field safety certification.
- **Session-Disjoint Split (`sessionOverlapCount = 0`)**:
  - **Train**: 16 sessions (`session-001` .. `session-016`)
  - **Validation**: 4 sessions (`session-017` .. `session-020`)
  - **Held-Out Test**: 4 sessions (`session-021` .. `session-024`)

## 2. Public Reference Datasets (Auxiliary Pretraining / Research Only)
Per PRD §10.1, public datasets (`DISCO`, `UCF-QNRF`, `FSD50K`, `ShanghaiTech Campus`) do not contain synchronized railway congestion-onset timestamps and are never used as forecast ground truth.
