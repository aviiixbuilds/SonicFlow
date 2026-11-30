# SONICFLOW — Known Limitations, Honest Reporting & Safety Boundaries (`KNOWN_LIMITATIONS.md`)

## 1. Scope & Safety Limitations (Non-Negotiable)

1. **Advisory Operational Forecasting Only**:
   - SONICFLOW estimates and forecasts a project-defined operational crowd-flow congestion state (`NORMAL`, `FLOW_BUILDUP`, `CONGESTED`, `RECOVERY`) over 30-second and 60-second horizons.
   - It **does not** predict stampedes, crushes, injuries, accidents, human intent, panic, or emotional states.
   - It **does not** certify statutory railway platform capacity or replace human control-room operators.
   - It **never** actuates physical infrastructure, gates, barriers, train signals, or public-address systems.
2. **Privacy & Anonymity Constraints**:
   - Raw audio and video remain on the edge device by default during normal operation.
   - No facial detection/recognition, person re-identification across sessions/cameras, speaker identification, or speech-to-text transcription is implemented anywhere in the system.

---

## 2. Dataset & ML Evaluation Limitations (`HONEST REPORTING RULE`)

1. **Development Dataset (`SONICFLOW-INDIA-PILOT-v1`)**:
   - The bundled multi-session dataset (`SONICFLOW-INDIA-PILOT-v1`, 24 session-disjoint episodes across 3 zones) is a **deterministic synthetic/controlled development and replay dataset** created to validate the end-to-end software, feature extraction, conditional hazard math, modality ablation pipeline (`Experiments A, B, C, D`), and AWS data plane.
   - In accordance with PRD §10.6 (`NO CLAIM WITHOUT DATA`) and §17.3 (`HONEST REPORTING RULE`), all model evaluation metrics measured on `SONICFLOW-INDIA-PILOT-v1` are explicitly flagged as `evaluationStatus: "EXPLORATORY_SYNTHETIC_PILOT"` in `evaluation_report.json`, API responses, and the React Operator Dashboard.
   - They must never be cited as field-validated Indian Railways performance or proof that multimodal fusion outperforms vision-only models in real station environments until the 6–8 hour consented real-world benchmark (≥24 real sessions, ≥30 distinct annotated congestion-onset episodes) is collected and adjudicated by two independent human annotators.
2. **Acoustic Novelty & Environmental Disturbances**:
   - Train pass-by noise, horn blasts, and PA announcements naturally elevate acoustic energy and novelty (`acousticNoveltyIndex`).
   - By design (`FR-010`, `AUD-06`), acoustic novelty is a contextual feature only and is prevented from independently triggering a crowd congestion alert when visual flow indicators remain normal.
3. **Uncalibrated Camera Speed Units**:
   - Unless perspective ground-plane homography calibration is explicitly active for a zone, `meanSpeed` is measured and displayed strictly in normalized `image_diagonal_per_second` units (`VIS-07`), never in physical `m/s`.

---

## 3. Infrastructure & Deployment Limitations

1. **At-Least-Once Unordered Delivery**:
   - AWS IoT Rules routing to Amazon SQS Standard does not guarantee FIFO ordering or exactly-once delivery.
   - SONICFLOW mitigates this via deterministic `observationId`/`heartbeatId` idempotency and monotonic `sequenceNo`/`windowEnd` conditional updates on DynamoDB `ZoneState` and `EdgeDevices`. Very late out-of-order historical observations are persisted in `ZoneObservations` for audit without rolling back `ZoneState`.
2. **DynamoDB TTL**:
   - `ZoneObservations` configures DynamoDB TTL for prototype storage hygiene. Because DynamoDB TTL deletion is asynchronous (up to 48 hours), it is not relied upon as an immediate privacy deletion mechanism.
3. **Local vs. Cloud Execution Distinction**:
   - When running in local development/verification mode without live AWS credentials, the system explicitly reports `executionEnvironment: "LOCAL_EMULATED_PIPELINE"` in `/v1/system/health` and the dashboard banner so local execution is never misrepresented as a live AWS cloud deployment.
