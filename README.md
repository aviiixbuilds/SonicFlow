# SONICFLOW — Multimodal Predictive Crowd-Flow Intelligence (PRD v2.2)

> **Advisory Decision-Support Prototype for Indian Railway Stations & Public Transport**  
> Built for the **Campus to Cloud Hackathon sponsored by AWS (Techfest, IIT Bombay)**.

SONICFLOW combines synchronized local computer vision (`RTMDet-tiny` + `ByteTrack` + Farneback optical flow) and environmental audio intelligence (`YAMNet` + `PCA32` + 8-class frozen ontology + 26-D MFCC + `IsolationForest` site-relative novelty) over a 30-second sliding history (six consecutive 5.0-second windows) to estimate the current operational flow state (`NORMAL`, `FLOW_BUILDUP`, `CONGESTED`, `RECOVERY`) and forecast 30-second (`pCongestion30s`) and 60-second (`pCongestion60s`) conditional congestion-onset hazards via an AWS IoT and Serverless data plane.

---

## Quick Start (Local End-to-End Execution & Verification)

### 1. Verify Normative Contract Checksums & Model Bundle Checksums
```bash
cd docs/reference/contracts-v2.1 && shasum -a 256 -c SHA256SUMS && cd ../../..
cd ml/artifacts/v1.0.0 && shasum -a 256 -c manifest.sha256 && cd ../../..
```

### 2. Re-Train Models, Run Modality Ablation (`A/B/C/D`) & Package Model Bundle
```bash
.venv/bin/python scripts/train/train_and_package.py
```

### 3. Run the Automated Test Suite (`TC-001`–`TC-025`, `AUD-01`–`08`, `VIS-01`–`08`)
```bash
.venv/bin/pytest
```

### 4. Start the Authenticated API Lambda Adapter & Operator Dashboard
```bash
# Terminal 1: Start API Gateway / API Lambda local adapter on port 8000
.venv/bin/python backend/api_lambda/local_server.py

# Terminal 2: Build & serve the Operator Dashboard on port 5173
cd frontend && npm run build && npm run preview
```
Open `http://127.0.0.1:5173` in your browser.

---

## Repository Structure (PRD §19.1)

- `AGENTS.md` — Persistent architectural guidelines, contracts, and safety boundaries.
- `THIRD_PARTY_NOTICES.md` — Model, checkpoint, library, and dataset license verification (`VIS-08`).
- `docs/` — Authoritative reference contracts (`docs/reference/contracts-v2.1/`), runtime contracts (`docs/contracts/`), `CONTRACT_ERRATA.md`, `DECISIONS.md`, `TRACEABILITY_MATRIX.md`, `KNOWN_LIMITATIONS.md`, `IMPLEMENTATION_STATUS.md`, `ARCHITECTURE.md`, `DATASET.md`, `ANNOTATION.md`, `TRAINING.md`, `EVALUATION.md`, `AWS_DEPLOYMENT.md`, `PRIVACY.md`, `RUNBOOK.md`.
- `edge-agent/sonicflow_edge/` — Python 3.11+ edge agent (`audio/`, `vision/`, `sync/`, `features/`, `health/`, `mqtt/`, `agent.py`).
- `ml/` — `SONICFLOW-INDIA-PILOT-v1` multi-session dataset generator, frozen YAMNet ontology, temporal feature builder, XGBoost & Logistic Regression trainer, modality ablation engine, and versioned artifacts (`ml/artifacts/v1.0.0/`).
- `backend/` — `inference_lambda/` (SQS dispatcher, idempotency, monotonic `ZoneState`, `CloudModelPredictor`, hysteretic Alert State Machine) and `api_lambda/` (Cognito JWT auth, server-side station scope enforcement, `AlertIdIndex` GSI lookup, all 10 PRD §13.5 REST routes).
- `frontend/` — Operator Dashboard implementing all required monitoring, acoustic intelligence, alert acknowledgement/resolution, history/ablation, and health screens.
- `infrastructure/template.yaml` — AWS SAM / CloudFormation template (`ap-south-1`).
- `tests/` — Automated `unit/`, `fault_injection/`, and `e2e/` test suites.
- `submission/` — Hackathon submission deliverables (`IDEA_BRIEF.md`, `AWS_BUILD_SUMMARY.md`, `DEMO_SCRIPT.md`, `EVIDENCE_CHECKLIST.md`).
