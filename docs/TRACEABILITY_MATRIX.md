# SONICFLOW — Requirement & Test Case Traceability Matrix (`TRACEABILITY_MATRIX.md`)

## 1. Functional Requirements (`FR-001` – `FR-030`)

| ID | Priority | Requirement | Implementation Module(s) | Verification Test(s) |
| :--- | :---: | :--- | :--- | :--- |
| **FR-001** | P0 | Station, zone & device configuration with stable IDs | `edge-agent/config/station_zones.json`, `backend/api_lambda/handler.py` | `tests/unit/test_config_and_contracts.py` |
| **FR-002** | P0 | Start/stop monitoring session in `REPLAY` mode | `edge-agent/sonicflow_edge/capture/replay.py`, `backend/api_lambda/handler.py` | `TC-001`, `tests/integration/test_edge_to_cloud.py` |
| **FR-003** | P0 | Support `LIVE` camera/mic capture where host supports it | `edge-agent/sonicflow_edge/capture/live.py` | `tests/unit/test_edge_pipeline.py` |
| **FR-004** | P0 | Capture audio as 16 kHz mono for YAMNet preprocessing | `edge-agent/sonicflow_edge/audio/preprocess.py` | `AUD-01`, `TC-005` |
| **FR-005** | P0 | Sample video at 3–5 FPS from 720p source with quality metrics | `edge-agent/sonicflow_edge/vision/preprocess.py` | `VIS-06`, `tests/unit/test_edge_pipeline.py` |
| **FR-006** | P0 | Synchronize sensor streams into 5-second windows (`syncErrorMs`) | `edge-agent/sonicflow_edge/sync/window_aligner.py` | `AUD-02`, `TC-002`, `TC-003` |
| **FR-007** | P0 | Maintain 6 ordered consecutive windows per inference event | `edge-agent/sonicflow_edge/features/context_buffer.py` | `TC-004`, `tests/unit/test_edge_pipeline.py` |
| **FR-008** | P0 | Extract YAMNet embeddings (PCA32), variation (8), 8 event scores, MFCC (26), spectral/energy (6) | `edge-agent/sonicflow_edge/audio/extractor.py` | `AUD-03`, `AUD-04`, `AUD-08` |
| **FR-009** | P0 | Detect/track pedestrians and compute zone movement features | `edge-agent/sonicflow_edge/vision/extractor.py`, `tracker.py` | `VIS-01`..`VIS-07`, `TC-007`, `TC-008` |
| **FR-010** | P0 | Produce site-relative acoustic anomaly score (`acousticNoveltyIndex`) | `edge-agent/sonicflow_edge/audio/anomaly.py`, `ml/audio/anomaly.py` | `AUD-05`, `AUD-06`, `TC-006` |
| **FR-011** | P0 | Produce current flow state classification (`NORMAL`, `FLOW_BUILDUP`, `CONGESTED`, `RECOVERY`) | `ml/fusion/trainer.py`, `backend/inference_lambda/predictor.py` | `TC-021`, `tests/unit/test_ml_and_hazard.py` |
| **FR-012** | P0 | Produce conditional 30s/60s congestion-onset forecasts (`p60 >= p30`) | `backend/inference_lambda/hazard.py`, `ml/fusion/trainer.py` | `TC-020`, `TC-021` |
| **FR-013** | P0 | Compare audio-only, vision-only, and fused model variants on identical session split | `ml/evaluation/ablation.py`, `scripts/evaluate/run_ablation.py` | `TC-024`, `AUD-05` |
| **FR-014** | P0 | Support explicit `MULTIMODAL`, `VISION_ONLY`, `AUDIO_STATUS_ONLY`, `NO_PREDICTION` modes | `backend/inference_lambda/mode_selector.py` | `AUD-07`, `TC-003`, `TC-009`, `TC-010` |
| **FR-015** | P0 | Publish telemetry through AWS IoT Core using device X.509 certificate | `edge-agent/sonicflow_edge/mqtt/publisher.py` | `TC-001`, `TC-022` |
| **FR-016** | P0 | Route IoT telemetry & status through IoT Rules to SQS Standard + DLQ | `infrastructure/template.yaml`, `backend/inference_lambda/handler.py` | `TC-015` |
| **FR-017** | P0 | Process SQS messages through Lambda using idempotent & monotonic writes | `backend/inference_lambda/handler.py`, `storage.py` | `TC-011`, `TC-012`, `TC-025` |
| **FR-018** | P0 | Persist observations, latest zone state, alerts, devices, sessions in DynamoDB | `backend/inference_lambda/storage.py` | `TC-011`, `TC-012`, `TC-018`, `TC-019` |
| **FR-019** | P0 | Expose authenticated operator APIs through API Gateway/Cognito + station scope checks | `backend/api_lambda/handler.py`, `auth.py` | `TC-016`, `TC-017` |
| **FR-020** | P0 | Serve React dashboard over HTTPS using CloudFront/private S3 origin (OAC) | `frontend/`, `infrastructure/template.yaml` | `tests/e2e/test_full_system.py` |
| **FR-021** | P0 | Acknowledge and resolve alerts as separate audited actions | `backend/api_lambda/handler.py`, `frontend/src/App.tsx` | `TC-018`, `TC-019` |
| **FR-022** | P0 | Display model version, mode, timestamp, quality, and feature evidence | `frontend/src/App.tsx`, `backend/inference_lambda/explainer.py` | `tests/e2e/test_full_system.py` |
| **FR-023** | P0 | Show stale/degraded sensor and pipeline status | `frontend/src/App.tsx`, `backend/api_lambda/handler.py` | `TC-004`, `TC-009`, `TC-010` |
| **FR-024** | P0 | Record model, feature schema, and calibration versions + SHA-256 manifest | `ml/artifacts/v1.0.0/`, `scripts/package_model/build_bundle.py` | `TC-013`, `TC-014` |
| **FR-025** | P0 | Implement cost alerts, log retention, and resource shutdown checklist | `infrastructure/template.yaml`, `docs/RUNBOOK.md` | IaC template audit |
| **FR-026..030** | P1 | Device policy scoping, SNS hook, evaluation summary export (`GET /v1/evaluation/report`) | `infrastructure/policies/`, `backend/api_lambda/handler.py` | `tests/e2e/test_full_system.py` |

---

## 2. Test Catalogue Traceability (`TC-001` – `TC-025`, `AUD-01` – `08`, `VIS-01` – `08`)

All 25 PRD Appendix C test cases (`TC-001` through `TC-025`), 8 audio acceptance tests (`AUD-01` through `AUD-08`), and 8 visual acceptance tests (`VIS-01` through `VIS-08`) are implemented in `tests/` and executed via `pytest`.
