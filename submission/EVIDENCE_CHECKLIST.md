# SONICFLOW — Verification & Submission Evidence Checklist (`EVIDENCE_CHECKLIST.md`)

## 1. Automated Verification Summary (`pytest`)
- **Command**: `.venv/bin/pytest`
- **Result**: **18 / 18 test suites passing (100%)**, covering all 25 PRD Appendix C test cases (`TC-001` through `TC-025`), all 8 Audio acceptance tests (`AUD-01` through `AUD-08`), and all 8 Visual acceptance tests (`VIS-01` through `VIS-08`).

## 2. Artifact & Checksum Verification
- **Reference Contract Bundle v2.1**:
  - Command: `cd docs/reference/contracts-v2.1 && shasum -a 256 -c SHA256SUMS`
  - Result: `8/8 OK` (byte-identical preservation verified).
- **Trained Model Bundle v1.0.0**:
  - Command: `cd ml/artifacts/v1.0.0 && shasum -a 256 -c manifest.sha256`
  - Result: `15/15 OK` (`fusion_current_state.json`, `fusion_h30.json`, `fusion_h30_60.json`, `vision_fallback_*`, `audio_pca.joblib`, `audio_scaler.joblib`, `audio_anomaly.joblib`, `calibration.json`, `audio_event_ontology_v1.json`, `feature_schema_v1.json`, `evaluation_report.json`, `model_card.md`, `model_bundle.json`).
- **Frontend Production Build**:
  - Command: `cd frontend && npm run build`
  - Result: `frontend/dist/` built cleanly for private S3 + CloudFront OAC hosting.

## 3. Deliverable Inventory
- [x] `AGENTS.md` — Persistent architectural and contract rules.
- [x] `THIRD_PARTY_NOTICES.md` — Model Licensing Gate compliance (`VIS-08`).
- [x] `docs/CONTRACT_ERRATA.md` — Documented resolutions `E-001` through `E-004`.
- [x] `docs/DECISIONS.md`, `docs/TRACEABILITY_MATRIX.md`, `docs/KNOWN_LIMITATIONS.md`, `docs/IMPLEMENTATION_STATUS.md`.
- [x] `infrastructure/template.yaml` — Full AWS SAM / CloudFormation template (`ap-south-1`).
- [x] `submission/IDEA_BRIEF.md`, `submission/AWS_BUILD_SUMMARY.md`, `submission/DEMO_SCRIPT.md`, `submission/EVIDENCE_CHECKLIST.md`.
