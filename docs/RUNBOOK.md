# SONICFLOW — Operations, Incident Response & Rollback Runbook (`RUNBOOK.md`)

| Incident | Automated System Behaviour | Operator / Engineer Action |
| :--- | :--- | :--- |
| **Edge Device Offline** | Heartbeat age exceeds threshold; dashboard displays `DEVICE_STALE` distinct from crowd state. | Inspect edge power/network/X.509 certificate; reconnect agent (bounded offline buffer flushes oldest-first without rolling back newer cloud state). |
| **Microphone Disconnected / Clipped** | Quality gate downgrades mode to `VISION_ONLY` (using dedicated `vision_fallback_*` model) and displays reason (`TC-009`). | Inspect microphone connection and gain; never zero-fill audio into multimodal model. |
| **Camera Blocked / Occluded** | Quality gate downgrades mode to `AUDIO_STATUS_ONLY` or `NO_PREDICTION` with `null` congestion probabilities (`TC-010`). | Clear camera obstruction or verify lighting. |
| **Audio/Video Sync Drift > 250 ms** | Rejects `MULTIMODAL` mode (`TC-003`); falls back to `VISION_ONLY` or `NO_PREDICTION`. | Verify NTP/monotonic session clock alignment on edge host. |
| **SQS Poison-Pill / Malformed Event** | Rejected by `validate_feature_observation`; after `maxReceiveCount = 5`, moves to `SonicFlowIngestionDLQ` and triggers `DLQMessagesVisibleAlarm` (`TC-015`). | Inspect sanitized failure reason in DLQ; fix schema mismatch before replaying. |
| **Corrupt Model Bundle Checksum** | `verify_model_bundle_integrity` refuses to load artifact (`TC-014`); triggers `InferenceLambdaErrorsAlarm`. | Roll back `ModelBundleVersion` to previous immutable S3 bundle prefix. |
