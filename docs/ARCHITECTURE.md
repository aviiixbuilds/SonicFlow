# SONICFLOW — System Architecture (`ARCHITECTURE.md`)

## 1. End-to-End Runtime Topology
1. **Edge Device Plane (`edge-agent/sonicflow_edge/`)**:
   - Captures synchronized 720p video (sampled at 3–5 FPS, 640x640 letterbox) and 16 kHz mono audio in `REPLAY` or `LIVE` mode.
   - Extracts visual movement features (`RTMDet-tiny` person detector + `ByteTrack` short-term tracker + Farneback optical flow + zone polygon/virtual line geometry) and acoustic features (`YAMNet` 9 patches/5s + `PCA32` + 8 frozen event scores + 26-D MFCC + spectral/energy + `IsolationForest` site-relative novelty).
   - Builds 5.0-second synchronized windows (`syncErrorMs <= 250` for `MULTIMODAL`) and maintains a 6-window (30-second) ordered context buffer.
   - Publishes compact feature telemetry (`<= 32 KB`, zero raw media) to AWS IoT Core over TLS using unique X.509 certificates with MQTT QoS 1.
2. **AWS Telemetry & Inference Plane (`backend/inference_lambda/`, `infrastructure/template.yaml`)**:
   - Two AWS IoT SQL Rules route `sonicflow/v1/+/+/+/telemetry` (`FEATURE_OBSERVATION`) and `sonicflow/v1/+/+/+/status` (`DEVICE_HEARTBEAT`) to an Amazon SQS Standard queue with a Dead-Letter Queue (`maxReceiveCount = 5`).
   - The SQS-triggered Inference Lambda validates JSON Schema and semantic invariants, checks deterministic `observationId`/`heartbeatId` idempotency, selects the operating mode (`MULTIMODAL`, `VISION_ONLY`, `AUDIO_STATUS_ONLY`, `NO_PREDICTION`), loads the SHA-256 verified model bundle from private S3, runs XGBoost current-state and conditional hazard inference (`h30`, `h30_60`, `p30 = h30`, `p60 = h30 + (1 - h30) * h30_60`), computes grouped TreeSHAP contributors, runs the hysteretic Alert State Machine, and writes conditionally to DynamoDB (`ZoneObservations`, `ZoneState`, `ZoneAlerts`, `EdgeDevices`, `Sessions`).
3. **Operator Application Plane (`backend/api_lambda/`, `frontend/`)**:
   - Amazon Cognito User Pool authenticates operators and assigns groups (`operator`, `supervisor`, `admin`).
   - API Gateway HTTP API validates JWTs and forwards requests to the API Lambda, which enforces server-side station/zone authorization and resolves alerts in $O(1)$ via the `AlertIdIndex` GSI.
   - CloudFront serves the React Operator Dashboard over HTTPS from a private S3 origin using Origin Access Control (OAC).
