# SONICFLOW — Architectural Guidelines, Contracts & Agent Instructions (`AGENTS.md`)

> **Source of Truth**: `SONICFLOW_PRD_v2.2_Final_Engineering_PRD.pdf` (v2.2) and `SONICFLOW_Contract_Bundle_v2.1.zip` (v2.1, normative companion schemas stored in `docs/contracts/`).
> Any change to feature ordering, window semantics, MQTT topics, payload fields, labels, or model output semantics requires an explicit schema/model version bump, change-log entry, and updated contract tests.

---

## 1. Product Scope & Non-Negotiable Safety Boundaries

1. **Operational Congestion Forecasting Only**:
   - SONICFLOW estimates and forecasts a human-defined operational crowd-flow congestion state (`NORMAL`, `FLOW_BUILDUP`, `CONGESTED`, `RECOVERY`) over 30-second and 60-second horizons from synchronized acoustic and visual patterns.
   - **Prohibited Claims & Features**: Never claim or implement stampede prediction, panic/emotion detection, human intent inference, accident/injury prevention, statutory platform capacity certification, facial detection/recognition, person re-identification across sessions/cameras, voiceprints, or speech transcription.
2. **Human-in-the-Loop Decision Support**:
   - All alerts and recommendations are advisory (`"Inspect zone"`, `"Review entrance flow"`, `"Consider staff presence"`).
   - SONICFLOW must never trigger automated railway infrastructure, gates, barriers, or PA systems.
   - Operator **Acknowledgement** and **Resolution** are distinct, separately audited actions. Acknowledging an alert never auto-resolves the underlying condition.
3. **Local-First Media Privacy**:
   - Raw passenger audio and video stay on the edge device by default and must never be uploaded to S3, IoT Core, SQS, Lambda, DynamoDB, CloudWatch logs, or browser storage during normal operation.
   - Tracklet IDs are ephemeral, session-local technical identifiers (maximum 2-second unassociated buffer age) and expire at session end.
4. **Research & ML Honesty**:
   - Combine synchronized acoustic and visual evidence as a **testable hypothesis**. Compare `audio-only`, `vision-only`, and `multimodal` models on identical session-disjoint splits.
   - Never fabricate dataset sizes, model metrics, latency benchmarks, calibration scores, or AWS deployment state. Clearly distinguish between *implemented functionality*, *tested functionality*, *measured model results*, and *proposed PRD targets*.

---

## 2. Locked End-to-End Architecture

```
Camera + Microphone (LIVE or REPLAY)
  └── Python 3.11 Edge Agent (Local capture, 16 kHz audio / YAMNet + PCA32 / Isolation Forest, 720p@3-5FPS / RTMDet-tiny + ByteTrack + Farneback optical flow)
        └── 5-second Feature Window Aggregator & 6-Window (30s) Ordered Context Builder
              ├── Telemetry Topic: sonicflow/v1/{stationId}/{zoneId}/{deviceId}/telemetry (QoS 1, X.509 mTLS)
              └── Status Topic:    sonicflow/v1/{stationId}/{zoneId}/{deviceId}/status    (QoS 1, X.509 mTLS)
                    └── AWS IoT Core → AWS IoT Rules Engine (2 SQL rules)
                          └── Amazon SQS Standard Queue (+ Dead-Letter Queue, maxReceiveCount=5)
                                └── AWS Lambda (Inference & Event Dispatcher, ReportBatchItemFailures)
                                      ├── DEVICE_HEARTBEAT → Conditional update on EdgeDevices table (never invokes ML)
                                      └── FEATURE_OBSERVATION → Schema/semantic validation → Idempotency check → Mode selection → Load immutable model bundle from private S3 → XGBoost current-state + conditional hazard inference + calibration + TreeSHAP grouped contributors → Conditional writes to DynamoDB (ZoneObservations, ZoneState, ZoneAlerts)
                                            └── Amazon API Gateway (HTTP API + Cognito JWT Authorizer) → API Lambda (Station/Zone & Group Scope Enforcement)
                                                  └── React Operator Dashboard (CloudFront HTTPS + Private S3 Origin with OAC)
```

### Distributed-Systems Rules
- **No FIFO Assumption**: AWS IoT Core SQS rule actions use **SQS Standard** (at-least-once delivery, unordered).
- **Idempotency**:
  - `observationId` is deterministic: `{deviceId}:{sessionId}:{sequenceNo:06d}`.
  - `heartbeatId` is deterministic: `{deviceId}:{bootId}:{heartbeatSequenceNo:06d}`.
  - `ZoneObservations` puts use a condition expression ensuring `observationId` does not already exist; duplicate deliveries return success without emitting duplicate alerts or side effects.
- **Monotonic State Projection**:
  - `ZoneState` updates conditionally only when the incoming event is newer (higher `sequenceNo` within the same `sessionId`, or newer `windowEnd` timestamp across sessions). Out-of-order historical events may be recorded in `ZoneObservations` without rolling back `ZoneState`.
  - `EdgeDevices` updates conditionally only when `statusAt` / `heartbeatSequenceNo` is newer.

---

## 3. Canonical Feature, Temporal & Mode Contracts

### 3.1 Temporal Window Contract
- **Window duration**: Exactly 5.0 seconds (`windowEnd - windowStart == 5s`, ISO-8601 UTC).
- **Context length**: Exactly 6 consecutive, non-overlapping windows ordered oldest-to-newest (`windowFeatures[0..5]`), representing 30 seconds of history.
- **Envelope timestamps**: Top-level `windowStart` and `windowEnd` must match `windowFeatures[5]` (the newest window).
- **Warm-up**: No `FEATURE_OBSERVATION` is published until 6 valid consecutive windows are available. During warm-up, zone status is `WARMING_UP` (never `NORMAL`).
- **Missing windows**: Never zero-fill or pad missing 5-second windows as valid sensor data.
- **Synchronization**: Audio and video are assigned by capture timestamp. For `MULTIMODAL` mode, `syncErrorMs <= 250` across windows and both modality quality gates must pass.

### 3.2 Acoustic Feature Contract (`featureSchemaVersion = "fusion-features-v1"`)
- **Input**: 16,000 Hz mono float waveform, anti-aliased resampling, no per-window loudness normalization that erases relative energy changes.
- **YAMNet Patching**: 0.96s window, 0.48s hop -> exactly 9 complete patches per 5.0s window (ignore final incomplete tail).
- **Per-window `audio` object**:
  - `embeddingPca`: `float[32]` — 32 PCA components of the mean 1024-D YAMNet embedding (PCA fit on training split only).
  - `embeddingVariation`: `float[8]` — 8 fixed summary statistics of within-window patch embedding variation.
  - `eventScores`: `float[8]` in `[0, 1]` — Mean YAMNet class scores in this exact frozen order (`audio_event_ontology_v1.json`):
    1. `Walk, footsteps` (index `48`)
    2. `Cheering` (index `61`)
    3. `Applause` (index `62`)
    4. `Chatter` (index `63`)
    5. `Crowd` (index `64`)
    6. `Hubbub, speech noise, speech babble` (index `65`)
    7. `Train` (index `323`)
    8. `Train whistle` (index `324`)
  - `mfccMeanStd`: `float[26]` — 13 MFCC means followed by 13 MFCC standard deviations (25 ms Hann frame, 10 ms hop, 512-point FFT, 64 mel bands, 50–7,600 Hz, orthonormal DCT-II).
  - `spectralAndEnergy`: `float[6]` — `[rmsMean, rmsStd, centroidMean, centroidStd, fluxMean, fluxStd]`.
  - `acousticNoveltyIndex`: `float` in `[0, 1]` — Validation-calibrated novelty score from Isolation Forest trained on normal site audio (contextual feature only; must never independently trigger a congestion alert).
  - `quality`: `{ clippingRatio: [0,1], silenceRatio: [0,1], signalQualityProxy: [0,1], microphonePresent: bool }`.

### 3.3 Visual Feature Contract (`featureSchemaVersion = "fusion-features-v1"`)
- **Input**: 720p video sampled at 3 FPS (up to 5 FPS if benchmarked without frame drops), 640x640 letterbox resize.
- **Detector & Tracker**: RTMDet-tiny (COCO person class only, initial conf 0.35) + ByteTrack (high 0.50, low 0.10, match 0.80, max 2.0s unassociated tracklet age) + OpenCV Farneback optical flow. All checkpoints require license verification recorded in `THIRD_PARTY_NOTICES.md`.
- **Per-window `vision` object**:
  - `personCountEstimate`: `int >= 0`
  - `occupancyIndex`: `float` in `[0, 1]`
  - `meanSpeed`: `float >= 0` (normalized image-diagonal units/sec unless ground-plane calibration is active; never display `m/s` without calibration)
  - `stoppedRatio`: `float` in `[0, 1]` (fraction of tracklets with >=2.0s continuity below zone stopped speed threshold)
  - `counterFlowRatio`: `float` in `[0, 1]` (share of tracklet movement with dot product `<= -0.5` against configured dominant-flow unit vector)
  - `flowInRate`, `flowOutRate`: `float >= 0` (virtual-line crossings per 5s window multiplied by 12 -> crossings/minute)
  - `densityGrowthRate`: `float` (occupancy change per second)
  - `opticalFlowMean`, `opticalFlowVariance`: `float >= 0`
  - `quality`: `{ detectionCoverage: [0,1], frameDropRatio: [0,1], blurProxy: [0,1], occlusionProxy: [0,1], cameraPresent: bool }`

### 3.4 Cross-Modal Interaction Contract
- **Per-window `interaction` object**:
  - `densityGrowthXAudioNovelty`: `float`
  - `stoppedXCounterFlow`: `float` in `[0, 1]`
  - `crowdSoundXFlowSlowdown`: `float` in `[0, 1]`
  - `qualityAgreement`: `float` in `[0, 1]`

### 3.5 Prediction Targets & Conditional Hazard Math
- `currentState`: `NORMAL | FLOW_BUILDUP | CONGESTED | RECOVERY | UNKNOWN`
- `forecastStatus`: `VALID | CURRENTLY_CONGESTED | WARMING_UP | STALE | DEGRADED | NO_PREDICTION`
- `forecastMode`: `MULTIMODAL | VISION_ONLY | AUDIO_STATUS_ONLY | NO_PREDICTION`
- **Two Conditional Hazard Heads**:
  - `h30`: $P(\text{onset in } (t, t+30\text{s}] \mid \text{history, at-risk at } t)$
  - `h30_60`: $P(\text{onset in } (t+30\text{s}, t+60\text{s}] \mid \text{no onset in } (t, t+30\text{s}], \text{history})$
  - `pCongestion30s = h30`
  - `pCongestion60s = h30 + (1.0 - h30) * h30_60`
  - **Invariant**: Whenever `forecastStatus == "VALID"`, `0.0 <= pCongestion30s <= pCongestion60s <= 1.0` must hold by construction.
  - **Null Rules**:
    - When `currentState == "CONGESTED"`, `forecastStatus` MUST be `"CURRENTLY_CONGESTED"`, and `h30`, `h30_60`, `pCongestion30s`, `pCongestion60s` MUST all be `null`.
    - When `forecastMode` is `AUDIO_STATUS_ONLY` or `NO_PREDICTION`, or `forecastStatus` is `WARMING_UP`, `STALE`, `DEGRADED`, or `NO_PREDICTION`, all four probability fields MUST be `null` and `reason` MUST be populated.
- **Mode Isolation**:
  - `VISION_ONLY` must use a separately trained and calibrated vision-only model bundle. Never zero-impute audio columns and feed them into the multimodal model.

---

## 4. Repository Structure & Engineering Conventions

Maintain the repository layout defined in PRD §19.1:
```
SONICFLOW/
  AGENTS.md
  README.md
  THIRD_PARTY_NOTICES.md
  .gitignore
  docs/
    reference/
      contracts-v2.1/   # Unmodified normative v2.1 contract bundle + SHA256SUMS (byte-identical)
    contracts/          # Runtime JSON schemas + corrected project-local examples (p60 = 0.5998)
    CONTRACT_ERRATA.md
    DECISIONS.md
    TRACEABILITY_MATRIX.md
    KNOWN_LIMITATIONS.md
    IMPLEMENTATION_STATUS.md
    PRD.md
    ARCHITECTURE.md
    DATASET.md
    ANNOTATION.md
    TRAINING.md
    EVALUATION.md
    AWS_DEPLOYMENT.md
    PRIVACY.md
    RUNBOOK.md
  edge-agent/
    sonicflow_edge/
      capture/ audio/ vision/ sync/ features/ mqtt/ health/
    config/ schemas/ tests/
  ml/
    datasets/ manifests/ labels/ preprocessing/ audio/ vision/ fusion/
    experiments/ evaluation/ artifacts/ model_cards/
  backend/
    inference_lambda/ api_lambda/ schemas/ tests/
  frontend/
    src/ pages/ components/ dashboard/ api/
  infrastructure/
    template.yaml parameters/ policies/ scripts/
  tests/
    unit/ integration/ e2e/ fault_injection/
  scripts/
    train/ evaluate/ package_model/ deploy/ replay/
```

### Coding & Operational Standards
1. **Python Runtime**: Python 3.11 managed with `uv` / pinned lockfiles.
2. **Validation**: Every incoming/outgoing payload must be validated with both JSON Schema Draft 2020-12 (`docs/contracts/schemas/*.schema.json`) and explicit runtime semantic validators (finite numbers, no `NaN`/`Inf`, window duration = 5s, 6 consecutive non-overlapping windows, envelope timestamps = window 6, `syncErrorMs <= 250` for `MULTIMODAL`, hazard probability coherence).
3. **Secrets & Credentials**: Never commit X.509 certificates, private keys, `.env` secrets, or AWS credentials to Git.
4. **Testing Discipline**: Every vertical slice requires unit, contract, and fault-injection/integration tests executed via `pytest` before marking a milestone complete.
