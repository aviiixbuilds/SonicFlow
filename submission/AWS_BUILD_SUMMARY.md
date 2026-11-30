# SONICFLOW — AWS Architecture & Build Summary (`AWS_BUILD_SUMMARY.md`)

## 1. End-to-End AWS Serverless Data Plane (`infrastructure/template.yaml`)

AWS is the active telemetry ingestion, queueing, cloud inference, state persistence, and authenticated delivery plane for SONICFLOW—not merely static website hosting.

| AWS Service | Resource Name in `infrastructure/template.yaml` | Operational Responsibility in SONICFLOW |
| :--- | :--- | :--- |
| **AWS IoT Core** | `SonicFlowEdgeThing`, `SonicFlowDeviceScopedPolicy` | Authenticates each edge device via unique X.509 certificates over mTLS (MQTT QoS 1) and scopes publishing strictly to `sonicflow/v1/{stationId}/{zoneId}/{deviceId}/telemetry` and `/status`. |
| **AWS IoT Rules Engine** | `SonicFlowTelemetryIoTRule`, `SonicFlowHeartbeatIoTRule` | Two SQL rules route `/telemetry` (`FEATURE_OBSERVATION`) and `/status` (`DEVICE_HEARTBEAT`) to SQS Standard via a least-privilege IAM role. |
| **Amazon SQS Standard + DLQ** | `SonicFlowIngestionQueue`, `SonicFlowIngestionDLQ` | Buffers device telemetry with 180s visibility timeout (`6x` Lambda timeout) and redrives poison-pill messages after `maxReceiveCount = 5` to the Dead-Letter Queue. |
| **AWS Lambda (Inference)** | `SonicFlowInferenceFunction` | Polls SQS with `ReportBatchItemFailures`; validates JSON Schema & semantics; enforces idempotency; verifies SHA-256 model bundle from private S3; runs XGBoost current-state + conditional hazard inference + Platt calibration + TreeSHAP grouped attributions; updates DynamoDB conditionally. |
| **AWS Lambda (API)** | `SonicFlowApiFunction` | Serves all 10 PRD §13.5 REST routes; enforces server-side Cognito station/zone scope; performs $O(1)$ alert lookups via `AlertIdIndex` GSI; records separate audited acknowledgements and resolutions. |
| **Amazon DynamoDB** | `ZoneObservationsTable`, `ZoneStateTable`, `ZoneAlertsTable`, `EdgeDevicesTable`, `SessionsTable` | Persists immutable observations (with condition expression & TTL), monotonic latest zone state, alerts (`AlertIdIndex` GSI), device heartbeats, and session metadata. |
| **Amazon S3 (Private)** | `SonicFlowModelRegistryBucket`, `SonicFlowFrontendBucket` | Stores versioned immutable model bundles (`artifacts/v1.0.0/`) and private React frontend assets with all public ACLs/policies blocked. |
| **Amazon CloudFront + OAC** | `SonicFlowDashboardDistribution`, `SonicFlowFrontendOAC` | Delivers the React Operator Dashboard over HTTPS from the private S3 origin using Origin Access Control (SigV4). |
| **Amazon Cognito** | `SonicFlowOperatorUserPool`, `CognitoGroupOperator`, `Supervisor`, `Admin` | Manages operator identities, JWT issuance, and RBAC groups (`operator`, `supervisor`, `admin`). |
| **Amazon API Gateway** | `SonicFlowHttpApi` | Fronts the API Lambda with a Cognito JWT Authorizer and CORS restricted to the CloudFront HTTPS origin. |
| **Amazon CloudWatch** | `DLQMessagesVisibleAlarm`, `InferenceLambdaErrorsAlarm` | Monitors SQS DLQ depth, inference errors, and structured logs. |
| **AWS Budgets** | `SonicFlowMonthlyCostBudget` | Enforces cost guardrails with email alerts at 50%, 80%, and 100% of the monthly budget threshold. |

---

## 2. Distributed-Systems Correctness Guarantees
1. **No FIFO Assumption on IoT-to-SQS**: Since AWS IoT Core SQS actions use SQS Standard (at-least-once, unordered), SONICFLOW enforces deterministic `observationId` (`{deviceId}:{sessionId}:{sequenceNo:06d}`) and `heartbeatId` (`{deviceId}:{bootId}:{heartbeatSequenceNo:06d}`).
2. **Idempotent Deduplication (`TC-011`)**: Duplicate SQS deliveries of an already-processed `observationId` return success without creating duplicate observations or duplicate alert transitions.
3. **Monotonic State Projection (`TC-012`, `TC-025`)**: Out-of-order historical events are stored in `ZoneObservations` for audit but rejected from rolling back `ZoneState` or `EdgeDevices.lastSeenAt`.
