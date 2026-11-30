# SONICFLOW v2.1 Contract Bundle

This folder is the normative companion contract for the SONICFLOW PRD v2.1. It is intended to be copied into `docs/contracts/` in the implementation repository.

## Files

- `schemas/feature-observation.schema.json` — MQTT telemetry envelope containing exactly six five-second feature windows.
- `schemas/device-heartbeat.schema.json` — device health/status event. Heartbeats must never invoke ML inference.
- `schemas/prediction-response.schema.json` — response returned by the authenticated API.
- `feature-schema.v1.json` — canonical dimensions, class-score order, processing defaults, interaction-feature order and forecast semantics.
- `examples/` — schema-valid event and response examples.

## MQTT topics

- Feature event: `sonicflow/v1/{stationId}/{zoneId}/{deviceId}/telemetry`
- Heartbeat event: `sonicflow/v1/{stationId}/{zoneId}/{deviceId}/status`

Use MQTT QoS 1. The cloud path is AWS IoT Core → IoT Rule → SQS Standard/DLQ → Lambda. Delivery is at-least-once and not ordered. The server must be idempotent on `observationId` / `heartbeatId` and must update latest zone state only when a sequence/timestamp is newer.

## Semantic validation required in addition to JSON Schema

1. `windowFeatures` has six windows, oldest to newest; every window duration is exactly five seconds.
2. Windows are consecutive and non-overlapping; no missing window is zero-filled.
3. The envelope `windowStart`/`windowEnd` match the newest window; `sequenceNo` increases within a device session.
4. For `MULTIMODAL`, audio/video synchronization error is ≤250 ms and both modality quality gates pass.
5. `eventScores` order is: Walk, footsteps (48); Cheering (61); Applause (62); Chatter (63); Crowd (64); Hubbub, speech noise, speech babble (65); Train (323); Train whistle (324).
6. `pCongestion60s = h30 + (1-h30)*h30_60`; therefore `0 ≤ pCongestion30s ≤ pCongestion60s ≤ 1`.
7. If current state is `CONGESTED`, use `CURRENTLY_CONGESTED` and null future-onset probabilities. `AUDIO_STATUS_ONLY` and `NO_PREDICTION` never return a congestion forecast.
8. Validate all numeric values are finite; reject NaN and Infinity. Validate any out-of-range feature before inference.

## Versioning

The JSON envelope version (`schemaVersion`), feature definition (`featureSchemaVersion`), model (`modelVersion`) and probability calibration (`calibrationVersion`) are separate. Never mutate a released feature definition in place. Any feature order, dimension, meaning, unit or transform change requires a new `featureSchemaVersion`, retraining, evaluation and compatibility tests.

## Example validation

Validate each example with a JSON Schema Draft 2020-12 validator. JSON Schema validates structure and array dimensions; semantic checks listed above must be implemented in application code.
