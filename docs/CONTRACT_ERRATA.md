# SONICFLOW — Contract Bundle v2.1 Errata & Normative Wire Resolutions (`CONTRACT_ERRATA.md`)

## 1. Purpose & Reference Preservation

The original upstream `SONICFLOW_Contract_Bundle_v2.1.zip` is preserved **byte-identically** under:
- `docs/reference/contracts-v2.1/`

Its SHA-256 manifest (`docs/reference/contracts-v2.1/SHA256SUMS`) passes verification without modification:
```bash
cd docs/reference/contracts-v2.1 && shasum -a 256 -c SHA256SUMS
```

Project-local runtime schemas and corrected examples reside under `docs/contracts/`.

---

## 2. Documented Errata

### Erratum E-001: Illustrative `pCongestion60s` Value in Upstream `prediction-response.example.json`
- **Upstream Reference File**: `docs/reference/contracts-v2.1/examples/prediction-response.example.json` (SHA-256: `24c6348655378b31989911f45494410982ab384b921ad051dd14b7cd47b57562`)
- **Discrepancy**:
  - The upstream example specifies `"h30": 0.42` and `"h30_60": 0.31`, alongside `"pCongestion30s": 0.42` and `"pCongestion60s": 0.4498` (while PRD v2.2 §13.4 shows `"pCongestion60s": 0.55` with a note that example probabilities are illustrative).
  - Under the locked conditional hazard formula (PRD §9.3, §11.3, and `feature-schema.v1.json`):
    $$\text{pCongestion30s} = h_{30}$$
    $$\text{pCongestion60s} = h_{30} + (1 - h_{30}) \cdot h_{30\_60}$$
  - Substituting $h_{30} = 0.42$ and $h_{30\_60} = 0.31$:
    $$\text{pCongestion60s} = 0.42 + (1 - 0.42) \times 0.31 = 0.42 + 0.1798 = 0.5998$$
- **Resolution**:
  - `docs/reference/contracts-v2.1/examples/prediction-response.example.json` is retained untouched (`0.4498`) as historical audit evidence and so `SHA256SUMS` remains valid.
  - `docs/contracts/examples/prediction-response.example.json` uses the mathematically exact value `0.5998`.
  - All runtime code and unit/contract tests enforce `abs(pCongestion60s - (h30 + (1.0 - h30) * h30_60)) <= 1e-6` and `0.0 <= pCongestion30s <= pCongestion60s <= 1.0`.

### Erratum E-002: Abbreviated Prose Field Names in PRD §13.2 / §13.3 vs. Authoritative JSON Schema
- **Discrepancy**:
  - PRD v2.2 Table 13.2 refers to the anomaly field as `audio.anomaly`, and the abbreviated snippet in PRD §13.3 omits `modelFeatureVersion` and shows `"quality": {}` at the window level rather than nested inside `audio` and `vision`.
- **Resolution**:
  - `schemas/feature-observation.schema.json` and `feature-schema.v1.json` are the strict wire-format authority (`additionalProperties: false`).
  - All telemetry events include root `modelFeatureVersion`, window-level `windowQuality` (`GOOD | DEGRADED | INVALID`), `audio.acousticNoveltyIndex`, nested `audio.quality`, nested `vision.quality`, and `interaction` (`densityGrowthXAudioNovelty`, `stoppedXCounterFlow`, `crowdSoundXFlowSlowdown`, `qualityAgreement`).

### Erratum E-003: First-Window `densityGrowthRate` Calculation Without Zero-Imputation
- **Discrepancy**:
  - PRD §8.3.1 notes that the first five-second window has no prior window delta and warns against zero-filling, while `schemas/feature-observation.schema.json` requires `vision.densityGrowthRate` to be a finite `number` in every window of `windowFeatures[6]` (`additionalProperties: false`).
- **Resolution**:
  - For the first five-second window of a session (where no prior five-second window exists), `densityGrowthRate` is computed via ordinary least-squares linear regression of valid frame-level `occupancyIndex` measurements against their actual capture timestamps $(t_i, \text{occupancyIndex}_i)$ inside that 5.0-second window.
  - Missing or invalid sensor measurements are never zero-imputed; if fewer than 2 valid frame measurements exist in the window, the window is marked `INVALID` / `DEGRADED` and excluded from valid forecast sequences.

### Erratum E-004: Alert Lookup by `{alertId}` Without DynamoDB Table Scan
- **Discrepancy**:
  - PRD §13.5 defines `POST /v1/alerts/{alertId}/acknowledgements` and `POST /v1/alerts/{alertId}/resolution` keyed solely by `alertId`, whereas PRD §13.6 defines `ZoneAlerts` with `PK = ZONE#{stationId}#{zoneId}` and `SK = ALERT#{createdAt}#{alertId}`.
- **Resolution**:
  - `ZoneAlerts` includes a Global Secondary Index `AlertIdIndex` with partition key `alertId`.
  - The API handler queries `AlertIdIndex` in $O(1)$ to retrieve the base item (`PK`, `SK`, `stationId`, `zoneId`), verifies the authenticated operator's Cognito JWT station/zone scope server-side, and then performs a conditional update on the base table. Table scans are prohibited.
