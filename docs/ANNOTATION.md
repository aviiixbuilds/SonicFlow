# SONICFLOW — Annotation Handbook & Congestion-Onset Rubric (`ANNOTATION.md`)

> Machine-readable rubric: `ml/labels/annotation_rubric_v1.json` (`annotation-rubric-v1.0`).

## 1. Two-of-Three Operational Congestion-Onset Rubric (PRD §10.4)
Annotators mark `CONGESTION_ONSET` at the first timestamp where at least **2 of the following 3 criteria** are present and sustained for **>= 10.0 seconds**:
1. **Queue / Backlog Expansion**: A queue or backlog persists and expands into a defined circulation path, stairway landing, or access point.
2. **Persistent Stop-and-Go / Near-Stationary Movement**: Pedestrian movement becomes persistently stop-and-go or near-stationary (`stoppedRatio` above zone threshold) rather than a momentary pause.
3. **Sustained Throughput Mismatch**: Outflow across the configured virtual counting line drops while inflow or occupancy remains elevated.

## 2. Anti-Circularity & Adjudication Rules
- Annotators review only the visual timeline and zone boundary overlays; they **never** view audio anomaly scores or model predictions while assigning congestion labels.
- Two independent annotators label each session; disagreements exceeding 5.0 seconds on onset time are resolved by a third adjudicator or excluded as uncertain.
