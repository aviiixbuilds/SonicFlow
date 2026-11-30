# SONICFLOW — Third-Party Software, Model & Dataset Notices (`THIRD_PARTY_NOTICES.md`)

> **Model Licensing Gate Compliance (PRD §8.2 & `VIS-08`)**:
> Every model architecture, library, pretrained checkpoint, and public reference dataset used or referenced by SONICFLOW has been reviewed for code and weight licensing obligations prior to integration. No AGPL-3.0 (e.g., default Ultralytics YOLOv8) or GPL-3.0 (e.g., `cython-bbox`) packages are included in SONICFLOW.

---

## 1. Pretrained Models & Reference Architectures

### 1.1 YAMNet Environmental Audio Encoder
- **Component**: Audio embedding (1024-D) and 521-class AudioSet environmental event scoring (`edge-agent/sonicflow_edge/audio/`, `ml/audio/`).
- **Upstream Source**: Google Research — TensorFlow Models (`research/audioset/yamnet`) & `yamnet_class_map.csv`.
- **Code License**: **Apache License 2.0**.
- **Pretrained Checkpoint / Class Map License**: **Apache License 2.0** (released by Google LLC).
- **Frozen 8-Class Ontology Subset (`audio_event_ontology_v1.json`)**:
  1. `48`: `Walk, footsteps`
  2. `61`: `Cheering`
  3. `62`: `Applause`
  4. `63`: `Chatter`
  5. `64`: `Crowd`
  6. `65`: `Hubbub, speech noise, speech babble`
  7. `323`: `Train`
  8. `324`: `Train whistle`
- **Usage Constraint**: Used strictly for environmental acoustic representation and context; never used for speech recognition, speaker identification, or emotion/panic classification.

### 1.2 RTMDet-tiny Person Detector
- **Component**: Person-class (`COCO class 0`) bounding-box detector at 640x640 letterbox (`edge-agent/sonicflow_edge/vision/`, `ml/vision/`).
- **Upstream Source**: OpenMMLab MMDetection (`configs/rtmdet/rtmdet_tiny_8xb32-300e_coco.py`).
- **Code License**: **Apache License 2.0** (OpenMMLab).
- **Checkpoint License**: **Apache License 2.0** (OpenMMLab model zoo weights trained on COCO 2017; COCO annotations licensed under **CC-BY-4.0**).
- **Runtime Note**: Executed via ONNX Runtime / NumPy detector pipeline with configurable checkpoint SHA-256 verification so macOS ARM64 and Linux x86_64 edge hosts do not require fragile C++ `mmcv` compilation.

### 1.3 ByteTrack Multi-Object Association
- **Component**: Short-term person tracklet association across 3–5 FPS sampled frames (`edge-agent/sonicflow_edge/vision/tracker.py`).
- **Upstream Reference**: FoundationVision ByteTrack (`https://github.com/FoundationVision/ByteTrack`).
- **Reference License**: **MIT License** (Copyright (c) 2021 Yifu Zhang).
- **Implementation Note**: Implemented in clean Python/NumPy/SciPy (`scipy.optimize.linear_sum_assignment` + vectorized box IoU + Kalman filter state estimator) without the GPL-3.0 `cython-bbox` dependency. Tracklet IDs are ephemeral session-local integers (maximum 2.0-second unassociated age) and never persist across sessions or cameras.

### 1.4 OpenCV Farneback Dense Optical Flow
- **Component**: Zone-level dense optical flow magnitude and variance (`cv2.calcOpticalFlowFarneback`).
- **Package**: `opencv-python-headless`
- **License**: **Apache License 2.0**.

---

## 2. Core Python & Frontend Libraries

| Package | Role | License |
| :--- | :--- | :--- |
| `numpy` | Array mathematics, FFT/DCT-II acoustic transforms, linear regression | BSD-3-Clause |
| `scipy` | Anti-aliased polyphase audio resampling (`resample_poly`), Hungarian matching | BSD-3-Clause |
| `scikit-learn` | `PCA(32)`, `StandardScaler`, `IsolationForest`, `LogisticRegression`, calibration | BSD-3-Clause |
| `xgboost` | Multi-class current-state classifier and binary logistic `h30`, `h30_60` hazard models | Apache-2.0 |
| `shap` / TreeSHAP | Tree feature attribution aggregated into 5 operator-facing feature groups | MIT |
| `jsonschema` | JSON Schema Draft 2020-12 contract validation | MIT |
| `pydantic` | Typed configuration and API payload validation | MIT |
| `boto3` / `botocore` | AWS S3, DynamoDB, SQS, IoT Core, CloudWatch integration | Apache-2.0 |
| `pytest` | Automated unit, contract, fault-injection, and integration testing | MIT |
| `react`, `react-dom`, `vite`, `tailwindcss`, `lucide-react` | Operator dashboard UI | MIT |

---

## 3. Public & Controlled Datasets Governance (PRD §10.1)

| Dataset | Role in SONICFLOW | License / Terms & Mandatory Limitations |
| :--- | :--- | :--- |
| **SONICFLOW-INDIA-PILOT-v1** | Primary deterministic multi-session synchronized development & replay dataset | Project-generated synthetic/controlled pilot dataset. Explicitly labeled `SYNTHETIC_DEVELOPMENT_DATASET` / `EXPLORATORY`. Never claimed as real railway passenger footage or safety certification evidence. |
| **DISCO** (GeWu-Lab) | Auxiliary paired audio-visual crowd counting representation research | Academic/research terms. Not continuous synchronized railway video; contains no congestion-onset timestamps. |
| **UCF-QNRF** | Auxiliary still-image visual crowd density evaluation | University of Central Florida research terms. Contains no audio or temporal sequences. |
| **FSD50K** | Auxiliary environmental sound-event analysis | Per-clip Creative Commons licenses (CC-BY, CC0, CC-BY-NC); requires attribution if redistributed. Not station-specific. |
| **ShanghaiTech Campus** | Auxiliary visual motion research | Academic research terms; campus anomalies do not equal railway congestion. |
