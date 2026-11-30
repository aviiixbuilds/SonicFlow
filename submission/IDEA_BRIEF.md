# SONICFLOW — Idea Brief (`IDEA_BRIEF.md`)
**Campus to Cloud Hackathon Sponsored by AWS • Techfest, IIT Bombay**

---

## 1. Problem Framing & Indian Public-Transport Context
Indian suburban and intercity railway stations (such as Mumbai Central, Dadar, CSMT, and Howrah) experience rapid passenger-flow transitions around train arrivals, foot-over-bridge (FOB) stairways, concourse exits, and narrow platform passages.
- **Limitation of Static Headcounts**: A single CCTV frame or headcount measures instantaneous occupancy, not *how flow is evolving*. A platform with 50 steadily walking passengers is operationally normal, whereas 35 passengers stalling against opposing counter-flow at an FOB landing can transition into sustained congestion within 30–60 seconds.
- **Limitation of Naive Audio Triggers**: Railway acoustics contain loud but benign events—train arrivals, horn blasts, and PA announcements—that cause high false-alarm rates if treated as standalone danger triggers.

## 2. The SONICFLOW Solution & Product Thesis
**SONICFLOW** is a privacy-first, multimodal predictive crowd-flow intelligence platform that listens to and observes a monitored zone over a 30-second sliding history (six consecutive five-second windows) to estimate the current operational flow state (`NORMAL`, `FLOW_BUILDUP`, `CONGESTED`, `RECOVERY`) and forecast the conditional probability of congestion onset within the next **30 seconds (`pCongestion30s`)** and **60 seconds (`pCongestion60s`)**.

### Core Differentiators
1. **Testable Multimodal Hypothesis (Not Novelty for Novelty's Sake)**:
   - Combines localized visual movement features (`RTMDet-tiny` person detection + `ByteTrack` short-term anonymous tracklets + Farneback optical flow + zone polygon/virtual line crossings) with environmental acoustic context (`YAMNet` embeddings compressed via `PCA32` + 8 frozen AudioSet classes + 26-D MFCC + site-relative `IsolationForest` novelty).
   - Evaluates `Vision-Only`, `Audio-Only`, and `Multimodal Fused` models on identical session-disjoint splits.
2. **Mathematically Coherent Two-Head Conditional Hazard Forecasting**:
   - Models $h_{30} = P(\text{onset in } (t, t+30\text{s}] \mid \text{at-risk at } t)$ and $h_{30\_60} = P(\text{onset in } (t+30\text{s}, t+60\text{s}] \mid \text{no onset in } (t, t+30\text{s}])$.
   - Guarantees $0 \le p_{30} \le p_{60} \le 1$ by construction: $p_{60} = h_{30} + (1 - h_{30}) \cdot h_{30\_60}$.
   - Suppresses future onset probabilities (`null`) when a zone is already `CONGESTED` or when sensors degrade.
3. **Explicit Degraded Operating Modes ("Fail Visibly")**:
   - Exposes `MULTIMODAL`, `VISION_ONLY` (using a separately trained and calibrated vision-only model bundle, never zero-imputing missing audio), `AUDIO_STATUS_ONLY`, and `NO_PREDICTION`.
4. **Local-First Media Privacy & Human-in-the-Loop Safety**:
   - Raw passenger audio and video stay on the edge device (`0` raw media bytes uploaded to AWS).
   - Zero facial recognition, person re-identification, voiceprints, speech transcription, or emotion/panic claims.
   - All alerts are advisory (`"Inspect zone"`, `"Review entrance flow"`, `"Consider staff presence"`), with separate audited **Acknowledgement** and **Resolution** operator workflows.
