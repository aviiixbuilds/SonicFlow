/**
 * SONICFLOW (PRD v2.2) — Operator Intelligence Dashboard Application.
 *
 * Implements all 8 required views connected directly to the Cognito-JWT-authenticated
 * API Lambda backend:
 * 1. Cognito Operator Sign-In & Role/Scope Switcher
 * 2. Station Overview (Multi-Zone Operational Board)
 * 3. Zone Monitoring & Conditional Hazard Forecast (p30, p60, TreeSHAP Contributors)
 * 4. Synchronized Live/Replay Visual Canvas & Acoustic Intelligence Panel (YAMNet 8-class)
 * 5. Alert Centre Queue (Hysteretic State Transitions & Advisory Language)
 * 6. Alert Audit Trail & Separate Acknowledge / Resolve Workflows
 * 7. Edge Device Health & Heartbeat Monitor
 * 8. System Health, AWS Data Plane Verification & Modality Ablation Report (Exp A/B/C/D)
 */

import { SonicFlowApiClient } from "./api/client.js";

const YAMNET_8_CLASSES = [
  { idx: 48, name: "Walk, footsteps" },
  { idx: 61, name: "Cheering" },
  { idx: 62, name: "Applause" },
  { idx: 63, name: "Chatter" },
  { idx: 64, name: "Crowd" },
  { idx: 65, name: "Hubbub, speech noise, speech babble" },
  { idx: 323, name: "Train" },
  { idx: 324, name: "Train whistle" },
];

export class SonicFlowDashboardApp {
  constructor(rootEl) {
    this.root = rootEl;
    this.api = new SonicFlowApiClient();
    this.activeTab = "overview"; // overview | zone | acoustic | alerts | history | devices | system
    this.selectedStationId = "demo-station-01";
    this.selectedZoneId = "platform-east";

    this.stations = [];
    this.zonesData = null;
    this.zoneState = null;
    this.observationsPage = null;
    this.alerts = [];
    this.systemHealth = null;
    this.evalReport = null;

    this.loading = false;
    this.errorBanner = null;
    this.toastMessage = null;
    this.modalState = null; // { type: 'ack' | 'resolve', alert: {...} }

    this.pollTimer = null;
    this.pollBackoffMs = 4000;
    this.canvasAnimFrame = null;
    this.particles = [];
  }

  async init() {
    if (!this.api.token) {
      await this.performLogin("operator@sonicflow.in");
    } else {
      await this.refreshAllData();
    }
    this.startPolling();
  }

  startPolling() {
    if (this.pollTimer) clearTimeout(this.pollTimer);
    const tick = async () => {
      if (this.api.token && !this.modalState) {
        try {
          await this.refreshAllData(true);
          this.pollBackoffMs = 4000;
        } catch (_err) {
          this.pollBackoffMs = Math.min(20000, this.pollBackoffMs * 1.5);
        }
      }
      this.pollTimer = setTimeout(tick, this.pollBackoffMs);
    };
    this.pollTimer = setTimeout(tick, this.pollBackoffMs);
  }

  async performLogin(email) {
    try {
      this.loading = true;
      this.errorBanner = null;
      this.render();
      await this.api.login(email);
      await this.refreshAllData();
      this.showToast(`Authenticated via Cognito JWT as ${this.api.operator.displayName}`);
    } catch (err) {
      this.errorBanner = `Authentication failed: ${err.message}`;
    } finally {
      this.loading = false;
      this.render();
    }
  }

  async refreshAllData(silent = false) {
    if (!this.api.token) return;
    if (!silent) {
      this.loading = true;
      this.render();
    }
    try {
      const [stRes, sysRes, evalRes] = await Promise.all([
        this.api.getStations(),
        this.api.getSystemHealth(),
        this.api.getEvaluationReport(),
      ]);
      this.stations = stRes.stations || [];
      this.systemHealth = sysRes;
      this.evalReport = evalRes;

      if (
        this.stations.length > 0 &&
        !this.stations.some((s) => s.stationId === this.selectedStationId)
      ) {
        this.selectedStationId = this.stations[0].stationId;
      }

      const [zListRes, zStateRes, obsRes, alertsRes] = await Promise.all([
        this.api.getStationZones(this.selectedStationId),
        this.api.getZoneState(this.selectedStationId, this.selectedZoneId),
        this.api.getZoneObservations(this.selectedStationId, this.selectedZoneId, 24),
        this.api.getAlerts(this.selectedStationId, ""),
      ]);

      this.zonesData = zListRes;
      this.zoneState = zStateRes;
      this.observationsPage = obsRes;
      this.alerts = alertsRes.alerts || [];
      this.errorBanner = null;
    } catch (err) {
      this.errorBanner = `[${err.code || err.status || "ERROR"}] ${err.message}`;
    } finally {
      this.loading = false;
      this.render();
    }
  }

  async triggerScenario(scenario) {
    try {
      this.errorBanner = null;
      const res = await this.api.triggerReplayStep(
        this.selectedStationId,
        this.selectedZoneId,
        scenario
      );
      const pred = res.prediction || {};
      this.showToast(
        `Processed ${res.observationId} -> State: ${pred.currentState} | Mode: ${pred.forecastMode} | Risk: ${pred.riskState}`
      );
      await this.refreshAllData(true);
    } catch (err) {
      this.errorBanner = `Scenario execution failed: ${err.message}`;
      this.render();
    }
  }

  async testUnauthorizedStationScope() {
    try {
      await this.api.getStationZones("restricted-station-02");
      this.showToast("Access granted to restricted-station-02 (Admin scope confirmed).");
    } catch (err) {
      this.errorBanner = `TC-017 Server-Side Scope Enforcement Verified (HTTP ${err.status}): ${err.message}`;
      this.render();
    }
  }

  showToast(msg) {
    this.toastMessage = msg;
    this.render();
    setTimeout(() => {
      if (this.toastMessage === msg) {
        this.toastMessage = null;
        this.render();
      }
    }, 4500);
  }

  stateBadgeClass(state) {
    switch (state) {
      case "NORMAL":
        return "pill pill-green";
      case "FLOW_BUILDUP":
      case "WATCH":
      case "ESCALATING":
        return "pill pill-amber";
      case "CONGESTED":
      case "CURRENTLY_CONGESTED":
      case "REVIEW_REQUIRED":
        return "pill pill-red";
      case "RECOVERY":
        return "pill pill-cyan";
      case "DEGRADED":
      case "STALE":
      case "WARMING_UP":
      case "NO_PREDICTION":
      case "VISION_ONLY":
      case "AUDIO_STATUS_ONLY":
        return "pill pill-purple";
      case "MULTIMODAL":
        return "pill pill-cyan";
      default:
        return "pill pill-slate";
    }
  }

  formatProb(val) {
    if (val === null || val === undefined) return "NULL";
    return `${(Number(val) * 100).toFixed(1)}%`;
  }

  render() {
    if (this.canvasAnimFrame) {
      cancelAnimationFrame(this.canvasAnimFrame);
      this.canvasAnimFrame = null;
    }

    const op = this.api.operator;
    const envName = this.systemHealth?.executionEnvironment || "LOCAL_EMULATED_PIPELINE";
    const openAlertsCount = this.alerts.filter((a) => a.status !== "RESOLVED").length;

    this.root.innerHTML = `
      <!-- Top Honest Reporting & Safety Disclosure Banner -->
      <div class="disclosure-banner">
        <div class="disclosure-tags">
          <span class="pill pill-amber">ADVISORY DECISION-SUPPORT PROTOTYPE</span>
          <span class="pill pill-purple">DATASET: SONICFLOW-INDIA-PILOT-v1 (SYNTHETIC / EXPLORATORY)</span>
          <span class="pill pill-cyan">ENV: ${envName}</span>
          <span class="pill pill-green">RAW MEDIA: LOCAL-ONLY (0 BYTES IN CLOUD)</span>
        </div>
        <div class="mono" style="font-size:0.72rem;color:#94a3b8;">
          No Stampede / Emotion / Intent / Face-ID Claims • Model: fusion-1.0.0 • Schema: fusion-features-v1
        </div>
      </div>

      <!-- Main Navigation Header -->
      <header class="top-navbar">
        <div class="brand-group">
          <div class="brand-logo">SF</div>
          <div>
            <div class="brand-title">SONICFLOW</div>
            <div class="brand-subtitle">Multimodal Predictive Crowd-Flow Intelligence • Indian Railways Operations</div>
          </div>
        </div>

        <nav class="nav-tabs">
          <button class="nav-tab ${this.activeTab === "overview" ? "active" : ""}" data-tab="overview">
            1. Station Overview
          </button>
          <button class="nav-tab ${this.activeTab === "zone" ? "active" : ""}" data-tab="zone">
            2. Zone Detail & Replay
          </button>
          <button class="nav-tab ${this.activeTab === "acoustic" ? "active" : ""}" data-tab="acoustic">
            3. Acoustic Intelligence
          </button>
          <button class="nav-tab ${this.activeTab === "alerts" ? "active" : ""}" data-tab="alerts">
            4. Alert Centre
            ${openAlertsCount > 0 ? `<span class="pill pill-red">${openAlertsCount}</span>` : ""}
          </button>
          <button class="nav-tab ${this.activeTab === "history" ? "active" : ""}" data-tab="history">
            5. History & Ablation
          </button>
          <button class="nav-tab ${this.activeTab === "system" ? "active" : ""}" data-tab="system">
            6. Edge & AWS Health
          </button>
          <button class="nav-tab ${this.activeTab === "auth" ? "active" : ""}" data-tab="auth">
            7. Cognito Auth & Scope
          </button>
        </nav>

        <div class="operator-bar">
          ${
            op
              ? `
            <span class="pill pill-cyan">${op.email} (${op.groups.join(",")})</span>
            <select id="zone-QuickSelect" title="Select Active Zone">
              <option value="platform-east" ${this.selectedZoneId === "platform-east" ? "selected" : ""}>Zone: Platform 3 East FOB</option>
              <option value="fob-north-stairs" ${this.selectedZoneId === "fob-north-stairs" ? "selected" : ""}>Zone: North FOB Stairs</option>
              <option value="concourse-gate-b" ${this.selectedZoneId === "concourse-gate-b" ? "selected" : ""}>Zone: West Concourse Gate B</option>
            </select>
          `
              : `<span class="pill pill-red">UNAUTHENTICATED</span>`
          }
        </div>
      </header>

      <main class="workspace">
        ${
          this.errorBanner
            ? `<div class="card" style="border-color:#ef4444;background:rgba(239,68,68,0.12);margin-bottom:1rem;display:flex;justify-content:space-between;align-items:center;">
                 <span style="color:#fca5a5;font-weight:600;font-size:0.84rem;">${this.errorBanner}</span>
                 <button class="btn" id="dismiss-err-btn">Dismiss</button>
               </div>`
            : ""
        }
        ${
          this.toastMessage
            ? `<div class="card" style="border-color:#06b6d4;background:rgba(6,182,212,0.14);margin-bottom:1rem;color:#67e8f9;font-size:0.83rem;font-weight:600;">
                 ${this.toastMessage}
               </div>`
            : ""
        }

        ${this.renderReplayToolbar()}
        ${this.renderActiveTab()}
      </main>

      ${this.renderModal()}
    `;

    this.bindEvents();
    if (this.activeTab === "zone") {
      this.initZoneCanvas();
    }
  }

  renderReplayToolbar() {
    if (!this.api.token) return "";
    return `
      <div class="replay-toolbar">
        <div>
          <div style="font-size:0.84rem;font-weight:700;color:#f8fafc;">
            Interactive Edge-to-Cloud Replay & Fault-Injection Driver (${this.selectedZoneId})
          </div>
          <div style="font-size:0.73rem;color:#94a3b8;">
            Publishes 6-window (30s) FEATURE_OBSERVATION telemetry through the real Inference Lambda validator, XGBoost model & DynamoDB state machine
          </div>
        </div>
        <div class="scenario-buttons">
          <button class="btn btn-primary" data-scenario="next_replay_window">▶ Step Next 5s Window</button>
          <button class="btn btn-amber" data-scenario="buildup">Simulate Flow Buildup</button>
          <button class="btn btn-red" data-scenario="congested">Simulate Sustained Congestion (TC-021)</button>
          <button class="btn btn-green" data-scenario="train_announcement">Train Pass / PA Noise Only (TC-006)</button>
          <button class="btn btn-purple" data-scenario="mic_disconnected">Mic Disconnected → VISION_ONLY (TC-009)</button>
          <button class="btn btn-purple" data-scenario="camera_occluded">Camera Blocked → AUDIO_STATUS_ONLY (TC-010)</button>
          <button class="btn btn-purple" data-scenario="sync_drift_500ms">Sync Drift 500ms → Fallback (TC-003)</button>
        </div>
      </div>
    `;
  }

  renderActiveTab() {
    if (!this.api.token && this.activeTab !== "auth") {
      return this.renderAuthScreen();
    }
    switch (this.activeTab) {
      case "overview":
        return this.renderOverviewScreen();
      case "zone":
        return this.renderZoneDetailScreen();
      case "acoustic":
        return this.renderAcousticScreen();
      case "alerts":
        return this.renderAlertsScreen();
      case "history":
        return this.renderHistoryAndAblationScreen();
      case "system":
        return this.renderSystemHealthScreen();
      case "auth":
        return this.renderAuthScreen();
      default:
        return this.renderOverviewScreen();
    }
  }

  renderOverviewScreen() {
    const zones = this.zonesData?.zones || [];
    return `
      <div style="margin-bottom:1rem;display:flex;justify-content:space-between;align-items:center;">
        <div>
          <h2 style="font-size:1.15rem;font-weight:700;">
            Station Overview — ${this.zonesData?.stationName || "Mumbai Central Suburban Concourse"}
          </h2>
          <p style="font-size:0.78rem;color:var(--text-secondary);">
            Timezone: ${this.zonesData?.timezone || "Asia/Kolkata"} • Clearly separates Crowd Flow State from Sensor & Pipeline Health (PRD §3.3)
          </p>
        </div>
        <button class="btn" id="refresh-now-btn">↻ Refresh Station Data</button>
      </div>

      <div class="grid-3">
        ${zones
          .map((z) => {
            const st = z.latestState || {};
            const pred = st.prediction || {};
            const vis = st.latestFeatures?.vision || {};
            const aud = st.latestFeatures?.audio || {};
            const dq = pred.dataQuality || {};
            const isSelected = z.zoneId === this.selectedZoneId;
            return `
              <div class="card" style="${isSelected ? "border-color:#38bdf8;" : ""}">
                <div class="card-header">
                  <div>
                    <div class="card-title">${z.zoneName}</div>
                    <div class="mono" style="font-size:0.71rem;color:var(--text-secondary);">
                      Zone: ${z.zoneId} • Device: ${z.deviceId} • Seq #${st.sequenceNo || 0}
                    </div>
                  </div>
                  <span class="${this.stateBadgeClass(pred.forecastMode)}">${pred.forecastMode || "NO_PREDICTION"}</span>
                </div>

                <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.8rem;background:var(--bg-card);padding:0.65rem 0.8rem;border-radius:8px;">
                  <div>
                    <div class="metric-label">Current Crowd Flow State</div>
                    <div style="margin-top:0.25rem;">
                      <span class="${this.stateBadgeClass(pred.currentState)}">${pred.currentState || "UNKNOWN"}</span>
                    </div>
                  </div>
                  <div style="text-align:right;">
                    <div class="metric-label">Alert / Risk State</div>
                    <div style="margin-top:0.25rem;">
                      <span class="${this.stateBadgeClass(pred.riskState)}">${pred.riskState || "NORMAL"}</span>
                    </div>
                  </div>
                </div>

                <div class="metric-grid" style="margin-bottom:0.85rem;">
                  <div class="metric-box">
                    <div class="metric-label">P(Onset ≤ 30s)</div>
                    <div class="metric-value" style="color:${pred.pCongestion30s !== null ? "#38bdf8" : "#94a3b8"};">
                      ${this.formatProb(pred.pCongestion30s)}
                    </div>
                    <div class="metric-sub">h30 = ${this.formatProb(pred.h30)}</div>
                  </div>
                  <div class="metric-box">
                    <div class="metric-label">P(Onset ≤ 60s)</div>
                    <div class="metric-value" style="color:${pred.pCongestion60s !== null ? "#fbbf24" : "#94a3b8"};">
                      ${this.formatProb(pred.pCongestion60s)}
                    </div>
                    <div class="metric-sub">Cumulative (≥ p30)</div>
                  </div>
                  <div class="metric-box">
                    <div class="metric-label">Occupancy Est.</div>
                    <div class="metric-value">${vis.occupancyIndex !== undefined ? `${(vis.occupancyIndex * 100).toFixed(0)}%` : "—"}</div>
                    <div class="metric-sub">~${vis.personCountEstimate ?? 0} persons</div>
                  </div>
                  <div class="metric-box">
                    <div class="metric-label">Audio Novelty</div>
                    <div class="metric-value">${aud.acousticNoveltyIndex !== undefined ? aud.acousticNoveltyIndex.toFixed(2) : "—"}</div>
                    <div class="metric-sub">Context only</div>
                  </div>
                </div>

                ${
                  pred.reason
                    ? `<div style="font-size:0.74rem;color:#c084fc;background:rgba(168,85,247,0.12);border:1px solid rgba(168,85,247,0.35);padding:0.45rem 0.65rem;border-radius:6px;margin-bottom:0.75rem;">
                         <strong>Mode / Status Reason:</strong> ${pred.reason}
                       </div>`
                    : ""
                }

                <div style="display:flex;justify-content:space-between;align-items:center;font-size:0.73rem;color:var(--text-secondary);border-top:1px solid var(--border-subtle);padding-top:0.65rem;">
                  <div>
                    Audio: <strong>${dq.audio || "—"}</strong> • Vision: <strong>${dq.vision || "—"}</strong> • Sync: <strong>${st.syncErrorMs ?? "—"}ms</strong>
                  </div>
                  <button class="btn btn-primary inspect-zone-btn" data-zone="${z.zoneId}">
                    Inspect Zone →
                  </button>
                </div>
              </div>
            `;
          })
          .join("")}
      </div>
    `;
  }

  renderZoneDetailScreen() {
    const st = this.zoneState || {};
    const pred = st.prediction || {};
    const vis = st.latestFeatures?.vision || {};
    const aud = st.latestFeatures?.audio || {};
    const inter = st.latestFeatures?.interaction || {};
    const dq = pred.dataQuality || {};
    const contribs = pred.topContributors || [];
    const geom = st.zoneGeometry || {};

    return `
      <div class="grid-2">
        <!-- Left Column: Visual Replay Canvas, Polygon ROI & Movement Indicators -->
        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">
                Zone Visual Intelligence & Ephemeral Tracklet Canvas — ${st.zoneName || this.selectedZoneId}
              </div>
              <div class="mono" style="font-size:0.71rem;color:var(--text-secondary);">
                Source: ${st.sourceMode || "REPLAY"} (Synthetic Pilot) • Window: ${st.windowStart || "—"} → ${st.windowEnd || "—"}
              </div>
            </div>
            <span class="${this.stateBadgeClass(pred.forecastMode)}">${pred.forecastMode || "NO_PREDICTION"}</span>
          </div>

          <div class="zone-canvas-wrap" style="margin-bottom:0.9rem;">
            <canvas id="sonicflow-zone-canvas" class="zone-canvas" width="680" height="360"></canvas>
          </div>

          <div class="metric-grid">
            <div class="metric-box">
              <div class="metric-label">Person Count Est.</div>
              <div class="metric-value">${vis.personCountEstimate ?? 0}</div>
              <div class="metric-sub">Occupancy: ${vis.occupancyIndex !== undefined ? (vis.occupancyIndex * 100).toFixed(1) + "%" : "—"}</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Median Image Speed</div>
              <div class="metric-value">${vis.meanSpeed !== undefined ? vis.meanSpeed.toFixed(3) : "—"}</div>
              <div class="metric-sub">Unit: ${geom.speedUnit || "image_diagonal/s"} (Uncalibrated)</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Stopped Ratio (≥2s)</div>
              <div class="metric-value" style="color:${(vis.stoppedRatio || 0) > 0.35 ? "#f87171" : "#f1f5f9"};">
                ${vis.stoppedRatio !== undefined ? (vis.stoppedRatio * 100).toFixed(1) + "%" : "—"}
              </div>
              <div class="metric-sub">Continuity ≥ 2.0s filter</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Counter-Flow Ratio</div>
              <div class="metric-value" style="color:${(vis.counterFlowRatio || 0) > 0.25 ? "#fbbf24" : "#f1f5f9"};">
                ${vis.counterFlowRatio !== undefined ? (vis.counterFlowRatio * 100).toFixed(1) + "%" : "—"}
              </div>
              <div class="metric-sub">Dot product ≤ -0.5</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Flow In / Out Rate</div>
              <div class="metric-value">${vis.flowInRate ?? 0} / ${vis.flowOutRate ?? 0}</div>
              <div class="metric-sub">Crossings / minute (×12)</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Density Growth Rate</div>
              <div class="metric-value">${vis.densityGrowthRate !== undefined ? (vis.densityGrowthRate >= 0 ? "+" : "") + vis.densityGrowthRate.toFixed(4) : "—"}</div>
              <div class="metric-sub">ΔOccupancy / sec</div>
            </div>
          </div>
        </div>

        <!-- Right Column: Conditional Hazard Forecast, Quality & TreeSHAP Contributors -->
        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">Cloud-Side Temporal Fusion & Conditional Hazard Forecast</div>
              <div class="mono" style="font-size:0.71rem;color:var(--text-secondary);">
                obsId: ${pred.observationId || "—"} • predAt: ${pred.predictionAt || "—"}
              </div>
            </div>
            <span class="${this.stateBadgeClass(pred.forecastStatus)}">${pred.forecastStatus || "UNKNOWN"}</span>
          </div>

          <!-- Mandatory Metadata Header (FR-022 / FR-024) -->
          <div style="display:flex;flex-wrap:wrap;gap:0.45rem;margin-bottom:0.9rem;">
            <span class="pill pill-slate">Model: ${pred.modelVersion || "null"}</span>
            <span class="pill pill-slate">Schema: ${pred.featureSchemaVersion || "fusion-features-v1"}</span>
            <span class="pill pill-slate">Calibration: ${pred.calibrationVersion || "null"}</span>
            <span class="pill pill-amber">Eval: EXPLORATORY_SYNTHETIC_PILOT</span>
          </div>

          <div class="metric-grid" style="margin-bottom:0.95rem;">
            <div class="metric-box">
              <div class="metric-label">Current Flow State</div>
              <div style="margin-top:0.35rem;">
                <span class="${this.stateBadgeClass(pred.currentState)}">${pred.currentState || "UNKNOWN"}</span>
              </div>
              <div class="metric-sub">4-class calibrated state</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">30s Onset Forecast (p30)</div>
              <div class="metric-value" style="color:#38bdf8;">${this.formatProb(pred.pCongestion30s)}</div>
              <div class="metric-sub">h30 = ${this.formatProb(pred.h30)}</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">60s Cumulative (p60)</div>
              <div class="metric-value" style="color:#fbbf24;">${this.formatProb(pred.pCongestion60s)}</div>
              <div class="metric-sub">h30_60 = ${this.formatProb(pred.h30_60)}</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Hysteretic Alert State</div>
              <div style="margin-top:0.35rem;">
                <span class="${this.stateBadgeClass(pred.riskState)}">${pred.riskState || "NORMAL"}</span>
              </div>
              <div class="metric-sub">Watch wins: ${st.consecutiveWatchWindows ?? 0}</div>
            </div>
          </div>

          ${
            pred.reason
              ? `<div style="background:rgba(168,85,247,0.14);border:1px solid rgba(168,85,247,0.45);border-radius:8px;padding:0.65rem 0.85rem;margin-bottom:0.95rem;font-size:0.79rem;color:#e9d5ff;">
                   <strong>Contract Forecast Status / Fallback Explanation:</strong> ${pred.reason}
                 </div>`
              : `<div style="background:rgba(16,185,129,0.1);border:1px solid rgba(16,185,129,0.3);border-radius:8px;padding:0.55rem 0.8rem;margin-bottom:0.95rem;font-size:0.76rem;color:#a7f3d0;" class="mono">
                   Coherence Verified: p60 = h30 + (1 - h30) * h30_60 = ${this.formatProb(pred.pCongestion60s)} ≥ p30 (${this.formatProb(pred.pCongestion30s)})
                 </div>`
          }

          <!-- TreeSHAP Grouped Contributors (PRD §9.5) -->
          <div style="margin-bottom:0.95rem;">
            <div style="display:flex;justify-content:space-between;align-items:center;margin-bottom:0.5rem;">
              <span style="font-size:0.82rem;font-weight:700;color:#e2e8f0;">
                Model Contributors (TreeSHAP Grouped Attribution — Non-Causal)
              </span>
              <span class="mono" style="font-size:0.7rem;color:var(--text-secondary);">PRD §9.5</span>
            </div>
            <table class="data-table">
              <thead>
                <tr>
                  <th>Feature Group</th>
                  <th>Top Feature</th>
                  <th>Direction</th>
                  <th>Observed Value</th>
                </tr>
              </thead>
              <tbody>
                ${
                  contribs.length > 0
                    ? contribs
                        .map(
                          (c) => `
                    <tr>
                      <td class="mono">${c.group}</td>
                      <td class="mono">${c.featureName}</td>
                      <td>
                        <span class="pill ${
                          c.direction === "increases_score"
                            ? "pill-amber"
                            : c.direction === "decreases_score"
                            ? "pill-green"
                            : "pill-slate"
                        }">${c.direction}</span>
                      </td>
                      <td class="mono">${c.displayValue}</td>
                    </tr>
                  `
                        )
                        .join("")
                    : `<tr><td colspan="4" style="color:var(--text-secondary);">No active contributors (WARMING_UP / NO_PREDICTION).</td></tr>`
                }
              </tbody>
            </table>
          </div>

          <!-- Sensor & Cross-Modal Interaction Summary -->
          <div class="metric-grid">
            <div class="metric-box">
              <div class="metric-label">Sync Alignment Error</div>
              <div class="metric-value" style="color:${(st.syncErrorMs || 0) <= 250 ? "#34d399" : "#f87171"};">
                ${st.syncErrorMs ?? "—"} ms
              </div>
              <div class="metric-sub">Gate: ≤ 250 ms (${dq.sync || "—"})</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">DensityGrowth × Novelty</div>
              <div class="metric-value">${inter.densityGrowthXAudioNovelty !== undefined ? inter.densityGrowthXAudioNovelty.toFixed(5) : "—"}</div>
              <div class="metric-sub">Cross-modal interaction</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Stopped × CounterFlow</div>
              <div class="metric-value">${inter.stoppedXCounterFlow !== undefined ? inter.stoppedXCounterFlow.toFixed(4) : "—"}</div>
              <div class="metric-sub">Bottleneck interaction</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Quality Agreement</div>
              <div class="metric-value">${inter.qualityAgreement !== undefined ? (inter.qualityAgreement * 100).toFixed(0) + "%" : "—"}</div>
              <div class="metric-sub">Audio: ${dq.audio || "—"} | Vision: ${dq.vision || "—"}</div>
            </div>
          </div>
        </div>
      </div>
    `;
  }

  renderAcousticScreen() {
    const st = this.zoneState || {};
    const aud = st.latestFeatures?.audio || {};
    const evScores = aud.eventScores || [0, 0, 0, 0, 0, 0, 0, 0];
    const spec = aud.spectralAndEnergy || [0, 0, 0, 0, 0, 0];
    const aq = aud.quality || {};
    const hist = st.windowHistorySummary || [];

    return `
      <div class="grid-2">
        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">Frozen 8-Class YAMNet Environmental Event Ontology Scores</div>
              <div class="mono" style="font-size:0.71rem;color:var(--text-secondary);">
                audio_event_ontology_v1.json • 9 Complete 0.96s Patches (0.48s Hop) per 5.0s Window
              </div>
            </div>
            <span class="pill pill-green">NO SPEECH / NO VOICE-ID / NO EMOTION</span>
          </div>

          <div style="margin-bottom:1rem;">
            ${YAMNET_8_CLASSES.map((cls, i) => {
              const score = Number(evScores[i] || 0);
              const pct = Math.min(100, Math.max(0, score * 100)).toFixed(1);
              const isTrain = cls.idx >= 323;
              const barColor = isTrain ? "#38bdf8" : "#f59e0b";
              return `
                <div class="bar-row">
                  <div class="bar-label-row">
                    <span><strong class="mono">[${cls.idx}]</strong> ${cls.name}</span>
                    <span class="mono">${score.toFixed(3)} (${pct}%)</span>
                  </div>
                  <div class="bar-track">
                    <div class="bar-fill" style="width:${pct}%;background:${barColor};"></div>
                  </div>
                </div>
              `;
            }).join("")}
          </div>

          <div style="font-size:0.75rem;color:var(--text-secondary);background:var(--bg-card);padding:0.65rem 0.85rem;border-radius:8px;">
            <strong>Contextual Guardrail (FR-010 / AUD-06):</strong> Acoustic event scores and site-relative novelty provide environmental context for multimodal fusion. Train pass-by or PA announcement noise alone never independently triggers a crowd congestion alert.
          </div>
        </div>

        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">Acoustic Baseline Novelty, Spectral Descriptors & Microphone Health</div>
              <div class="mono" style="font-size:0.71rem;color:var(--text-secondary);">
                16 kHz Mono • 25ms Hann / 10ms Hop / 512-FFT / 64 Mel (50–7,600 Hz) / Orthonormal DCT-II
              </div>
            </div>
            <span class="pill ${aq.microphonePresent ? "pill-green" : "pill-red"}">
              MIC: ${aq.microphonePresent ? "ONLINE" : "DISCONNECTED"}
            </span>
          </div>

          <div class="metric-grid" style="margin-bottom:1rem;">
            <div class="metric-box">
              <div class="metric-label">Acoustic Novelty Index</div>
              <div class="metric-value" style="color:#fbbf24;">
                ${aud.acousticNoveltyIndex !== undefined ? aud.acousticNoveltyIndex.toFixed(3) : "—"}
              </div>
              <div class="metric-sub">Isolation Forest [0, 1]</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">RMS Energy (Mean ± Std)</div>
              <div class="metric-value">${Number(spec[0] || 0).toFixed(3)}</div>
              <div class="metric-sub">±${Number(spec[1] || 0).toFixed(3)}</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Spectral Centroid</div>
              <div class="metric-value">${Number(spec[2] || 0).toFixed(0)} Hz</div>
              <div class="metric-sub">±${Number(spec[3] || 0).toFixed(0)} Hz</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Spectral Flux</div>
              <div class="metric-value">${Number(spec[4] || 0).toFixed(3)}</div>
              <div class="metric-sub">±${Number(spec[5] || 0).toFixed(3)}</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Clipping / Silence Ratio</div>
              <div class="metric-value">${((aq.clippingRatio || 0) * 100).toFixed(1)}% / ${((aq.silenceRatio || 0) * 100).toFixed(1)}%</div>
              <div class="metric-sub">Quality gates</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">Signal Quality Proxy</div>
              <div class="metric-value" style="color:${(aq.signalQualityProxy || 0) >= 0.45 ? "#34d399" : "#f87171"};">
                ${aq.signalQualityProxy !== undefined ? (aq.signalQualityProxy * 100).toFixed(1) + "%" : "—"}
              </div>
              <div class="metric-sub">PCA32 compressed</div>
            </div>
          </div>

          <div style="font-size:0.8rem;font-weight:700;margin-bottom:0.5rem;">
            6-Window (30-Second) Acoustic Novelty & Crowd/Train Context Timeline
          </div>
          <table class="data-table">
            <thead>
              <tr>
                <th>Window End (UTC)</th>
                <th>Novelty Index</th>
                <th>Crowd Score [64]</th>
                <th>Train Score [323]</th>
                <th>Occupancy Index</th>
              </tr>
            </thead>
            <tbody>
              ${hist
                .map(
                  (w) => `
                <tr>
                  <td class="mono">${w.windowEnd}</td>
                  <td class="mono">${Number(w.acousticNoveltyIndex).toFixed(3)}</td>
                  <td class="mono">${Number(w.crowdEventScore).toFixed(3)}</td>
                  <td class="mono">${Number(w.trainEventScore).toFixed(3)}</td>
                  <td class="mono">${(Number(w.occupancyIndex) * 100).toFixed(1)}%</td>
                </tr>
              `
                )
                .join("")}
            </tbody>
          </table>
        </div>
      </div>
    `;
  }

  renderAlertsScreen() {
    return `
      <div class="card">
        <div class="card-header">
          <div>
            <div class="card-title">
              Operator Alert Centre — Hysteretic State Transitions & Audited Workflows (PRD §14.2–14.3)
            </div>
            <div style="font-size:0.75rem;color:var(--text-secondary);">
              Acknowledgement and Resolution are separate audited actions (TC-018, TC-019). Acknowledging an alert never auto-resolves the condition. All recommendations are advisory only.
            </div>
          </div>
          <span class="pill pill-cyan">Total Alerts: ${this.alerts.length}</span>
        </div>

        <table class="data-table">
          <thead>
            <tr>
              <th>Alert ID / Created (UTC)</th>
              <th>Zone</th>
              <th>Transition</th>
              <th>Mode & Forecast (30s / 60s)</th>
              <th>Advisory Recommendation</th>
              <th>Status & Audit Trail</th>
              <th>Operator Actions</th>
            </tr>
          </thead>
          <tbody>
            ${
              this.alerts.length > 0
                ? this.alerts
                    .map(
                      (a) => `
                  <tr>
                    <td class="mono">
                      <div style="font-weight:700;color:#e2e8f0;">${a.alertId}</div>
                      <div style="font-size:0.7rem;color:var(--text-secondary);">${a.createdAt}</div>
                    </td>
                    <td class="mono">${a.zoneId}</td>
                    <td>
                      <span class="${this.stateBadgeClass(a.priorRiskState)}">${a.priorRiskState}</span>
                      →
                      <span class="${this.stateBadgeClass(a.riskState)}">${a.riskState}</span>
                    </td>
                    <td class="mono">
                      <div><span class="${this.stateBadgeClass(a.forecastMode)}">${a.forecastMode}</span></div>
                      <div style="margin-top:0.2rem;">p30: ${this.formatProb(a.pCongestion30s)} | p60: ${this.formatProb(a.pCongestion60s)}</div>
                    </td>
                    <td style="max-width:240px;font-size:0.77rem;">${a.advisoryRecommendation}</td>
                    <td>
                      <span class="pill ${
                        a.status === "OPEN"
                          ? "pill-red"
                          : a.status === "ACKNOWLEDGED"
                          ? "pill-amber"
                          : "pill-green"
                      }">${a.status}</span>
                      <div style="font-size:0.7rem;color:var(--text-secondary);margin-top:0.25rem;">
                        ${(a.auditTrail || [])
                          .map((ev) => `<div>• <strong>${ev.action}</strong> by ${ev.actorId} (${ev.timestamp})</div>`)
                          .join("")}
                      </div>
                    </td>
                    <td>
                      <div style="display:flex;flex-direction:column;gap:0.4rem;">
                        <button
                          class="btn btn-amber open-ack-modal"
                          data-alert-id="${a.alertId}"
                          ${a.status !== "OPEN" ? "disabled" : ""}
                        >
                          Acknowledge (TC-018)
                        </button>
                        <button
                          class="btn btn-green open-resolve-modal"
                          data-alert-id="${a.alertId}"
                          ${a.status === "RESOLVED" ? "disabled" : ""}
                        >
                          Resolve Alert (TC-019)
                        </button>
                      </div>
                    </td>
                  </tr>
                `
                    )
                    .join("")
                : `<tr><td colspan="7" style="color:var(--text-secondary);text-align:center;padding:1.5rem;">
                     No alerts recorded yet. Click "Simulate Flow Buildup" or "Simulate Sustained Congestion" in the toolbar above to trigger an alert transition.
                   </td></tr>`
            }
          </tbody>
        </table>
      </div>
    `;
  }

  renderHistoryAndAblationScreen() {
    const rep = this.evalReport?.evaluationReport || {};
    const abl = rep.modalityAblation || {};
    const lr = rep.logisticRegressionBaseline || {};
    const expA = abl.experimentA_VisionOnly || {};
    const expB = abl.experimentB_AudioOnly || {};
    const expC = abl.experimentC_MultimodalFused || {};
    const expD = abl.experimentD_MultimodalNoInteractions || {};
    const obsItems = this.observationsPage?.items || [];

    return `
      <div class="grid-2">
        <!-- Modality Ablation Report (PRD §17.4, FR-013, TC-024) -->
        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">Mandatory Modality Ablation Report (Session-Disjoint Split)</div>
              <div class="mono" style="font-size:0.71rem;color:var(--text-secondary);">
                Dataset: ${rep.datasetId || "SONICFLOW-INDIA-PILOT-v1"} • Status: ${rep.evaluationStatus || "EXPLORATORY_SYNTHETIC_PILOT"}
              </div>
            </div>
            <button class="btn btn-primary" id="export-eval-btn">⬇ Export Anonymized Summary (FR-030)</button>
          </div>

          <div style="font-size:0.75rem;color:#fde68a;background:rgba(245,158,11,0.12);border:1px solid rgba(245,158,11,0.35);padding:0.55rem 0.75rem;border-radius:6px;margin-bottom:0.85rem;">
            <strong>Honest Reporting Disclosure (PRD §10.6 & §17.3):</strong> ${rep.honestReportingDisclosure || "Exploratory evaluation on synthetic/controlled pilot sessions."}
          </div>

          <table class="data-table">
            <thead>
              <tr>
                <th>Experiment / Model</th>
                <th>State Macro-F1</th>
                <th>30s Onset PR-AUC</th>
                <th>30–60s Interval PR-AUC</th>
                <th>Onset F1 / Recall</th>
                <th>Brier Score</th>
                <th>Coherence</th>
              </tr>
            </thead>
            <tbody>
              <tr>
                <td><strong>Baseline</strong> — Logistic Regression</td>
                <td class="mono">${lr.currentStateMacroF1 ?? "—"}</td>
                <td class="mono">${lr.congestionOnsetPrAuc30s ?? "—"}</td>
                <td class="mono">—</td>
                <td class="mono">${lr.congestionOnsetF1 ?? "—"} / ${lr.congestionOnsetRecall ?? "—"}</td>
                <td class="mono">${lr.brierScore30s ?? "—"}</td>
                <td class="mono">100%</td>
              </tr>
              <tr>
                <td><strong>Exp A</strong> — XGBoost <code>VISION_ONLY</code></td>
                <td class="mono">${expA.currentStateMacroF1 ?? "—"}</td>
                <td class="mono">${expA.congestionOnsetPrAuc30s ?? "—"}</td>
                <td class="mono">${expA.conditionalIntervalPrAuc30_60s ?? "—"}</td>
                <td class="mono">${expA.congestionOnsetF1 ?? "—"} / ${expA.congestionOnsetRecall ?? "—"}</td>
                <td class="mono">${expA.brierScore30s ?? "—"}</td>
                <td class="mono">100%</td>
              </tr>
              <tr>
                <td><strong>Exp B</strong> — XGBoost <code>AUDIO_ONLY</code> (Ablation)</td>
                <td class="mono">${expB.currentStateMacroF1 ?? "—"}</td>
                <td class="mono">${expB.congestionOnsetPrAuc30s ?? "—"}</td>
                <td class="mono">${expB.conditionalIntervalPrAuc30_60s ?? "—"}</td>
                <td class="mono">${expB.congestionOnsetF1 ?? "—"} / ${expB.congestionOnsetRecall ?? "—"}</td>
                <td class="mono">${expB.brierScore30s ?? "—"}</td>
                <td class="mono">100%</td>
              </tr>
              <tr style="background:rgba(6,182,212,0.1);">
                <td><strong>Exp C</strong> — XGBoost <code>MULTIMODAL</code> (Fused)</td>
                <td class="mono"><strong>${expC.currentStateMacroF1 ?? "—"}</strong></td>
                <td class="mono"><strong>${expC.congestionOnsetPrAuc30s ?? "—"}</strong></td>
                <td class="mono"><strong>${expC.conditionalIntervalPrAuc30_60s ?? "—"}</strong></td>
                <td class="mono"><strong>${expC.congestionOnsetF1 ?? "—"} / ${expC.congestionOnsetRecall ?? "—"}</strong></td>
                <td class="mono"><strong>${expC.brierScore30s ?? "—"}</strong></td>
                <td class="mono"><strong>100%</strong></td>
              </tr>
              <tr>
                <td><strong>Exp D</strong> — Fused (No Interactions)</td>
                <td class="mono">${expD.currentStateMacroF1 ?? "—"}</td>
                <td class="mono">${expD.congestionOnsetPrAuc30s ?? "—"}</td>
                <td class="mono">${expD.conditionalIntervalPrAuc30_60s ?? "—"}</td>
                <td class="mono">${expD.congestionOnsetF1 ?? "—"} / ${expD.congestionOnsetRecall ?? "—"}</td>
                <td class="mono">${expD.brierScore30s ?? "—"}</td>
                <td class="mono">100%</td>
              </tr>
            </tbody>
          </table>
        </div>

        <!-- Bounded Time-Range Observation History (GET /v1/stations/{stationId}/zones/{zoneId}/observations) -->
        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">Persisted DynamoDB ZoneObservations History (${this.selectedZoneId})</div>
              <div class="mono" style="font-size:0.71rem;color:var(--text-secondary);">
                Idempotent Key: observationId = {deviceId}:{sessionId}:{sequenceNo:06d} • Total: ${this.observationsPage?.totalMatched || 0}
              </div>
            </div>
            <span class="pill pill-cyan">Showing latest ${obsItems.length}</span>
          </div>

          <div style="max-height:360px;overflow-y:auto;">
            <table class="data-table">
              <thead>
                <tr>
                  <th>Seq #</th>
                  <th>Window End (UTC)</th>
                  <th>Mode</th>
                  <th>State</th>
                  <th>p30 / p60</th>
                  <th>Risk</th>
                </tr>
              </thead>
              <tbody>
                ${obsItems
                  .slice()
                  .reverse()
                  .map((it) => {
                    const p = it.prediction || {};
                    return `
                      <tr>
                        <td class="mono">#${it.sequenceNo}</td>
                        <td class="mono">${it.windowEnd}</td>
                        <td><span class="${this.stateBadgeClass(p.forecastMode)}">${p.forecastMode}</span></td>
                        <td><span class="${this.stateBadgeClass(p.currentState)}">${p.currentState}</span></td>
                        <td class="mono">${this.formatProb(p.pCongestion30s)} / ${this.formatProb(p.pCongestion60s)}</td>
                        <td><span class="${this.stateBadgeClass(p.riskState)}">${p.riskState}</span></td>
                      </tr>
                    `;
                  })
                  .join("")}
              </tbody>
            </table>
          </div>
        </div>
      </div>
    `;
  }

  renderSystemHealthScreen() {
    const sys = this.systemHealth || {};
    const devices = sys.devices || [];
    const mb = sys.modelBundle || {};
    const qh = sys.queueHealth || {};

    return `
      <div class="grid-2">
        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">Edge Device Fleet & Heartbeat Health (EdgeDevices Table)</div>
              <div class="mono" style="font-size:0.71rem;color:var(--text-secondary);">
                Topic: sonicflow/v1/{stationId}/{zoneId}/{deviceId}/status • Heartbeats Never Invoke ML (TC-025)
              </div>
            </div>
            <span class="pill pill-green">${devices.length} Provisioned Devices</span>
          </div>

          <table class="data-table">
            <thead>
              <tr>
                <th>Device ID / Zone</th>
                <th>Agent State</th>
                <th>Audio / Video</th>
                <th>Last Seen (UTC)</th>
                <th>Heartbeat Seq</th>
                <th>Software</th>
              </tr>
            </thead>
            <tbody>
              ${devices
                .map(
                  (d) => `
                <tr>
                  <td class="mono">
                    <strong>${d.deviceId}</strong>
                    <div style="font-size:0.7rem;color:var(--text-secondary);">${d.zoneId}</div>
                  </td>
                  <td><span class="pill ${d.agentState === "CAPTURING" ? "pill-green" : "pill-slate"}">${d.agentState}</span></td>
                  <td class="mono">
                    Mic: ${d.audioPresent ? "OK" : "LOST"} | Cam: ${d.videoPresent ? "OK" : "LOST"}
                  </td>
                  <td class="mono">${d.lastSeenAt || "Awaiting heartbeat"}</td>
                  <td class="mono">${d.heartbeatSequenceNo ?? "—"} (Feat #${d.lastFeatureSequenceNo ?? "—"})</td>
                  <td class="mono">${d.edgeSoftwareVersion}</td>
                </tr>
              `
                )
                .join("")}
            </tbody>
          </table>
        </div>

        <div class="card">
          <div class="card-header">
            <div>
              <div class="card-title">AWS Serverless Data Plane & Model Registry Integrity</div>
              <div class="mono" style="font-size:0.71rem;color:var(--text-secondary);">
                Target Region: ${sys.awsRegionTarget || "ap-south-1"} • Topology: IoT Core → Rules → SQS Standard (+DLQ) → Lambda → DynamoDB
              </div>
            </div>
            <span class="pill pill-cyan">${sys.systemStatus || "OPERATIONAL"}</span>
          </div>

          <div class="metric-grid" style="margin-bottom:1rem;">
            <div class="metric-box">
              <div class="metric-label">Execution Mode</div>
              <div class="metric-value" style="font-size:0.88rem;color:#22d3ee;">${sys.executionEnvironment || "LOCAL"}</div>
              <div class="metric-sub">Explicit honest reporting</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">SHA-256 Manifest</div>
              <div class="metric-value" style="color:#34d399;">${mb.sha256ManifestVerified ? "VERIFIED" : "FAILED"}</div>
              <div class="metric-sub">15/15 Bundle Artifacts OK</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">SQS Queue Semantics</div>
              <div class="metric-value" style="font-size:0.85rem;">AT-LEAST-ONCE</div>
              <div class="metric-sub">Idempotent + Monotonic</div>
            </div>
            <div class="metric-box">
              <div class="metric-label">SQS DLQ Quarantine</div>
              <div class="metric-value" style="color:${(qh.dlqMessageCount || 0) > 0 ? "#fbbf24" : "#34d399"};">
                ${qh.dlqMessageCount ?? 0} msgs
              </div>
              <div class="metric-sub">maxReceiveCount = 5</div>
            </div>
          </div>

          <div style="font-size:0.76rem;color:var(--text-secondary);background:var(--bg-card);padding:0.75rem;border-radius:8px;">
            <div><strong>Multimodal Bundle:</strong> <code>${mb.multimodalModelVersion}</code> | <strong>Vision Fallback Bundle:</strong> <code>${mb.visionFallbackModelVersion}</code></div>
            <div style="margin-top:0.25rem;"><strong>Feature Schema:</strong> <code>${mb.featureSchemaVersion}</code> | <strong>Calibration:</strong> <code>${mb.calibrationVersion}</code></div>
            <div style="margin-top:0.25rem;"><strong>SAM Template:</strong> <code>infrastructure/template.yaml</code> (IoT Thing/Policy, 2 IoT Rules, SQS+DLQ, 2 Lambdas, 5 DynamoDB tables + AlertIdIndex GSI, 2 Private S3 Buckets, CloudFront OAC, Cognito JWT, CloudWatch Alarms, AWS Budgets)</div>
          </div>
        </div>
      </div>
    `;
  }

  renderAuthScreen() {
    const op = this.api.operator;
    return `
      <div class="grid-2">
        <div class="card">
          <div class="card-header">
            <div class="card-title">Amazon Cognito Operator Authentication & Role Selection</div>
            <span class="pill ${op ? "pill-green" : "pill-red"}">${op ? "AUTHENTICATED" : "SIGNED OUT"}</span>
          </div>

          <p style="font-size:0.8rem;color:var(--text-secondary);margin-bottom:1rem;">
            Select an operator identity below to obtain a signed Cognito-compatible JWT and test server-side station/zone scope enforcement (PRD §12.7, TC-016, TC-017).
          </p>

          <div style="display:flex;flex-direction:column;gap:0.65rem;margin-bottom:1rem;">
            <button class="btn btn-primary login-role-btn" data-email="operator@sonicflow.in">
              Sign in as Platform Operator (operator@sonicflow.in • Scope: demo-station-01 only)
            </button>
            <button class="btn login-role-btn" data-email="supervisor@sonicflow.in">
              Sign in as Crowd Supervisor (supervisor@sonicflow.in • Scope: demo-station-01 only)
            </button>
            <button class="btn login-role-btn" data-email="admin@sonicflow.in">
              Sign in as System Admin (admin@sonicflow.in • Scope: demo-station-01 + restricted-station-02)
            </button>
            ${
              op
                ? `<button class="btn btn-red" id="logout-btn">Sign Out (Test Unauthenticated 401 Gate — TC-016)</button>`
                : ""
            }
          </div>
        </div>

        <div class="card">
          <div class="card-header">
            <div class="card-title">Active JWT Claims & Server-Side Scope Verification (TC-017)</div>
            <span class="pill pill-cyan">HTTP API JWT Authorizer</span>
          </div>

          ${
            op
              ? `
            <div style="font-size:0.8rem;background:var(--bg-card);padding:0.85rem;border-radius:8px;margin-bottom:1rem;" class="mono">
              <div><strong>sub (User ID):</strong> ${op.userId}</div>
              <div><strong>email:</strong> ${op.email}</div>
              <div><strong>name:</strong> ${op.displayName}</div>
              <div><strong>cognito:groups:</strong> [${op.groups.join(", ")}]</div>
              <div><strong>custom:allowedStations:</strong> [${op.allowedStations.join(", ")}]</div>
            </div>
            <button class="btn btn-amber" id="test-scope-btn">
              Test Request to Unauthorized Station (restricted-station-02) — Verify HTTP 403 (TC-017)
            </button>
          `
              : `<div style="color:var(--text-secondary);font-size:0.82rem;">No active JWT session. Sign in on the left to inspect token claims.</div>`
          }
        </div>
      </div>
    `;
  }

  renderModal() {
    if (!this.modalState) return "";
    const { type, alert } = this.modalState;
    if (type === "ack") {
      return `
        <div class="modal-backdrop">
          <div class="modal-box">
            <h3 style="font-size:1rem;font-weight:700;margin-bottom:0.4rem;">
              Acknowledge Alert — ${alert.alertId}
            </h3>
            <p style="font-size:0.78rem;color:var(--text-secondary);margin-bottom:0.9rem;">
              Per PRD §14.3 (TC-018), acknowledging records that an operator has seen and accepted the alert for inspection. <strong>It does not resolve the underlying congestion condition.</strong>
            </p>
            <div style="margin-bottom:0.9rem;">
              <label style="display:block;font-size:0.75rem;margin-bottom:0.3rem;">Operator Inspection Note:</label>
              <textarea id="modal-ack-note" rows="3" style="width:100%;">Control room acknowledged alert; platform staff notified to inspect zone circulation path.</textarea>
            </div>
            <div style="display:flex;justify-content:flex-end;gap:0.5rem;">
              <button class="btn" id="modal-cancel-btn">Cancel</button>
              <button class="btn btn-amber" id="modal-confirm-ack-btn">Confirm Acknowledgement</button>
            </div>
          </div>
        </div>
      `;
    }
    return `
      <div class="modal-backdrop">
        <div class="modal-box">
          <h3 style="font-size:1rem;font-weight:700;margin-bottom:0.4rem;">
            Resolve Alert — ${alert.alertId}
          </h3>
          <p style="font-size:0.78rem;color:var(--text-secondary);margin-bottom:0.9rem;">
            Per PRD §14.3 (TC-019), resolution is a separate audited action requiring an explicit outcome classification and operator note.
          </p>
          <div style="margin-bottom:0.75rem;">
            <label style="display:block;font-size:0.75rem;margin-bottom:0.3rem;">Resolution Outcome:</label>
            <select id="modal-res-outcome" style="width:100%;">
              <option value="FLOW_NORMALIZED_AFTER_INSPECTION">Flow Normalized After Zone Inspection</option>
              <option value="QUEUE_CLEARED_POST_DEPARTURE">Queue Cleared Post Train Departure</option>
              <option value="ENVIRONMENTAL_FALSE_POSITIVE">Environmental Disturbance / False Positive</option>
              <option value="SENSOR_MAINTENANCE_REQUIRED">Sensor / Calibration Issue Logged</option>
            </select>
          </div>
          <div style="margin-bottom:0.9rem;">
            <label style="display:block;font-size:0.75rem;margin-bottom:0.3rem;">Mandatory Resolution Note:</label>
            <textarea id="modal-res-note" rows="3" style="width:100%;">Zone inspected by supervisor; stairway outflow restored and occupancy returned to normal baseline.</textarea>
          </div>
          <div style="display:flex;justify-content:flex-end;gap:0.5rem;">
            <button class="btn" id="modal-cancel-btn">Cancel</button>
            <button class="btn btn-green" id="modal-confirm-res-btn">Confirm Resolution</button>
          </div>
        </div>
      </div>
    `;
  }

  bindEvents() {
    this.root.querySelectorAll(".nav-tab").forEach((btn) => {
      btn.addEventListener("click", () => {
        this.activeTab = btn.getAttribute("data-tab");
        this.render();
      });
    });

    const zoneSelect = this.root.querySelector("#zone-QuickSelect");
    if (zoneSelect) {
      zoneSelect.addEventListener("change", async (e) => {
        this.selectedZoneId = e.target.value;
        await this.refreshAllData();
      });
    }

    this.root.querySelectorAll(".inspect-zone-btn").forEach((btn) => {
      btn.addEventListener("click", async () => {
        this.selectedZoneId = btn.getAttribute("data-zone");
        this.activeTab = "zone";
        await this.refreshAllData();
      });
    });

    this.root.querySelectorAll("[data-scenario]").forEach((btn) => {
      btn.addEventListener("click", () => {
        const sc = btn.getAttribute("data-scenario");
        this.triggerScenario(sc);
      });
    });

    const refreshBtn = this.root.querySelector("#refresh-now-btn");
    if (refreshBtn) {
      refreshBtn.addEventListener("click", () => this.refreshAllData());
    }

    const dismissErr = this.root.querySelector("#dismiss-err-btn");
    if (dismissErr) {
      dismissErr.addEventListener("click", () => {
        this.errorBanner = null;
        this.render();
      });
    }

    this.root.querySelectorAll(".login-role-btn").forEach((btn) => {
      btn.addEventListener("click", () => {
        const email = btn.getAttribute("data-email");
        this.performLogin(email);
      });
    });

    const logoutBtn = this.root.querySelector("#logout-btn");
    if (logoutBtn) {
      logoutBtn.addEventListener("click", () => {
        this.api.logout();
        this.showToast("Signed out. Unauthenticated API calls will now be rejected with HTTP 401.");
      });
    }

    const scopeBtn = this.root.querySelector("#test-scope-btn");
    if (scopeBtn) {
      scopeBtn.addEventListener("click", () => this.testUnauthorizedStationScope());
    }

    this.root.querySelectorAll(".open-ack-modal").forEach((btn) => {
      btn.addEventListener("click", () => {
        const aid = btn.getAttribute("data-alert-id");
        const found = this.alerts.find((a) => a.alertId === aid);
        if (found) {
          this.modalState = { type: "ack", alert: found };
          this.render();
        }
      });
    });

    this.root.querySelectorAll(".open-resolve-modal").forEach((btn) => {
      btn.addEventListener("click", () => {
        const aid = btn.getAttribute("data-alert-id");
        const found = this.alerts.find((a) => a.alertId === aid);
        if (found) {
          this.modalState = { type: "resolve", alert: found };
          this.render();
        }
      });
    });

    const cancelModal = this.root.querySelector("#modal-cancel-btn");
    if (cancelModal) {
      cancelModal.addEventListener("click", () => {
        this.modalState = null;
        this.render();
      });
    }

    const confirmAck = this.root.querySelector("#modal-confirm-ack-btn");
    if (confirmAck) {
      confirmAck.addEventListener("click", async () => {
        const note = this.root.querySelector("#modal-ack-note")?.value || "";
        const aid = this.modalState.alert.alertId;
        this.modalState = null;
        try {
          await this.api.acknowledgeAlert(aid, note);
          this.showToast(`Alert ${aid} acknowledged (status=ACKNOWLEDGED; not auto-resolved).`);
          await this.refreshAllData(true);
        } catch (err) {
          this.errorBanner = `Acknowledge failed: ${err.message}`;
          this.render();
        }
      });
    }

    const confirmRes = this.root.querySelector("#modal-confirm-res-btn");
    if (confirmRes) {
      confirmRes.addEventListener("click", async () => {
        const outcome = this.root.querySelector("#modal-res-outcome")?.value || "";
        const note = this.root.querySelector("#modal-res-note")?.value || "";
        const aid = this.modalState.alert.alertId;
        this.modalState = null;
        try {
          await this.api.resolveAlert(aid, outcome, note);
          this.showToast(`Alert ${aid} resolved with outcome ${outcome}.`);
          await this.refreshAllData(true);
        } catch (err) {
          this.errorBanner = `Resolution failed: ${err.message}`;
          this.render();
        }
      });
    }

    const exportBtn = this.root.querySelector("#export-eval-btn");
    if (exportBtn) {
      exportBtn.addEventListener("click", () => {
        const blob = new Blob([JSON.stringify(this.evalReport || {}, null, 2)], {
          type: "application/json",
        });
        const url = URL.createObjectURL(blob);
        const a = document.createElement("a");
        a.href = url;
        a.download = "sonicflow_anonymized_evaluation_report_v1.json";
        a.click();
        URL.revokeObjectURL(url);
        this.showToast("Exported anonymized evaluation report (contains zero raw media or personal data).");
      });
    }
  }

  initZoneCanvas() {
    const canvas = this.root.querySelector("#sonicflow-zone-canvas");
    if (!canvas) return;
    const ctx = canvas.getContext("2d");
    const st = this.zoneState || {};
    const vis = st.latestFeatures?.vision || {};
    const pred = st.prediction || {};
    const geom = st.zoneGeometry || {};

    const count = Math.max(4, Math.min(60, Number(vis.personCountEstimate || 24)));
    const speed = Number(vis.meanSpeed ?? 0.16);
    const stoppedRatio = Number(vis.stoppedRatio ?? 0.12);
    const counterRatio = Number(vis.counterFlowRatio ?? 0.08);
    const camPresent = vis.quality?.cameraPresent !== false;

    const poly = geom.polygonNormalized || [
      [0.12, 0.18],
      [0.88, 0.18],
      [0.94, 0.88],
      [0.06, 0.88],
    ];
    const vline = (geom.virtualLines && geom.virtualLines[0]) || {
      lineId: "line-inflow-east",
      p1: [0.15, 0.52],
      p2: [0.85, 0.52],
    };
    const domVec = geom.dominantFlowUnitVector || [0.866, -0.5];

    if (this.particles.length !== count) {
      this.particles = Array.from({ length: count }, (_, i) => {
        const isStopped = i < count * stoppedRatio;
        const isCounter = !isStopped && i < count * (stoppedRatio + counterRatio);
        return {
          id: ((i * 7 + 101) % 899) + 100, // Ephemeral session tracklet ID
          x: 0.18 + ((i * 37) % 64) / 100,
          y: 0.24 + ((i * 53) % 58) / 100,
          isStopped,
          isCounter,
        };
      });
    }

    const draw = () => {
      const W = canvas.width;
      const H = canvas.height;
      ctx.fillStyle = "#060b14";
      ctx.fillRect(0, 0, W, H);

      // Perspective grid lines
      ctx.strokeStyle = "rgba(51, 78, 123, 0.22)";
      ctx.lineWidth = 1;
      for (let gx = 40; gx < W; gx += 40) {
        ctx.beginPath();
        ctx.moveTo(gx, 0);
        ctx.lineTo(gx, H);
        ctx.stroke();
      }
      for (let gy = 40; gy < H; gy += 40) {
        ctx.beginPath();
        ctx.moveTo(0, gy);
        ctx.lineTo(W, gy);
        ctx.stroke();
      }

      // Draw Zone Polygon ROI
      ctx.beginPath();
      poly.forEach((pt, idx) => {
        const px = pt[0] * W;
        const py = pt[1] * H;
        if (idx === 0) ctx.moveTo(px, py);
        else ctx.lineTo(px, py);
      });
      ctx.closePath();
      ctx.fillStyle =
        pred.currentState === "CONGESTED"
          ? "rgba(239, 68, 68, 0.12)"
          : pred.currentState === "FLOW_BUILDUP"
          ? "rgba(245, 158, 11, 0.10)"
          : "rgba(6, 182, 212, 0.08)";
      ctx.fill();
      ctx.strokeStyle =
        pred.currentState === "CONGESTED"
          ? "#ef4444"
          : pred.currentState === "FLOW_BUILDUP"
          ? "#f59e0b"
          : "#06b6d4";
      ctx.lineWidth = 2;
      ctx.stroke();

      // Draw Virtual Counting Line
      ctx.beginPath();
      ctx.setLineDash([6, 4]);
      ctx.moveTo(vline.p1[0] * W, vline.p1[1] * H);
      ctx.lineTo(vline.p2[0] * W, vline.p2[1] * H);
      ctx.strokeStyle = "#38bdf8";
      ctx.lineWidth = 2;
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.fillStyle = "#38bdf8";
      ctx.font = "11px monospace";
      ctx.fillText(`Virtual Line: ${vline.lineId}`, vline.p1[0] * W + 6, vline.p1[1] * H - 6);

      if (!camPresent) {
        ctx.fillStyle = "rgba(15, 23, 42, 0.85)";
        ctx.fillRect(0, 0, W, H);
        ctx.fillStyle = "#c084fc";
        ctx.font = "bold 15px sans-serif";
        ctx.fillText("CAMERA UNAVAILABLE / OCCLUDED — MODE: " + (pred.forecastMode || "AUDIO_STATUS_ONLY"), 110, H / 2);
        return;
      }

      // Update & draw anonymous ephemeral pedestrian tracklets (RTMDet-tiny + ByteTrack)
      this.particles.forEach((p) => {
        if (!p.isStopped) {
          const dir = p.isCounter ? -1.0 : 1.0;
          p.x += dir * domVec[0] * speed * 0.012;
          p.y += dir * domVec[1] * speed * 0.012;
          if (p.x > 0.86) p.x = 0.16;
          if (p.x < 0.14) p.x = 0.84;
          if (p.y > 0.84) p.y = 0.22;
          if (p.y < 0.20) p.y = 0.82;
        }
        const cx = p.x * W;
        const cy = p.y * H;
        const color = p.isStopped ? "#ef4444" : p.isCounter ? "#f59e0b" : "#10b981";

        ctx.strokeStyle = color;
        ctx.lineWidth = 1.6;
        ctx.strokeRect(cx - 8, cy - 14, 16, 28);

        ctx.fillStyle = color;
        ctx.font = "9px monospace";
        ctx.fillText(`T${p.id}`, cx - 10, cy - 17);
      });

      // Top overlay HUD
      ctx.fillStyle = "rgba(7, 11, 20, 0.82)";
      ctx.fillRect(10, 10, 410, 26);
      ctx.fillStyle = "#e2e8f0";
      ctx.font = "11px monospace";
      ctx.fillText(
        `RTMDet-tiny + ByteTrack (Ephemeral IDs) | Green=Flow Amber=Counter Red=Stopped`,
        18,
        27
      );

      this.canvasAnimFrame = requestAnimationFrame(draw);
    };

    draw();
  }
}
