/**
 * SONICFLOW — Authenticated API Gateway Client (frontend/src/api/client.js).
 * Communicates exclusively with the Cognito-JWT-protected API Lambda endpoints (PRD §13.5).
 * Never accesses DynamoDB or AWS credentials directly from the browser.
 */

export const DEFAULT_API_BASE = window.SONICFLOW_API_BASE_URL || "http://127.0.0.1:8000";

export class SonicFlowApiClient {
  constructor(baseUrl = DEFAULT_API_BASE) {
    this.baseUrl = baseUrl.replace(/\/$/, "");
    this.token = localStorage.getItem("sonicflow_jwt") || null;
    this.operator = JSON.parse(localStorage.getItem("sonicflow_operator") || "null");
  }

  setSession(token, operator) {
    this.token = token;
    this.operator = operator;
    if (token) {
      localStorage.setItem("sonicflow_jwt", token);
      localStorage.setItem("sonicflow_operator", JSON.stringify(operator));
    } else {
      localStorage.removeItem("sonicflow_jwt");
      localStorage.removeItem("sonicflow_operator");
    }
  }

  async request(method, path, body = null) {
    const headers = { "Content-Type": "application/json" };
    if (this.token) {
      headers["Authorization"] = `Bearer ${this.token}`;
    }
    const resp = await fetch(`${this.baseUrl}${path}`, {
      method,
      headers,
      body: body ? JSON.stringify(body) : null,
    });
    const data = await resp.json().catch(() => ({}));
    if (!resp.ok) {
      const err = new Error(data.message || `API Error (${resp.status})`);
      err.status = resp.status;
      err.code = data.error || "API_ERROR";
      throw err;
    }
    return data;
  }

  async login(email) {
    const res = await this.request("POST", "/v1/auth/login", { email });
    this.setSession(res.accessToken, res.operator);
    return res;
  }

  logout() {
    this.setSession(null, null);
  }

  getStations() {
    return this.request("GET", "/v1/stations");
  }

  getStationZones(stationId) {
    return this.request("GET", `/v1/stations/${encodeURIComponent(stationId)}/zones`);
  }

  getZoneState(stationId, zoneId) {
    return this.request(
      "GET",
      `/v1/stations/${encodeURIComponent(stationId)}/zones/${encodeURIComponent(zoneId)}/state`
    );
  }

  getZoneObservations(stationId, zoneId, limit = 24) {
    return this.request(
      "GET",
      `/v1/stations/${encodeURIComponent(stationId)}/zones/${encodeURIComponent(zoneId)}/observations?limit=${limit}`
    );
  }

  getAlerts(stationId = "", status = "") {
    const params = new URLSearchParams();
    if (stationId) params.set("stationId", stationId);
    if (status) params.set("status", status);
    const qs = params.toString() ? `?${params.toString()}` : "";
    return this.request("GET", `/v1/alerts${qs}`);
  }

  acknowledgeAlert(alertId, note) {
    return this.request("POST", `/v1/alerts/${encodeURIComponent(alertId)}/acknowledgements`, { note });
  }

  resolveAlert(alertId, outcome, note) {
    return this.request("POST", `/v1/alerts/${encodeURIComponent(alertId)}/resolution`, { outcome, note });
  }

  getDeviceHealth(deviceId) {
    return this.request("GET", `/v1/devices/${encodeURIComponent(deviceId)}/health`);
  }

  getSystemHealth() {
    return this.request("GET", "/v1/system/health");
  }

  getEvaluationReport() {
    return this.request("GET", "/v1/evaluation/report");
  }

  triggerReplayStep(stationId, zoneId, scenario) {
    return this.request("POST", "/v1/replay/step", { stationId, zoneId, scenario });
  }
}
