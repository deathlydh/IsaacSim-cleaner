import type {
  AdapterMode,
  AttachmentType,
  CameraActiveResponse,
  CameraRole,
  CleaningMode,
  DemoScenario,
  IncidentRecord,
  IsaacCrowdResponse,
  IsaacDeepSnowResponse,
  IsaacPedestrianResponse,
  IsaacSpawnKind,
  IsaacSpawnTargetResponse,
  LightingPreset,
  MapData,
  MissionBlackboxSummary,
  MissionRecord,
  MissionReportDetail,
  NavEngine,
  NavEngineResponse,
  OperatorStatus,
  ServiceActionResponse,
  ServiceName,
  ServicesStatusResponse,
  SiteId,
  SystemEvent,
  SystemStatus,
  TelemetryFrame,
  ZoneConfig,
} from '../types/api';
import {
  normalizeDemoScenarios,
  normalizeEvent,
  normalizeIncident,
  normalizeMapData,
  normalizeMission,
  normalizeMissionBlackbox,
  normalizeMissionReport,
  normalizeServicesStatus,
  normalizeSystemStatus,
  normalizeTelemetry,
  normalizeZone,
  unwrapList,
} from './normalizers';

const API_BASE = '/api/v1';

export class ApiError extends Error {
  status: number;
  detail: string;

  constructor(status: number, detail: string) {
    super(detail || `Ошибка HTTP ${status}`);
    this.status = status;
    this.detail = detail;
  }
}

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const headers: Record<string, string> = {
    Accept: 'application/json',
    ...(init?.headers as Record<string, string> | undefined),
  };
  if (init?.body && !headers['Content-Type']) {
    headers['Content-Type'] = 'application/json';
  }
  const resp = await fetch(`${API_BASE}${path}`, { ...init, headers });
  if (!resp.ok) {
    let detail = `Ошибка сервера (${resp.status})`;
    try {
      const data = await resp.json();
      if (typeof data?.detail === 'string') detail = data.detail;
      else if (typeof data?.message === 'string') detail = data.message;
      else if (typeof data?.error === 'string') detail = data.error;
    } catch {
      // ignore non-JSON body
    }
    throw new ApiError(resp.status, detail);
  }
  if (resp.status === 204) return {} as T;
  return (await resp.json()) as T;
}

function qs(params: Record<string, string | number | undefined | null>): string {
  const sp = new URLSearchParams();
  for (const [k, v] of Object.entries(params)) {
    if (v !== undefined && v !== null && v !== '') {
      sp.set(k, String(v));
    }
  }
  const s = sp.toString();
  return s ? `?${s}` : '';
}

export const api = {
  // System controls
  async getSystemStatus(): Promise<SystemStatus> {
    const raw = await requestJson<unknown>('/system/status');
    return normalizeSystemStatus(raw);
  },

  async setSystemMode(mode: AdapterMode): Promise<Record<string, unknown>> {
    return requestJson('/system/mode', {
      method: 'POST',
      body: JSON.stringify({ mode }),
    });
  },

  async setSystemSite(site_id: SiteId): Promise<Record<string, unknown>> {
    return requestJson('/system/site', {
      method: 'POST',
      body: JSON.stringify({ site_id }),
    });
  },

  async setSystemAttachment(attachment_type: AttachmentType): Promise<Record<string, unknown>> {
    return requestJson('/system/attachment', {
      method: 'POST',
      body: JSON.stringify({ attachment_type }),
    });
  },

  async probeIsaac(): Promise<{ connected?: boolean; ok?: boolean; message?: string }> {
    return requestJson('/system/isaac/probe', { method: 'POST' });
  },

  async controlIsaacPedestrian(action: 'start' | 'stop'): Promise<IsaacPedestrianResponse> {
    return requestJson('/system/isaac/pedestrian', {
      method: 'POST',
      body: JSON.stringify({ action }),
    });
  },

  async spawnIsaacTarget(payload: {
    kind: IsaacSpawnKind;
    x?: number;
    y?: number;
    radius_m?: number;
  }): Promise<IsaacSpawnTargetResponse> {
    return requestJson('/system/isaac/spawn-target', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  async setLighting(lighting: LightingPreset): Promise<Record<string, unknown>> {
    return requestJson('/system/lighting', {
      method: 'POST',
      body: JSON.stringify({ lighting }),
    });
  },

  async setNavEngine(nav_engine: NavEngine): Promise<NavEngineResponse> {
    return requestJson('/system/nav-engine', {
      method: 'POST',
      body: JSON.stringify({ nav_engine }),
    });
  },

  async controlIsaacCrowd(payload: {
    action: 'spawn' | 'clear';
    count?: number;
    zone_id?: string | null;
    speed_mps?: number;
  }): Promise<IsaacCrowdResponse> {
    return requestJson('/system/isaac/crowd', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  async controlIsaacDeepSnow(payload: {
    action: 'spawn' | 'clear';
    kind?: 'drift' | 'wall';
    x?: number | null;
    y?: number | null;
    depth_m?: number | null;
    radius_m?: number | null;
  }): Promise<IsaacDeepSnowResponse> {
    return requestJson('/system/isaac/deep-snow', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  // Stage 6 Local Service Orchestrator
  async getServicesStatus(): Promise<ServicesStatusResponse> {
    const raw = await requestJson<unknown>('/system/services');
    return normalizeServicesStatus(raw);
  },

  async startService(service: ServiceName): Promise<ServiceActionResponse> {
    return requestJson(`/system/services/${service}/start`, { method: 'POST' });
  },

  async stopService(service: ServiceName): Promise<ServiceActionResponse> {
    return requestJson(`/system/services/${service}/stop`, { method: 'POST' });
  },

  // Stage 6 4-Camera Switching
  async setActiveCamera(camera: CameraRole): Promise<CameraActiveResponse> {
    return requestJson('/camera/active', {
      method: 'POST',
      body: JSON.stringify({ camera }),
    });
  },

  // Stage 6 Mission Blackbox
  async getMissionBlackbox(missionId: number): Promise<MissionBlackboxSummary> {
    const raw = await requestJson<unknown>(`/missions/${missionId}/blackbox`);
    return normalizeMissionBlackbox(raw, missionId);
  },

  getMissionBlackboxDownloadUrl(missionId: number): string {
    return `${API_BASE}/missions/${missionId}/blackbox.jsonl`;
  },

  // Map & Zones
  async getMap(siteId?: SiteId): Promise<MapData> {
    const raw = await requestJson<unknown>(`/map${qs({ site_id: siteId })}`);
    return normalizeMapData(raw, siteId);
  },

  async getZones(siteId: SiteId): Promise<ZoneConfig[]> {
    const raw = await requestJson<unknown>(`/zones${qs({ site_id: siteId })}`);
    return unwrapList(raw).map((z, idx) => normalizeZone(z, siteId, idx));
  },

  async saveZonesConfig(payload: {
    site_id: SiteId;
    zones: Array<{
      id: string;
      enabled: boolean;
      priority: number;
      default_mode: CleaningMode;
      order_index: number;
    }>;
  }): Promise<Record<string, unknown>> {
    return requestJson('/zones/config', {
      method: 'PUT',
      body: JSON.stringify(payload),
    });
  },

  // Missions
  async getMissions(): Promise<MissionRecord[]> {
    const raw = await requestJson<unknown>('/missions');
    return unwrapList(raw).map(normalizeMission);
  },

  async getMission(id: number): Promise<MissionRecord> {
    const raw = await requestJson<unknown>(`/missions/${id}`);
    return normalizeMission(raw);
  },

  async createMission(payload: {
    name?: string;
    site_id?: SiteId;
    attachment_type?: AttachmentType;
    cleaning_mode?: CleaningMode;
    zone_ids?: string[];
    auto_start?: boolean;
  }): Promise<MissionRecord> {
    const raw = await requestJson<unknown>('/missions', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
    return normalizeMission(raw);
  },

  async startMission(id: number): Promise<Record<string, unknown>> {
    return requestJson(`/missions/${id}/start`, { method: 'POST' });
  },

  async pauseMission(id: number): Promise<Record<string, unknown>> {
    return requestJson(`/missions/${id}/pause`, { method: 'POST' });
  },

  async resumeMission(id: number): Promise<Record<string, unknown>> {
    return requestJson(`/missions/${id}/resume`, { method: 'POST' });
  },

  async cancelMission(id: number): Promise<Record<string, unknown>> {
    return requestJson(`/missions/${id}/cancel`, { method: 'POST' });
  },

  async returnMissionToStation(id: number): Promise<Record<string, unknown>> {
    return requestJson(`/missions/${id}/return-to-station`, { method: 'POST' });
  },

  async safeStopMission(id: number): Promise<Record<string, unknown>> {
    return requestJson(`/missions/${id}/safe-stop`, { method: 'POST' });
  },

  // Robot direct controls
  async robotSafeStop(): Promise<Record<string, unknown>> {
    return requestJson('/robot/safe-stop', { method: 'POST' });
  },

  async robotClearEstop(): Promise<Record<string, unknown>> {
    return requestJson('/robot/clear-estop', { method: 'POST' });
  },

  async sendTeleop(payload: {
    vx: number;
    vy: number;
    wz: number;
    duration_s: number;
  }): Promise<Record<string, unknown>> {
    return requestJson('/robot/teleop', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  async setCleaningMode(payload: {
    mode: CleaningMode;
    chute_angle_deg?: number;
  }): Promise<Record<string, unknown>> {
    return requestJson('/robot/cleaning-mode', {
      method: 'POST',
      body: JSON.stringify(payload),
    });
  },

  async setSensorHeater(enabled: boolean): Promise<Record<string, unknown>> {
    return requestJson('/robot/sensor-heater', {
      method: 'POST',
      body: JSON.stringify({ enabled }),
    });
  },

  // Incidents & Events
  async getIncidents(params?: {
    site_id?: SiteId;
    mission_id?: number;
    kind?: string;
  }): Promise<IncidentRecord[]> {
    const raw = await requestJson<unknown>(`/incidents${qs(params ?? {})}`);
    return unwrapList(raw).map(normalizeIncident);
  },

  async reviewIncident(
    id: number,
    payload: { operator_status: OperatorStatus; operator_note?: string }
  ): Promise<IncidentRecord> {
    const raw = await requestJson<unknown>(`/incidents/${id}/review`, {
      method: 'PATCH',
      body: JSON.stringify(payload),
    });
    return normalizeIncident(raw);
  },

  async getEvents(params?: { limit?: number; mission_id?: number }): Promise<SystemEvent[]> {
    const raw = await requestJson<unknown>(`/events${qs(params ?? { limit: 120 })}`);
    return unwrapList(raw).map(normalizeEvent);
  },

  // Reports & Settings
  async getMissionReport(id: number): Promise<MissionReportDetail> {
    const raw = await requestJson<unknown>(`/reports/mission/${id}`);
    return normalizeMissionReport(raw);
  },

  getMissionPdfUrl(id: number): string {
    return `${API_BASE}/reports/mission/${id}/pdf`;
  },

  getMissionCsvUrl(id: number): string {
    return `${API_BASE}/reports/mission/${id}/csv`;
  },

  async getSettings(): Promise<Record<string, unknown>> {
    return requestJson('/settings');
  },

  async updateSettings(payload: Record<string, unknown>): Promise<Record<string, unknown>> {
    return requestJson('/settings', {
      method: 'PUT',
      body: JSON.stringify(payload),
    });
  },

  // Demo scenarios
  async getDemoScenarios(): Promise<DemoScenario[]> {
    const raw = await requestJson<unknown>('/demo/scenarios');
    return normalizeDemoScenarios(raw);
  },

  async triggerDemoScenario(scenario_id: string): Promise<Record<string, unknown>> {
    return requestJson('/demo/trigger', {
      method: 'POST',
      body: JSON.stringify({ scenario_id }),
    });
  },

  async resetDemo(): Promise<Record<string, unknown>> {
    return requestJson('/demo/reset', { method: 'POST' });
  },
};

export function createWsUrl(path: string): string {
  const proto = window.location.protocol === 'https:' ? 'wss:' : 'ws:';
  return `${proto}//${window.location.host}${path}`;
}

export class ReconnectingSocket<T> {
  private ws: WebSocket | null = null;
  private timer: number | null = null;
  private closed = false;
  private attempt = 0;

  constructor(
    private readonly path: string,
    private readonly parser: (raw: unknown) => T,
    private readonly onMessage: (data: T) => void,
    private readonly onStateChange?: (connected: boolean) => void
  ) {}

  start(): void {
    this.closed = false;
    this.connect();
  }

  private connect(): void {
    if (this.closed) return;
    try {
      const ws = new WebSocket(createWsUrl(this.path));
      this.ws = ws;

      ws.onopen = () => {
        this.attempt = 0;
        this.onStateChange?.(true);
      };

      ws.onmessage = (ev) => {
        try {
          const parsed = JSON.parse(ev.data);
          this.onMessage(this.parser(parsed));
        } catch {
          // ignore malformed WS frames
        }
      };

      ws.onclose = () => {
        this.onStateChange?.(false);
        this.scheduleReconnect();
      };

      ws.onerror = () => {
        this.onStateChange?.(false);
        ws.close();
      };
    } catch {
      this.onStateChange?.(false);
      this.scheduleReconnect();
    }
  }

  private scheduleReconnect(): void {
    if (this.closed) return;
    if (this.timer !== null) window.clearTimeout(this.timer);
    const delay = Math.min(4000, 600 * Math.pow(1.4, this.attempt));
    this.attempt += 1;
    this.timer = window.setTimeout(() => this.connect(), delay);
  }

  stop(): void {
    this.closed = true;
    if (this.timer !== null) {
      window.clearTimeout(this.timer);
      this.timer = null;
    }
    if (this.ws) {
      this.ws.onopen = null;
      this.ws.onmessage = null;
      this.ws.onclose = null;
      this.ws.onerror = null;
      this.ws.close();
      this.ws = null;
    }
  }
}

export function createTelemetrySocket(
  onFrame: (frame: TelemetryFrame) => void,
  onStateChange?: (connected: boolean) => void
): ReconnectingSocket<TelemetryFrame> {
  return new ReconnectingSocket('/ws/telemetry', normalizeTelemetry, onFrame, onStateChange);
}

export function createEventsSocket(
  onEvent: (event: SystemEvent) => void,
  onStateChange?: (connected: boolean) => void
): ReconnectingSocket<SystemEvent> {
  return new ReconnectingSocket('/ws/events', normalizeEvent, onEvent, onStateChange);
}
