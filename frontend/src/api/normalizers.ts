import {
  FALLBACK_DEMO_SCENARIOS,
  FALLBACK_MAPS,
  INITIAL_SERVICES_STATUS,
  MISSION_STATE_META,
  SCENARIO_PRIORITY_ORDER,
} from '../constants/cleaner';
import type {
  AdapterMode,
  AttachmentType,
  CameraRole,
  CleaningMode,
  CoverageCellItem,
  DeepSnowHazard,
  DeepSnowMode,
  DemoScenario,
  IncidentKind,
  IncidentRecord,
  LightingPreset,
  LocalServiceStatus,
  MapData,
  MapTarget,
  MissionBlackboxFrame,
  MissionBlackboxSummary,
  MissionRecord,
  MissionReportDetail,
  MissionState,
  NavEngine,
  OperatorStatus,
  PedestrianTelemetry,
  ServiceCycleRecord,
  ServiceName,
  ServiceState,
  ServicesStatusResponse,
  SiteId,
  StaticObstacle,
  SystemEvent,
  SystemStatus,
  TelemetryFrame,
  ZoneConfig,
} from '../types/api';

type AnyObj = Record<string, unknown>;

function asObj(v: unknown): AnyObj {
  return v && typeof v === 'object' && !Array.isArray(v) ? (v as AnyObj) : {};
}

function asNum(v: unknown, fallback = 0): number {
  const n = typeof v === 'number' ? v : typeof v === 'string' ? Number(v) : NaN;
  return Number.isFinite(n) ? n : fallback;
}

function asStr(v: unknown, fallback = ''): string {
  return typeof v === 'string' ? v : fallback;
}

function asBool(v: unknown, fallback = false): boolean {
  if (typeof v === 'boolean') return v;
  if (typeof v === 'number') return v !== 0;
  return fallback;
}

export function unwrapList(raw: unknown): unknown[] {
  if (Array.isArray(raw)) return raw;
  const o = asObj(raw);
  if (Array.isArray(o.items)) return o.items;
  if (Array.isArray(o.data)) return o.data;
  if (Array.isArray(o.zones)) return o.zones;
  return [];
}

function normSiteId(v: unknown): SiteId {
  return v === 'campus_hall' ? 'campus_hall' : 'street_plaza';
}

function normAttachment(v: unknown, siteId?: SiteId): AttachmentType {
  if (v === 'indoor_vacuum') return 'indoor_vacuum';
  if (v === 'snow_plow_auger') return 'snow_plow_auger';
  return siteId === 'campus_hall' ? 'indoor_vacuum' : 'snow_plow_auger';
}

function normLighting(v: unknown): LightingPreset {
  if (v === 'dusk' || v === 'night' || v === 'day') return v;
  return 'day';
}

function normAdapterMode(v: unknown): AdapterMode {
  if (v === 'isaac' || v === 'real_cleanbot' || v === 'mock') return v;
  return 'mock';
}

function normCleaningMode(v: unknown): CleaningMode {
  const s = asStr(v, 'idle');
  if (
    s === 'idle' ||
    s === 'snow_plow' ||
    s === 'snow_blower' ||
    s === 'turbo' ||
    s === 'vacuum_eco' ||
    s === 'vacuum_turbo'
  ) {
    return s;
  }
  return 'idle';
}

function normMissionState(v: unknown): MissionState {
  const s = asStr(v, 'idle') as MissionState;
  return s in MISSION_STATE_META ? s : 'idle';
}

function normNavEngine(v: unknown): NavEngine {
  return v === 'ros2_nav2' ? 'ros2_nav2' : 'python_a_star';
}

function normDeepSnowMode(v: unknown): DeepSnowMode {
  if (v === 'deep_snow_bite' || v === 'deep_snow_wall' || v === 'normal') return v;
  return 'normal';
}

export function normCameraRole(v: unknown): CameraRole {
  if (v === 'left' || v === 'right' || v === 'floor' || v === 'front') return v;
  return 'front';
}

function normServiceState(v: unknown, running: boolean): ServiceState {
  if (v === 'stopped' || v === 'starting' || v === 'running' || v === 'error') return v;
  return running ? 'running' : 'stopped';
}

function normCvBackendName(v: unknown): string {
  const s = asStr(v, '').trim();
  return s || 'opencv_pixel_v1';
}

function normPedestrians(raw: unknown): PedestrianTelemetry[] {
  if (!Array.isArray(raw)) return [];
  return raw.map((item, idx) => {
    const o = asObj(item);
    return {
      id: asStr(o.id, `ped_${idx + 1}`),
      x: asNum(o.x, 0),
      y: asNum(o.y, 0),
      yaw_deg: asNum(o.yaw_deg, 0),
      distance_m:
        o.distance_m !== null && o.distance_m !== undefined ? asNum(o.distance_m) : null,
      active: asBool(o.active, true),
    };
  });
}

function normDeepSnowHazards(raw: unknown): DeepSnowHazard[] {
  if (!Array.isArray(raw)) return [];
  return raw.map((item, idx) => {
    const o = asObj(item);
    const depth = asNum(o.depth_m, 0.5);
    const rawKind = asStr(o.kind, depth >= 0.8 ? 'wall' : 'drift');
    return {
      id: asStr(o.id, `deep_snow_${idx + 1}`),
      x: asNum(o.x, 0),
      y: asNum(o.y, 0),
      radius_m: asNum(o.radius_m, 1.15),
      depth_m: depth,
      kind: rawKind === 'wall' || rawKind === 'deep_snow_wall' ? 'wall' : 'drift',
    };
  });
}

function normIncidentKind(v: unknown): IncidentKind {
  const s = asStr(v, 'dry_snow');
  if (
    s === 'dry_snow' ||
    s === 'wet_snow' ||
    s === 'ice_patch' ||
    s === 'dry_trash' ||
    s === 'wet_hazard' ||
    s === 'large_obstacle' ||
    s === 'sensor_snow_fouled' ||
    s === 'deep_snow_wall' ||
    s === 'deferred_crowd'
  ) {
    return s;
  }
  return 'dry_snow';
}

function normOperatorStatus(v: unknown): OperatorStatus {
  const s = asStr(v, 'pending');
  if (s === 'confirmed' || s === 'false_positive' || s === 'resolved' || s === 'pending') {
    return s;
  }
  return 'pending';
}

function normPoints(raw: unknown): [number, number][] {
  if (!Array.isArray(raw)) return [];
  const out: [number, number][] = [];
  for (const pt of raw) {
    if (Array.isArray(pt) && pt.length >= 2) {
      out.push([asNum(pt[0]), asNum(pt[1])]);
    } else if (pt && typeof pt === 'object') {
      const o = pt as AnyObj;
      out.push([asNum(o.x), asNum(o.y)]);
    }
  }
  return out;
}

export function normalizeSystemStatus(raw: unknown): SystemStatus {
  const o = asObj(raw);
  const siteId = normSiteId(o.active_site_id);
  const rawUser = o.active_user;
  let activeUser = {
    username: 'operator',
    display_name: 'Диспетчер смены',
    role: 'operator',
  };
  if (typeof rawUser === 'string' && rawUser.trim()) {
    activeUser = { username: rawUser, display_name: rawUser, role: 'operator' };
  } else if (rawUser && typeof rawUser === 'object') {
    const u = rawUser as AnyObj;
    activeUser = {
      username: asStr(u.username, 'operator'),
      display_name: asStr(u.display_name, asStr(u.username, 'Диспетчер смены')),
      role: asStr(u.role, 'operator'),
    };
  }
  const missionId = o.active_mission_id !== null && o.active_mission_id !== undefined
    ? asNum(o.active_mission_id, 0) || null
    : null;

  const navEngine = normNavEngine(o.nav_engine);
  const requestedNavEngine = normNavEngine(o.requested_nav_engine ?? navEngine);
  const nav2WslConnected = asBool(o.nav2_wsl_connected, false);
  const pedestrians = normPedestrians(o.pedestrians);
  const deepSnowHazards = normDeepSnowHazards(o.deep_snow_hazards);

  return {
    ok: asBool(o.ok, true),
    backend_ready: asBool(o.backend_ready, asBool(o.ok, true)),
    cv_ready: asBool(o.cv_ready, true),
    isaac_connected: asBool(o.isaac_connected, false),
    isaac_starting: asBool(o.isaac_starting, false),
    auto_isaac_watching: asBool(o.auto_isaac_watching, false),
    isaac_auto_switched: asBool(o.isaac_auto_switched, false),
    pedestrian_running: asBool(o.pedestrian_running, false),
    active_mode: normAdapterMode(o.active_mode),
    active_site_id: siteId,
    active_attachment_type: normAttachment(o.active_attachment_type, siteId),
    lighting: normLighting(o.lighting),
    active_user: activeUser,
    outbox_pending: asNum(o.outbox_pending, 0),
    active_mission_id: missionId,
    nav_engine: navEngine,
    requested_nav_engine: requestedNavEngine,
    nav2_wsl_connected: nav2WslConnected,
    nav_fallback_active: asBool(
      o.nav_fallback_active,
      requestedNavEngine === 'ros2_nav2' && !nav2WslConnected
    ),
    auger_load_pct: Math.max(0, Math.min(100, asNum(o.auger_load_pct, 0))),
    deep_snow_mode: normDeepSnowMode(o.deep_snow_mode),
    crowd_count: Math.max(0, Math.min(5, asNum(o.crowd_count, pedestrians.filter((p) => p.active).length))),
    chute_safety_override: asBool(o.chute_safety_override, false),
    pedestrians,
    deep_snow_hazards: deepSnowHazards,
    active_camera: normCameraRole(o.active_camera),
    camera_live_rtx: asBool(o.camera_live_rtx, false),
    watchdog_ok: asBool(o.watchdog_ok, true),
    watchdog_age_ms: Math.max(0, asNum(o.watchdog_age_ms, 0)),
    wheel_slip_pct: Math.max(0, Math.min(100, asNum(o.wheel_slip_pct, 0))),
    blackbox_frames: Math.max(0, Math.round(asNum(o.blackbox_frames, 0))),
    cv_backend_active: normCvBackendName(o.cv_backend_active ?? o.cv_engine),
  };
}

export function normalizeServicesStatus(raw: unknown): ServicesStatusResponse {
  const o = asObj(raw);
  const rawServices = asObj(o.services);
  const autoObj = asObj(o.auto_attach);

  const normalizeOne = (name: ServiceName): LocalServiceStatus => {
    const fb = INITIAL_SERVICES_STATUS.services[name];
    const s = asObj(rawServices[name]);
    const running = asBool(s.running, fb.running);
    const portsRaw = Array.isArray(s.ports) ? s.ports : fb.ports;
    const logsRaw = Array.isArray(s.logs) ? s.logs.map((line) => String(line)) : [];
    return {
      name,
      label: asStr(s.label, fb.label),
      state: normServiceState(s.state, running),
      running,
      healthy: asBool(s.healthy, false),
      pid: s.pid !== null && s.pid !== undefined ? asNum(s.pid) : null,
      managed_by_orchestrator: asBool(s.managed_by_orchestrator, false),
      ports: portsRaw.map((p) => asNum(p, 0)).filter((p) => p > 0),
      message: asStr(s.message, fb.message),
      started_at: typeof s.started_at === 'string' ? s.started_at : null,
      logs: logsRaw,
    };
  };

  const logs = Array.isArray(o.logs) ? o.logs.map((line) => String(line)) : [];
  return {
    ok: asBool(o.ok, true),
    services: {
      isaac_sim: normalizeOne('isaac_sim'),
      wsl_nav2: normalizeOne('wsl_nav2'),
      rviz2: normalizeOne('rviz2'),
    },
    logs,
    auto_attach: {
      isaac_active: asBool(autoObj.isaac_active, false),
      nav2_active: asBool(autoObj.nav2_active, false),
    },
  };
}

export function normalizeMissionBlackbox(raw: unknown, missionId: number): MissionBlackboxSummary {
  const o = asObj(raw);
  const rawCounts = asObj(o.safety_event_counts);
  const safety_event_counts: Record<string, number> = {};
  for (const [k, v] of Object.entries(rawCounts)) {
    safety_event_counts[k] = Math.max(0, Math.round(asNum(v, 0)));
  }
  const recentRaw = Array.isArray(o.recent_frames) ? o.recent_frames : [];
  const recent_frames: MissionBlackboxFrame[] = recentRaw
    .filter((f) => f && typeof f === 'object')
    .map((f) => f as MissionBlackboxFrame);
  const resolvedId = Math.max(0, Math.round(asNum(o.mission_id, missionId)));
  return {
    ok: asBool(o.ok, true),
    mission_id: resolvedId,
    file_name: asStr(o.file_name, `mission_${resolvedId}.jsonl`),
    exists: asBool(o.exists, false),
    total_frames: Math.max(0, Math.round(asNum(o.total_frames, 0))),
    telemetry_frames: Math.max(0, Math.round(asNum(o.telemetry_frames, 0))),
    safety_events_count: Math.max(0, Math.round(asNum(o.safety_events_count, 0))),
    safety_event_counts,
    size_bytes: Math.max(0, Math.round(asNum(o.size_bytes, 0))),
    download_url: asStr(o.download_url, `/api/v1/missions/${resolvedId}/blackbox.jsonl`),
    recent_frames,
  };
}

export function normalizeTelemetry(raw: unknown): TelemetryFrame {
  const o = asObj(raw);
  const siteId = normSiteId(o.site_id);
  const attachment = normAttachment(o.attachment_type, siteId);
  const state = normMissionState(o.mission_state);
  const r = asObj(o.robot);
  const pose = asObj(r.pose);
  const m = asObj(r.modules);
  const res = asObj(o.resources);
  const cov = asObj(o.coverage);
  const cv = asObj(o.cv);
  const missionObj = asObj(o.mission);
  const fallbackDock = FALLBACK_MAPS[siteId].dock_station;

  const estopActive = asBool(r.estop_active, false);
  const cleaningMode = normCleaningMode(r.cleaning_mode);
  const vx = asNum(r.vx, 0);
  const wz = asNum(r.wz, 0);
  const moving = asBool(m.drive_base_moving, Math.abs(vx) > 0.03 || Math.abs(wz) > 0.05);
  const occlusion = asNum(res.sensor_occlusion_pct, asNum(cv.sensor_occlusion_pct, 0));

  return {
    ts: asStr(o.ts, new Date().toISOString()),
    site_id: siteId,
    attachment_type: attachment,
    lighting: normLighting(o.lighting),
    mission_id:
      o.mission_id !== null && o.mission_id !== undefined ? asNum(o.mission_id) : null,
    mission_state: state,
    mission_state_ru: asStr(o.mission_state_ru, MISSION_STATE_META[state].ru),
    robot: {
      pose: {
        x: asNum(pose.x, fallbackDock.x),
        y: asNum(pose.y, fallbackDock.y),
        yaw_deg: asNum(pose.yaw_deg, fallbackDock.yaw_deg),
      },
      vx,
      wz,
      cleaning_mode: cleaningMode,
      auger_active: asBool(r.auger_active, false),
      plow_down: asBool(r.plow_down, false),
      chute_angle_deg: asNum(r.chute_angle_deg, 45),
      brushes_active: asBool(r.brushes_active, false),
      led_color: asStr(r.led_color, 'cyan'),
      modules: {
        drive_base_moving: moving,
        drive_base_ok: asBool(m.drive_base_ok, !estopActive),
        perception_analyzing: asBool(m.perception_analyzing, moving),
        perception_ok: asBool(m.perception_ok, occlusion < 45),
        perception_snow_fouled: asBool(m.perception_snow_fouled, occlusion >= 45),
        attachment_type: normAttachment(m.attachment_type, siteId),
        attachment_coupled: asBool(m.attachment_coupled, true),
        attachment_interlock_ok: asBool(
          m.attachment_interlock_ok,
          moving && cleaningMode !== 'idle' && !estopActive
        ),
        attachment_active: asBool(
          m.attachment_active,
          asBool(r.auger_active, false) || asBool(r.brushes_active, false) || asBool(r.plow_down, false)
        ),
      },
      docked: asBool(r.docked, false),
      servicing: asBool(r.servicing, false),
      service_stage: typeof r.service_stage === 'string' ? r.service_stage : null,
      estop_active: estopActive,
      obstacle_detected: asBool(r.obstacle_detected, false),
      obstacle_distance_m:
        r.obstacle_distance_m !== null && r.obstacle_distance_m !== undefined
          ? asNum(r.obstacle_distance_m)
          : null,
      lidar_points: normPoints(r.lidar_points),
      active_path: normPoints(r.active_path),
      auger_load_pct: Math.max(0, Math.min(100, asNum(r.auger_load_pct, 0))),
      deep_snow_mode: normDeepSnowMode(r.deep_snow_mode),
      crowd_count: Math.max(
        0,
        Math.min(
          5,
          asNum(
            r.crowd_count,
            normPedestrians(r.pedestrians).filter((p) => p.active).length
          )
        )
      ),
      chute_safety_override: asBool(r.chute_safety_override, false),
      nav_engine: normNavEngine(r.nav_engine),
      nav2_wsl_connected: asBool(r.nav2_wsl_connected, false),
      pedestrians: normPedestrians(r.pedestrians),
      deep_snow_hazards: normDeepSnowHazards(r.deep_snow_hazards),
      active_camera: normCameraRole(r.active_camera ?? o.active_camera),
      camera_live_rtx: asBool(r.camera_live_rtx ?? o.camera_live_rtx, false),
      watchdog_ok: asBool(r.watchdog_ok ?? o.watchdog_ok, true),
      watchdog_age_ms: Math.max(0, asNum(r.watchdog_age_ms ?? o.watchdog_age_ms, 0)),
      wheel_slip_pct: Math.max(0, Math.min(100, asNum(r.wheel_slip_pct ?? o.wheel_slip_pct, 0))),
      blackbox_frames: Math.max(
        0,
        Math.round(asNum(r.blackbox_frames ?? missionObj.blackbox_frames ?? o.blackbox_frames, 0))
      ),
    },
    resources: {
      battery_pct: asNum(res.battery_pct, 92),
      voltage_v: asNum(res.voltage_v, 49.4),
      remaining_min: asNum(res.remaining_min, 68),
      charging: asBool(res.charging, false),
      snow_cleared_m3: asNum(res.snow_cleared_m3, 0),
      snow_pushed_kg: asNum(res.snow_pushed_kg, 0),
      blade_snow_load_pct: asNum(res.blade_snow_load_pct, 0),
      sensor_occlusion_pct: occlusion,
      sensor_heater_active: asBool(res.sensor_heater_active, false),
      hopper_fill_pct: asNum(res.hopper_fill_pct, 0),
      hopper_collected_kg: asNum(res.hopper_collected_kg, 0),
      uses_hopper: asBool(res.uses_hopper, attachment === 'indoor_vacuum'),
    },
    coverage: {
      cleaned_area_m2: asNum(cov.cleaned_area_m2, 0),
      total_area_m2: asNum(cov.total_area_m2, siteId === 'street_plaza' ? 520 : 380),
      coverage_pct: asNum(cov.coverage_pct, 0),
      cleaned_cells: asNum(cov.cleaned_cells, 0),
      total_cells: asNum(cov.total_cells, 0),
      current_zone_id: typeof cov.current_zone_id === 'string' ? cov.current_zone_id : null,
      cleared_targets: asNum(cov.cleared_targets, 0),
      recent_cleaned_xy: normPoints(cov.recent_cleaned_xy),
    },
    cv: {
      last_cleanliness_score: asNum(cv.last_cleanliness_score, 88),
      sensor_occlusion_pct: asNum(cv.sensor_occlusion_pct, occlusion),
      processing_ms: asNum(cv.processing_ms, 22),
      active_detections: asNum(cv.active_detections, 0),
      engine: normCvBackendName(cv.engine ?? cv.backend_active ?? o.cv_backend_active),
      backend_active: normCvBackendName(
        cv.backend_active ?? cv.cv_backend_active ?? cv.engine ?? o.cv_backend_active
      ),
    },
  };
}

function parseRectFromZone(o: AnyObj, fallback?: [number, number, number, number]): [number, number, number, number] {
  if (Array.isArray(o.rect_m) && o.rect_m.length === 4) {
    return [asNum(o.rect_m[0]), asNum(o.rect_m[1]), asNum(o.rect_m[2]), asNum(o.rect_m[3])];
  }
  const polyRaw = o.polygon_json ?? o.polygon;
  let poly: unknown = polyRaw;
  if (typeof polyRaw === 'string') {
    try {
      poly = JSON.parse(polyRaw);
    } catch {
      poly = null;
    }
  }
  if (Array.isArray(poly) && poly.length >= 2) {
    if (poly.length === 4 && typeof poly[0] === 'number') {
      return [asNum(poly[0]), asNum(poly[1]), asNum(poly[2]), asNum(poly[3])];
    }
    const pts = normPoints(poly);
    if (pts.length >= 2) {
      const xs = pts.map((p) => p[0]);
      const ys = pts.map((p) => p[1]);
      return [Math.min(...xs), Math.min(...ys), Math.max(...xs), Math.max(...ys)];
    }
  }
  return fallback ?? [-5, -5, 5, 5];
}

export function normalizeZone(raw: unknown, siteId: SiteId, idx: number): ZoneConfig {
  const o = asObj(raw);
  const id = asStr(o.id, asStr(o.code, `Z${idx + 1}`));
  const fb = FALLBACK_MAPS[siteId].zones.find((z) => z.id === id || z.code === id);
  const rect = parseRectFromZone(o, fb?.rect_m);
  const area = asNum(
    o.area_m2,
    fb?.area_m2 ?? Math.round(Math.abs((rect[2] - rect[0]) * (rect[3] - rect[1])) * 10) / 10
  );
  return {
    id,
    site_id: normSiteId(o.site_id ?? siteId),
    code: asStr(o.code, id),
    name: asStr(o.name, fb?.name ?? `Зона ${id}`),
    default_mode: normCleaningMode(o.default_mode ?? fb?.default_mode ?? (siteId === 'street_plaza' ? 'snow_blower' : 'vacuum_eco')),
    priority: asNum(o.priority, fb?.priority ?? idx + 1),
    order_index: asNum(o.order_index, fb?.order_index ?? idx),
    enabled: asBool(o.enabled, true),
    area_m2: area,
    color: asStr(o.color, fb?.color ?? '#38bdf8'),
    rect_m: rect,
  };
}

export function normalizeMapData(raw: unknown, expectedSiteId?: SiteId): MapData {
  const o = asObj(raw);
  const siteObj = asObj(o.site);
  const siteId = normSiteId(siteObj.site_id ?? siteObj.id ?? o.site_id ?? expectedSiteId);
  const fb = FALLBACK_MAPS[siteId];

  const b = asObj(o.bounds_m);
  const bounds_m = {
    x_min: asNum(b.x_min, fb.bounds_m.x_min),
    x_max: asNum(b.x_max, fb.bounds_m.x_max),
    y_min: asNum(b.y_min, fb.bounds_m.y_min),
    y_max: asNum(b.y_max, fb.bounds_m.y_max),
    width: asNum(b.width, fb.bounds_m.width),
    height: asNum(b.height, fb.bounds_m.height),
  };

  const dockObj = asObj(o.dock_station);
  const dock_station = {
    id: asStr(dockObj.id, fb.dock_station.id),
    label: asStr(dockObj.label, fb.dock_station.label),
    x: asNum(dockObj.x, fb.dock_station.x),
    y: asNum(dockObj.y, fb.dock_station.y),
    yaw_deg: asNum(dockObj.yaw_deg, fb.dock_station.yaw_deg),
    approach_x: asNum(dockObj.approach_x, fb.dock_station.approach_x ?? fb.dock_station.x + 2),
    approach_y: asNum(dockObj.approach_y, fb.dock_station.approach_y ?? fb.dock_station.y),
    capabilities: Array.isArray(dockObj.capabilities)
      ? dockObj.capabilities.map((c) => String(c))
      : fb.dock_station.capabilities,
  };

  const dumpRaw = Array.isArray(o.snow_dump_zones) ? o.snow_dump_zones : fb.snow_dump_zones;
  const snow_dump_zones = dumpRaw.map((dz, i) => {
    const d = asObj(dz);
    return {
      id: asStr(d.id, `DUMP_${i + 1}`),
      label: asStr(d.label, 'Зона сброса снега'),
      rect_m: parseRectFromZone(d, fb.snow_dump_zones[i]?.rect_m),
    };
  });

  const rawZones = Array.isArray(o.zones) ? o.zones : [];
  const zones =
    rawZones.length > 0
      ? rawZones.map((z, idx) => normalizeZone(z, siteId, idx))
      : fb.zones;

  const rawObs = Array.isArray(o.static_obstacles) ? o.static_obstacles : [];
  const static_obstacles: StaticObstacle[] =
    rawObs.length > 0
      ? rawObs.map((item, i) => {
          const ob = asObj(item);
          return {
            id: asStr(ob.id, `obs_${i}`),
            kind: asStr(ob.kind, 'obstacle'),
            label: asStr(ob.label, 'Препятствие'),
            x: asNum(ob.x),
            y: asNum(ob.y),
            w: asNum(ob.w, 1),
            h: asNum(ob.h, 1),
          };
        })
      : fb.static_obstacles;

  const rawTargets = Array.isArray(o.targets) ? o.targets : null;
  const targets: MapTarget[] = rawTargets
    ? rawTargets.map((item, i) => {
        const t = asObj(item);
        return {
          id: asStr(t.id, `t_${i}`),
          zone_id: asStr(t.zone_id, ''),
          kind: normIncidentKind(t.kind),
          label: asStr(t.label, asStr(t.kind, 'Объект')),
          x: asNum(t.x),
          y: asNum(t.y),
          radius_m: asNum(t.radius_m, 0.8),
          depth_cm: t.depth_cm !== undefined ? asNum(t.depth_cm) : undefined,
          cleared: asBool(t.cleared, false),
        };
      })
    : fb.targets;

  const rawCells = Array.isArray(o.coverage_cells) ? o.coverage_cells : [];
  const coverage_cells: CoverageCellItem[] = rawCells.map((item, i) => {
    const c = asObj(item);
    const st = asStr(c.status, 'pending');
    return {
      cell_index: asNum(c.cell_index, i),
      zone_id: asStr(c.zone_id, ''),
      gx: asNum(c.gx, 0),
      gy: asNum(c.gy, 0),
      x: asNum(c.x, 0),
      y: asNum(c.y, 0),
      status:
        st === 'cleaned' || st === 'skipped_obstacle' || st === 'ice_flagged' || st === 'spot_turbo'
          ? st
          : 'pending',
      passes: asNum(c.passes, 0),
    };
  });

  const rawHeat = Array.isArray(o.heatmap) ? o.heatmap : [];
  const heatmap = rawHeat.map((item) => {
    const h = asObj(item);
    return {
      x: asNum(h.x),
      y: asNum(h.y),
      intensity: asNum(h.intensity, 0.5),
      kind: typeof h.kind === 'string' ? h.kind : undefined,
    };
  });

  return {
    site: {
      site_id: siteId,
      name: asStr(siteObj.name, fb.site.name),
      environment: asStr(siteObj.environment, fb.site.environment),
      attachment_type: normAttachment(siteObj.attachment_type, siteId),
      uses_hopper: asBool(siteObj.uses_hopper, fb.site.uses_hopper),
      default_cleaning_mode: normCleaningMode(
        siteObj.default_cleaning_mode ?? fb.site.default_cleaning_mode
      ),
    },
    bounds_m,
    dock_station,
    snow_dump_zones,
    zones,
    static_obstacles,
    targets,
    coverage_cells,
    heatmap,
  };
}

export function normalizeMission(raw: unknown): MissionRecord {
  const o = asObj(raw);
  const siteId = normSiteId(o.site_id);
  let summary: Record<string, unknown> = {};
  if (typeof o.summary_json === 'string') {
    try {
      summary = JSON.parse(o.summary_json) as Record<string, unknown>;
    } catch {
      summary = {};
    }
  } else if (o.summary && typeof o.summary === 'object') {
    summary = o.summary as Record<string, unknown>;
  }
  return {
    id: asNum(o.id, 0),
    site_id: siteId,
    attachment_type: normAttachment(o.attachment_type, siteId),
    name: asStr(o.name, `Смена #${asNum(o.id, 0)}`),
    status: normMissionState(o.status),
    adapter_mode: normAdapterMode(o.adapter_mode),
    scenario_name: typeof o.scenario_name === 'string' ? o.scenario_name : null,
    seed: o.seed !== null && o.seed !== undefined ? asNum(o.seed) : null,
    cleaning_mode: normCleaningMode(o.cleaning_mode),
    started_by: typeof o.started_by === 'string' ? o.started_by : null,
    created_at: asStr(o.created_at, new Date().toISOString()),
    started_at: typeof o.started_at === 'string' ? o.started_at : null,
    finished_at: typeof o.finished_at === 'string' ? o.finished_at : null,
    total_cells: asNum(o.total_cells, 0),
    cleaned_cells: asNum(o.cleaned_cells, 0),
    skipped_cells: asNum(o.skipped_cells, 0),
    cleaned_area_m2: asNum(o.cleaned_area_m2, 0),
    coverage_pct: asNum(o.coverage_pct, 0),
    snow_cleared_m3: asNum(o.snow_cleared_m3, 0),
    collected_items: asNum(o.collected_items, 0),
    collected_kg: asNum(o.collected_kg, 0),
    service_cycles: asNum(o.service_cycles, 0),
    incidents_count: asNum(
      o.incidents_count,
      asNum(summary.incidents_count, asNum(summary.total_incidents, 0))
    ),
    summary,
  };
}

export function normalizeIncident(raw: unknown): IncidentRecord {
  const o = asObj(raw);
  return {
    id: asNum(o.id, 0),
    mission_id: o.mission_id !== null && o.mission_id !== undefined ? asNum(o.mission_id) : null,
    site_id: normSiteId(o.site_id),
    zone_id: typeof o.zone_id === 'string' ? o.zone_id : null,
    target_id: typeof o.target_id === 'string' ? o.target_id : null,
    kind: normIncidentKind(o.kind),
    action_taken: asStr(o.action_taken, 'alerted'),
    x: asNum(o.x, 0),
    y: asNum(o.y, 0),
    confidence: asNum(o.confidence, 0.9),
    before_score: o.before_score !== null && o.before_score !== undefined ? asNum(o.before_score) : null,
    after_score: o.after_score !== null && o.after_score !== undefined ? asNum(o.after_score) : null,
    before_image_url: typeof o.before_image_url === 'string' && o.before_image_url ? o.before_image_url : null,
    after_image_url: typeof o.after_image_url === 'string' && o.after_image_url ? o.after_image_url : null,
    annotated_image_url:
      typeof o.annotated_image_url === 'string' && o.annotated_image_url
        ? o.annotated_image_url
        : null,
    operator_status: normOperatorStatus(o.operator_status),
    operator_note: typeof o.operator_note === 'string' ? o.operator_note : null,
    created_at: asStr(o.created_at, new Date().toISOString()),
  };
}

export function normalizeEvent(raw: unknown): SystemEvent {
  const o = asObj(raw);
  const sev = asStr(o.severity, 'info').toLowerCase();
  const severity: SystemEvent['severity'] =
    sev === 'critical' || sev === 'error' || sev === 'warning' || sev === 'success'
      ? sev
      : 'info';
  return {
    id:
      typeof o.id === 'number' || typeof o.id === 'string'
        ? o.id
        : `${Date.now()}-${Math.random().toString(36).slice(2, 6)}`,
    mission_id: o.mission_id !== null && o.mission_id !== undefined ? asNum(o.mission_id) : null,
    zone_id: typeof o.zone_id === 'string' ? o.zone_id : null,
    category: asStr(o.category, 'system'),
    severity,
    code: asStr(o.code, 'EVENT'),
    message: asStr(o.message, 'Системное событие'),
    actor: typeof o.actor === 'string' ? o.actor : null,
    created_at: asStr(o.created_at, asStr(o.ts, new Date().toISOString())),
    payload: asObj(o.payload),
  };
}

export function normalizeDemoScenarios(raw: unknown): DemoScenario[] {
  const items = unwrapList(raw);
  if (items.length === 0) return FALLBACK_DEMO_SCENARIOS;

  const normalized: DemoScenario[] = items.map((item) => {
    const o = asObj(item);
    const id = asStr(o.id, asStr(o.scenario_id, 'winter_snow_clear'));
    const fb = FALLBACK_DEMO_SCENARIOS.find((s) => s.id === id);
    const rawSite = asStr(o.site_id, fb?.site_id ?? 'street_plaza');
    return {
      id,
      title: asStr(o.title, asStr(o.title_ru, asStr(o.name, fb?.title ?? id))),
      subtitle: asStr(o.subtitle, fb?.subtitle ?? ''),
      description: asStr(o.description, asStr(o.description_ru, fb?.description ?? '')),
      site_id: rawSite === 'campus_hall' ? 'campus_hall' : rawSite === 'any' ? 'any' : 'street_plaza',
      attachment_type:
        o.attachment_type === 'snow_plow_auger' || o.attachment_type === 'indoor_vacuum'
          ? o.attachment_type
          : fb?.attachment_type,
      expected_behavior: asStr(o.expected_behavior, fb?.expected_behavior ?? ''),
    };
  });

  // Sort strictly with winter snow & sensor fouling prioritized at top
  return normalized.sort((a, b) => {
    const ia = SCENARIO_PRIORITY_ORDER.indexOf(a.id);
    const ib = SCENARIO_PRIORITY_ORDER.indexOf(b.id);
    if (ia !== -1 && ib !== -1) return ia - ib;
    if (ia !== -1) return -1;
    if (ib !== -1) return 1;
    return a.title.localeCompare(b.title, 'ru');
  });
}

export function normalizeMissionReport(raw: unknown): MissionReportDetail {
  const o = asObj(raw);
  const metrics = asObj(o.metrics);
  const rawMission = o.mission
    ? o.mission
    : {
        ...o,
        id: o.id ?? o.mission_id,
        name: o.name ?? o.mission_name,
        total_cells: o.total_cells ?? metrics.total_cells,
        cleaned_cells: o.cleaned_cells ?? metrics.cleaned_cells,
        skipped_cells: o.skipped_cells ?? metrics.skipped_cells,
        cleaned_area_m2: o.cleaned_area_m2 ?? metrics.cleaned_area_m2,
        coverage_pct: o.coverage_pct ?? metrics.coverage_pct,
        snow_cleared_m3: o.snow_cleared_m3 ?? metrics.snow_cleared_m3,
        collected_items: o.collected_items ?? metrics.collected_items,
        collected_kg: o.collected_kg ?? metrics.collected_kg,
        service_cycles: o.service_cycles ?? metrics.service_cycles_count,
        incidents_count: o.incidents_count ?? metrics.incidents_count,
      };
  const mission = normalizeMission(rawMission);
  const incidents = Array.isArray(o.incidents) ? o.incidents.map(normalizeIncident) : [];
  const rawCycles = Array.isArray(o.service_cycles) ? o.service_cycles : [];
  const service_cycles: ServiceCycleRecord[] = rawCycles.map((c, idx) => {
    const sc = asObj(c);
    return {
      id: asNum(sc.id, idx + 1),
      mission_id: asNum(sc.mission_id, mission.id),
      trigger_reason: asStr(sc.trigger_reason, 'manual'),
      battery_before: asNum(sc.battery_before, 20),
      battery_after: asNum(sc.battery_after, 85),
      hopper_before: asNum(sc.hopper_before, 0),
      hopper_after: asNum(sc.hopper_after, 0),
      occlusion_before: asNum(sc.occlusion_before, 0),
      occlusion_after: asNum(sc.occlusion_after, 0),
      started_at: asStr(sc.started_at, mission.created_at),
      finished_at: typeof sc.finished_at === 'string' ? sc.finished_at : null,
    };
  });
  const rawZoneStats = Array.isArray(o.zone_stats) ? o.zone_stats : [];
  const zone_stats = rawZoneStats.map((zs) => {
    const z = asObj(zs);
    return {
      zone_id: asStr(z.zone_id, ''),
      name: asStr(z.name, asStr(z.zone_id, 'Зона')),
      total_cells: asNum(z.total_cells, 0),
      cleaned_cells: asNum(z.cleaned_cells, 0),
      coverage_pct: asNum(z.coverage_pct, 0),
    };
  });

  return { mission, incidents, service_cycles, zone_stats };
}
