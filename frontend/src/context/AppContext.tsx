import React, { createContext, useCallback, useContext, useEffect, useMemo, useRef, useState } from 'react';
import { api, createEventsSocket, createTelemetrySocket } from '../api/client';
import {
  CAMERA_ROLE_META,
  FALLBACK_DEMO_SCENARIOS,
  FALLBACK_MAPS,
  INITIAL_SERVICES_STATUS,
  LIGHTING_META,
} from '../constants/cleaner';
import type {
  AdapterMode,
  AttachmentType,
  CameraRole,
  CleaningMode,
  DemoScenario,
  IncidentRecord,
  LightboxState,
  LightingPreset,
  MapData,
  MissionRecord,
  NavEngine,
  NavView,
  ServiceName,
  ServicesStatusResponse,
  SiteId,
  SystemEvent,
  SystemStatus,
  TelemetryFrame,
  ToastMessage,
  ZoneConfig,
} from '../types/api';

const INITIAL_STATUS: SystemStatus = {
  ok: false,
  backend_ready: false,
  cv_ready: true,
  isaac_connected: false,
  isaac_starting: false,
  auto_isaac_watching: false,
  isaac_auto_switched: false,
  pedestrian_running: false,
  active_mode: 'mock',
  active_site_id: 'street_plaza',
  active_attachment_type: 'snow_plow_auger',
  lighting: 'day',
  active_user: {
    username: 'dispatcher',
    display_name: 'Диспетчер смены',
    role: 'operator',
  },
  outbox_pending: 0,
  active_mission_id: null,
  nav_engine: 'python_a_star',
  requested_nav_engine: 'python_a_star',
  nav2_wsl_connected: false,
  nav_fallback_active: false,
  auger_load_pct: 0,
  deep_snow_mode: 'normal',
  crowd_count: 0,
  chute_safety_override: false,
  pedestrians: [],
  deep_snow_hazards: [],
  active_camera: 'front',
  camera_live_rtx: false,
  watchdog_ok: true,
  watchdog_age_ms: 0,
  wheel_slip_pct: 0,
  blackbox_frames: 0,
  cv_backend_active: 'opencv_pixel_v1',
};

const INITIAL_TELEMETRY: TelemetryFrame = {
  ts: new Date().toISOString(),
  site_id: 'street_plaza',
  attachment_type: 'snow_plow_auger',
  lighting: 'day',
  mission_id: null,
  mission_state: 'idle',
  mission_state_ru: 'Дежурный режим',
  robot: {
    pose: { x: -17.2, y: -10.8, yaw_deg: 0 },
    vx: 0,
    wz: 0,
    cleaning_mode: 'idle',
    auger_active: false,
    plow_down: false,
    chute_angle_deg: 45,
    brushes_active: false,
    led_color: 'cyan',
    modules: {
      drive_base_moving: false,
      drive_base_ok: true,
      perception_analyzing: false,
      perception_ok: true,
      perception_snow_fouled: false,
      attachment_type: 'snow_plow_auger',
      attachment_coupled: true,
      attachment_interlock_ok: false,
      attachment_active: false,
    },
    docked: true,
    servicing: false,
    service_stage: null,
    estop_active: false,
    obstacle_detected: false,
    obstacle_distance_m: null,
    lidar_points: [],
    active_path: [],
    auger_load_pct: 0,
    deep_snow_mode: 'normal',
    crowd_count: 0,
    chute_safety_override: false,
    nav_engine: 'python_a_star',
    nav2_wsl_connected: false,
    pedestrians: [],
    deep_snow_hazards: [],
    active_camera: 'front',
    camera_live_rtx: false,
    watchdog_ok: true,
    watchdog_age_ms: 0,
    wheel_slip_pct: 0,
    blackbox_frames: 0,
  },
  resources: {
    battery_pct: 94.0,
    voltage_v: 50.2,
    remaining_min: 74,
    charging: false,
    snow_cleared_m3: 0,
    snow_pushed_kg: 0,
    blade_snow_load_pct: 0,
    sensor_occlusion_pct: 0,
    sensor_heater_active: false,
    hopper_fill_pct: 0,
    hopper_collected_kg: 0,
    uses_hopper: false,
  },
  coverage: {
    cleaned_area_m2: 0,
    total_area_m2: 520,
    coverage_pct: 0,
    cleaned_cells: 0,
    total_cells: 924,
    current_zone_id: null,
    cleared_targets: 0,
    recent_cleaned_xy: [],
  },
  cv: {
    last_cleanliness_score: 92,
    sensor_occlusion_pct: 0,
    processing_ms: 21.0,
    active_detections: 0,
    engine: 'opencv_pixel_v1',
    backend_active: 'opencv_pixel_v1',
  },
};

interface AppContextValue {
  activeView: NavView;
  setActiveView: (view: NavView) => void;
  demoDrawerOpen: boolean;
  setDemoDrawerOpen: (open: boolean) => void;
  lightbox: LightboxState | null;
  setLightbox: (lb: LightboxState | null) => void;
  toasts: ToastMessage[];
  pushToast: (t: Omit<ToastMessage, 'id'>) => void;
  dismissToast: (id: string) => void;

  // Live SCADA state
  systemStatus: SystemStatus;
  telemetry: TelemetryFrame;
  wsTelemetryConnected: boolean;
  wsEventsConnected: boolean;
  activeSiteId: SiteId;
  activeAttachment: AttachmentType;
  activeLighting: LightingPreset;
  activeCamera: CameraRole;
  servicesStatus: ServicesStatusResponse;
  servicesPanelOpen: boolean;
  setServicesPanelOpen: (open: boolean) => void;
  mapData: MapData;
  zones: ZoneConfig[];
  missions: MissionRecord[];
  incidents: IncidentRecord[];
  events: SystemEvent[];
  demoScenarios: DemoScenario[];

  // Actions
  refreshAll: (siteOverride?: SiteId) => Promise<void>;
  refreshStatus: () => Promise<void>;
  refreshServices: () => Promise<void>;
  refreshMap: (siteOverride?: SiteId) => Promise<void>;
  refreshZones: (siteOverride?: SiteId) => Promise<void>;
  refreshMissions: () => Promise<void>;
  refreshIncidents: () => Promise<void>;
  refreshEvents: () => Promise<void>;

  switchSite: (siteId: SiteId) => Promise<void>;
  switchAttachment: (attachment: AttachmentType) => Promise<void>;
  switchMode: (mode: AdapterMode) => Promise<void>;
  switchLighting: (lighting: LightingPreset) => Promise<void>;
  switchNavEngine: (navEngine: NavEngine) => Promise<void>;
  switchCamera: (camera: CameraRole) => Promise<void>;
  startLocalService: (service: ServiceName) => Promise<void>;
  stopLocalService: (service: ServiceName) => Promise<void>;
  triggerEstop: () => Promise<void>;
  clearEstop: () => Promise<void>;
  toggleSensorHeater: (enabled: boolean) => Promise<void>;
  startQuickMission: (opts?: { zoneIds?: string[]; cleaningMode?: CleaningMode }) => Promise<void>;
  openIncidentLightbox: (inc: IncidentRecord) => void;
}

const AppContext = createContext<AppContextValue | null>(null);

export const AppProvider: React.FC<{ children: React.ReactNode }> = ({ children }) => {
  const [activeView, setActiveView] = useState<NavView>('overview');
  const [demoDrawerOpen, setDemoDrawerOpen] = useState(false);
  const [lightbox, setLightbox] = useState<LightboxState | null>(null);
  const [toasts, setToasts] = useState<ToastMessage[]>([]);

  const [systemStatus, setSystemStatus] = useState<SystemStatus>(INITIAL_STATUS);
  const [telemetry, setTelemetry] = useState<TelemetryFrame>(INITIAL_TELEMETRY);
  const [servicesStatus, setServicesStatus] = useState<ServicesStatusResponse>(
    INITIAL_SERVICES_STATUS
  );
  const [servicesPanelOpen, setServicesPanelOpen] = useState(false);
  const [activeCamera, setActiveCameraState] = useState<CameraRole>('front');
  const [wsTelemetryConnected, setWsTelemetryConnected] = useState(false);
  const [wsEventsConnected, setWsEventsConnected] = useState(false);

  const [mapData, setMapData] = useState<MapData>(FALLBACK_MAPS.street_plaza);
  const [zones, setZones] = useState<ZoneConfig[]>(FALLBACK_MAPS.street_plaza.zones);
  const [missions, setMissions] = useState<MissionRecord[]>([]);
  const [incidents, setIncidents] = useState<IncidentRecord[]>([]);
  const [events, setEvents] = useState<SystemEvent[]>([]);
  const [demoScenarios, setDemoScenarios] = useState<DemoScenario[]>(FALLBACK_DEMO_SCENARIOS);

  const activeSiteRef = useRef<SiteId>('street_plaza');
  const lastTelemetrySiteRef = useRef<SiteId>('street_plaza');
  const lastMissionStateRef = useRef<string>('idle');
  const lastClearedTargetsRef = useRef<number>(0);
  const lastBackendCameraRef = useRef<CameraRole>('front');
  const cameraSwitchGuardUntilRef = useRef<number>(0);

  const activeSiteId: SiteId = systemStatus.active_site_id;
  const activeAttachment: AttachmentType = systemStatus.active_attachment_type;
  const activeLighting: LightingPreset = telemetry.lighting || systemStatus.lighting;
  activeSiteRef.current = activeSiteId;

  const dismissToast = useCallback((id: string) => {
    setToasts((prev) => prev.filter((t) => t.id !== id));
  }, []);

  const pushToast = useCallback((toast: Omit<ToastMessage, 'id'>) => {
    const id = `${Date.now()}-${Math.random().toString(36).slice(2, 7)}`;
    setToasts((prev) => [...prev.slice(-4), { ...toast, id }]);
    window.setTimeout(() => {
      setToasts((prev) => prev.filter((t) => t.id !== id));
    }, 4500);
  }, []);

  const refreshMap = useCallback(async (siteOverride?: SiteId) => {
    const targetSite = siteOverride ?? activeSiteRef.current;
    try {
      const m = await api.getMap(targetSite);
      setMapData(m);
      if (m.zones.length > 0) {
        setZones(m.zones);
      }
    } catch {
      setMapData((prev) =>
        prev.site.site_id === targetSite ? prev : FALLBACK_MAPS[targetSite]
      );
    }
  }, []);

  const refreshZones = useCallback(async (siteOverride?: SiteId) => {
    const targetSite = siteOverride ?? activeSiteRef.current;
    try {
      const list = await api.getZones(targetSite);
      if (list.length > 0) {
        setZones(list);
      }
    } catch {
      setZones((prev) =>
        prev.length > 0 && prev[0].site_id === targetSite
          ? prev
          : FALLBACK_MAPS[targetSite].zones
      );
    }
  }, []);

  const refreshStatus = useCallback(async () => {
    try {
      const st = await api.getSystemStatus();
      const prevSite = activeSiteRef.current;
      activeSiteRef.current = st.active_site_id;
      setSystemStatus(st);
      if (
        st.active_camera !== lastBackendCameraRef.current &&
        Date.now() >= cameraSwitchGuardUntilRef.current
      ) {
        lastBackendCameraRef.current = st.active_camera;
        setActiveCameraState(st.active_camera);
      }
      if (prevSite !== st.active_site_id) {
        void refreshMap(st.active_site_id);
        void refreshZones(st.active_site_id);
      }
    } catch {
      setSystemStatus((prev) => ({ ...prev, ok: false, backend_ready: false }));
    }
  }, [refreshMap, refreshZones]);

  const refreshServices = useCallback(async () => {
    try {
      const svcs = await api.getServicesStatus();
      setServicesStatus(svcs);
    } catch {
      // keep existing services state offline
    }
  }, []);

  const refreshMissions = useCallback(async () => {
    try {
      const list = await api.getMissions();
      setMissions(list);
    } catch {
      // keep existing missions offline
    }
  }, []);

  const refreshIncidents = useCallback(async () => {
    try {
      const list = await api.getIncidents();
      setIncidents(list);
    } catch {
      // keep existing incidents offline
    }
  }, []);

  const refreshEvents = useCallback(async () => {
    try {
      const list = await api.getEvents({ limit: 120 });
      setEvents(list);
    } catch {
      // keep existing events offline
    }
  }, []);

  const refreshAll = useCallback(
    async (siteOverride?: SiteId) => {
      let targetSite = siteOverride ?? activeSiteRef.current;
      try {
        const st = await api.getSystemStatus();
        setSystemStatus(st);
        targetSite = siteOverride ?? st.active_site_id;
        activeSiteRef.current = targetSite;
      } catch {
        // offline fallback
      }
      await Promise.allSettled([
        refreshMap(targetSite),
        refreshZones(targetSite),
        refreshMissions(),
        refreshIncidents(),
        refreshEvents(),
        refreshServices(),
        api
          .getDemoScenarios()
          .then((list) => {
            if (list.length > 0) setDemoScenarios(list);
          })
          .catch(() => {}),
      ]);
    },
    [refreshEvents, refreshIncidents, refreshMap, refreshMissions, refreshServices, refreshZones]
  );

  // Initial load & periodic sync
  useEffect(() => {
    void refreshAll();
    const statusTimer = window.setInterval(() => {
      void refreshStatus();
    }, 2500);
    const dataTimer = window.setInterval(() => {
      void refreshMap();
      void refreshMissions();
      void refreshIncidents();
    }, 4500);
    return () => {
      window.clearInterval(statusTimer);
      window.clearInterval(dataTimer);
    };
  }, [refreshAll, refreshIncidents, refreshMap, refreshMissions, refreshStatus]);

  // Poll local services status faster while the Services panel is open (and gently in background)
  useEffect(() => {
    if (servicesPanelOpen) {
      void refreshServices();
    }
    const intervalMs = servicesPanelOpen ? 2000 : 6000;
    const t = window.setInterval(() => {
      void refreshServices();
    }, intervalMs);
    return () => window.clearInterval(t);
  }, [refreshServices, servicesPanelOpen]);

  // WebSockets (10 Hz telemetry + live events)
  useEffect(() => {
    const telemetrySocket = createTelemetrySocket(
      (frame) => {
        setTelemetry(frame);
        if (
          frame.robot.active_camera !== lastBackendCameraRef.current &&
          Date.now() >= cameraSwitchGuardUntilRef.current
        ) {
          lastBackendCameraRef.current = frame.robot.active_camera;
          setActiveCameraState(frame.robot.active_camera);
        }
        if (frame.site_id !== lastTelemetrySiteRef.current) {
          lastTelemetrySiteRef.current = frame.site_id;
          activeSiteRef.current = frame.site_id;
          setSystemStatus((prev) => ({
            ...prev,
            active_site_id: frame.site_id,
            active_attachment_type: frame.attachment_type,
            lighting: frame.lighting,
          }));
          void refreshMap(frame.site_id);
          void refreshZones(frame.site_id);
        }
        if (
          frame.mission_state !== lastMissionStateRef.current ||
          frame.coverage.cleared_targets !== lastClearedTargetsRef.current
        ) {
          lastMissionStateRef.current = frame.mission_state;
          lastClearedTargetsRef.current = frame.coverage.cleared_targets;
          void refreshMap(frame.site_id);
          void refreshMissions();
          void refreshIncidents();
        }
      },
      setWsTelemetryConnected
    );

    const eventsSocket = createEventsSocket(
      (ev) => {
        setEvents((prev) => {
          if (prev.some((e) => e.id === ev.id)) return prev;
          return [ev, ...prev].slice(0, 200);
        });
      },
      setWsEventsConnected
    );

    telemetrySocket.start();
    eventsSocket.start();

    return () => {
      telemetrySocket.stop();
      eventsSocket.stop();
    };
  }, [refreshIncidents, refreshMap, refreshMissions, refreshZones]);

  useEffect(() => {
    if (wsEventsConnected) return;
    const t = window.setInterval(() => {
      void refreshEvents();
    }, 4000);
    return () => window.clearInterval(t);
  }, [refreshEvents, wsEventsConnected]);

  const switchSite = useCallback(
    async (siteId: SiteId) => {
      const autoAttachment: AttachmentType =
        siteId === 'street_plaza' ? 'snow_plow_auger' : 'indoor_vacuum';
      try {
        await api.setSystemSite(siteId);
        activeSiteRef.current = siteId;
        setSystemStatus((prev) => ({
          ...prev,
          active_site_id: siteId,
          active_attachment_type: autoAttachment,
        }));
        setMapData(FALLBACK_MAPS[siteId]);
        setZones(FALLBACK_MAPS[siteId].zones);
        const dock = FALLBACK_MAPS[siteId].dock_station;
        setTelemetry((prev) => ({
          ...prev,
          site_id: siteId,
          attachment_type: autoAttachment,
          robot: {
            ...prev.robot,
            pose: { x: dock.x, y: dock.y, yaw_deg: dock.yaw_deg },
            modules: { ...prev.robot.modules, attachment_type: autoAttachment },
          },
          resources: {
            ...prev.resources,
            uses_hopper: autoAttachment === 'indoor_vacuum',
          },
        }));
        await Promise.allSettled([
          refreshStatus(),
          refreshMap(siteId),
          refreshZones(siteId),
          refreshIncidents(),
          refreshMissions(),
        ]);
        pushToast({
          type: 'success',
          title:
            siteId === 'street_plaza'
              ? 'Активна локация: Улица · Зима (Снег)'
              : 'Активна локация: Кампус · Пылесос',
          detail:
            siteId === 'street_plaza'
              ? 'Установлен сменный фиолетовый модуль: Отвал + Шнекоротор (0.92 м).'
              : 'Установлен сменный фиолетовый модуль: Пылесос + Бункер 35 л (0.76 м).',
        });
      } catch (err) {
        pushToast({
          type: 'error',
          title: 'Не удалось переключить локацию',
          detail: err instanceof Error ? err.message : 'Нет связи с сервером',
        });
      }
    },
    [pushToast, refreshIncidents, refreshMap, refreshMissions, refreshStatus, refreshZones]
  );

  const switchAttachment = useCallback(
    async (attachment: AttachmentType) => {
      try {
        await api.setSystemAttachment(attachment);
        setSystemStatus((prev) => ({ ...prev, active_attachment_type: attachment }));
        await refreshStatus();
        pushToast({
          type: 'success',
          title:
            attachment === 'snow_plow_auger'
              ? 'Установлен модуль: Снегоотвал + Шнекоротор'
              : 'Установлен модуль: Пылесос кампуса (35 л)',
          detail: 'Передняя сцепка зафиксирована, interlock обновлён.',
        });
      } catch (err) {
        pushToast({
          type: 'error',
          title: 'Ошибка смены навесного модуля',
          detail: err instanceof Error ? err.message : 'Проверьте соединение с сервером',
        });
      }
    },
    [pushToast, refreshStatus]
  );

  const switchMode = useCallback(
    async (mode: AdapterMode) => {
      try {
        await api.setSystemMode(mode);
        await refreshStatus();
        pushToast({
          type: 'success',
          title: `Режим подключения: ${mode === 'isaac' ? 'Isaac Sim 3D' : mode === 'real_cleanbot' ? 'Real ROS 2' : 'Mock-стенд'}`,
        });
      } catch (err) {
        pushToast({
          type: 'error',
          title: 'Ошибка переключения режима HAL',
          detail: err instanceof Error ? err.message : 'Нет ответа от сервера',
        });
      }
    },
    [pushToast, refreshStatus]
  );

  const switchLighting = useCallback(
    async (lighting: LightingPreset) => {
      try {
        await api.setLighting(lighting);
        setSystemStatus((prev) => ({ ...prev, lighting }));
        setTelemetry((prev) => ({ ...prev, lighting }));
        pushToast({
          type: 'info',
          title: `Освещение сцены: ${LIGHTING_META[lighting].ru}`,
        });
      } catch (err) {
        pushToast({
          type: 'error',
          title: 'Не удалось сменить освещение',
          detail: err instanceof Error ? err.message : 'Ошибка сервера',
        });
      }
    },
    [pushToast]
  );

  const switchNavEngine = useCallback(
    async (navEngine: NavEngine) => {
      try {
        const res = await api.setNavEngine(navEngine);
        setSystemStatus((prev) => ({
          ...prev,
          nav_engine: res.nav_engine,
          requested_nav_engine: res.requested_nav_engine,
          nav2_wsl_connected: res.nav2_wsl_connected,
          nav_fallback_active: res.fallback_active,
        }));
        setTelemetry((prev) => ({
          ...prev,
          robot: {
            ...prev.robot,
            nav_engine: res.nav_engine,
            nav2_wsl_connected: res.nav2_wsl_connected,
          },
        }));
        pushToast({
          type: res.fallback_active ? 'warning' : 'success',
          title:
            res.nav_engine === 'ros2_nav2'
              ? res.nav2_wsl_connected
                ? 'Навигация: ROS 2 Nav2 (WSL2 подключён)'
                : 'Навигация: ROS 2 Nav2 (резерв Python A*)'
              : 'Навигация: Python A*',
          detail: res.message,
        });
        void refreshStatus();
      } catch (err) {
        pushToast({
          type: 'error',
          title: 'Не удалось переключить навигационный движок',
          detail: err instanceof Error ? err.message : 'Нет ответа от сервера',
        });
      }
    },
    [pushToast, refreshStatus]
  );

  const switchCamera = useCallback(
    async (camera: CameraRole) => {
      cameraSwitchGuardUntilRef.current = Date.now() + 1800;
      lastBackendCameraRef.current = camera;
      setActiveCameraState(camera);
      setTelemetry((prev) => ({
        ...prev,
        robot: { ...prev.robot, active_camera: camera },
      }));
      setSystemStatus((prev) => ({ ...prev, active_camera: camera }));
      try {
        const res = await api.setActiveCamera(camera);
        if (res.active_camera) {
          lastBackendCameraRef.current = res.active_camera;
          setActiveCameraState(res.active_camera);
        }
      } catch (err) {
        pushToast({
          type: 'warning',
          title: `Локальный вид: ${CAMERA_ROLE_META[camera].ru}`,
          detail: err instanceof Error ? err.message : 'Сервер камер недоступен',
        });
      }
    },
    [pushToast]
  );

  const startLocalService = useCallback(
    async (service: ServiceName) => {
      try {
        const res = await api.startService(service);
        await Promise.allSettled([refreshServices(), refreshStatus()]);
        const label = servicesStatus.services[service]?.label ?? service;
        if (res.ok === false) {
          pushToast({
            type: 'warning',
            title: `Служба «${label}» не запущена`,
            detail: res.error || res.message || 'Запуск отклонён оркестратором',
          });
        } else {
          pushToast({
            type: 'success',
            title: `Запуск службы: ${label}`,
            detail:
              res.message ||
              (service === 'isaac_sim'
                ? 'Ожидание :8227 — переключение в Isaac 3D выполнится автоматически.'
                : service === 'wsl_nav2'
                  ? 'Ожидание UDP-моста Nav2 — автоподхват активен.'
                  : 'Окно RViz2 (Domain 47) запускается в WSL2.'),
          });
        }
      } catch (err) {
        pushToast({
          type: 'error',
          title: 'Ошибка запуска службы',
          detail: err instanceof Error ? err.message : 'Нет ответа от сервера',
        });
      }
    },
    [pushToast, refreshServices, refreshStatus, servicesStatus.services]
  );

  const stopLocalService = useCallback(
    async (service: ServiceName) => {
      try {
        const res = await api.stopService(service);
        await Promise.allSettled([refreshServices(), refreshStatus()]);
        const label = servicesStatus.services[service]?.label ?? service;
        pushToast({
          type: res.ok === false ? 'warning' : 'info',
          title: `Остановка службы: ${label}`,
          detail: res.message || res.error || 'Команда остановки передана оркестратору.',
        });
      } catch (err) {
        pushToast({
          type: 'error',
          title: 'Ошибка остановки службы',
          detail: err instanceof Error ? err.message : 'Нет ответа от сервера',
        });
      }
    },
    [pushToast, refreshServices, refreshStatus, servicesStatus.services]
  );

  const triggerEstop = useCallback(async () => {
    try {
      if (telemetry.mission_id) {
        await api.safeStopMission(telemetry.mission_id);
      } else {
        await api.robotSafeStop();
      }
      pushToast({
        type: 'error',
        title: 'АКТИВИРОВАН E-STOP — БЕЗОПАСНАЯ ОСТАНОВКА',
        detail: 'База DriveBase остановлена, навесной модуль заблокирован по interlock.',
      });
      void refreshStatus();
      void refreshMissions();
    } catch (err) {
      pushToast({
        type: 'error',
        title: 'Ошибка команды E-STOP',
        detail: err instanceof Error ? err.message : 'Сервер недоступен',
      });
    }
  }, [pushToast, refreshMissions, refreshStatus, telemetry.mission_id]);

  const clearEstop = useCallback(async () => {
    try {
      await api.robotClearEstop();
      pushToast({
        type: 'success',
        title: 'Защёлка E-STOP сброшена',
        detail: 'Можно продолжить миссию или перейти к ручному Teleop.',
      });
      void refreshStatus();
      void refreshMissions();
    } catch (err) {
      pushToast({
        type: 'error',
        title: 'Не удалось сбросить E-STOP',
        detail: err instanceof Error ? err.message : 'Ошибка запроса',
      });
    }
  }, [pushToast, refreshMissions, refreshStatus]);

  const toggleSensorHeater = useCallback(
    async (enabled: boolean) => {
      try {
        await api.setSensorHeater(enabled);
        pushToast({
          type: enabled ? 'success' : 'info',
          title: enabled
            ? 'Обогрев оптики (De-icing) включён'
            : 'Обогрев оптики отключён',
          detail: enabled
            ? 'Очистка линз и датчиков от мокрого снега (~18%/с).'
            : 'Штатный режим энергопотребления PerceptionDeck.',
        });
      } catch (err) {
        pushToast({
          type: 'error',
          title: 'Ошибка управления обогревом датчиков',
          detail: err instanceof Error ? err.message : 'Нет ответа от сервера',
        });
      }
    },
    [pushToast]
  );

  const startQuickMission = useCallback(
    async (opts?: { zoneIds?: string[]; cleaningMode?: CleaningMode }) => {
      const siteId = activeSiteRef.current;
      const attachment = systemStatus.active_attachment_type;
      const defaultMode: CleaningMode =
        opts?.cleaningMode ??
        (attachment === 'snow_plow_auger' ? 'snow_blower' : 'vacuum_eco');
      const timeLabel = new Date().toLocaleTimeString('ru-RU', {
        hour: '2-digit',
        minute: '2-digit',
      });
      const enabledZoneIds =
        opts?.zoneIds ?? zones.filter((z) => z.enabled).map((z) => z.id);
      try {
        const created = await api.createMission({
          name:
            siteId === 'street_plaza'
              ? `Снегоуборка площади (${timeLabel})`
              : `Пылесос-уборка кампуса (${timeLabel})`,
          site_id: siteId,
          attachment_type: attachment,
          cleaning_mode: defaultMode,
          zone_ids: enabledZoneIds.length > 0 ? enabledZoneIds : undefined,
          auto_start: true,
        });
        pushToast({
          type: 'success',
          title: `Миссия #${created.id} запущена`,
          detail: `${created.name} • Зон: ${enabledZoneIds.length || 4}`,
        });
        void refreshMissions();
        void refreshStatus();
      } catch (err) {
        pushToast({
          type: 'error',
          title: 'Не удалось запустить миссию',
          detail: err instanceof Error ? err.message : 'Проверьте соединение с сервером',
        });
      }
    },
    [pushToast, refreshMissions, refreshStatus, systemStatus.active_attachment_type, zones]
  );

  const openIncidentLightbox = useCallback((inc: IncidentRecord) => {
    const hasCompare = Boolean(inc.before_image_url && inc.after_image_url);
    const meta: Array<{ label: string; value: string }> = [
      { label: 'Зона', value: inc.zone_id ?? '—' },
      { label: 'Координаты', value: `X ${inc.x.toFixed(2)} • Y ${inc.y.toFixed(2)} м` },
      { label: 'Уверенность CV', value: `${Math.round(inc.confidence * 100)}%` },
    ];
    if (inc.before_score !== null && inc.after_score !== null) {
      meta.push({
        label: 'Чистота До → После',
        value: `${Math.round(inc.before_score)}% → ${Math.round(inc.after_score)}%`,
      });
    }
    setLightbox({
      title: `Инцидент #${inc.id} · ${inc.target_id || inc.kind}`,
      subtitle: `Локация: ${inc.site_id === 'street_plaza' ? 'Улица · Зима' : 'Кампус · Внутри'}`,
      beforeUrl: inc.before_image_url,
      afterUrl: inc.after_image_url,
      annotatedUrl: inc.annotated_image_url,
      initialTab: hasCompare ? 'compare' : inc.annotated_image_url ? 'annotated' : 'before',
      metadata: meta,
    });
  }, []);

  const value = useMemo<AppContextValue>(
    () => ({
      activeView,
      setActiveView,
      demoDrawerOpen,
      setDemoDrawerOpen,
      lightbox,
      setLightbox,
      toasts,
      pushToast,
      dismissToast,
      systemStatus,
      telemetry,
      wsTelemetryConnected,
      wsEventsConnected,
      activeSiteId,
      activeAttachment,
      activeLighting,
      activeCamera,
      servicesStatus,
      servicesPanelOpen,
      setServicesPanelOpen,
      mapData,
      zones,
      missions,
      incidents,
      events,
      demoScenarios,
      refreshAll,
      refreshStatus,
      refreshServices,
      refreshMap,
      refreshZones,
      refreshMissions,
      refreshIncidents,
      refreshEvents,
      switchSite,
      switchAttachment,
      switchMode,
      switchLighting,
      switchNavEngine,
      switchCamera,
      startLocalService,
      stopLocalService,
      triggerEstop,
      clearEstop,
      toggleSensorHeater,
      startQuickMission,
      openIncidentLightbox,
    }),
    [
      activeAttachment,
      activeCamera,
      activeLighting,
      activeSiteId,
      activeView,
      clearEstop,
      demoDrawerOpen,
      demoScenarios,
      dismissToast,
      events,
      incidents,
      lightbox,
      mapData,
      missions,
      openIncidentLightbox,
      pushToast,
      refreshAll,
      refreshEvents,
      refreshIncidents,
      refreshMap,
      refreshMissions,
      refreshServices,
      refreshStatus,
      refreshZones,
      servicesPanelOpen,
      servicesStatus,
      startLocalService,
      startQuickMission,
      stopLocalService,
      switchAttachment,
      switchCamera,
      switchLighting,
      switchMode,
      switchNavEngine,
      switchSite,
      systemStatus,
      telemetry,
      toasts,
      toggleSensorHeater,
      triggerEstop,
      wsEventsConnected,
      wsTelemetryConnected,
      zones,
    ]
  );

  return <AppContext.Provider value={value}>{children}</AppContext.Provider>;
};

export function useApp(): AppContextValue {
  const ctx = useContext(AppContext);
  if (!ctx) throw new Error('useApp must be used inside AppProvider');
  return ctx;
}
