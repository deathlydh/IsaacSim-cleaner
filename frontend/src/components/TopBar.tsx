import React, { useState } from 'react';
import {
  AlertTriangle,
  BatteryCharging,
  BatteryFull,
  BatteryLow,
  BatteryMedium,
  Box,
  Building2,
  ChevronDown,
  ChevronRight,
  Cpu,
  ExternalLink,
  Gauge,
  Loader2,
  Moon,
  Navigation,
  OctagonAlert,
  Play,
  Radio,
  RefreshCw,
  RotateCcw,
  Server,
  ShieldAlert,
  Snowflake,
  Sparkles,
  Square,
  Sun,
  Sunrise,
  Terminal,
  Users,
} from 'lucide-react';
import { api } from '../api/client';
import {
  ADAPTER_MODE_META,
  DEEP_SNOW_MODE_META,
  LIGHTING_META,
  SERVICE_ORDER,
} from '../constants/cleaner';
import { useApp } from '../context/AppContext';
import type {
  AdapterMode,
  LightingPreset,
  LocalServiceStatus,
  NavEngine,
  ServiceName,
  SiteId,
} from '../types/api';

export const TopBar: React.FC = () => {
  const {
    systemStatus,
    telemetry,
    wsTelemetryConnected,
    activeSiteId,
    activeAttachment,
    activeLighting,
    servicesStatus,
    servicesPanelOpen,
    setServicesPanelOpen,
    setDemoDrawerOpen,
    switchSite,
    switchMode,
    switchLighting,
    switchNavEngine,
    startLocalService,
    stopLocalService,
    triggerEstop,
    clearEstop,
    refreshStatus,
    refreshServices,
    pushToast,
  } = useApp();

  const [switchingSite, setSwitchingSite] = useState<SiteId | null>(null);
  const [switchingMode, setSwitchingMode] = useState(false);
  const [switchingNav, setSwitchingNav] = useState<NavEngine | null>(null);
  const [probingIsaac, setProbingIsaac] = useState(false);
  const [modeMenuOpen, setModeMenuOpen] = useState(false);
  const [busyService, setBusyService] = useState<ServiceName | null>(null);
  const [refreshingServices, setRefreshingServices] = useState(false);
  const [logsExpanded, setLogsExpanded] = useState(true);

  const batteryPct = Math.round(telemetry.resources.battery_pct);
  const isCharging = telemetry.resources.charging;
  const estopActive = telemetry.robot.estop_active;

  const navEngine: NavEngine = wsTelemetryConnected
    ? telemetry.robot.nav_engine
    : systemStatus.nav_engine || 'python_a_star';
  const nav2WslConnected = wsTelemetryConnected
    ? Boolean(telemetry.robot.nav2_wsl_connected)
    : Boolean(systemStatus.nav2_wsl_connected);
  const navFallbackActive = navEngine === 'ros2_nav2' && !nav2WslConnected;

  const augerLoadPct = Math.round(
    Math.max(
      0,
      Math.min(
        100,
        wsTelemetryConnected ? telemetry.robot.auger_load_pct : systemStatus.auger_load_pct ?? 0
      )
    )
  );
  const augerOverload = augerLoadPct > 85;
  const deepSnowMode = wsTelemetryConnected
    ? telemetry.robot.deep_snow_mode
    : systemStatus.deep_snow_mode || 'normal';
  const crowdCount = wsTelemetryConnected
    ? telemetry.robot.crowd_count
    : systemStatus.crowd_count ?? 0;
  const chuteSafetyOverride = wsTelemetryConnected
    ? Boolean(telemetry.robot.chute_safety_override)
    : Boolean(systemStatus.chute_safety_override);
  const isSnowModule = activeAttachment === 'snow_plow_auger';

  const serviceItems: LocalServiceStatus[] = SERVICE_ORDER.map(
    (name) => servicesStatus.services[name]
  );
  const runningServicesCount = serviceItems.filter(
    (s) => s.running || s.state === 'running'
  ).length;
  const startingServicesCount = serviceItems.filter((s) => s.state === 'starting').length;
  const errorServicesCount = serviceItems.filter((s) => s.state === 'error').length;
  const recentServiceLogs = servicesStatus.logs.slice(-6);

  const handleServiceAction = async (service: ServiceName, action: 'start' | 'stop') => {
    if (busyService !== null) return;
    setBusyService(service);
    try {
      if (action === 'start') {
        await startLocalService(service);
      } else {
        await stopLocalService(service);
      }
    } finally {
      setBusyService(null);
    }
  };

  const handleRefreshServices = async () => {
    setRefreshingServices(true);
    try {
      await Promise.allSettled([refreshServices(), refreshStatus()]);
    } finally {
      setRefreshingServices(false);
    }
  };

  const handleOpenService = async (service: ServiceName) => {
    setBusyService(service);
    try {
      if (service === 'isaac_sim') {
        await api.probeIsaac();
        await switchMode('isaac');
        await refreshServices();
        setServicesPanelOpen(false);
      } else if (service === 'wsl_nav2') {
        await switchNavEngine('ros2_nav2');
        await refreshServices();
        setServicesPanelOpen(false);
      }
    } finally {
      setBusyService(null);
    }
  };

  const BatteryIcon = isCharging
    ? BatteryCharging
    : batteryPct <= 22
      ? BatteryLow
      : batteryPct <= 60
        ? BatteryMedium
        : BatteryFull;

  const batteryTone = isCharging
    ? 'text-emerald-300 border-emerald-500/35 bg-emerald-500/15'
    : batteryPct <= 20
      ? 'text-red-300 border-red-500/45 bg-red-500/15 animate-pulse'
      : batteryPct <= 35
        ? 'text-amber-300 border-amber-500/40 bg-amber-500/15'
        : 'text-slate-200 border-slate-700/80 bg-slate-800/70';

  const handleSiteClick = async (site: SiteId) => {
    if (site === activeSiteId || switchingSite !== null) return;
    setSwitchingSite(site);
    try {
      await switchSite(site);
    } finally {
      setSwitchingSite(null);
    }
  };

  const handleModeSelect = async (mode: AdapterMode) => {
    setModeMenuOpen(false);
    if (mode === systemStatus.active_mode) return;
    setSwitchingMode(true);
    try {
      await switchMode(mode);
    } finally {
      setSwitchingMode(false);
    }
  };

  const handleNavEngineClick = async (engine: NavEngine) => {
    if (switchingNav !== null) return;
    if (engine === navEngine && engine === 'python_a_star') return;
    setSwitchingNav(engine);
    try {
      await switchNavEngine(engine);
    } finally {
      setSwitchingNav(null);
    }
  };

  const handleProbeIsaac = async () => {
    setProbingIsaac(true);
    try {
      const res = await api.probeIsaac();
      await refreshStatus();
      pushToast({
        type: res.connected ? 'success' : 'warning',
        title: res.connected ? 'Isaac Sim 6.1 (3D) онлайн' : 'Isaac Sim 6.1 недоступен',
        detail:
          res.message ||
          (res.connected
            ? 'Мост :8227 отвечает, 3D-сцена готова к управлению.'
            : 'Порт :8227 не отвечает — система работает в Mock-режиме.'),
      });
    } catch (err) {
      pushToast({
        type: 'error',
        title: 'Ошибка проверки Isaac Sim',
        detail: err instanceof Error ? err.message : 'Нет связи с сервером',
      });
    } finally {
      setProbingIsaac(false);
    }
  };

  return (
    <header className="h-14 shrink-0 bg-[#0A101E]/95 backdrop-blur-md border-b border-slate-800/90 px-2.5 flex items-center justify-between gap-1.5 z-30 min-w-0">
      {/* Left: CleanBot S1 Brand + 3-module badge */}
      <div className="flex items-center gap-2 shrink-0">
        <div
          className="relative w-8 h-8 rounded-lg bg-[#10182A] border border-slate-700/90 flex flex-col items-center justify-center p-1 shadow-scada"
          title="3-модульная архитектура: Чёрный DriveBase · Красный PerceptionDeck · Фиолетовый Attachment"
        >
          <div className="flex items-center gap-0.5 w-full justify-center">
            <span className="w-3.5 h-2 rounded-[2px] bg-red-500 border border-red-300/40" />
            <span className="w-1.5 h-3.5 rounded-[2px] bg-violet-500 border border-violet-300/50" />
          </div>
          <span className="w-5 h-1.5 rounded-[2px] bg-slate-500 -mt-1 mr-1.5" />
          <span
            className={`absolute -top-0.5 -right-0.5 w-2 h-2 rounded-full ring-2 ring-[#0A101E] ${
              systemStatus.backend_ready ? 'bg-emerald-400' : 'bg-amber-400'
            }`}
          />
        </div>
        <div className="leading-tight">
          <div className="flex items-center gap-1">
            <span className="font-bold text-[13px] tracking-tight text-white">CleanBot S1</span>
            <span className="text-[9px] font-bold uppercase px-1 py-0.5 rounded bg-violet-500/20 border border-violet-400/40 text-violet-200">
              SCADA
            </span>
          </div>
          <div className="text-[10px] text-slate-400 font-mono flex items-center gap-1">
            <span className={wsTelemetryConnected ? 'text-emerald-400' : 'text-amber-400'}>
              {wsTelemetryConnected ? 'WS 10Гц' : 'Офлайн'}
            </span>
            <span className="text-slate-600">|</span>
            <span className={systemStatus.cv_ready ? 'text-cyan-300' : 'text-slate-500'}>
              CV {Math.round(telemetry.cv.processing_ms)}мс
            </span>
          </div>
        </div>
      </div>

      {/* Center-Left: 1-Click Site Switcher + Stage 5 Nav Engine Switcher */}
      <div className="flex items-center gap-1.5 shrink-0 min-w-0">
        <div
          className="inline-flex items-center p-0.5 rounded-xl bg-slate-900/90 border border-slate-700/80 shadow-inner shrink-0"
          role="group"
          aria-label="Переключение локации и сменного модуля"
        >
          <button
            type="button"
            onClick={() => handleSiteClick('street_plaza')}
            disabled={switchingSite !== null}
            title="Улица · Зима (Снегоотвал + Шнекоротор)"
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] font-semibold transition-all whitespace-nowrap ${
              activeSiteId === 'street_plaza'
                ? 'bg-gradient-to-r from-sky-600/90 to-violet-600/85 text-white shadow-glowCyan border border-sky-300/40'
                : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/70 border border-transparent'
            }`}
          >
            {switchingSite === 'street_plaza' ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Snowflake className="w-3 h-3 text-sky-200" />
            )}
            <span>
              Улица · Зима<span className="hidden 2xl:inline"> (Снег)</span>
            </span>
          </button>

          <button
            type="button"
            onClick={() => handleSiteClick('campus_hall')}
            disabled={switchingSite !== null}
            title="Кампус · Внутри (Модуль пылесоса 35 л)"
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] font-semibold transition-all whitespace-nowrap ${
              activeSiteId === 'campus_hall'
                ? 'bg-gradient-to-r from-violet-600/90 to-fuchsia-600/80 text-white shadow-glowViolet border border-violet-300/40'
                : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/70 border border-transparent'
            }`}
          >
            {switchingSite === 'campus_hall' ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Building2 className="w-3 h-3 text-violet-200" />
            )}
            <span>Кампус · Пылесос</span>
          </button>
        </div>

        {/* Navigation Engine Switcher: Python A* / ROS 2 Nav2 (WSL2) + WSL2 Status Pill */}
        <div
          className="inline-flex items-center gap-0.5 p-0.5 rounded-xl bg-slate-900/90 border border-slate-700/80 shrink-0"
          role="group"
          aria-label="Переключатель навигационного движка"
        >
          <button
            type="button"
            disabled={switchingNav !== null}
            onClick={() => void handleNavEngineClick('python_a_star')}
            title="Встроенный планировщик Python A*"
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] font-semibold transition-all whitespace-nowrap ${
              navEngine === 'python_a_star'
                ? 'bg-cyan-600/30 text-cyan-100 border border-cyan-400/45'
                : 'text-slate-400 hover:text-slate-200 border border-transparent'
            }`}
          >
            {switchingNav === 'python_a_star' ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Navigation className="w-3 h-3" />
            )}
            <span>Python A*</span>
          </button>

          <button
            type="button"
            disabled={switchingNav !== null}
            onClick={() => void handleNavEngineClick('ros2_nav2')}
            title="ROS 2 Nav2 (WSL2) с автоматическим резервом на Python A*"
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg text-[11px] font-semibold transition-all whitespace-nowrap ${
              navEngine === 'ros2_nav2'
                ? nav2WslConnected
                  ? 'bg-emerald-600/30 text-emerald-100 border border-emerald-400/50'
                  : 'bg-amber-600/25 text-amber-100 border border-amber-400/50'
                : 'text-slate-400 hover:text-slate-200 border border-transparent'
            }`}
          >
            {switchingNav === 'ros2_nav2' && <Loader2 className="w-3 h-3 animate-spin" />}
            <span>
              ROS 2 Nav2<span className="hidden 2xl:inline"> (WSL2)</span>
            </span>
          </button>

          {/* WSL2 Connection Status Pill: green connected / amber fallback / slate standby */}
          <span
            title={
              nav2WslConnected
                ? 'WSL2 ROS 2 Nav2 мост подключён'
                : navFallbackActive
                  ? 'WSL2 Nav2 офлайн — активен автоматический резерв Python A*'
                  : 'WSL2 Nav2 в режиме ожидания (Standby)'
            }
            className={`inline-flex items-center gap-1 px-1.5 py-1 rounded-lg border text-[10px] font-bold whitespace-nowrap ${
              nav2WslConnected
                ? 'bg-emerald-500/20 border-emerald-400/50 text-emerald-200'
                : navFallbackActive
                  ? 'bg-amber-500/20 border-amber-400/50 text-amber-200'
                  : 'bg-slate-800/90 border-slate-700 text-slate-400'
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                nav2WslConnected
                  ? 'bg-emerald-400 animate-pulse'
                  : navFallbackActive
                    ? 'bg-amber-400 animate-pulse'
                    : 'bg-slate-500'
              }`}
            />
            <span>{nav2WslConnected ? 'WSL2' : navFallbackActive ? 'Резерв A*' : 'Standby'}</span>
          </span>
        </div>
      </div>

      {/* Center-Right: Stage 5 Auger/Snow/Crowd Telemetry + Lighting + Mode + Battery */}
      <div className="flex items-center gap-1.5 shrink-0">
        {/* Compact Auger Load Gauge (with >85% warning highlight) */}
        {isSnowModule && (
          <div
            title={`Нагрузка шнека: ${augerLoadPct}% (предупреждение > 85%) • Режим: ${DEEP_SNOW_MODE_META[deepSnowMode].ru}`}
            className={`inline-flex items-center gap-1.5 px-2 py-1 rounded-lg border text-[11px] font-mono-num font-semibold whitespace-nowrap ${
              augerOverload
                ? 'bg-red-500/20 border-red-400/60 text-red-200 animate-pulse'
                : augerLoadPct >= 65
                  ? 'bg-amber-500/15 border-amber-400/45 text-amber-200'
                  : 'bg-slate-900/90 border-slate-700/80 text-slate-200'
            }`}
          >
            <Gauge
              className={`w-3.5 h-3.5 shrink-0 ${
                augerOverload ? 'text-red-300' : augerLoadPct >= 65 ? 'text-amber-300' : 'text-violet-300'
              }`}
            />
            <div className="w-7 h-1.5 rounded-full bg-slate-800 overflow-hidden hidden 2xl:block">
              <div
                className={`h-full transition-all duration-200 ${
                  augerOverload ? 'bg-red-400' : augerLoadPct >= 65 ? 'bg-amber-400' : 'bg-violet-400'
                }`}
                style={{ width: `${augerLoadPct}%` }}
              />
            </div>
            <span>{augerLoadPct}%</span>
          </div>
        )}

        {/* Deep Snow Mode Badge (when bite/wall active) */}
        {deepSnowMode !== 'normal' && (
          <span
            title={DEEP_SNOW_MODE_META[deepSnowMode].ru}
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg border text-[10px] font-bold whitespace-nowrap ${DEEP_SNOW_MODE_META[deepSnowMode].badgeClass}`}
          >
            <AlertTriangle className="w-3 h-3 shrink-0" />
            <span>
              {deepSnowMode === 'deep_snow_wall' ? 'Завал >0.8м' : 'Надкусывание'}
            </span>
          </span>
        )}

        {/* Chute Safety Auto-Deflect Badge */}
        {chuteSafetyOverride && (
          <span
            title="Активирован автоотворот жёлоба выброса снега от пешеходов"
            className="inline-flex items-center gap-1 px-2 py-1 rounded-lg border bg-amber-500/20 border-amber-400/55 text-amber-100 text-[10px] font-bold whitespace-nowrap"
          >
            <ShieldAlert className="w-3 h-3 text-cyan-300 shrink-0" />
            <span>Автоотворот</span>
          </span>
        )}

        {/* Crowd Count Badge */}
        {crowdCount > 0 && (
          <span
            title={`Активная толпа пешеходов: ${crowdCount} чел.`}
            className="inline-flex items-center gap-1 px-1.5 py-1 rounded-lg border bg-amber-500/15 border-amber-400/45 text-amber-200 text-[10px] font-mono-num font-bold whitespace-nowrap"
          >
            <Users className="w-3 h-3 shrink-0" />
            <span>{crowdCount}</span>
          </span>
        )}

        {/* Lighting toggle */}
        <div
          className="hidden lg:inline-flex items-center p-0.5 rounded-lg bg-slate-900/90 border border-slate-800"
          title="Освещение 3D-сцены и симулятора камер"
        >
          {(
            [
              { id: 'day', icon: Sun },
              { id: 'dusk', icon: Sunrise },
              { id: 'night', icon: Moon },
            ] as Array<{ id: LightingPreset; icon: React.ComponentType<{ className?: string }> }>
          ).map(({ id, icon: Icon }) => {
            const active = activeLighting === id;
            return (
              <button
                key={id}
                type="button"
                title={LIGHTING_META[id].ru}
                onClick={() => void switchLighting(id)}
                className={`inline-flex items-center gap-1 px-1.5 py-1 rounded-md text-[11px] font-medium transition-colors whitespace-nowrap ${
                  active
                    ? id === 'night'
                      ? 'bg-indigo-600/80 text-white'
                      : id === 'dusk'
                        ? 'bg-amber-600/80 text-white'
                        : 'bg-sky-600/80 text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className="w-3 h-3" />
                <span className="hidden 2xl:inline">{LIGHTING_META[id].short}</span>
              </button>
            );
          })}
        </div>

        {/* Live Isaac Sim 6.1 3D Status Badge */}
        {systemStatus.isaac_connected ? (
          <button
            type="button"
            disabled={switchingMode || probingIsaac}
            onClick={() =>
              void (systemStatus.active_mode !== 'isaac' ? handleModeSelect('isaac') : handleProbeIsaac())
            }
            title="NVIDIA Isaac Sim 6.1 (:8227) онлайн — нажмите для переключения или проверки 3D-моста"
            className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-400/45 text-emerald-200 text-[11px] font-semibold transition-colors whitespace-nowrap"
          >
            <span className="w-1.5 h-1.5 rounded-full bg-emerald-400 animate-pulse shrink-0" />
            <Box className="w-3 h-3 text-emerald-300 shrink-0" />
            <span>3D Онлайн</span>
          </button>
        ) : systemStatus.isaac_starting ? (
          <div
            title="Ожидание готовности NVIDIA Isaac Sim 6.1 (:8227) — автопереключение произойдёт автоматически"
            className="inline-flex items-center gap-1 px-2 py-1 rounded-lg bg-amber-500/15 border border-amber-400/45 text-amber-200 text-[11px] font-semibold whitespace-nowrap"
          >
            <Loader2 className="w-3 h-3 text-amber-300 animate-spin shrink-0" />
            <span>3D старт...</span>
          </div>
        ) : null}

        {/* Local Services Orchestrator Popover («Службы») */}
        <div className="relative">
          <button
            type="button"
            onClick={() => {
              setModeMenuOpen(false);
              setServicesPanelOpen(!servicesPanelOpen);
            }}
            title="Управление локальными службами: Isaac Sim 6.1, WSL2 ROS 2 Nav2, RViz2"
            className={`inline-flex items-center gap-1.5 px-2 py-1 rounded-lg border text-[11px] font-semibold transition-colors whitespace-nowrap ${
              servicesPanelOpen
                ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-100'
                : errorServicesCount > 0
                  ? 'bg-red-500/15 border-red-400/45 text-red-200 hover:bg-red-500/20'
                  : runningServicesCount > 0
                    ? 'bg-emerald-500/15 border-emerald-400/45 text-emerald-100 hover:bg-emerald-500/20'
                    : startingServicesCount > 0
                      ? 'bg-amber-500/15 border-amber-400/45 text-amber-100'
                      : 'bg-slate-900/90 border-slate-700/80 text-slate-200 hover:bg-slate-800/90'
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full shrink-0 ${
                errorServicesCount > 0
                  ? 'bg-red-400 animate-pulse'
                  : runningServicesCount > 0
                    ? 'bg-emerald-400 animate-pulse'
                    : startingServicesCount > 0
                      ? 'bg-amber-400 animate-pulse'
                      : 'bg-slate-500'
              }`}
            />
            <Server className="w-3 h-3 shrink-0 text-cyan-300" />
            <span>Службы</span>
            {runningServicesCount > 0 && (
              <span className="font-mono-num text-[10px] px-1 rounded bg-emerald-500/25 text-emerald-200">
                {runningServicesCount}/3
              </span>
            )}
            <ChevronDown className="w-3 h-3 opacity-75" />
          </button>

          {servicesPanelOpen && (
            <>
              <div
                className="fixed inset-0 z-40"
                onClick={() => setServicesPanelOpen(false)}
              />
              <div className="absolute right-0 mt-1.5 w-[430px] max-w-[calc(100vw-24px)] rounded-xl bg-[#0F172A] border border-slate-700/90 shadow-2xl p-3 z-50 space-y-2.5">
                <div className="flex items-center justify-between gap-2 pb-2 border-b border-slate-800">
                  <div>
                    <div className="flex items-center gap-1.5">
                      <Server className="w-3.5 h-3.5 text-cyan-400" />
                      <span className="text-xs font-bold text-white">
                        Службы локального стенда
                      </span>
                    </div>
                    <div className="text-[10px] text-slate-400 mt-0.5">
                      Управление процессами с автоподхватом Isaac 3D и ROS 2 Nav2
                    </div>
                  </div>
                  <div className="flex items-center gap-1.5">
                    <span className="px-1.5 py-0.5 rounded bg-slate-800 border border-slate-700 text-[10px] font-mono-num text-slate-300">
                      {runningServicesCount}/3 активно
                    </span>
                    <button
                      type="button"
                      disabled={refreshingServices}
                      onClick={() => void handleRefreshServices()}
                      title="Обновить статусы служб"
                      className="p-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-cyan-300 transition-colors"
                    >
                      <RefreshCw
                        className={`w-3.5 h-3.5 ${refreshingServices ? 'animate-spin' : ''}`}
                      />
                    </button>
                  </div>
                </div>

                {/* 3 Managed Local Services */}
                <div className="space-y-2">
                  {serviceItems.map((srv) => {
                    const isBusy = busyService === srv.name;
                    const isRunning = srv.state === 'running' || srv.running;
                    const isStarting = srv.state === 'starting';
                    const isError = srv.state === 'error';

                    const stateBadgeClass = isRunning
                      ? 'bg-emerald-500/20 border-emerald-400/50 text-emerald-200'
                      : isStarting
                        ? 'bg-amber-500/20 border-amber-400/50 text-amber-200'
                        : isError
                          ? 'bg-red-500/20 border-red-400/50 text-red-200'
                          : 'bg-slate-800 border-slate-700 text-slate-400';

                    const stateLabel = isRunning
                      ? 'Запущен'
                      : isStarting
                        ? 'Запускается...'
                        : isError
                          ? 'Ошибка'
                          : 'Остановлен';

                    const isaacAttached =
                      servicesStatus.auto_attach.isaac_active ||
                      (systemStatus.active_mode === 'isaac' && systemStatus.isaac_connected);
                    const nav2Attached =
                      servicesStatus.auto_attach.nav2_active || systemStatus.nav2_wsl_connected;

                    const displayLabel =
                      srv.name === 'isaac_sim'
                        ? 'NVIDIA Isaac Sim 6.1'
                        : srv.name === 'wsl_nav2'
                          ? 'WSL2 ROS 2 Nav2'
                          : 'RViz2 (Domain 47)';

                    return (
                      <div
                        key={srv.name}
                        className="rounded-lg bg-[#0A1120] border border-slate-800/95 p-2.5 space-y-2"
                      >
                        <div className="flex items-start justify-between gap-2">
                          <div className="min-w-0">
                            <div className="flex items-center gap-1.5 flex-wrap">
                              <span className="text-xs font-bold text-slate-100">
                                {displayLabel}
                              </span>
                              <span
                                className={`inline-flex items-center gap-1 px-1.5 py-0.5 rounded border text-[10px] font-semibold ${stateBadgeClass}`}
                              >
                                {isStarting && <Loader2 className="w-2.5 h-2.5 animate-spin" />}
                                <span>{stateLabel}</span>
                              </span>
                            </div>

                            <div className="flex items-center gap-1.5 flex-wrap mt-1">
                              {srv.name === 'isaac_sim' && (
                                <span
                                  className={`px-1.5 py-0.5 rounded border text-[10px] font-semibold ${
                                    isaacAttached
                                      ? 'bg-emerald-500/15 border-emerald-400/45 text-emerald-200'
                                      : 'bg-cyan-500/10 border-cyan-400/35 text-cyan-200'
                                  }`}
                                >
                                  {isaacAttached ? 'Isaac 3D подключён' : 'Автоподхват :8227'}
                                </span>
                              )}

                              {srv.name === 'wsl_nav2' && (
                                <span
                                  className={`px-1.5 py-0.5 rounded border text-[10px] font-semibold ${
                                    nav2Attached
                                      ? 'bg-emerald-500/15 border-emerald-400/45 text-emerald-200'
                                      : 'bg-amber-500/15 border-amber-400/40 text-amber-200'
                                  }`}
                                >
                                  {nav2Attached ? 'ROS 2 Nav2 · Активен' : 'Резерв A*'}
                                </span>
                              )}

                              {srv.ports.length > 0 && (
                                <span className="text-[10px] font-mono text-slate-500">
                                  {srv.ports.map((p) => `:${p}`).join(' ')}
                                </span>
                              )}
                              {srv.pid !== null && (
                                <span className="text-[10px] font-mono text-slate-500">
                                  PID {srv.pid}
                                </span>
                              )}
                            </div>
                          </div>

                          <div className="flex items-center gap-1 shrink-0">
                            {isRunning || isStarting ? (
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => void handleServiceAction(srv.name, 'stop')}
                                className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-rose-600/20 hover:bg-rose-600/35 border border-rose-400/45 text-rose-200 text-[11px] font-semibold transition-colors disabled:opacity-50"
                              >
                                {isBusy ? (
                                  <Loader2 className="w-3 h-3 animate-spin" />
                                ) : (
                                  <Square className="w-2.5 h-2.5 fill-current" />
                                )}
                                <span>Остановить</span>
                              </button>
                            ) : (
                              <button
                                type="button"
                                disabled={isBusy}
                                onClick={() => void handleServiceAction(srv.name, 'start')}
                                className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-emerald-600/25 hover:bg-emerald-600/40 border border-emerald-400/45 text-emerald-100 text-[11px] font-semibold transition-colors disabled:opacity-50"
                              >
                                {isBusy ? (
                                  <Loader2 className="w-3 h-3 animate-spin" />
                                ) : (
                                  <Play className="w-2.5 h-2.5 fill-current" />
                                )}
                                <span>Запустить</span>
                              </button>
                            )}

                            {srv.name === 'isaac_sim' &&
                              (isRunning || systemStatus.isaac_connected) && (
                                <button
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() => void handleOpenService('isaac_sim')}
                                  title="Переключить SCADA в живой режим Isaac Sim 3D"
                                  className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-cyan-600/20 hover:bg-cyan-600/35 border border-cyan-400/45 text-cyan-100 text-[11px] font-semibold transition-colors disabled:opacity-50"
                                >
                                  <ExternalLink className="w-3 h-3" />
                                  <span>Открыть</span>
                                </button>
                              )}

                            {srv.name === 'wsl_nav2' &&
                              (isRunning || nav2Attached) && (
                                <button
                                  type="button"
                                  disabled={isBusy}
                                  onClick={() => void handleOpenService('wsl_nav2')}
                                  title="Активировать навигационный движок ROS 2 Nav2"
                                  className="inline-flex items-center gap-1 px-2 py-1 rounded-md bg-cyan-600/20 hover:bg-cyan-600/35 border border-cyan-400/45 text-cyan-100 text-[11px] font-semibold transition-colors disabled:opacity-50"
                                >
                                  <ExternalLink className="w-3 h-3" />
                                  <span>Открыть</span>
                                </button>
                              )}
                          </div>
                        </div>

                        {srv.message && (
                          <div className="text-[10px] text-slate-400 leading-snug truncate" title={srv.message}>
                            {srv.message}
                          </div>
                        )}
                      </div>
                    );
                  })}
                </div>

                {/* Collapsible Recent Orchestrator Logs */}
                <div className="rounded-lg bg-[#070C17] border border-slate-800/90 overflow-hidden">
                  <button
                    type="button"
                    onClick={() => setLogsExpanded((v) => !v)}
                    className="w-full px-2.5 py-1.5 flex items-center justify-between text-[10px] font-semibold text-slate-300 hover:bg-slate-800/50 transition-colors"
                  >
                    <span className="inline-flex items-center gap-1.5">
                      <Terminal className="w-3 h-3 text-cyan-400" />
                      <span>Журнал оркестратора</span>
                      <span className="font-mono-num text-slate-500">
                        ({servicesStatus.logs.length})
                      </span>
                    </span>
                    {logsExpanded ? (
                      <ChevronDown className="w-3 h-3 text-slate-400" />
                    ) : (
                      <ChevronRight className="w-3 h-3 text-slate-400" />
                    )}
                  </button>
                  {logsExpanded && (
                    <div className="px-2.5 pb-2 max-h-28 overflow-y-auto border-t border-slate-800/80 space-y-1 pt-1.5 font-mono text-[10px]">
                      {recentServiceLogs.length === 0 ? (
                        <div className="text-slate-500">
                          Записи оркестратора появятся после запуска или проверки служб.
                        </div>
                      ) : (
                        recentServiceLogs.map((line, idx) => (
                          <div
                            key={`${idx}-${line.slice(0, 24)}`}
                            className="text-slate-300 leading-tight break-words"
                          >
                            {line}
                          </div>
                        ))
                      )}
                    </div>
                  )}
                </div>
              </div>
            </>
          )}
        </div>

        {/* Mode dropdown */}
        <div className="relative">
          <button
            type="button"
            disabled={switchingMode}
            onClick={() => {
              setServicesPanelOpen(false);
              setModeMenuOpen((v) => !v);
            }}
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg border text-[11px] font-semibold transition-colors whitespace-nowrap ${
              systemStatus.active_mode === 'isaac'
                ? 'bg-emerald-500/15 border-emerald-400/45 text-emerald-200'
                : systemStatus.active_mode === 'real_cleanbot'
                  ? 'bg-violet-500/15 border-violet-400/45 text-violet-200'
                  : 'bg-cyan-500/10 border-cyan-500/35 text-cyan-100 hover:bg-cyan-500/20'
            }`}
          >
            {switchingMode ? (
              <Loader2 className="w-3 h-3 animate-spin" />
            ) : (
              <Cpu className="w-3 h-3" />
            )}
            <span>{ADAPTER_MODE_META[systemStatus.active_mode].short}</span>
            <ChevronDown className="w-3 h-3 opacity-75" />
          </button>

          {modeMenuOpen && (
            <>
              <div className="fixed inset-0 z-40" onClick={() => setModeMenuOpen(false)} />
              <div className="absolute right-0 mt-1.5 w-72 rounded-xl bg-[#10182B] border border-slate-700/90 shadow-2xl p-2 z-50 space-y-1">
                <div className="px-2 py-1 text-[10px] font-bold uppercase tracking-wider text-slate-400">
                  Режим подключения (CleanerHAL)
                </div>
                {(['mock', 'isaac', 'real_cleanbot'] as AdapterMode[]).map((mode) => {
                  const active = systemStatus.active_mode === mode;
                  const meta = ADAPTER_MODE_META[mode];
                  return (
                    <button
                      key={mode}
                      type="button"
                      onClick={() => void handleModeSelect(mode)}
                      className={`w-full text-left px-2.5 py-2 rounded-lg transition-colors border ${
                        active
                          ? 'bg-cyan-500/15 border-cyan-400/40'
                          : 'border-transparent hover:bg-slate-800/80'
                      }`}
                    >
                      <div className="flex items-center justify-between gap-2">
                        <span className="text-xs font-semibold text-slate-100">{meta.ru}</span>
                        {mode === 'isaac' && (
                          <span
                            className={`text-[10px] font-semibold px-1.5 py-0.5 rounded ${
                              systemStatus.isaac_connected
                                ? 'bg-emerald-500/20 text-emerald-300'
                                : systemStatus.isaac_starting
                                  ? 'bg-amber-500/20 text-amber-300'
                                  : 'bg-slate-800 text-slate-400'
                            }`}
                          >
                            {systemStatus.isaac_connected
                              ? 'Онлайн'
                              : systemStatus.isaac_starting
                                ? 'Запускается...'
                                : 'Офлайн'}
                          </span>
                        )}
                      </div>
                      <p className="text-[11px] text-slate-400 mt-0.5 leading-snug">{meta.desc}</p>
                    </button>
                  );
                })}
                <div className="pt-1 border-t border-slate-800">
                  <button
                    type="button"
                    disabled={probingIsaac}
                    onClick={() => void handleProbeIsaac()}
                    className="w-full inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-xs font-medium text-cyan-200 border border-slate-700"
                  >
                    {probingIsaac ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Radio className="w-3.5 h-3.5 text-cyan-400" />
                    )}
                    <span>Проверить мост Isaac Sim (:8227)</span>
                  </button>
                </div>
              </div>
            </>
          )}
        </div>

        {/* Battery quick badge */}
        <div
          title={`Напряжение ${telemetry.resources.voltage_v.toFixed(1)} В • Запас ~${Math.round(
            telemetry.resources.remaining_min
          )} мин`}
          className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg border text-[11px] font-mono-num font-semibold whitespace-nowrap ${batteryTone}`}
        >
          <BatteryIcon className="w-3.5 h-3.5" />
          <span>{batteryPct}%</span>
        </div>
      </div>

      {/* Right: Demo Drawer Button + Tactile Red E-STOP */}
      <div className="flex items-center gap-1.5 shrink-0">
        <button
          type="button"
          onClick={() => setDemoDrawerOpen(true)}
          title="Открыть панель демо-сценариев и управления 3D-сценой"
          className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-gradient-to-r from-cyan-600 to-sky-600 hover:from-cyan-500 hover:to-sky-500 text-white text-[11px] font-semibold border border-cyan-300/35 shadow-glowCyan transition-all whitespace-nowrap"
        >
          <Sparkles className="w-3.5 h-3.5" />
          <span>
            Демо<span className="hidden 2xl:inline"> в 1 клик</span>
          </span>
        </button>

        {estopActive ? (
          <div className="flex items-center gap-1">
            <div className="estop-switch-latched inline-flex items-center gap-1 px-2 py-1.5 rounded-lg text-white text-[11px] font-extrabold tracking-wider animate-pulse whitespace-nowrap">
              <OctagonAlert className="w-3.5 h-3.5" />
              <span>E-STOP</span>
            </div>
            <button
              type="button"
              onClick={() => void clearEstop()}
              className="inline-flex items-center gap-1 px-2 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-[11px] font-semibold border border-emerald-300/40 shadow-glowEmerald transition-all whitespace-nowrap"
            >
              <RotateCcw className="w-3 h-3" />
              <span>Сброс</span>
            </button>
          </div>
        ) : (
          <button
            type="button"
            onClick={() => void triggerEstop()}
            title="Аварийная остановка (E-STOP): мгновенно останавливает DriveBase и блокирует навесной агрегат"
            className="estop-switch inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-white text-[11px] font-extrabold tracking-wider transition-all active:scale-95 whitespace-nowrap"
          >
            <OctagonAlert className="w-3.5 h-3.5" />
            <span>E-STOP</span>
          </button>
        )}
      </div>
    </header>
  );
};
