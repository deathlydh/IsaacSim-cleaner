import React, { useState } from 'react';
import {
  AlertTriangle,
  BatteryWarning,
  Box,
  Building2,
  Droplets,
  EyeOff,
  Loader2,
  Moon,
  MountainSnow,
  OctagonAlert,
  Play,
  Plus,
  RotateCcw,
  Snowflake,
  Sparkles,
  Square,
  Sun,
  Sunrise,
  Trash2,
  UserRound,
  UserRoundX,
  Users,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import { LIGHTING_META } from '../constants/cleaner';
import { useApp } from '../context/AppContext';
import type { DemoScenario, IsaacSpawnKind, LightingPreset } from '../types/api';

function scenarioVisual(id: string): {
  icon: React.ComponentType<{ className?: string }>;
  accent: string;
  targetView: 'operation' | 'map';
} {
  switch (id) {
    case 'winter_snow_clear':
      return {
        icon: Snowflake,
        accent: 'text-sky-200 bg-sky-500/20 border-sky-400/45',
        targetView: 'map',
      };
    case 'wet_snow_sensor_fouling':
      return {
        icon: EyeOff,
        accent: 'text-rose-200 bg-rose-500/20 border-rose-400/45',
        targetView: 'operation',
      };
    case 'hidden_obstacle_and_ice':
      return {
        icon: AlertTriangle,
        accent: 'text-cyan-200 bg-cyan-500/20 border-cyan-400/45',
        targetView: 'map',
      };
    case 'pedestrian_crossing':
      return {
        icon: UserRoundX,
        accent: 'text-amber-200 bg-amber-500/20 border-amber-400/45',
        targetView: 'map',
      };
    case 'low_battery_return':
      return {
        icon: BatteryWarning,
        accent: 'text-amber-200 bg-amber-500/20 border-amber-400/45',
        targetView: 'map',
      };
    case 'campus_vacuum_swap':
      return {
        icon: Building2,
        accent: 'text-violet-200 bg-violet-500/20 border-violet-400/45',
        targetView: 'map',
      };
    case 'night_snow_and_estop':
      return {
        icon: OctagonAlert,
        accent: 'text-indigo-200 bg-indigo-500/20 border-indigo-400/45',
        targetView: 'operation',
      };
    case 'crowd_campus_break':
      return {
        icon: Users,
        accent: 'text-amber-200 bg-amber-500/20 border-amber-400/50',
        targetView: 'map',
      };
    case 'deep_snow_drift':
      return {
        icon: MountainSnow,
        accent: 'text-rose-200 bg-rose-500/20 border-rose-400/50',
        targetView: 'map',
      };
    default:
      return {
        icon: Sparkles,
        accent: 'text-cyan-200 bg-cyan-500/15 border-cyan-400/35',
        targetView: 'operation',
      };
  }
}

export const DemoDrawer: React.FC = () => {
  const {
    demoDrawerOpen,
    setDemoDrawerOpen,
    demoScenarios,
    systemStatus,
    telemetry,
    wsTelemetryConnected,
    activeSiteId,
    activeLighting,
    switchLighting,
    setActiveView,
    pushToast,
    refreshAll,
    refreshStatus,
    refreshMap,
  } = useApp();

  const [runningId, setRunningId] = useState<string | null>(null);
  const [resetting, setResetting] = useState(false);
  const [pedBusy, setPedBusy] = useState<'start' | 'stop' | null>(null);
  const [crowdBusy, setCrowdBusy] = useState<string | null>(null);
  const [deepSnowBusy, setDeepSnowBusy] = useState<string | null>(null);
  const [spawningKind, setSpawningKind] = useState<IsaacSpawnKind | null>(null);

  if (!demoDrawerOpen) return null;

  const isaacOnline = Boolean(systemStatus.isaac_connected);
  const isaacStarting = !isaacOnline && Boolean(systemStatus.isaac_starting);
  const activeCrowdCount = wsTelemetryConnected
    ? telemetry.robot.crowd_count
    : systemStatus.crowd_count ?? 0;
  const activeDeepSnowCount = wsTelemetryConnected
    ? telemetry.robot.deep_snow_hazards.length
    : systemStatus.deep_snow_hazards.length;

  const handleCrowdAction = async (action: 'spawn' | 'clear', count = 5) => {
    const busyKey = action === 'clear' ? 'clear' : `spawn_${count}`;
    setCrowdBusy(busyKey);
    try {
      const zoneId = activeSiteId === 'campus_hall' ? 'V1' : 'E1';
      const res = await api.controlIsaacCrowd(
        action === 'spawn'
          ? { action: 'spawn', count, zone_id: zoneId, speed_mps: 0.9 }
          : { action: 'clear' }
      );
      pushToast({
        type: action === 'spawn' ? 'warning' : 'info',
        title:
          action === 'spawn'
            ? `Толпа (${res.crowd_count} чел.) добавлена`
            : 'Толпа пешеходов убрана',
        detail: res.message,
      });
      void refreshStatus();
      void refreshMap(activeSiteId);
    } catch (err) {
      pushToast({
        type: 'error',
        title: 'Ошибка управления толпой 3D',
        detail: err instanceof Error ? err.message : 'Нет ответа от сервера',
      });
    } finally {
      setCrowdBusy(null);
    }
  };

  const handleDeepSnowAction = async (
    action: 'spawn' | 'clear',
    kind: 'drift' | 'wall' = 'drift',
    depth_m?: number
  ) => {
    const busyKey = action === 'clear' ? 'clear' : `${kind}_${depth_m ?? ''}`;
    setDeepSnowBusy(busyKey);
    try {
      const res = await api.controlIsaacDeepSnow(
        action === 'spawn' ? { action: 'spawn', kind, depth_m } : { action: 'clear', kind }
      );
      pushToast({
        type: action === 'clear' ? 'info' : kind === 'wall' ? 'error' : 'warning',
        title:
          action === 'clear'
            ? 'Глубокий снег очищен'
            : kind === 'wall'
              ? `Снежная стена (${res.depth_m.toFixed(2)} м)`
              : `Глубокий сугроб (${res.depth_m.toFixed(2)} м)`,
        detail: res.message,
      });
      void refreshStatus();
      void refreshMap(activeSiteId);
    } catch (err) {
      pushToast({
        type: 'error',
        title: 'Ошибка управления глубоким снегом',
        detail: err instanceof Error ? err.message : 'Нет ответа от сервера',
      });
    } finally {
      setDeepSnowBusy(null);
    }
  };

  const handlePedestrianAction = async (action: 'start' | 'stop') => {
    setPedBusy(action);
    try {
      const res = await api.controlIsaacPedestrian(action);
      pushToast({
        type: res.running ? 'success' : 'info',
        title: res.running ? 'Пешеход 3D запущен' : 'Пешеход 3D остановлен',
        detail: res.message,
      });
      void refreshStatus();
    } catch (err) {
      pushToast({
        type: 'error',
        title: 'Ошибка управления пешеходом 3D',
        detail: err instanceof Error ? err.message : 'Нет ответа от сервера',
      });
    } finally {
      setPedBusy(null);
    }
  };

  const handleQuickSpawn = async (kind: IsaacSpawnKind, label: string) => {
    setSpawningKind(kind);
    try {
      const res = await api.spawnIsaacTarget({ kind });
      pushToast({
        type: res.isaac_synced ? 'success' : 'info',
        title: `Добавлен объект: ${label}`,
        detail:
          res.message ||
          `Координаты (${res.x.toFixed(1)}, ${res.y.toFixed(1)}) • ID ${res.target_id}`,
      });
      void refreshMap(activeSiteId);
      void refreshStatus();
    } catch (err) {
      pushToast({
        type: 'error',
        title: `Ошибка спавна (${label})`,
        detail: err instanceof Error ? err.message : 'Нет ответа от сервера',
      });
    } finally {
      setSpawningKind(null);
    }
  };

  const handleTrigger = async (sc: DemoScenario) => {
    setRunningId(sc.id);
    try {
      await api.triggerDemoScenario(sc.id);
      const vis = scenarioVisual(sc.id);
      pushToast({
        type: 'success',
        title: `Сценарий запущен: ${sc.title}`,
        detail: sc.expected_behavior || sc.description,
      });
      setDemoDrawerOpen(false);
      setActiveView(vis.targetView);
      void refreshAll(sc.site_id === 'campus_hall' ? 'campus_hall' : sc.site_id === 'street_plaza' ? 'street_plaza' : undefined);
    } catch (err) {
      pushToast({
        type: 'error',
        title: `Ошибка запуска «${sc.title}»`,
        detail: err instanceof Error ? err.message : 'Проверьте соединение с сервером',
      });
    } finally {
      setRunningId(null);
    }
  };

  const handleReset = async () => {
    setResetting(true);
    try {
      await api.resetDemo();
      pushToast({
        type: 'info',
        title: 'Стенд сброшен в исходное состояние',
        detail: 'Активирована зимняя площадь (street_plaza), очищены сбои и E-STOP.',
      });
      await refreshAll('street_plaza');
    } catch (err) {
      pushToast({
        type: 'error',
        title: 'Не удалось сбросить стенд',
        detail: err instanceof Error ? err.message : 'Сервер недоступен',
      });
    } finally {
      setResetting(false);
    }
  };

  return (
    <div className="fixed inset-0 z-50 flex justify-end">
      <div
        className="absolute inset-0 bg-black/65 backdrop-blur-sm"
        onClick={() => setDemoDrawerOpen(false)}
      />

      <div className="relative w-full max-w-[520px] h-full bg-[#0B1222] border-l border-slate-700/80 shadow-2xl flex flex-col">
        {/* Header */}
        <div className="px-5 py-4 border-b border-slate-800 flex items-start justify-between gap-3 bg-gradient-to-r from-cyan-500/10 via-violet-500/10 to-transparent">
          <div>
            <div className="flex items-center gap-2">
              <Sparkles className="w-5 h-5 text-cyan-400" />
              <h2 className="text-base font-bold text-white">Демо в 1 клик</h2>
              <span className="px-2 py-0.5 rounded-full bg-cyan-500/20 border border-cyan-400/40 text-[10px] font-bold text-cyan-200">
                {demoScenarios.length} сценариев
              </span>
            </div>
            <p className="text-xs text-slate-400 mt-1">
              Приоритет — зимняя снегоуборка, залепление датчиков мокрым снегом и мгновенная смена на модуль пылесоса.
            </p>
          </div>
          <button
            type="button"
            onClick={() => setDemoDrawerOpen(false)}
            className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 transition-colors"
            aria-label="Закрыть панель демо-сценариев"
          >
            <X className="w-5 h-5" />
          </button>
        </div>

        {/* Lighting + Reset toolbar */}
        <div className="px-5 py-3 bg-slate-900/75 border-b border-slate-800/90 flex items-center justify-between gap-2 flex-wrap">
          <div className="flex items-center gap-1.5">
            <span className="text-[11px] text-slate-400 mr-1">Свет:</span>
            {(
              [
                { id: 'day', icon: Sun },
                { id: 'dusk', icon: Sunrise },
                { id: 'night', icon: Moon },
              ] as Array<{ id: LightingPreset; icon: React.ComponentType<{ className?: string }> }>
            ).map(({ id, icon: Icon }) => (
              <button
                key={id}
                type="button"
                onClick={() => void switchLighting(id)}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border text-xs font-medium transition-colors ${
                  activeLighting === id
                    ? 'bg-cyan-600/25 border-cyan-400/50 text-cyan-100'
                    : 'bg-slate-800/80 border-slate-700 text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{LIGHTING_META[id].ru}</span>
              </button>
            ))}
          </div>

          <button
            type="button"
            disabled={resetting}
            onClick={() => void handleReset()}
            className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-800 hover:bg-slate-700 text-slate-200 text-xs font-semibold border border-slate-700 transition-colors"
          >
            {resetting ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin text-cyan-400" />
            ) : (
              <RotateCcw className="w-3.5 h-3.5 text-cyan-300" />
            )}
            <span>Сбросить стенд</span>
          </button>
        </div>

        {/* 3D Isaac Sim Scene Control + 7 Scenarios List */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-3">
          {/* Compact 3D Scene Isaac Sim (:8227) Control Block */}
          <section className="rounded-xl bg-gradient-to-b from-[#101C35] to-[#0D1628] border border-cyan-500/35 p-3.5 space-y-2.5">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <div className="flex items-center gap-2">
                <Box className="w-4 h-4 text-cyan-400 shrink-0" />
                <h3 className="text-xs font-bold uppercase tracking-wider text-cyan-200">
                  Управление 3D-сценой Isaac Sim (:8227)
                </h3>
              </div>
              <span
                className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-full border text-[11px] font-semibold ${
                  isaacOnline
                    ? 'bg-emerald-500/15 border-emerald-400/45 text-emerald-200'
                    : isaacStarting
                      ? 'bg-amber-500/15 border-amber-400/45 text-amber-200'
                      : 'bg-slate-800/90 border-slate-700 text-slate-300'
                }`}
              >
                <span
                  className={`w-1.5 h-1.5 rounded-full ${
                    isaacOnline
                      ? 'bg-emerald-400 animate-pulse'
                      : isaacStarting
                        ? 'bg-amber-400 animate-pulse'
                        : 'bg-slate-500'
                  }`}
                />
                <span>{isaacOnline ? 'Онлайн' : isaacStarting ? 'Запускается...' : 'Офлайн'}</span>
              </span>
            </div>

            {/* Pedestrian 3D start / stop */}
            <div className="grid grid-cols-2 gap-2">
              <button
                type="button"
                disabled={pedBusy !== null}
                onClick={() => void handlePedestrianAction('start')}
                className="inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-emerald-600/25 hover:bg-emerald-600/35 border border-emerald-400/40 text-emerald-100 text-xs font-semibold transition-colors disabled:opacity-50"
              >
                {pedBusy === 'start' ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <UserRound className="w-3.5 h-3.5 text-emerald-300" />
                )}
                <span>Запустить пешехода 3D</span>
              </button>

              <button
                type="button"
                disabled={pedBusy !== null}
                onClick={() => void handlePedestrianAction('stop')}
                className="inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-800/90 hover:bg-slate-700/90 border border-slate-700 text-slate-200 text-xs font-semibold transition-colors disabled:opacity-50"
              >
                {pedBusy === 'stop' ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Square className="w-3 h-3 text-amber-300 fill-current" />
                )}
                <span>Остановить пешехода 3D</span>
              </button>
            </div>

            {/* Crowd Control (4–5 pedestrians / clear) */}
            <div className="space-y-1.5 pt-1.5 border-t border-slate-800/80">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-amber-200/90 flex items-center gap-1">
                  <Users className="w-3 h-3 text-amber-300" />
                  Толпа студентов (4–5 пешеходов)
                </span>
                {activeCrowdCount > 0 && (
                  <span className="text-[10px] font-mono-num font-bold px-1.5 py-0.5 rounded bg-amber-500/20 border border-amber-400/45 text-amber-200">
                    Активно: {activeCrowdCount} чел.
                  </span>
                )}
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                <button
                  type="button"
                  disabled={crowdBusy !== null}
                  onClick={() => void handleCrowdAction('spawn', 4)}
                  className="inline-flex items-center justify-center gap-1 px-2 py-1.5 rounded-lg bg-amber-500/15 hover:bg-amber-500/25 border border-amber-400/45 text-amber-100 text-[11px] font-semibold transition-colors disabled:opacity-50"
                >
                  {crowdBusy === 'spawn_4' ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <Users className="w-3 h-3 text-amber-300" />
                  )}
                  <span>Толпа (4)</span>
                </button>

                <button
                  type="button"
                  disabled={crowdBusy !== null}
                  onClick={() => void handleCrowdAction('spawn', 5)}
                  className="inline-flex items-center justify-center gap-1 px-2 py-1.5 rounded-lg bg-orange-500/20 hover:bg-orange-500/30 border border-orange-400/50 text-orange-100 text-[11px] font-semibold transition-colors disabled:opacity-50"
                >
                  {crowdBusy === 'spawn_5' ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <Users className="w-3 h-3 text-orange-300" />
                  )}
                  <span>Толпа (5)</span>
                </button>

                <button
                  type="button"
                  disabled={crowdBusy !== null}
                  onClick={() => void handleCrowdAction('clear')}
                  className="inline-flex items-center justify-center gap-1 px-2 py-1.5 rounded-lg bg-slate-800/90 hover:bg-slate-700 border border-slate-700 text-slate-200 text-[11px] font-semibold transition-colors disabled:opacity-50"
                >
                  {crowdBusy === 'clear' ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <Trash2 className="w-3 h-3 text-slate-400" />
                  )}
                  <span>Убрать</span>
                </button>
              </div>
            </div>

            {/* Deep Snow Controls (0.50 m drift / 0.95 m wall / clear) */}
            <div className="space-y-1.5 pt-1.5 border-t border-slate-800/80">
              <div className="flex items-center justify-between gap-2">
                <span className="text-[10px] font-semibold uppercase tracking-wider text-violet-200/90 flex items-center gap-1">
                  <MountainSnow className="w-3 h-3 text-violet-300" />
                  Глубокий снег и завалы
                </span>
                {activeDeepSnowCount > 0 && (
                  <span className="text-[10px] font-mono-num font-bold px-1.5 py-0.5 rounded bg-rose-500/20 border border-rose-400/45 text-rose-200">
                    Очагов: {activeDeepSnowCount}
                  </span>
                )}
              </div>
              <div className="grid grid-cols-3 gap-1.5">
                <button
                  type="button"
                  disabled={deepSnowBusy !== null}
                  onClick={() => void handleDeepSnowAction('spawn', 'drift', 0.5)}
                  className="inline-flex items-center justify-center gap-1 px-2 py-1.5 rounded-lg bg-violet-500/20 hover:bg-violet-500/30 border border-violet-400/50 text-violet-100 text-[11px] font-semibold transition-colors disabled:opacity-50"
                >
                  {deepSnowBusy === 'drift_0.5' ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <Snowflake className="w-3 h-3 text-violet-300" />
                  )}
                  <span>Сугроб 0.50м</span>
                </button>

                <button
                  type="button"
                  disabled={deepSnowBusy !== null}
                  onClick={() => void handleDeepSnowAction('spawn', 'wall', 0.95)}
                  className="inline-flex items-center justify-center gap-1 px-2 py-1.5 rounded-lg bg-red-500/20 hover:bg-red-500/30 border border-red-400/55 text-red-100 text-[11px] font-semibold transition-colors disabled:opacity-50"
                >
                  {deepSnowBusy === 'wall_0.95' ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <AlertTriangle className="w-3 h-3 text-red-300" />
                  )}
                  <span>Стена 0.95м</span>
                </button>

                <button
                  type="button"
                  disabled={deepSnowBusy !== null}
                  onClick={() => void handleDeepSnowAction('clear')}
                  className="inline-flex items-center justify-center gap-1 px-2 py-1.5 rounded-lg bg-slate-800/90 hover:bg-slate-700 border border-slate-700 text-slate-200 text-[11px] font-semibold transition-colors disabled:opacity-50"
                >
                  {deepSnowBusy === 'clear' ? (
                    <Loader2 className="w-3 h-3 animate-spin" />
                  ) : (
                    <Trash2 className="w-3 h-3 text-slate-400" />
                  )}
                  <span>Очистить</span>
                </button>
              </div>
            </div>

            {/* Quick spawn snowdrift / obstacle / hazard in 3D */}
            <div className="space-y-1.5 pt-1 border-t border-slate-800/80">
              <div className="text-[10px] font-semibold uppercase tracking-wider text-slate-400">
                Быстрый спавн перед роботом
              </div>
              <div className="flex items-center gap-1.5 flex-wrap">
                {(
                  [
                    {
                      kind: 'dry_snow',
                      label: 'Сугроб',
                      cls: 'bg-sky-500/15 hover:bg-sky-500/25 border-sky-400/40 text-sky-100',
                      icon: Snowflake,
                    },
                    {
                      kind: 'wet_snow',
                      label: 'Мокрый снег',
                      cls: 'bg-cyan-500/15 hover:bg-cyan-500/25 border-cyan-400/40 text-cyan-100',
                      icon: Snowflake,
                    },
                    {
                      kind: 'ice_patch',
                      label: 'Наледь',
                      cls: 'bg-indigo-500/15 hover:bg-indigo-500/25 border-indigo-400/40 text-indigo-100',
                      icon: Sparkles,
                    },
                    {
                      kind: 'large_obstacle',
                      label: 'Препятствие',
                      cls: 'bg-amber-500/15 hover:bg-amber-500/25 border-amber-400/40 text-amber-100',
                      icon: AlertTriangle,
                    },
                    {
                      kind: 'wet_hazard',
                      label: 'Лужа',
                      cls: 'bg-violet-500/15 hover:bg-violet-500/25 border-violet-400/40 text-violet-100',
                      icon: Droplets,
                    },
                  ] as Array<{
                    kind: IsaacSpawnKind;
                    label: string;
                    cls: string;
                    icon: React.ComponentType<{ className?: string }>;
                  }>
                ).map(({ kind, label, cls, icon: Icon }) => (
                  <button
                    key={kind}
                    type="button"
                    disabled={spawningKind !== null}
                    onClick={() => void handleQuickSpawn(kind, label)}
                    className={`inline-flex items-center gap-1 px-2 py-1 rounded-md border text-[11px] font-semibold transition-colors disabled:opacity-50 ${cls}`}
                  >
                    {spawningKind === kind ? (
                      <Loader2 className="w-3 h-3 animate-spin" />
                    ) : (
                      <Plus className="w-3 h-3 opacity-80" />
                    )}
                    <Icon className="w-3 h-3" />
                    <span>{label}</span>
                  </button>
                ))}
              </div>
            </div>
          </section>

          {demoScenarios.map((sc, idx) => {
            const vis = scenarioVisual(sc.id);
            const Icon = vis.icon;
            const busy = runningId === sc.id;
            const isStage5Highlight =
              sc.id === 'crowd_campus_break' || sc.id === 'deep_snow_drift';
            const isWinterPriority = idx < 2 || isStage5Highlight;

            return (
              <div
                key={sc.id}
                className={`rounded-xl border p-3.5 transition-all ${
                  isStage5Highlight
                    ? 'bg-gradient-to-r from-[#1E1633] via-[#151A30] to-[#11192E] border-amber-400/45 hover:border-amber-300/70'
                    : isWinterPriority
                      ? 'bg-gradient-to-r from-[#111D35] to-[#11192E] border-sky-500/35 hover:border-sky-400/60'
                      : 'bg-[#10182A] border-slate-800/90 hover:border-cyan-500/40'
                }`}
              >
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-start gap-2.5 min-w-0">
                    <div
                      className={`w-8 h-8 rounded-lg border flex items-center justify-center shrink-0 mt-0.5 ${vis.accent}`}
                    >
                      <Icon className="w-4 h-4" />
                    </div>
                    <div className="min-w-0">
                      <div className="flex items-center gap-1.5 flex-wrap">
                        <span className="text-[10px] font-mono font-bold text-slate-500">
                          #{idx + 1}
                        </span>
                        <h3 className="text-sm font-semibold text-slate-100 leading-snug">
                          {sc.title}
                        </h3>
                        {isStage5Highlight && (
                          <span className="px-1.5 py-0.5 rounded bg-amber-500/20 border border-amber-400/50 text-[9px] font-bold uppercase tracking-wider text-amber-200">
                            Stage 5
                          </span>
                        )}
                      </div>
                      <div className="flex items-center gap-1.5 mt-1 flex-wrap">
                        <span
                          className={`px-1.5 py-0.5 rounded text-[10px] font-semibold border ${
                            sc.site_id === 'campus_hall'
                              ? 'bg-violet-500/15 border-violet-400/35 text-violet-200'
                              : sc.site_id === 'street_plaza'
                                ? 'bg-sky-500/15 border-sky-400/35 text-sky-200'
                                : 'bg-slate-800 border-slate-700 text-slate-300'
                          }`}
                        >
                          {sc.site_id === 'campus_hall'
                            ? 'Кампус · Пылесос'
                            : sc.site_id === 'street_plaza'
                              ? 'Улица · Зима (Снег)'
                              : 'Любая локация'}
                        </span>
                        <span className="font-mono text-[10px] text-slate-500">{sc.id}</span>
                      </div>
                    </div>
                  </div>

                  <button
                    type="button"
                    disabled={runningId !== null}
                    onClick={() => void handleTrigger(sc)}
                    className="shrink-0 inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 disabled:opacity-50 text-white text-xs font-semibold transition-colors"
                  >
                    {busy ? (
                      <Loader2 className="w-3.5 h-3.5 animate-spin" />
                    ) : (
                      <Play className="w-3.5 h-3.5 fill-current" />
                    )}
                    <span>Запустить</span>
                  </button>
                </div>

                <p className="text-xs text-slate-300/90 mt-2 leading-relaxed">
                  {sc.description}
                </p>

                {sc.expected_behavior && (
                  <div className="mt-2 pt-2 border-t border-slate-800/80 text-[11px] text-slate-400 leading-snug">
                    <span className="text-cyan-300/80 font-medium">Ожидаемый эффект: </span>
                    {sc.expected_behavior}
                  </div>
                )}
              </div>
            );
          })}
        </div>
      </div>
    </div>
  );
};
