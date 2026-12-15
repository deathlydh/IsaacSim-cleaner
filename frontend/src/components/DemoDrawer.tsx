import React, { useState } from 'react';
import {
  AlertTriangle,
  BatteryWarning,
  Building2,
  EyeOff,
  Loader2,
  Moon,
  OctagonAlert,
  Play,
  RotateCcw,
  Snowflake,
  Sparkles,
  Sun,
  Sunrise,
  UserRoundX,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import { LIGHTING_META } from '../constants/cleaner';
import { useApp } from '../context/AppContext';
import type { DemoScenario, LightingPreset } from '../types/api';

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
    activeLighting,
    switchLighting,
    setActiveView,
    pushToast,
    refreshAll,
  } = useApp();

  const [runningId, setRunningId] = useState<string | null>(null);
  const [resetting, setResetting] = useState(false);

  if (!demoDrawerOpen) return null;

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
                7 сценариев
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

        {/* 7 Scenarios List */}
        <div className="flex-1 overflow-y-auto px-5 py-4 space-y-2.5">
          {demoScenarios.map((sc, idx) => {
            const vis = scenarioVisual(sc.id);
            const Icon = vis.icon;
            const busy = runningId === sc.id;
            const isWinterPriority = idx < 2;

            return (
              <div
                key={sc.id}
                className={`rounded-xl border p-3.5 transition-all ${
                  isWinterPriority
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
