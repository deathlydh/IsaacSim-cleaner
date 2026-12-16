import React, { useState } from 'react';
import {
  BatteryCharging,
  BatteryFull,
  BatteryLow,
  BatteryMedium,
  Box,
  Building2,
  ChevronDown,
  Cpu,
  Loader2,
  Moon,
  OctagonAlert,
  Radio,
  RotateCcw,
  Snowflake,
  Sparkles,
  Sun,
  Sunrise,
} from 'lucide-react';
import { api } from '../api/client';
import { ADAPTER_MODE_META, LIGHTING_META } from '../constants/cleaner';
import { useApp } from '../context/AppContext';
import type { AdapterMode, LightingPreset, SiteId } from '../types/api';

export const TopBar: React.FC = () => {
  const {
    systemStatus,
    telemetry,
    wsTelemetryConnected,
    activeSiteId,
    activeLighting,
    setDemoDrawerOpen,
    switchSite,
    switchMode,
    switchLighting,
    triggerEstop,
    clearEstop,
    refreshStatus,
    pushToast,
  } = useApp();

  const [switchingSite, setSwitchingSite] = useState<SiteId | null>(null);
  const [switchingMode, setSwitchingMode] = useState(false);
  const [probingIsaac, setProbingIsaac] = useState(false);
  const [modeMenuOpen, setModeMenuOpen] = useState(false);

  const batteryPct = Math.round(telemetry.resources.battery_pct);
  const isCharging = telemetry.resources.charging;
  const estopActive = telemetry.robot.estop_active;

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
    <header className="h-14 shrink-0 bg-[#0A101E]/95 backdrop-blur-md border-b border-slate-800/90 px-3 flex items-center justify-between gap-2 z-30 min-w-0">
      {/* Left: CleanBot S1 Brand + 3-module badge */}
      <div className="flex items-center gap-2.5 shrink-0">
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
          <div className="flex items-center gap-1.5">
            <span className="font-bold text-sm tracking-tight text-white">CleanBot S1</span>
            <span className="text-[10px] font-bold uppercase px-1.5 py-0.5 rounded bg-violet-500/20 border border-violet-400/40 text-violet-200">
              SCADA
            </span>
          </div>
          <div className="text-[10px] text-slate-400 font-mono flex items-center gap-1.5">
            <span className={wsTelemetryConnected ? 'text-emerald-400' : 'text-amber-400'}>
              {wsTelemetryConnected ? 'WS 10 Гц' : 'Офлайн-резерв'}
            </span>
            <span className="text-slate-600">|</span>
            <span className={systemStatus.cv_ready ? 'text-cyan-300' : 'text-slate-500'}>
              CV {Math.round(telemetry.cv.processing_ms)} мс
            </span>
          </div>
        </div>
      </div>

      {/* Center-Left: Prominent 1-Click Site / Swappable Attachment Switcher */}
      <div
        className="inline-flex items-center p-0.5 rounded-xl bg-slate-900/90 border border-slate-700/80 shadow-inner shrink-0"
        role="group"
        aria-label="Переключение локации и сменного модуля"
      >
        <button
          type="button"
          onClick={() => handleSiteClick('street_plaza')}
          disabled={switchingSite !== null}
          className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold transition-all whitespace-nowrap ${
            activeSiteId === 'street_plaza'
              ? 'bg-gradient-to-r from-sky-600/90 to-violet-600/85 text-white shadow-glowCyan border border-sky-300/40'
              : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/70 border border-transparent'
          }`}
        >
          {switchingSite === 'street_plaza' ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Snowflake className="w-3.5 h-3.5 text-sky-200" />
          )}
          <span>Улица · Зима (Снег)</span>
        </button>

        <button
          type="button"
          onClick={() => handleSiteClick('campus_hall')}
          disabled={switchingSite !== null}
          className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg text-xs font-semibold transition-all whitespace-nowrap ${
            activeSiteId === 'campus_hall'
              ? 'bg-gradient-to-r from-violet-600/90 to-fuchsia-600/80 text-white shadow-glowViolet border border-violet-300/40'
              : 'text-slate-400 hover:text-slate-100 hover:bg-slate-800/70 border border-transparent'
          }`}
        >
          {switchingSite === 'campus_hall' ? (
            <Loader2 className="w-3.5 h-3.5 animate-spin" />
          ) : (
            <Building2 className="w-3.5 h-3.5 text-violet-200" />
          )}
          <span>Кампус · Пылесос</span>
        </button>
      </div>

      {/* Center-Right: Lighting + Mode + Battery */}
      <div className="flex items-center gap-1.5 shrink-0">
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
                onClick={() => void switchLighting(id)}
                className={`inline-flex items-center gap-1 px-2 py-1 rounded-md text-[11px] font-medium transition-colors whitespace-nowrap ${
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
                <span className="hidden xl:inline">{LIGHTING_META[id].short}</span>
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
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-emerald-500/15 hover:bg-emerald-500/25 border border-emerald-400/45 text-emerald-200 text-xs font-semibold transition-colors whitespace-nowrap"
          >
            <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse shrink-0" />
            <Box className="w-3.5 h-3.5 text-emerald-300 shrink-0" />
            <span>Isaac Sim 3D • Онлайн</span>
          </button>
        ) : systemStatus.isaac_starting ? (
          <div
            title="Ожидание готовности NVIDIA Isaac Sim 6.1 (:8227) — автопереключение произойдёт автоматически"
            className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-amber-500/15 border border-amber-400/45 text-amber-200 text-xs font-semibold whitespace-nowrap"
          >
            <Loader2 className="w-3.5 h-3.5 text-amber-300 animate-spin shrink-0" />
            <span>Isaac Sim запускается...</span>
          </div>
        ) : null}

        {/* Mode dropdown */}
        <div className="relative">
          <button
            type="button"
            disabled={switchingMode}
            onClick={() => setModeMenuOpen((v) => !v)}
            className={`inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg border text-xs font-semibold transition-colors whitespace-nowrap ${
              systemStatus.active_mode === 'isaac'
                ? 'bg-emerald-500/15 border-emerald-400/45 text-emerald-200'
                : systemStatus.active_mode === 'real_cleanbot'
                  ? 'bg-violet-500/15 border-violet-400/45 text-violet-200'
                  : 'bg-cyan-500/10 border-cyan-500/35 text-cyan-100 hover:bg-cyan-500/20'
            }`}
          >
            {switchingMode ? (
              <Loader2 className="w-3.5 h-3.5 animate-spin" />
            ) : (
              <Cpu className="w-3.5 h-3.5" />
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
          className={`inline-flex items-center gap-1 px-2 py-1.5 rounded-lg border text-xs font-mono-num font-semibold whitespace-nowrap ${batteryTone}`}
        >
          <BatteryIcon className="w-3.5 h-3.5" />
          <span>{batteryPct}%</span>
        </div>
      </div>

      {/* Right: Demo Drawer Button + Tactile Red E-STOP */}
      <div className="flex items-center gap-2 shrink-0">
        <button
          type="button"
          onClick={() => setDemoDrawerOpen(true)}
          className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-gradient-to-r from-cyan-600 to-sky-600 hover:from-cyan-500 hover:to-sky-500 text-white text-xs font-semibold border border-cyan-300/35 shadow-glowCyan transition-all whitespace-nowrap"
        >
          <Sparkles className="w-3.5 h-3.5" />
          <span>Демо в 1 клик</span>
        </button>

        {estopActive ? (
          <div className="flex items-center gap-1.5">
            <div className="estop-switch-latched inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg text-white text-xs font-extrabold tracking-wider animate-pulse whitespace-nowrap">
              <OctagonAlert className="w-4 h-4" />
              <span>E-STOP</span>
            </div>
            <button
              type="button"
              onClick={() => void clearEstop()}
              className="inline-flex items-center gap-1 px-2.5 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-semibold border border-emerald-300/40 shadow-glowEmerald transition-all whitespace-nowrap"
            >
              <RotateCcw className="w-3.5 h-3.5" />
              <span>Сброс</span>
            </button>
          </div>
        ) : (
          <button
            type="button"
            onClick={() => void triggerEstop()}
            title="Аварийная остановка (E-STOP): мгновенно останавливает DriveBase и блокирует навесной агрегат"
            className="estop-switch inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg text-white text-xs font-extrabold tracking-wider transition-all active:scale-95 whitespace-nowrap"
          >
            <OctagonAlert className="w-4 h-4" />
            <span>E-STOP</span>
          </button>
        )}
      </div>
    </header>
  );
};
