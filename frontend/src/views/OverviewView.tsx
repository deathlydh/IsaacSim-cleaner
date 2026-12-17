import React, { useState } from 'react';
import {
  BatteryCharging,
  Eye,
  Flame,
  Home,
  LayoutGrid,
  Loader2,
  Map as MapIcon,
  Pause,
  Play,
  Snowflake,
  Square,
  Trash2,
} from 'lucide-react';
import { api } from '../api/client';
import { DEFAULT_MAP_LAYERS, SiteMapCanvas } from '../components/SiteMapCanvas';
import { MissionStateBadge } from '../components/StatusBadges';
import { ThreeModuleWidget } from '../components/ThreeModuleWidget';
import { formatTimestamp } from '../constants/cleaner';
import { useApp } from '../context/AppContext';

export const OverviewView: React.FC = () => {
  const {
    telemetry,
    activeSiteId,
    activeAttachment,
    activeLighting,
    mapData,
    zones,
    incidents,
    events,
    setActiveView,
    startQuickMission,
    toggleSensorHeater,
    openIncidentLightbox,
    pushToast,
    refreshMissions,
    refreshStatus,
  } = useApp();

  const [busyCmd, setBusyCmd] = useState<string | null>(null);
  const [missionScope, setMissionScope] = useState<'single' | 'all'>('single');

  const isWinter = activeAttachment === 'snow_plow_auger';
  const isStreetPlaza = activeSiteId === 'street_plaza';
  const primaryZoneId = isStreetPlaza ? 'E1' : 'V1';
  const allSiteZoneIds =
    zones.length > 0
      ? zones.map((z) => z.id)
      : isStreetPlaza
        ? ['E1', 'S1', 'G1', 'P1']
        : ['V1', 'A1', 'K1', 'C1'];
  const missionId = telemetry.mission_id;
  const state = telemetry.mission_state;
  const isIdle = ['idle', 'created', 'awaiting_manual_start', 'cancelled', 'completed_success', 'completed_with_warnings', 'completed_with_error'].includes(state);
  const isPaused = state === 'paused';

  const runCmd = async (key: string, fn: () => Promise<unknown>, okMsg: string) => {
    setBusyCmd(key);
    try {
      await fn();
      pushToast({ type: 'success', title: okMsg });
      void refreshMissions();
      void refreshStatus();
    } catch (err) {
      pushToast({
        type: 'error',
        title: `Ошибка: ${okMsg}`,
        detail: err instanceof Error ? err.message : 'Нет ответа от сервера',
      });
    } finally {
      setBusyCmd(null);
    }
  };

  const occlusion = Math.round(telemetry.resources.sensor_occlusion_pct);
  const fouled = telemetry.robot.modules.perception_snow_fouled || occlusion >= 45;
  const augerLoadPct = Math.max(
    0,
    Math.min(
      100,
      telemetry.robot.auger_load_pct !== undefined
        ? telemetry.robot.auger_load_pct
        : telemetry.resources.blade_snow_load_pct
    )
  );

  return (
    <div className="space-y-4">
      {/* Header strip + quick mission actions */}
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div>
          <div className="flex items-center gap-2.5 flex-wrap">
            <h1 className="text-lg font-bold text-white tracking-tight">
              Обзор смены · {activeSiteId === 'street_plaza' ? 'Улица · Зима (Снег)' : 'Кампус · Пылесос'}
            </h1>
            <MissionStateBadge
              state={telemetry.mission_state}
              labelOverride={telemetry.mission_state_ru}
            />
          </div>
          <p className="text-xs text-slate-400 mt-0.5">
            {mapData.site.name} • Миссия {missionId ? `#${missionId}` : 'не запущена'}
          </p>
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          {isIdle ? (
            <>
              <div
                className="inline-flex items-center rounded-xl bg-[#0A1120] border border-slate-700/90 p-0.5"
                role="group"
                aria-label="Выбор объёма уборки"
              >
                <button
                  type="button"
                  onClick={() => setMissionScope('single')}
                  className={`px-2.5 py-1.5 rounded-lg text-[11px] font-semibold transition-all whitespace-nowrap ${
                    missionScope === 'single'
                      ? 'bg-cyan-500/20 text-cyan-100 border border-cyan-400/50 shadow-sm'
                      : 'text-slate-400 hover:text-slate-200 border border-transparent'
                  }`}
                >
                  {isStreetPlaza ? 'Зона E1 (быстрая 100% змейка)' : 'Зона V1 (быстро)'}
                </button>
                <button
                  type="button"
                  onClick={() => setMissionScope('all')}
                  className={`px-2.5 py-1.5 rounded-lg text-[11px] font-semibold transition-all whitespace-nowrap ${
                    missionScope === 'all'
                      ? 'bg-cyan-500/20 text-cyan-100 border border-cyan-400/50 shadow-sm'
                      : 'text-slate-400 hover:text-slate-200 border border-transparent'
                  }`}
                >
                  {isStreetPlaza ? 'Вся площадь (4 зоны)' : 'Весь холл'}
                </button>
              </div>

              <button
                type="button"
                disabled={busyCmd !== null}
                onClick={() => {
                  if (missionId && (state === 'created' || state === 'awaiting_manual_start')) {
                    void runCmd('start', () => api.startMission(missionId), 'Миссия запущена');
                  } else {
                    setBusyCmd('start');
                    const selectedZoneIds =
                      missionScope === 'single' ? [primaryZoneId] : allSiteZoneIds;
                    void startQuickMission({ zoneIds: selectedZoneIds }).finally(() =>
                      setBusyCmd(null)
                    );
                  }
                }}
                className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-xs font-bold shadow-glowEmerald transition-all"
              >
                {busyCmd === 'start' ? (
                  <Loader2 className="w-3.5 h-3.5 animate-spin" />
                ) : (
                  <Play className="w-3.5 h-3.5 fill-current" />
                )}
                <span>Запустить уборку</span>
              </button>
            </>
          ) : isPaused ? (
            <button
              type="button"
              disabled={busyCmd !== null || !missionId}
              onClick={() =>
                missionId &&
                void runCmd('resume', () => api.resumeMission(missionId), 'Уборка продолжена')
              }
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-50 text-white text-xs font-bold"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              <span>Продолжить</span>
            </button>
          ) : (
            <button
              type="button"
              disabled={busyCmd !== null || !missionId}
              onClick={() =>
                missionId &&
                void runCmd('pause', () => api.pauseMission(missionId), 'Уборка на паузе')
              }
              className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-amber-600/90 hover:bg-amber-500 disabled:opacity-50 text-white text-xs font-semibold"
            >
              <Pause className="w-3.5 h-3.5" />
              <span>Пауза</span>
            </button>
          )}

          {missionId && !isIdle && (
            <>
              <button
                type="button"
                disabled={busyCmd !== null}
                onClick={() =>
                  void runCmd(
                    'dock',
                    () => api.returnMissionToStation(missionId),
                    'Команда возврата на станцию отправлена'
                  )
                }
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-cyan-600/20 hover:bg-cyan-600/30 border border-cyan-400/40 text-cyan-100 text-xs font-semibold"
              >
                <Home className="w-3.5 h-3.5" />
                <span>На станцию</span>
              </button>

              <button
                type="button"
                disabled={busyCmd !== null}
                onClick={() =>
                  void runCmd('cancel', () => api.cancelMission(missionId), 'Миссия отменена')
                }
                className="inline-flex items-center gap-1.5 px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 text-xs font-semibold"
              >
                <Square className="w-3.5 h-3.5" />
                <span>Отменить</span>
              </button>
            </>
          )}
        </div>
      </div>

      {/* Live 3-Module Sim-to-Real Architecture Widget */}
      <ThreeModuleWidget />

      {/* 4 Primary KPI Cards */}
      <div className="grid grid-cols-1 sm:grid-cols-2 xl:grid-cols-4 gap-3">
        {/* KPI 1: Battery */}
        <div className="scada-card rounded-2xl p-4 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-400">Батарея DriveBase</span>
            <BatteryCharging
              className={`w-4 h-4 ${
                telemetry.resources.charging
                  ? 'text-emerald-400'
                  : telemetry.resources.battery_pct <= 20
                    ? 'text-red-400'
                    : 'text-cyan-400'
              }`}
            />
          </div>
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-2xl font-extrabold font-mono-num text-white">
              {Math.round(telemetry.resources.battery_pct)}%
            </span>
            <span className="text-xs font-mono-num text-slate-400">
              {telemetry.resources.voltage_v.toFixed(1)} В · ~{Math.round(telemetry.resources.remaining_min)} мин
            </span>
          </div>
          <div className="h-2 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
            <div
              className={`h-full transition-all duration-300 ${
                telemetry.resources.battery_pct <= 20
                  ? 'bg-red-500'
                  : telemetry.resources.charging
                    ? 'bg-emerald-400'
                    : 'bg-cyan-400'
              }`}
              style={{ width: `${Math.min(100, Math.max(0, telemetry.resources.battery_pct))}%` }}
            />
          </div>
          <div className="text-[11px] text-slate-400 flex items-center justify-between">
            <span>Автовозврат ≤ 20%</span>
            <span className={telemetry.resources.charging ? 'text-emerald-300 font-semibold' : ''}>
              {telemetry.resources.charging
                ? 'Зарядка на станции'
                : telemetry.robot.docked
                  ? 'На док-станции'
                  : 'В работе'}
            </span>
          </div>
        </div>

        {/* KPI 2: Snow cleared (winter) OR Hopper fill (campus) */}
        {isWinter ? (
          <div className="scada-card rounded-2xl p-4 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-400">Убрано снега (Отвал/Шнек)</span>
              <Snowflake className="w-4 h-4 text-sky-300" />
            </div>
            <div className="flex items-baseline justify-between gap-2">
              <span className="text-2xl font-extrabold font-mono-num text-white">
                {telemetry.resources.snow_cleared_m3.toFixed(1)}{' '}
                <span className="text-sm font-semibold text-sky-300">м³</span>
              </span>
              <span className="text-xs font-mono-num text-slate-300">
                {Math.round(telemetry.resources.snow_pushed_kg)} кг
              </span>
            </div>
            <div className="h-2 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
              <div
                className={`h-full transition-all duration-300 ${
                  augerLoadPct > 85
                    ? 'bg-red-500'
                    : augerLoadPct >= 65
                      ? 'bg-amber-400'
                      : 'bg-gradient-to-r from-sky-400 to-violet-400'
                }`}
                style={{ width: `${Math.min(100, augerLoadPct)}%` }}
              />
            </div>
            <div className="text-[11px] text-slate-400 flex items-center justify-between">
              <span>Нагрузка шнека / отвала</span>
              <span
                className={`font-mono-num ${
                  augerLoadPct > 85
                    ? 'text-red-300 font-bold'
                    : augerLoadPct >= 65
                      ? 'text-amber-300 font-semibold'
                      : 'text-slate-200'
                }`}
              >
                {Math.round(augerLoadPct)}%
              </span>
            </div>
          </div>
        ) : (
          <div className="scada-card rounded-2xl p-4 space-y-2.5">
            <div className="flex items-center justify-between">
              <span className="text-xs font-semibold text-slate-400">Бункер пылесоса (35 л)</span>
              <Trash2 className="w-4 h-4 text-violet-300" />
            </div>
            <div className="flex items-baseline justify-between gap-2">
              <span className="text-2xl font-extrabold font-mono-num text-white">
                {Math.round(telemetry.resources.hopper_fill_pct)}%
              </span>
              <span className="text-xs font-mono-num text-slate-300">
                {telemetry.resources.hopper_collected_kg.toFixed(2)} кг
              </span>
            </div>
            <div className="h-2 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
              <div
                className={`h-full transition-all duration-300 ${
                  telemetry.resources.hopper_fill_pct >= 90 ? 'bg-amber-400' : 'bg-violet-400'
                }`}
                style={{ width: `${Math.min(100, telemetry.resources.hopper_fill_pct)}%` }}
              />
            </div>
            <div className="text-[11px] text-slate-400 flex items-center justify-between">
              <span>Автосброс на базе ≥ 95%</span>
              <span className="text-violet-300">Сухой вакуум</span>
            </div>
          </div>
        )}

        {/* KPI 3: Sensor Occlusion + Heater status */}
        <div
          className={`scada-card rounded-2xl p-4 space-y-2.5 ${
            fouled ? 'border-rose-500/60 shadow-glowRed' : ''
          }`}
        >
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-400">Залепление датчиков CV</span>
            <Eye className={`w-4 h-4 ${fouled ? 'text-rose-400 animate-pulse' : 'text-emerald-400'}`} />
          </div>
          <div className="flex items-baseline justify-between gap-2">
            <span
              className={`text-2xl font-extrabold font-mono-num ${
                fouled ? 'text-rose-300' : 'text-white'
              }`}
            >
              {occlusion}%
            </span>
            <button
              type="button"
              onClick={() => void toggleSensorHeater(!telemetry.resources.sensor_heater_active)}
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md border text-[11px] font-semibold transition-colors ${
                telemetry.resources.sensor_heater_active
                  ? 'bg-amber-500/25 border-amber-400/55 text-amber-100'
                  : 'bg-slate-800 hover:bg-slate-700 border-slate-700 text-slate-300'
              }`}
            >
              <Flame className="w-3 h-3 text-amber-300" />
              <span>{telemetry.resources.sensor_heater_active ? 'Обогрев ВКЛ' : 'Обогрев ВЫКЛ'}</span>
            </button>
          </div>
          <div className="relative h-2 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
            <div
              className={`h-full transition-all duration-300 ${
                fouled ? 'bg-rose-500' : occlusion >= 25 ? 'bg-amber-400' : 'bg-emerald-400'
              }`}
              style={{ width: `${Math.min(100, occlusion)}%` }}
            />
            <div className="absolute top-0 bottom-0 w-0.5 bg-red-300/80" style={{ left: '45%' }} />
          </div>
          <div className="text-[11px] text-slate-400 flex items-center justify-between">
            <span>Порог оттайки: 45%</span>
            <span className={fouled ? 'text-rose-300 font-semibold' : 'text-emerald-300'}>
              {fouled ? 'Оптика залеплена' : 'Оптика чистая'}
            </span>
          </div>
        </div>

        {/* KPI 4: Area Coverage */}
        <div className="scada-card rounded-2xl p-4 space-y-2.5">
          <div className="flex items-center justify-between">
            <span className="text-xs font-semibold text-slate-400">Покрытие площади</span>
            <LayoutGrid className="w-4 h-4 text-emerald-400" />
          </div>
          <div className="flex items-baseline justify-between gap-2">
            <span className="text-2xl font-extrabold font-mono-num text-white">
              {telemetry.coverage.coverage_pct.toFixed(1)}%
            </span>
            <span className="text-xs font-mono-num text-slate-300">
              {telemetry.coverage.cleaned_area_m2.toFixed(0)} / {telemetry.coverage.total_area_m2.toFixed(0)} м²
            </span>
          </div>
          <div className="h-2 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
            <div
              className="h-full bg-gradient-to-r from-cyan-400 to-emerald-400 transition-all duration-300"
              style={{ width: `${Math.min(100, telemetry.coverage.coverage_pct)}%` }}
            />
          </div>
          <div className="text-[11px] text-slate-400 flex items-center justify-between">
            <span className="font-mono-num">
              Клеток: {telemetry.coverage.cleaned_cells} / {telemetry.coverage.total_cells || '—'}
            </span>
            <span>
              Зона: <strong className="text-cyan-300">{telemetry.coverage.current_zone_id ?? '—'}</strong>
            </span>
          </div>
        </div>
      </div>

      {/* Bottom Row: Expanded 60 FPS Canvas Map + Recent Events Feed */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <div className="xl:col-span-8 scada-card rounded-2xl p-3.5 flex flex-col gap-2.5">
          <div className="flex items-center justify-between gap-2">
            <div className="flex items-center gap-2">
              <MapIcon className="w-4 h-4 text-cyan-400" />
              <h3 className="text-xs font-bold uppercase tracking-wider text-slate-200">
                Оперативная карта покрытия (60 FPS)
              </h3>
            </div>
            <button
              type="button"
              onClick={() => setActiveView('map')}
              className="text-xs font-semibold text-cyan-300 hover:text-cyan-200"
            >
              Открыть карту на весь экран →
            </button>
          </div>
          <div className="h-[480px] xl:h-[540px] 2xl:h-[620px]">
            <SiteMapCanvas
              mapData={mapData}
              telemetry={telemetry}
              incidents={incidents}
              lighting={activeLighting}
              layers={DEFAULT_MAP_LAYERS}
              onSelectIncident={openIncidentLightbox}
              onSelectTarget={(_target, linked) => {
                if (linked) openIncidentLightbox(linked);
                else setActiveView('map');
              }}
              onSelectZone={() => setActiveView('map')}
            />
          </div>
        </div>

        <div className="xl:col-span-4 scada-card rounded-2xl p-3.5 flex flex-col gap-2.5">
          <div className="flex items-center justify-between gap-2">
            <h3 className="text-xs font-bold uppercase tracking-wider text-slate-200">
              Журнал событий (WS в реальном времени)
            </h3>
            <span className="text-[11px] font-mono-num text-slate-400">
              Записей: {events.length}
            </span>
          </div>
          <div className="h-[480px] xl:h-[540px] 2xl:h-[620px] overflow-y-auto space-y-1.5 pr-1">
            {events.length === 0 ? (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                События появятся после запуска уборки или демо-сценария.
              </div>
            ) : (
              events.slice(0, 30).map((ev) => {
                const dotColor =
                  ev.severity === 'critical' || ev.severity === 'error'
                    ? 'bg-red-400'
                    : ev.severity === 'warning'
                      ? 'bg-amber-400'
                      : ev.severity === 'success'
                        ? 'bg-emerald-400'
                        : 'bg-cyan-400';
                return (
                  <div
                    key={ev.id}
                    className="rounded-lg bg-[#0A1120] border border-slate-800/85 px-2.5 py-2 flex items-start gap-2"
                  >
                    <span className={`w-1.5 h-1.5 rounded-full mt-1.5 shrink-0 ${dotColor}`} />
                    <div className="min-w-0 flex-1">
                      <div className="flex items-center justify-between gap-2">
                        <span className="font-mono text-[10px] font-semibold text-slate-400 truncate">
                          {ev.code}
                          {ev.zone_id ? ` · ${ev.zone_id}` : ''}
                        </span>
                        <span className="font-mono-num text-[10px] text-slate-500 shrink-0">
                          {formatTimestamp(ev.created_at)}
                        </span>
                      </div>
                      <div className="text-xs text-slate-200 leading-snug mt-0.5">
                        {ev.message}
                      </div>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>
      </div>
    </div>
  );
};
