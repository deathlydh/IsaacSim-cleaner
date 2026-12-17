import React, { useCallback, useEffect, useState } from 'react';
import {
  Activity,
  ArrowDown,
  ArrowLeft,
  ArrowRight,
  ArrowUp,
  Cpu,
  Download,
  FileJson,
  Flame,
  Gamepad2,
  Gauge,
  Home,
  OctagonAlert,
  Pause,
  Play,
  RefreshCw,
  RotateCcw,
  RotateCw,
  ShieldCheck,
  ShieldOff,
  Snowflake,
  Square,
  Wind,
} from 'lucide-react';
import { api } from '../api/client';
import { CameraFeed } from '../components/CameraFeed';
import { MissionStateBadge } from '../components/StatusBadges';
import { ThreeModuleWidget } from '../components/ThreeModuleWidget';
import {
  CAMPUS_MODES,
  CLEANING_MODE_META,
  WINTER_MODES,
} from '../constants/cleaner';
import { useApp } from '../context/AppContext';
import type { CleaningMode, MissionBlackboxSummary } from '../types/api';

const SAFETY_EVENT_LABELS: Record<string, string> = {
  estop: 'E-STOP',
  watchdog: 'Watchdog',
  chute_safety_override: 'Автоотворот жёлоба',
  deep_snow_wall: 'Завал >0.8 м',
  crowd: 'Толпа',
};

function formatBytes(bytes: number): string {
  if (bytes <= 0) return '0 Б';
  if (bytes < 1024) return `${bytes} Б`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} КБ`;
  return `${(bytes / (1024 * 1024)).toFixed(2)} МБ`;
}

export const ActiveOperationView: React.FC = () => {
  const {
    telemetry,
    systemStatus,
    missions,
    activeAttachment,
    toggleSensorHeater,
    triggerEstop,
    clearEstop,
    startQuickMission,
    pushToast,
    refreshMissions,
    refreshStatus,
  } = useApp();

  const [chuteDraft, setChuteDraft] = useState<number>(Math.round(telemetry.robot.chute_angle_deg));
  const [keyboardArmed, setKeyboardArmed] = useState(false);
  const [activeKey, setActiveKey] = useState<string | null>(null);
  const [busyMode, setBusyMode] = useState<string | null>(null);
  const [blackboxSummary, setBlackboxSummary] = useState<MissionBlackboxSummary | null>(null);
  const [blackboxLoading, setBlackboxLoading] = useState(false);

  const blackboxMissionId =
    telemetry.mission_id ??
    systemStatus.active_mission_id ??
    (missions.length > 0 ? missions[0].id : null);

  const loadBlackboxSummary = useCallback(async (id: number | null) => {
    if (id === null) {
      setBlackboxSummary(null);
      return;
    }
    setBlackboxLoading(true);
    try {
      const summary = await api.getMissionBlackbox(id);
      setBlackboxSummary(summary);
    } catch {
      // Keep last known summary or empty state when endpoint/mission not yet populated
      setBlackboxSummary((prev) => (prev && prev.mission_id === id ? prev : null));
    } finally {
      setBlackboxLoading(false);
    }
  }, []);

  useEffect(() => {
    void loadBlackboxSummary(blackboxMissionId);
    if (blackboxMissionId === null) return;
    const t = window.setInterval(() => {
      void loadBlackboxSummary(blackboxMissionId);
    }, 3500);
    return () => window.clearInterval(t);
  }, [blackboxMissionId, loadBlackboxSummary]);

  useEffect(() => {
    setChuteDraft(Math.round(telemetry.robot.chute_angle_deg));
  }, [telemetry.robot.chute_angle_deg]);

  const isWinter = activeAttachment === 'snow_plow_auger';
  const availableModes = isWinter ? WINTER_MODES : CAMPUS_MODES;
  const missionId = telemetry.mission_id;
  const isIdle = ['idle', 'created', 'awaiting_manual_start', 'cancelled', 'completed_success', 'completed_with_warnings', 'completed_with_error'].includes(
    telemetry.mission_state
  );
  const isPaused = telemetry.mission_state === 'paused';

  const handleSetCleaningMode = async (mode: CleaningMode, angleOverride?: number) => {
    setBusyMode(mode);
    try {
      await api.setCleaningMode({
        mode,
        chute_angle_deg: isWinter ? angleOverride ?? chuteDraft : undefined,
      });
      pushToast({
        type: 'success',
        title: `Режим модуля: ${CLEANING_MODE_META[mode].ru}`,
        detail: isWinter ? `Угол желоба выброса: ${angleOverride ?? chuteDraft}°` : undefined,
      });
    } catch (err) {
      pushToast({
        type: 'error',
        title: 'Ошибка переключения режима модуля',
        detail: err instanceof Error ? err.message : 'Нет ответа от сервера',
      });
    } finally {
      setBusyMode(null);
    }
  };

  const handleApplyChute = async (angle: number) => {
    setChuteDraft(angle);
    try {
      await api.setCleaningMode({
        mode: telemetry.robot.cleaning_mode,
        chute_angle_deg: angle,
      });
    } catch {
      // silent during drag, toast on error if needed
    }
  };

  const sendTeleop = useCallback(
    async (vx: number, vy: number, wz: number, keyLabel: string) => {
      if (telemetry.robot.estop_active) {
        pushToast({
          type: 'warning',
          title: 'Teleop заблокирован (E-STOP)',
          detail: 'Сбросьте защёлку E-STOP перед ручным управлением.',
        });
        return;
      }
      setActiveKey(keyLabel);
      try {
        await api.sendTeleop({ vx, vy, wz, duration_s: 0.4 });
      } catch (err) {
        pushToast({
          type: 'warning',
          title: 'Команда Teleop отклонена',
          detail: err instanceof Error ? err.message : 'Поставьте миссию на паузу',
        });
      } finally {
        window.setTimeout(() => setActiveKey(null), 220);
      }
    },
    [pushToast, telemetry.robot.estop_active]
  );

  // WASD / QE / Space keyboard capture when armed
  useEffect(() => {
    if (!keyboardArmed) return;
    const onKeyDown = (e: KeyboardEvent) => {
      const target = e.target as HTMLElement | null;
      if (target && ['INPUT', 'TEXTAREA', 'SELECT'].includes(target.tagName)) return;
      const k = e.key.toLowerCase();
      if (k === 'w' || k === 'ц' || e.key === 'ArrowUp') {
        e.preventDefault();
        void sendTeleop(0.45, 0, 0, 'W');
      } else if (k === 's' || k === 'ы' || e.key === 'ArrowDown') {
        e.preventDefault();
        void sendTeleop(-0.35, 0, 0, 'S');
      } else if (k === 'a' || k === 'ф' || e.key === 'ArrowLeft') {
        e.preventDefault();
        void sendTeleop(0, 0, 0.75, 'A');
      } else if (k === 'd' || k === 'в' || e.key === 'ArrowRight') {
        e.preventDefault();
        void sendTeleop(0, 0, -0.75, 'D');
      } else if (k === 'q' || k === 'й') {
        e.preventDefault();
        void sendTeleop(0.25, 0, 0.65, 'Q');
      } else if (k === 'e' || k === 'у') {
        e.preventDefault();
        void sendTeleop(0.25, 0, -0.65, 'E');
      } else if (e.key === ' ') {
        e.preventDefault();
        void sendTeleop(0, 0, 0, 'STOP');
      }
    };
    window.addEventListener('keydown', onKeyDown);
    return () => window.removeEventListener('keydown', onKeyDown);
  }, [keyboardArmed, sendTeleop]);

  const occlusion = Math.round(telemetry.resources.sensor_occlusion_pct);
  const watchdogOk = telemetry.robot.watchdog_ok;
  const watchdogAgeMs = Math.round(telemetry.robot.watchdog_age_ms);
  const wheelSlipPct = Math.max(0, Math.min(100, telemetry.robot.wheel_slip_pct));
  const cvBackendRaw =
    telemetry.cv.backend_active ||
    telemetry.cv.engine ||
    systemStatus.cv_backend_active ||
    'opencv_pixel_v1';
  const isOnnxActive = cvBackendRaw.toLowerCase().includes('onnx');

  const isViewingActiveMission =
    blackboxMissionId !== null &&
    (blackboxMissionId === telemetry.mission_id ||
      blackboxMissionId === systemStatus.active_mission_id);
  const liveBlackboxFrames = isViewingActiveMission
    ? Math.max(telemetry.robot.blackbox_frames, systemStatus.blackbox_frames)
    : 0;
  const totalBlackboxFrames = Math.max(
    liveBlackboxFrames,
    blackboxSummary?.total_frames ?? 0
  );
  const blackboxDownloadReady =
    blackboxMissionId !== null &&
    Boolean(blackboxSummary?.exists || totalBlackboxFrames > 0);
  const blackboxDownloadUrl =
    blackboxMissionId !== null
      ? blackboxSummary?.download_url || api.getMissionBlackboxDownloadUrl(blackboxMissionId)
      : '';
  const safetyCountsEntries = Object.entries(
    blackboxSummary?.safety_event_counts ?? {}
  ).filter(([, count]) => count > 0);

  return (
    <div className="space-y-4">
      {/* Header + Mission quick controls */}
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-center gap-2.5 flex-wrap">
          <h1 className="text-lg font-bold text-white tracking-tight">
            Активная уборка · Камеры, навесной модуль и Teleop
          </h1>
          <MissionStateBadge
            state={telemetry.mission_state}
            labelOverride={telemetry.mission_state_ru}
          />
        </div>

        <div className="flex items-center gap-2 flex-wrap">
          {isIdle ? (
            <button
              type="button"
              onClick={() => void startQuickMission()}
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              <span>Старт миссии</span>
            </button>
          ) : isPaused ? (
            <button
              type="button"
              onClick={() =>
                missionId &&
                void api.resumeMission(missionId).then(() => {
                  void refreshMissions();
                  void refreshStatus();
                })
              }
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              <span>Продолжить</span>
            </button>
          ) : (
            <button
              type="button"
              onClick={() =>
                missionId &&
                void api.pauseMission(missionId).then(() => {
                  void refreshMissions();
                  void refreshStatus();
                })
              }
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-amber-600 hover:bg-amber-500 text-white text-xs font-semibold"
            >
              <Pause className="w-3.5 h-3.5" />
              <span>Пауза</span>
            </button>
          )}

          {missionId && !isIdle && (
            <button
              type="button"
              onClick={() =>
                void api.returnMissionToStation(missionId).then(() => {
                  pushToast({ type: 'info', title: 'Робот направлен на станцию обслуживания' });
                })
              }
              className="inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-cyan-600/20 hover:bg-cyan-600/30 border border-cyan-400/40 text-cyan-100 text-xs font-semibold"
            >
              <Home className="w-3.5 h-3.5" />
              <span>На станцию</span>
            </button>
          )}
        </div>
      </div>

      {/* Compact 3-module interlock strip */}
      <ThreeModuleWidget compact />

      {/* Main 2-column layout: Live Camera + CV strip on left, Attachment + Teleop on right */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Left: Live Camera & CV Telemetry */}
        <div className="xl:col-span-7 space-y-3">
          <CameraFeed />

          {/* CV & Sim-to-Real Telemetry Strip */}
          <div className="scada-card rounded-xl p-3.5 space-y-2.5">
            <div className="grid grid-cols-2 sm:grid-cols-4 gap-2.5">
              <div className="rounded-lg bg-[#0A1120] border border-slate-800 px-3 py-2">
                <div className="text-[10px] text-slate-400">Оценка чистоты CV</div>
                <div className="font-mono-num text-base font-bold text-emerald-300 mt-0.5">
                  {Math.round(telemetry.cv.last_cleanliness_score)}%
                </div>
              </div>
              <div className="rounded-lg bg-[#0A1120] border border-slate-800 px-3 py-2">
                <div className="text-[10px] text-slate-400">Залепление оптики</div>
                <div
                  className={`font-mono-num text-base font-bold mt-0.5 ${
                    occlusion >= 45 ? 'text-rose-400' : occlusion >= 25 ? 'text-amber-300' : 'text-cyan-300'
                  }`}
                >
                  {occlusion}%
                </div>
              </div>
              <div className="rounded-lg bg-[#0A1120] border border-slate-800 px-3 py-2">
                <div className="text-[10px] text-slate-400">Время кадра CV</div>
                <div className="font-mono-num text-base font-bold text-slate-100 mt-0.5">
                  {telemetry.cv.processing_ms.toFixed(1)} мс
                </div>
              </div>
              <div className="rounded-lg bg-[#0A1120] border border-slate-800 px-3 py-2">
                <div className="text-[10px] text-slate-400">Детекций в кадре</div>
                <div className="font-mono-num text-base font-bold text-violet-300 mt-0.5">
                  {telemetry.cv.active_detections}
                </div>
              </div>
            </div>

            {/* Sim-to-Real Safety & Diagnostics Row */}
            <div className="grid grid-cols-1 sm:grid-cols-3 gap-2.5 pt-1 border-t border-slate-800/80">
              {/* Watchdog 0.5s */}
              <div
                className={`rounded-lg px-3 py-2 border flex items-center justify-between gap-2 ${
                  watchdogOk
                    ? 'bg-[#0A1120] border-slate-800'
                    : 'bg-red-950/50 border-red-500/60'
                }`}
              >
                <div className="min-w-0">
                  <div className="text-[10px] text-slate-400 flex items-center gap-1">
                    {watchdogOk ? (
                      <ShieldCheck className="w-3 h-3 text-emerald-400 shrink-0" />
                    ) : (
                      <ShieldOff className="w-3 h-3 text-red-400 shrink-0 animate-pulse" />
                    )}
                    <span>Watchdog 0.5 с</span>
                  </div>
                  <div
                    className={`font-mono-num text-xs font-bold mt-0.5 ${
                      watchdogOk ? 'text-emerald-300' : 'text-red-300 animate-pulse'
                    }`}
                  >
                    {watchdogOk
                      ? `OK · ${watchdogAgeMs} мс`
                      : `STOP · ${watchdogAgeMs >= 500 ? `${watchdogAgeMs} мс` : '>500 мс'}`}
                  </div>
                </div>
                <span
                  className={`w-2 h-2 rounded-full shrink-0 ${
                    watchdogOk ? 'bg-emerald-400' : 'bg-red-500 animate-ping'
                  }`}
                />
              </div>

              {/* 4WD Wheel Slip */}
              <div className="rounded-lg bg-[#0A1120] border border-slate-800 px-3 py-2 space-y-1">
                <div className="flex items-center justify-between gap-1 text-[10px] text-slate-400">
                  <span className="inline-flex items-center gap-1">
                    <Gauge className="w-3 h-3 text-cyan-400 shrink-0" />
                    <span>Пробуксовка 4WD</span>
                  </span>
                  <span
                    className={`font-mono-num text-xs font-bold ${
                      wheelSlipPct > 25
                        ? 'text-red-300'
                        : wheelSlipPct > 15
                          ? 'text-amber-300'
                          : 'text-emerald-300'
                    }`}
                  >
                    {wheelSlipPct.toFixed(1)}%
                  </span>
                </div>
                <div className="h-1.5 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
                  <div
                    className={`h-full transition-all duration-200 ${
                      wheelSlipPct > 25
                        ? 'bg-red-500'
                        : wheelSlipPct > 15
                          ? 'bg-amber-400'
                          : 'bg-cyan-400'
                    }`}
                    style={{ width: `${Math.min(100, (wheelSlipPct / 45) * 100)}%` }}
                  />
                </div>
              </div>

              {/* Active CV Engine */}
              <div className="rounded-lg bg-[#0A1120] border border-slate-800 px-3 py-2 flex items-center justify-between gap-2">
                <div className="min-w-0">
                  <div className="text-[10px] text-slate-400 flex items-center gap-1">
                    <Cpu className="w-3 h-3 text-violet-400 shrink-0" />
                    <span>CV-движок</span>
                  </div>
                  <div
                    className={`text-xs font-bold mt-0.5 ${
                      isOnnxActive ? 'text-violet-200' : 'text-cyan-200'
                    }`}
                  >
                    {isOnnxActive ? 'ONNX YOLO' : 'OpenCV CPU'}
                  </div>
                </div>
                <span className="font-mono text-[9px] px-1.5 py-0.5 rounded bg-slate-900 border border-slate-700 text-slate-400 truncate max-w-[96px]">
                  {cvBackendRaw}
                </span>
              </div>
            </div>
          </div>

          {/* Mission Blackbox Card («Чёрный ящик миссии») */}
          <div className="scada-card rounded-xl p-3.5 space-y-2.5">
            <div className="flex items-center justify-between gap-2 flex-wrap">
              <div className="flex items-center gap-2 min-w-0">
                <FileJson className="w-4 h-4 text-cyan-400 shrink-0" />
                <div>
                  <h2 className="text-xs font-bold uppercase tracking-wider text-slate-200">
                    Чёрный ящик миссии
                  </h2>
                  <div className="text-[10px] text-slate-400 font-mono">
                    {blackboxMissionId !== null
                      ? `Миссия #${blackboxMissionId} · ${blackboxSummary?.file_name ?? `mission_${blackboxMissionId}.jsonl`}`
                      : 'Активная или последняя миссия не найдена'}
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-1.5">
                {blackboxMissionId !== null && (
                  <button
                    type="button"
                    disabled={blackboxLoading}
                    onClick={() => void loadBlackboxSummary(blackboxMissionId)}
                    title="Обновить сводку чёрного ящика"
                    className="p-1.5 rounded-lg bg-slate-800/90 hover:bg-slate-700 border border-slate-700 text-slate-300"
                  >
                    <RefreshCw className={`w-3.5 h-3.5 ${blackboxLoading ? 'animate-spin' : ''}`} />
                  </button>
                )}

                {blackboxDownloadReady ? (
                  <a
                    href={blackboxDownloadUrl}
                    download={blackboxSummary?.file_name ?? `mission_${blackboxMissionId}.jsonl`}
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-cyan-600/20 hover:bg-cyan-600/35 border border-cyan-400/45 text-cyan-100 text-xs font-semibold transition-colors"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>Скачать blackbox.jsonl</span>
                  </a>
                ) : (
                  <button
                    type="button"
                    disabled
                    title="Нет записанных кадров чёрного ящика — запустите миссию уборки"
                    className="inline-flex items-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-slate-900 border border-slate-800 text-slate-500 text-xs font-semibold cursor-not-allowed"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>Скачать blackbox.jsonl</span>
                  </button>
                )}
              </div>
            </div>

            <div className="grid grid-cols-3 gap-2">
              <div className="rounded-lg bg-[#0A1120] border border-slate-800 px-2.5 py-1.5">
                <div className="text-[10px] text-slate-400">Записано кадров</div>
                <div className="font-mono-num text-sm font-bold text-slate-100 mt-0.5">
                  {totalBlackboxFrames}
                </div>
              </div>
              <div className="rounded-lg bg-[#0A1120] border border-slate-800 px-2.5 py-1.5">
                <div className="text-[10px] text-slate-400">Событий безопасности</div>
                <div
                  className={`font-mono-num text-sm font-bold mt-0.5 ${
                    (blackboxSummary?.safety_events_count ?? 0) > 0
                      ? 'text-amber-300'
                      : 'text-emerald-300'
                  }`}
                >
                  {blackboxSummary?.safety_events_count ?? 0}
                </div>
              </div>
              <div className="rounded-lg bg-[#0A1120] border border-slate-800 px-2.5 py-1.5">
                <div className="text-[10px] text-slate-400">Размер NDJSON</div>
                <div className="font-mono-num text-sm font-bold text-cyan-200 mt-0.5">
                  {formatBytes(blackboxSummary?.size_bytes ?? 0)}
                </div>
              </div>
            </div>

            <div className="flex items-center justify-between gap-2 flex-wrap text-[10px] pt-0.5">
              {safetyCountsEntries.length > 0 ? (
                <div className="flex items-center gap-1.5 flex-wrap">
                  {safetyCountsEntries.map(([kind, count]) => (
                    <span
                      key={kind}
                      className="inline-flex items-center gap-1 px-1.5 py-0.5 rounded bg-amber-500/15 border border-amber-400/40 text-amber-200 font-mono-num"
                    >
                      <Activity className="w-2.5 h-2.5" />
                      <span>{SAFETY_EVENT_LABELS[kind] ?? kind}:</span>
                      <strong>{count}</strong>
                    </span>
                  ))}
                </div>
              ) : (
                <span className="text-slate-500">
                  {blackboxDownloadReady
                    ? 'Событий безопасности в журнале не зафиксировано (5 Гц телеметрия активна).'
                    : 'Запись 5 Гц телеметрии и событий безопасности начнётся автоматически при запуске миссии.'}
                </span>
              )}
            </div>
          </div>
        </div>

        {/* Right: Adaptive Attachment Controls + Interactive Teleop Pad */}
        <div className="xl:col-span-5 space-y-4">
          {/* Attachment Control Card */}
          <div className="scada-card rounded-2xl p-4 space-y-3.5 border-violet-500/30">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                {isWinter ? (
                  <Snowflake className="w-4 h-4 text-violet-300" />
                ) : (
                  <Wind className="w-4 h-4 text-violet-300" />
                )}
                <h2 className="text-xs font-bold uppercase tracking-wider text-violet-200">
                  {isWinter
                    ? 'Управление: Снегоотвал + Шнекоротор'
                    : 'Управление: Модуль пылесоса (35 л)'}
                </h2>
              </div>
              <span className="font-mono text-[10px] text-slate-400">
                {isWinter ? '0.92 м' : '0.76 м'}
              </span>
            </div>

            {/* Mode Buttons */}
            <div className={`grid gap-2 ${isWinter ? 'grid-cols-2 sm:grid-cols-4' : 'grid-cols-3'}`}>
              {availableModes.map((mode) => {
                const active = telemetry.robot.cleaning_mode === mode;
                return (
                  <button
                    key={mode}
                    type="button"
                    disabled={busyMode !== null}
                    onClick={() => void handleSetCleaningMode(mode)}
                    className={`px-2.5 py-2 rounded-xl border text-xs font-semibold transition-all text-center ${
                      active
                        ? 'bg-violet-600/30 border-violet-400 text-white shadow-glowViolet'
                        : 'bg-slate-900/90 hover:bg-slate-800 border-slate-800 text-slate-300'
                    }`}
                  >
                    {CLEANING_MODE_META[mode].short}
                  </button>
                );
              })}
            </div>

            {/* Winter-specific: Chute Angle Slider + Visual Compass + Sensor Heater */}
            {isWinter ? (
              <div className="space-y-3 pt-1">
                <div className="rounded-xl bg-[#0A1120] border border-slate-800 p-3 space-y-2.5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-200">
                      Угол желоба выброса снега
                    </span>
                    <span className="font-mono-num text-sm font-bold text-violet-300">
                      {chuteDraft > 0 ? `+${chuteDraft}°` : `${chuteDraft}°`}
                    </span>
                  </div>

                  {/* Interactive visual throw direction gauge */}
                  <div className="flex items-center gap-3">
                    <svg viewBox="0 0 90 54" className="w-24 h-14 shrink-0">
                      <path
                        d="M 10 46 A 35 35 0 0 1 80 46"
                        fill="none"
                        stroke="rgba(148,163,184,0.25)"
                        strokeWidth="3"
                        strokeDasharray="3 3"
                      />
                      {/* Robot nose base */}
                      <rect x="37" y="40" width="16" height="10" rx="2" fill="#4C1D95" stroke="#A78BFA" strokeWidth="1" />
                      {/* Throw direction ray */}
                      <g transform={`translate(45,44) rotate(${chuteDraft})`}>
                        <path d="M 0 0 L -7 -34 L 7 -34 Z" fill="rgba(139,92,246,0.32)" />
                        <line x1="0" y1="0" x2="0" y2="-36" stroke="#38BDF8" strokeWidth="2.5" strokeLinecap="round" />
                        <circle cx="0" cy="-36" r="3" fill="#E0F2FE" />
                      </g>
                    </svg>

                    <div className="flex-1 space-y-2">
                      <input
                        type="range"
                        min={-75}
                        max={75}
                        step={5}
                        value={chuteDraft}
                        onChange={(e) => setChuteDraft(Number(e.target.value))}
                        onMouseUp={() => void handleApplyChute(chuteDraft)}
                        onTouchEnd={() => void handleApplyChute(chuteDraft)}
                        onKeyUp={() => void handleApplyChute(chuteDraft)}
                        className="w-full accent-violet-500 cursor-pointer"
                        aria-label="Угол желоба выброса снега"
                      />
                      <div className="flex items-center justify-between gap-1">
                        {[-60, -30, 0, 30, 60].map((deg) => (
                          <button
                            key={deg}
                            type="button"
                            onClick={() => void handleApplyChute(deg)}
                            className={`px-1.5 py-0.5 rounded text-[10px] font-mono-num border ${
                              Math.abs(chuteDraft - deg) <= 3
                                ? 'bg-violet-600/35 border-violet-400 text-white'
                                : 'bg-slate-800/80 border-slate-700 text-slate-400 hover:text-slate-200'
                            }`}
                          >
                            {deg > 0 ? `+${deg}°` : `${deg}°`}
                          </button>
                        ))}
                      </div>
                    </div>
                  </div>
                </div>

                {/* Sensor De-icing Heater Toggle */}
                <button
                  type="button"
                  onClick={() => void toggleSensorHeater(!telemetry.resources.sensor_heater_active)}
                  className={`w-full flex items-center justify-between px-3.5 py-2.5 rounded-xl border text-xs font-semibold transition-all ${
                    telemetry.resources.sensor_heater_active
                      ? 'bg-amber-500/20 border-amber-400/55 text-amber-100 shadow-glowAmber'
                      : 'bg-slate-900 hover:bg-slate-800 border-slate-700 text-slate-200'
                  }`}
                >
                  <span className="inline-flex items-center gap-2">
                    <Flame className="w-4 h-4 text-amber-400" />
                    <span>Обогрев датчиков и оптики (De-icing)</span>
                  </span>
                  <span
                    className={`px-2 py-0.5 rounded text-[10px] font-bold ${
                      telemetry.resources.sensor_heater_active
                        ? 'bg-amber-500/30 text-amber-100'
                        : 'bg-slate-800 text-slate-400'
                    }`}
                  >
                    {telemetry.resources.sensor_heater_active ? 'ВКЛ' : 'ВЫКЛ'}
                  </span>
                </button>
              </div>
            ) : (
              /* Campus Vacuum Hopper Gauge */
              <div className="rounded-xl bg-[#0A1120] border border-slate-800 p-3 space-y-2">
                <div className="flex items-center justify-between text-xs">
                  <span className="text-slate-300 font-semibold">Заполнение бункера (35 л)</span>
                  <span className="font-mono-num font-bold text-violet-300">
                    {Math.round(telemetry.resources.hopper_fill_pct)}% ({telemetry.resources.hopper_collected_kg.toFixed(2)} кг)
                  </span>
                </div>
                <div className="relative h-2.5 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
                  <div
                    className={`h-full transition-all duration-300 ${
                      telemetry.resources.hopper_fill_pct >= 90
                        ? 'bg-amber-400'
                        : 'bg-gradient-to-r from-violet-500 to-fuchsia-400'
                    }`}
                    style={{ width: `${Math.min(100, telemetry.resources.hopper_fill_pct)}%` }}
                  />
                  <div className="absolute top-0 bottom-0 w-0.5 bg-amber-300" style={{ left: '95%' }} />
                </div>
                <div className="text-[11px] text-slate-400 flex justify-between">
                  <span>Щётки: {telemetry.robot.brushes_active ? 'Вращаются' : 'Стоп'}</span>
                  <span>Автосброс при ≥ 95%</span>
                </div>
              </div>
            )}
          </div>

          {/* Interactive Teleop Pad (WASD / QE + on-screen buttons + E-STOP) */}
          <div className="scada-card rounded-2xl p-4 space-y-3">
            <div className="flex items-center justify-between gap-2">
              <div className="flex items-center gap-2">
                <Gamepad2 className="w-4 h-4 text-cyan-400" />
                <h2 className="text-xs font-bold uppercase tracking-wider text-slate-200">
                  Ручное управление (Teleop WASD / QE)
                </h2>
              </div>
              <button
                type="button"
                onClick={() => setKeyboardArmed((v) => !v)}
                className={`px-2.5 py-1 rounded-lg border text-[11px] font-semibold transition-colors ${
                  keyboardArmed
                    ? 'bg-cyan-600/25 border-cyan-400 text-cyan-100'
                    : 'bg-slate-800 border-slate-700 text-slate-400 hover:text-slate-200'
                }`}
              >
                Клавиатура: {keyboardArmed ? 'ВКЛ' : 'ВЫКЛ'}
              </button>
            </div>

            <div className="grid grid-cols-3 gap-2 max-w-[270px] mx-auto">
              <button
                type="button"
                onClick={() => void sendTeleop(0.25, 0, 0.65, 'Q')}
                className={`h-11 rounded-xl border flex flex-col items-center justify-center text-xs font-semibold transition-all ${
                  activeKey === 'Q'
                    ? 'bg-cyan-600 border-cyan-300 text-white'
                    : 'bg-slate-900 hover:bg-slate-800 border-slate-700 text-slate-300'
                }`}
              >
                <RotateCcw className="w-4 h-4" />
                <span className="text-[9px] font-mono opacity-75">Q</span>
              </button>

              <button
                type="button"
                onClick={() => void sendTeleop(0.45, 0, 0, 'W')}
                className={`h-11 rounded-xl border flex flex-col items-center justify-center text-xs font-semibold transition-all ${
                  activeKey === 'W'
                    ? 'bg-cyan-600 border-cyan-300 text-white'
                    : 'bg-slate-900 hover:bg-slate-800 border-slate-700 text-slate-100'
                }`}
              >
                <ArrowUp className="w-4 h-4" />
                <span className="text-[9px] font-mono opacity-75">W</span>
              </button>

              <button
                type="button"
                onClick={() => void sendTeleop(0.25, 0, -0.65, 'E')}
                className={`h-11 rounded-xl border flex flex-col items-center justify-center text-xs font-semibold transition-all ${
                  activeKey === 'E'
                    ? 'bg-cyan-600 border-cyan-300 text-white'
                    : 'bg-slate-900 hover:bg-slate-800 border-slate-700 text-slate-300'
                }`}
              >
                <RotateCw className="w-4 h-4" />
                <span className="text-[9px] font-mono opacity-75">E</span>
              </button>

              <button
                type="button"
                onClick={() => void sendTeleop(0, 0, 0.75, 'A')}
                className={`h-11 rounded-xl border flex flex-col items-center justify-center text-xs font-semibold transition-all ${
                  activeKey === 'A'
                    ? 'bg-cyan-600 border-cyan-300 text-white'
                    : 'bg-slate-900 hover:bg-slate-800 border-slate-700 text-slate-100'
                }`}
              >
                <ArrowLeft className="w-4 h-4" />
                <span className="text-[9px] font-mono opacity-75">A</span>
              </button>

              <button
                type="button"
                onClick={() => void sendTeleop(0, 0, 0, 'STOP')}
                className="h-11 rounded-xl border border-amber-500/45 bg-amber-500/15 hover:bg-amber-500/25 text-amber-200 flex flex-col items-center justify-center text-xs font-bold"
              >
                <Square className="w-3.5 h-3.5 fill-current" />
                <span className="text-[9px] font-mono">СТОП</span>
              </button>

              <button
                type="button"
                onClick={() => void sendTeleop(0, 0, -0.75, 'D')}
                className={`h-11 rounded-xl border flex flex-col items-center justify-center text-xs font-semibold transition-all ${
                  activeKey === 'D'
                    ? 'bg-cyan-600 border-cyan-300 text-white'
                    : 'bg-slate-900 hover:bg-slate-800 border-slate-700 text-slate-100'
                }`}
              >
                <ArrowRight className="w-4 h-4" />
                <span className="text-[9px] font-mono opacity-75">D</span>
              </button>

              <div />
              <button
                type="button"
                onClick={() => void sendTeleop(-0.35, 0, 0, 'S')}
                className={`h-11 rounded-xl border flex flex-col items-center justify-center text-xs font-semibold transition-all ${
                  activeKey === 'S'
                    ? 'bg-cyan-600 border-cyan-300 text-white'
                    : 'bg-slate-900 hover:bg-slate-800 border-slate-700 text-slate-100'
                }`}
              >
                <ArrowDown className="w-4 h-4" />
                <span className="text-[9px] font-mono opacity-75">S</span>
              </button>
              <div />
            </div>

            <div className="pt-2 border-t border-slate-800 flex items-center gap-2">
              {telemetry.robot.estop_active ? (
                <button
                  type="button"
                  onClick={() => void clearEstop()}
                  className="flex-1 inline-flex items-center justify-center gap-1.5 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold shadow-glowEmerald"
                >
                  <RotateCcw className="w-3.5 h-3.5" />
                  <span>Сбросить E-STOP</span>
                </button>
              ) : (
                <button
                  type="button"
                  onClick={() => void triggerEstop()}
                  className="flex-1 estop-switch inline-flex items-center justify-center gap-1.5 py-2 rounded-xl text-white text-xs font-extrabold tracking-wider"
                >
                  <OctagonAlert className="w-4 h-4" />
                  <span>АВАРИЙНЫЙ E-STOP</span>
                </button>
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
