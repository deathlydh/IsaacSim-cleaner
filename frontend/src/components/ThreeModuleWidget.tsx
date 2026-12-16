import React from 'react';
import {
  Cpu,
  Eye,
  Flame,
  Lock,
  Radio,
  ShieldCheck,
  Snowflake,
  Truck,
  Wind,
} from 'lucide-react';
import {
  CLEANING_MODE_META,
  getInterlockExplanation,
} from '../constants/cleaner';
import { useApp } from '../context/AppContext';

interface ThreeModuleWidgetProps {
  compact?: boolean;
}

export const ThreeModuleWidget: React.FC<ThreeModuleWidgetProps> = ({ compact = false }) => {
  const { telemetry, activeAttachment, toggleSensorHeater } = useApp();
  const { robot, resources, cv } = telemetry;
  const { modules } = robot;

  const isWinter = activeAttachment === 'snow_plow_auger';
  const occlusion = Math.round(resources.sensor_occlusion_pct);
  const fouled = modules.perception_snow_fouled || occlusion >= 45;
  const interlock = getInterlockExplanation(
    modules,
    robot.estop_active,
    robot.cleaning_mode
  );

  if (compact) {
    return (
      <div className="grid grid-cols-3 gap-2.5">
        {/* 1. Black DriveBase */}
        <div className="rounded-xl bg-[#0D1322] border border-slate-700/80 px-3 py-2.5 flex items-center justify-between gap-2">
          <div className="flex items-center gap-2 min-w-0">
            <div className="w-7 h-7 rounded-lg bg-slate-800 border border-slate-600 flex items-center justify-center shrink-0">
              <Truck className="w-3.5 h-3.5 text-slate-200" />
            </div>
            <div className="min-w-0">
              <div className="text-[11px] font-bold text-slate-200 truncate">
                DriveBase (Чёрный)
              </div>
              <div className="text-[10px] font-mono-num text-slate-400">
                vx {robot.vx.toFixed(2)} • wz {robot.wz.toFixed(2)}
              </div>
            </div>
          </div>
          <span
            className={`px-2 py-0.5 rounded-md text-[10px] font-bold border whitespace-nowrap ${
              robot.estop_active
                ? 'bg-red-500/20 border-red-400/50 text-red-200'
                : modules.drive_base_moving
                  ? 'bg-emerald-500/20 border-emerald-400/45 text-emerald-200'
                  : 'bg-slate-800 border-slate-700 text-slate-300'
            }`}
          >
            {robot.estop_active ? 'E-STOP' : modules.drive_base_moving ? 'ЕДЕТ' : 'СТОИТ'}
          </span>
        </div>

        {/* 2. Red PerceptionDeck */}
        <div
          className={`rounded-xl px-3 py-2.5 flex items-center justify-between gap-2 border ${
            fouled
              ? 'bg-rose-950/40 border-rose-500/55'
              : 'bg-[#170F1A] border-red-500/35'
          }`}
        >
          <div className="flex items-center gap-2 min-w-0">
            <div className="w-7 h-7 rounded-lg bg-red-600/25 border border-red-400/45 flex items-center justify-center shrink-0">
              <Eye className="w-3.5 h-3.5 text-red-300" />
            </div>
            <div className="min-w-0">
              <div className="text-[11px] font-bold text-red-100 truncate">
                PerceptionDeck (Красный)
              </div>
              <div className="text-[10px] font-mono-num text-slate-300">
                Оптика: {occlusion}% • CV {Math.round(cv.processing_ms)} мс
              </div>
            </div>
          </div>
          <span
            className={`px-2 py-0.5 rounded-md text-[10px] font-bold border whitespace-nowrap ${
              fouled
                ? 'bg-rose-500/25 border-rose-400/60 text-rose-100 animate-pulse'
                : resources.sensor_heater_active
                  ? 'bg-amber-500/20 border-amber-400/50 text-amber-200'
                  : modules.perception_analyzing
                    ? 'bg-emerald-500/15 border-emerald-400/40 text-emerald-200'
                    : 'bg-slate-800 border-slate-700 text-slate-300'
            }`}
          >
            {fouled
              ? 'ЗАЛЕПЛЕН'
              : resources.sensor_heater_active
                ? 'ОБОГРЕВ'
                : modules.perception_analyzing
                  ? 'АНАЛИЗ'
                  : 'ОЖИДАНИЕ'}
          </span>
        </div>

        {/* 3. Violet CleaningAttachment */}
        <div
          className={`rounded-xl px-3 py-2.5 flex items-center justify-between gap-2 border ${
            interlock.ok
              ? 'bg-violet-950/45 border-violet-400/55'
              : 'bg-[#131124] border-violet-500/30'
          }`}
          title={interlock.reason}
        >
          <div className="flex items-center gap-2 min-w-0">
            <div className="w-7 h-7 rounded-lg bg-violet-600/25 border border-violet-400/45 flex items-center justify-center shrink-0">
              {isWinter ? (
                <Snowflake className="w-3.5 h-3.5 text-violet-200" />
              ) : (
                <Wind className="w-3.5 h-3.5 text-violet-200" />
              )}
            </div>
            <div className="min-w-0">
              <div className="text-[11px] font-bold text-violet-100 truncate">
                {isWinter ? 'Снегоотвал + Шнек' : 'Пылесос + Бункер'}
              </div>
              <div className="text-[10px] text-slate-300 truncate">
                {CLEANING_MODE_META[robot.cleaning_mode]?.short ?? robot.cleaning_mode}
                {isWinter ? ` • Желоб ${Math.round(robot.chute_angle_deg)}°` : ` • Бункер ${Math.round(resources.hopper_fill_pct)}%`}
              </div>
            </div>
          </div>
          <span
            className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[10px] font-bold border whitespace-nowrap ${
              interlock.ok
                ? 'bg-emerald-500/20 border-emerald-400/50 text-emerald-200'
                : 'bg-amber-500/15 border-amber-400/45 text-amber-200'
            }`}
          >
            {interlock.ok ? <ShieldCheck className="w-3 h-3" /> : <Lock className="w-3 h-3" />}
            {interlock.ok ? 'OK' : 'LOCKED'}
          </span>
        </div>
      </div>
    );
  }

  return (
    <section className="scada-card rounded-2xl p-4 space-y-3">
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-center gap-2">
          <Cpu className="w-4 h-4 text-cyan-400" />
          <h2 className="text-sm font-bold text-white">
            3-модульная Sim-to-Real архитектура CleanBot S1
          </h2>
          <span className="text-[11px] text-slate-400 hidden md:inline">
            (Аппаратный interlock: навесной модуль активен только при движении базы)
          </span>
        </div>

        <div
          className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-xs font-bold ${
            interlock.ok
              ? 'bg-emerald-500/15 border-emerald-400/45 text-emerald-200 shadow-glowEmerald'
              : 'bg-amber-500/15 border-amber-400/45 text-amber-200'
          }`}
        >
          {interlock.ok ? <ShieldCheck className="w-3.5 h-3.5" /> : <Lock className="w-3.5 h-3.5" />}
          <span>{interlock.label}</span>
        </div>
      </div>

      <div className="grid grid-cols-1 lg:grid-cols-3 gap-3">
        {/* Module 1: Black DriveBase */}
        <div className="rounded-xl bg-[#0B111E] border border-slate-700/80 p-3.5 flex flex-col justify-between gap-3">
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-slate-700 to-slate-900 border border-slate-500/70 flex items-center justify-center shrink-0">
                <Truck className="w-4.5 h-4.5 text-slate-100" />
              </div>
              <div>
                <div className="flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-sm bg-slate-400 border border-slate-200/50" />
                  <span className="text-xs font-bold text-white">1. DriveBase (Чёрный)</span>
                </div>
                <div className="text-[11px] text-slate-400">
                  4WD шасси • Задача: ехать
                </div>
              </div>
            </div>
            <span
              className={`px-2 py-0.5 rounded-md border text-[11px] font-bold whitespace-nowrap ${
                robot.estop_active
                  ? 'bg-red-500/20 border-red-400/50 text-red-200'
                  : modules.drive_base_moving
                    ? 'bg-emerald-500/20 border-emerald-400/45 text-emerald-200'
                    : 'bg-slate-800 border-slate-700 text-slate-300'
              }`}
            >
              {robot.estop_active ? 'E-STOP' : modules.drive_base_moving ? 'ЕДЕТ' : 'СТОИТ'}
            </span>
          </div>

          <div className="grid grid-cols-3 gap-2 text-center">
            <div className="rounded-lg bg-slate-900/90 border border-slate-800 px-2 py-1.5">
              <div className="text-[10px] text-slate-500">Линейная vx</div>
              <div className="font-mono-num text-xs font-bold text-slate-100">
                {robot.vx.toFixed(2)} м/с
              </div>
            </div>
            <div className="rounded-lg bg-slate-900/90 border border-slate-800 px-2 py-1.5">
              <div className="text-[10px] text-slate-500">Поворот wz</div>
              <div className="font-mono-num text-xs font-bold text-slate-100">
                {robot.wz.toFixed(2)} рад/с
              </div>
            </div>
            <div className="rounded-lg bg-slate-900/90 border border-slate-800 px-2 py-1.5">
              <div className="text-[10px] text-slate-500">Питание</div>
              <div className="font-mono-num text-xs font-bold text-cyan-200">
                {resources.voltage_v.toFixed(1)} В
              </div>
            </div>
          </div>

          <div className="flex items-center justify-between text-[10px] text-slate-400 pt-1 border-t border-slate-800/80 font-mono">
            <span>/base/cmd_vel · /base/odom</span>
            <span className={robot.docked ? 'text-emerald-300 font-semibold' : 'text-slate-400'}>
              {robot.docked ? 'НА СТАНЦИИ' : 'В ПОЛЕ'}
            </span>
          </div>
        </div>

        {/* Module 2: Red PerceptionDeck */}
        <div
          className={`rounded-xl p-3.5 flex flex-col justify-between gap-3 border transition-colors ${
            fouled
              ? 'bg-gradient-to-b from-rose-950/60 to-[#140B16] border-rose-500/60 shadow-glowRed'
              : 'bg-gradient-to-b from-[#1D101B] to-[#110D19] border-red-500/35'
          }`}
        >
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-red-600/40 to-rose-900/60 border border-red-400/50 flex items-center justify-center shrink-0">
                <Eye className="w-4.5 h-4.5 text-red-200" />
              </div>
              <div>
                <div className="flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-sm bg-red-500 border border-red-300/60" />
                  <span className="text-xs font-bold text-white">2. PerceptionDeck (Красный)</span>
                </div>
                <div className="text-[11px] text-red-200/75">
                  360° LiDAR + 2 камеры • Анализ
                </div>
              </div>
            </div>
            <span
              className={`px-2 py-0.5 rounded-md border text-[11px] font-bold whitespace-nowrap ${
                fouled
                  ? 'bg-rose-500/25 border-rose-400/60 text-rose-100 animate-pulse'
                  : modules.perception_analyzing
                    ? 'bg-emerald-500/15 border-emerald-400/45 text-emerald-200'
                    : 'bg-slate-800/90 border-slate-700 text-slate-300'
              }`}
            >
              {fouled ? 'ЗАЛЕПЛЕНИЕ!' : modules.perception_analyzing ? 'АНАЛИЗ' : 'ДЕЖУРН.'}
            </span>
          </div>

          <div className="space-y-1.5">
            <div className="flex items-center justify-between text-[11px]">
              <span className="text-slate-300">Залепление оптики мокрым снегом</span>
              <span
                className={`font-mono-num font-bold ${
                  fouled ? 'text-rose-300' : occlusion >= 25 ? 'text-amber-300' : 'text-emerald-300'
                }`}
              >
                {occlusion}% <span className="text-[10px] text-slate-500">/ порог 45%</span>
              </span>
            </div>
            <div className="relative h-2 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
              <div
                className={`h-full transition-all duration-300 ${
                  fouled
                    ? 'bg-gradient-to-r from-amber-500 to-rose-500'
                    : occlusion >= 25
                      ? 'bg-amber-400'
                      : 'bg-emerald-400'
                }`}
                style={{ width: `${Math.min(100, Math.max(0, occlusion))}%` }}
              />
              {/* 45% threshold tick */}
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-red-300/80"
                style={{ left: '45%' }}
                title="Порог срабатывания обогрева: 45%"
              />
            </div>
          </div>

          <div className="flex items-center justify-between gap-2 pt-1 border-t border-red-950/80">
            <span className="text-[10px] text-slate-400 font-mono truncate">
              Чистота CV: <strong className="text-slate-200">{Math.round(cv.last_cleanliness_score)}%</strong> • {Math.round(cv.processing_ms)} мс
            </span>
            <button
              type="button"
              onClick={() => void toggleSensorHeater(!resources.sensor_heater_active)}
              className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md border text-[10px] font-semibold transition-colors whitespace-nowrap ${
                resources.sensor_heater_active
                  ? 'bg-amber-500/25 border-amber-400/55 text-amber-100'
                  : 'bg-slate-800/90 hover:bg-slate-700 border-slate-700 text-slate-300'
              }`}
            >
              <Flame className="w-3 h-3 text-amber-300" />
              <span>{resources.sensor_heater_active ? 'Обогрев ВКЛ' : 'Обогрев'}</span>
            </button>
          </div>
        </div>

        {/* Module 3: Violet CleaningAttachment */}
        <div
          className={`rounded-xl p-3.5 flex flex-col justify-between gap-3 border transition-colors ${
            interlock.ok
              ? 'bg-gradient-to-b from-violet-950/60 to-[#110F22] border-violet-400/55 shadow-glowViolet'
              : 'bg-gradient-to-b from-[#17122B] to-[#0F0E1F] border-violet-500/35'
          }`}
        >
          <div className="flex items-start justify-between gap-2">
            <div className="flex items-center gap-2.5">
              <div className="w-9 h-9 rounded-xl bg-gradient-to-br from-violet-600/45 to-purple-900/65 border border-violet-400/50 flex items-center justify-center shrink-0">
                {isWinter ? (
                  <Snowflake className="w-4.5 h-4.5 text-violet-200" />
                ) : (
                  <Wind className="w-4.5 h-4.5 text-violet-200" />
                )}
              </div>
              <div>
                <div className="flex items-center gap-1.5">
                  <span className="w-2.5 h-2.5 rounded-sm bg-violet-500 border border-violet-300/60" />
                  <span className="text-xs font-bold text-white">3. Attachment (Фиолетовый)</span>
                </div>
                <div className="text-[11px] text-violet-200/80">
                  {isWinter ? 'Отвал + Шнекоротор (0.92 м)' : 'Пылесос + Бункер 35 л (0.76 м)'}
                </div>
              </div>
            </div>
            <span
              className={`px-2 py-0.5 rounded-md border text-[11px] font-bold whitespace-nowrap ${
                interlock.ok
                  ? 'bg-emerald-500/20 border-emerald-400/50 text-emerald-200'
                  : 'bg-amber-500/15 border-amber-400/45 text-amber-200'
              }`}
            >
              {interlock.ok ? 'АКТИВЕН' : 'LOCKED'}
            </span>
          </div>

          <div className="rounded-lg bg-slate-950/75 border border-violet-500/20 px-2.5 py-2 text-[11px] leading-snug text-slate-200">
            <div className="flex items-center justify-between gap-2 mb-1">
              <span className="text-slate-400">Режим:</span>
              <span className="font-semibold text-violet-200">
                {CLEANING_MODE_META[robot.cleaning_mode]?.ru ?? robot.cleaning_mode}
              </span>
            </div>
            <div className="text-[10px] text-slate-400">{interlock.reason}</div>
          </div>

          <div className="flex items-center justify-between text-[10px] text-slate-300 pt-1 border-t border-violet-950/80 font-mono-num">
            {isWinter ? (
              <>
                <span>
                  Шнек: <strong className={robot.auger_active ? 'text-emerald-300' : 'text-slate-500'}>{robot.auger_active ? 'ВКЛ' : 'ВЫКЛ'}</strong>
                  {' · '}Нагрузка:{' '}
                  <strong className={robot.auger_load_pct > 85 ? 'text-red-300' : robot.auger_load_pct >= 65 ? 'text-amber-300' : 'text-cyan-300'}>
                    {Math.round(robot.auger_load_pct)}%
                  </strong>
                </span>
                <span
                  className={`inline-flex items-center gap-1 ${
                    robot.chute_safety_override ? 'text-amber-200 font-bold' : 'text-violet-200'
                  }`}
                >
                  <Radio className="w-3 h-3" />
                  {robot.chute_safety_override ? 'Автоотворот ' : 'Желоб '}
                  {robot.chute_angle_deg >= 0 ? '+' : ''}
                  {Math.round(robot.chute_angle_deg)}°
                </span>
              </>
            ) : (
              <>
                <span>
                  Щётки: <strong className={robot.brushes_active ? 'text-emerald-300' : 'text-slate-500'}>{robot.brushes_active ? 'ВКЛ' : 'ВЫКЛ'}</strong>
                </span>
                <span className="text-violet-200">
                  Бункер: <strong>{Math.round(resources.hopper_fill_pct)}%</strong> ({resources.hopper_collected_kg.toFixed(1)} кг)
                </span>
              </>
            )}
          </div>
        </div>
      </div>
    </section>
  );
};
