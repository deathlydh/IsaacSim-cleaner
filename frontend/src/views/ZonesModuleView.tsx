import React, { useEffect, useState } from 'react';
import {
  AlertTriangle,
  ArrowDown,
  ArrowUp,
  CheckCircle2,
  Cpu,
  Gauge,
  Layers,
  Loader2,
  Navigation,
  Play,
  Save,
  ShieldAlert,
  ShieldCheck,
  Snowflake,
  Users,
  Wind,
} from 'lucide-react';
import { api } from '../api/client';
import {
  ATTACHMENT_SPECS,
  CAMPUS_MODES,
  CLEANING_MODE_META,
  DEEP_SNOW_MODE_META,
  NAV_ENGINE_META,
  ROBOT_ROS_TOPICS,
  WINTER_MODES,
} from '../constants/cleaner';
import { useApp } from '../context/AppContext';
import type { AttachmentType, CleaningMode, NavEngine, ZoneConfig } from '../types/api';

export const ZonesModuleView: React.FC = () => {
  const {
    systemStatus,
    telemetry,
    wsTelemetryConnected,
    activeSiteId,
    activeAttachment,
    zones,
    switchSite,
    switchAttachment,
    switchNavEngine,
    refreshZones,
    refreshMap,
    startQuickMission,
    setActiveView,
    pushToast,
  } = useApp();

  const [draftZones, setDraftZones] = useState<ZoneConfig[]>([]);
  const [saving, setSaving] = useState(false);
  const [dirty, setDirty] = useState(false);
  const [swapping, setSwapping] = useState<AttachmentType | null>(null);
  const [switchingNav, setSwitchingNav] = useState<NavEngine | null>(null);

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
  const deepSnowHazards = wsTelemetryConnected
    ? telemetry.robot.deep_snow_hazards
    : systemStatus.deep_snow_hazards;
  const crowdCount = wsTelemetryConnected
    ? telemetry.robot.crowd_count
    : systemStatus.crowd_count ?? 0;
  const chuteSafetyOverride = wsTelemetryConnected
    ? Boolean(telemetry.robot.chute_safety_override)
    : Boolean(systemStatus.chute_safety_override);

  const handleNavEngineSwitch = async (engine: NavEngine) => {
    if (switchingNav !== null) return;
    setSwitchingNav(engine);
    try {
      await switchNavEngine(engine);
    } finally {
      setSwitchingNav(null);
    }
  };

  useEffect(() => {
    const sorted = [...zones].sort((a, b) => a.order_index - b.order_index || a.priority - b.priority);
    setDraftZones(sorted);
    setDirty(false);
  }, [zones]);

  const validModes: CleaningMode[] =
    activeAttachment === 'snow_plow_auger' ? WINTER_MODES : CAMPUS_MODES;

  const handleToggleZone = (id: string) => {
    setDraftZones((prev) =>
      prev.map((z) => (z.id === id ? { ...z, enabled: !z.enabled } : z))
    );
    setDirty(true);
  };

  const handleSelectOnlyPrimary = () => {
    const primaryId = activeSiteId === 'street_plaza' ? 'E1' : 'V1';
    setDraftZones((prev) =>
      prev.map((z) => ({ ...z, enabled: z.id === primaryId }))
    );
    setDirty(true);
  };

  const handleSelectAllZones = () => {
    setDraftZones((prev) => prev.map((z) => ({ ...z, enabled: true })));
    setDirty(true);
  };

  const handleModeChange = (id: string, mode: CleaningMode) => {
    setDraftZones((prev) =>
      prev.map((z) => (z.id === id ? { ...z, default_mode: mode } : z))
    );
    setDirty(true);
  };

  const handleMove = (index: number, delta: -1 | 1) => {
    const target = index + delta;
    if (target < 0 || target >= draftZones.length) return;
    const copy = [...draftZones];
    const [moved] = copy.splice(index, 1);
    copy.splice(target, 0, moved);
    const reindexed = copy.map((z, idx) => ({
      ...z,
      order_index: idx,
      priority: idx + 1,
    }));
    setDraftZones(reindexed);
    setDirty(true);
  };

  const handleSave = async () => {
    setSaving(true);
    try {
      await api.saveZonesConfig({
        site_id: activeSiteId,
        zones: draftZones.map((z, idx) => ({
          id: z.id,
          enabled: z.enabled,
          priority: idx + 1,
          default_mode: z.default_mode,
          order_index: idx,
        })),
      });
      setDirty(false);
      await Promise.allSettled([refreshZones(activeSiteId), refreshMap(activeSiteId)]);
      pushToast({
        type: 'success',
        title: 'Конфигурация зон сохранена',
        detail: `Активных зон: ${draftZones.filter((z) => z.enabled).length} из ${draftZones.length}`,
      });
    } catch (err) {
      pushToast({
        type: 'error',
        title: 'Ошибка сохранения зон',
        detail: err instanceof Error ? err.message : 'Нет ответа от сервера',
      });
    } finally {
      setSaving(false);
    }
  };

  const handleSelectAttachment = async (type: AttachmentType, alsoSwitchSite: boolean) => {
    setSwapping(type);
    try {
      if (alsoSwitchSite) {
        const targetSite = type === 'snow_plow_auger' ? 'street_plaza' : 'campus_hall';
        await switchSite(targetSite);
      } else {
        await switchAttachment(type);
      }
    } finally {
      setSwapping(null);
    }
  };

  const enabledZones = draftZones.filter((z) => z.enabled);
  const enabledZoneIds = enabledZones.map((z) => z.id);
  const enabledArea = enabledZones.reduce((acc, z) => acc + z.area_m2, 0);
  const primaryZoneCode = activeSiteId === 'street_plaza' ? 'E1' : 'V1';
  const isOnlyPrimarySelected =
    enabledZoneIds.length === 1 && enabledZoneIds[0] === primaryZoneCode;
  const isAllSelected =
    draftZones.length > 0 && enabledZoneIds.length === draftZones.length;

  return (
    <div className="space-y-5">
      {/* Header */}
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div>
          <h1 className="text-lg font-bold text-white flex items-center gap-2">
            <Layers className="w-5 h-5 text-violet-400" />
            <span>Редактор зон и сменного фиолетового модуля</span>
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Выбор навесного агрегата на передней сцепке (1.42×0.92×1.04 м) и настройка очередности уборки зон.
          </p>
        </div>
      </div>

      {/* Swappable Attachment Selector Cards */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {(['snow_plow_auger', 'indoor_vacuum'] as AttachmentType[]).map((type) => {
          const spec = ATTACHMENT_SPECS[type];
          const isCurrent = activeAttachment === type;
          const isWinter = type === 'snow_plow_auger';
          const Icon = isWinter ? Snowflake : Wind;

          return (
            <div
              key={type}
              className={`rounded-2xl p-4 border transition-all flex flex-col justify-between gap-3.5 ${
                isCurrent
                  ? 'bg-gradient-to-br from-violet-950/65 via-[#13172C] to-[#0D1323] border-violet-400/60 shadow-glowViolet'
                  : 'scada-card border-slate-800/90 hover:border-violet-500/40'
              }`}
            >
              <div className="space-y-3">
                <div className="flex items-start justify-between gap-3">
                  <div className="flex items-start gap-3">
                    <div
                      className={`w-10 h-10 rounded-xl border flex items-center justify-center shrink-0 ${
                        isCurrent
                          ? 'bg-violet-600/35 border-violet-300/60 text-violet-100'
                          : 'bg-slate-800/80 border-slate-700 text-slate-300'
                      }`}
                    >
                      <Icon className="w-5 h-5" />
                    </div>
                    <div>
                      <div className="flex items-center gap-2 flex-wrap">
                        <h2 className="text-sm font-bold text-white">{spec.displayName}</h2>
                        {isCurrent && (
                          <span className="inline-flex items-center gap-1 px-2 py-0.5 rounded-full bg-emerald-500/20 border border-emerald-400/45 text-[10px] font-bold text-emerald-200">
                            <CheckCircle2 className="w-3 h-3" />
                            УСТАНОВЛЕН
                          </span>
                        )}
                      </div>
                      <p className="text-xs text-slate-400 mt-0.5">{spec.environmentRu}</p>
                    </div>
                  </div>
                </div>

                <p className="text-xs text-slate-300 leading-relaxed">{spec.description}</p>

                {/* Engineering Specs Grid (from robots/cleanbot_s1.json) */}
                <div className="grid grid-cols-3 gap-2">
                  <div className="rounded-lg bg-slate-950/75 border border-slate-800 px-2.5 py-2">
                    <div className="text-[10px] text-slate-500">Ширина захвата</div>
                    <div className="font-mono-num text-sm font-bold text-violet-200">
                      {spec.clearingWidthM.toFixed(2)} м
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-950/75 border border-slate-800 px-2.5 py-2">
                    <div className="text-[10px] text-slate-500">Клетка сетки CPP</div>
                    <div className="font-mono-num text-sm font-bold text-cyan-200">
                      {spec.coverageCellM.toFixed(2)} м
                    </div>
                  </div>
                  <div className="rounded-lg bg-slate-950/75 border border-slate-800 px-2.5 py-2">
                    <div className="text-[10px] text-slate-500">Перекрытие</div>
                    <div className="font-mono-num text-sm font-bold text-slate-100">
                      {spec.overlapPct}%
                    </div>
                  </div>
                </div>

                <div className="rounded-lg bg-slate-950/70 border border-slate-800/90 p-2.5 space-y-1.5 text-[11px]">
                  <div className="flex items-start gap-1.5 text-slate-200">
                    <ShieldCheck className="w-3.5 h-3.5 text-emerald-400 shrink-0 mt-0.5" />
                    <span>{spec.interlockRuleRu}</span>
                  </div>
                  <div className="flex items-center gap-1.5 text-slate-400 font-mono text-[10px] flex-wrap pt-1 border-t border-slate-800/70">
                    <Cpu className="w-3 h-3 text-cyan-400 shrink-0" />
                    <span>ROS 2:</span>
                    {spec.rosTopics.map((topic) => (
                      <span
                        key={topic}
                        className="px-1.5 py-0.5 rounded bg-slate-900 border border-slate-800 text-cyan-200"
                      >
                        {topic}
                      </span>
                    ))}
                  </div>
                </div>
              </div>

              <div className="flex items-center gap-2 pt-1">
                <button
                  type="button"
                  disabled={swapping !== null || (isCurrent && activeSiteId === spec.siteId)}
                  onClick={() => void handleSelectAttachment(type, true)}
                  className={`flex-1 inline-flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl text-xs font-semibold transition-all ${
                    isCurrent && activeSiteId === spec.siteId
                      ? 'bg-emerald-500/15 border border-emerald-500/35 text-emerald-200 cursor-default'
                      : 'bg-violet-600 hover:bg-violet-500 text-white shadow-glowViolet'
                  }`}
                >
                  {swapping === type && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                  <span>
                    {isCurrent && activeSiteId === spec.siteId
                      ? `Активен (${spec.siteLabel})`
                      : `Установить и открыть «${spec.siteLabel}»`}
                  </span>
                </button>
                {!isCurrent && (
                  <button
                    type="button"
                    disabled={swapping !== null}
                    onClick={() => void handleSelectAttachment(type, false)}
                    className="px-3 py-2 rounded-xl bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-200 text-xs font-medium"
                    title="Сменить только навесной модуль без смены локации"
                  >
                    Только модуль
                  </button>
                )}
              </div>
            </div>
          );
        })}
      </section>

      {/* Stage 5: Navigation Engine Switcher + Auger Load / Deep Snow / Crowd Safety Panel */}
      <section className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        {/* Card A: Navigation Engine (Python A* / ROS 2 Nav2 WSL2) */}
        <div className="scada-card rounded-2xl p-4 space-y-3">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center gap-2">
              <Navigation className="w-4 h-4 text-cyan-400 shrink-0" />
              <h2 className="text-sm font-bold text-white">Навигационный движок</h2>
            </div>
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full border text-[11px] font-semibold whitespace-nowrap ${
                nav2WslConnected
                  ? 'bg-emerald-500/15 border-emerald-400/50 text-emerald-200'
                  : navFallbackActive
                    ? 'bg-amber-500/15 border-amber-400/50 text-amber-200'
                    : 'bg-slate-800/90 border-slate-700 text-slate-300'
              }`}
            >
              <span
                className={`w-1.5 h-1.5 rounded-full ${
                  nav2WslConnected
                    ? 'bg-emerald-400 animate-pulse'
                    : navFallbackActive
                      ? 'bg-amber-400 animate-pulse'
                      : 'bg-slate-500'
                }`}
              />
              <span>
                {nav2WslConnected
                  ? 'WSL2 Nav2 · Подключён'
                  : navFallbackActive
                    ? 'WSL2 офлайн · Резерв A*'
                    : 'WSL2 · Ожидание (Standby)'}
              </span>
            </span>
          </div>

          <div className="grid grid-cols-2 gap-2" role="group" aria-label="Выбор навигационного движка">
            {(['python_a_star', 'ros2_nav2'] as NavEngine[]).map((eng) => {
              const active = navEngine === eng;
              const isNav2 = eng === 'ros2_nav2';
              return (
                <button
                  key={eng}
                  type="button"
                  disabled={switchingNav !== null}
                  onClick={() => void handleNavEngineSwitch(eng)}
                  className={`flex items-center justify-center gap-1.5 px-3 py-2 rounded-xl border text-xs font-semibold transition-all ${
                    active
                      ? isNav2
                        ? nav2WslConnected
                          ? 'bg-emerald-600/25 border-emerald-400/60 text-emerald-100 shadow-glowEmerald'
                          : 'bg-amber-600/20 border-amber-400/55 text-amber-100'
                        : 'bg-cyan-600/25 border-cyan-400/55 text-cyan-100 shadow-glowCyan'
                      : 'bg-slate-900/90 hover:bg-slate-800 border-slate-800 text-slate-300'
                  }`}
                >
                  {switchingNav === eng && <Loader2 className="w-3.5 h-3.5 animate-spin" />}
                  <span>{NAV_ENGINE_META[eng].short}</span>
                </button>
              );
            })}
          </div>

          <p className="text-xs text-slate-400 leading-snug">
            {NAV_ENGINE_META[navEngine].desc}
          </p>
        </div>

        {/* Card B: Auger Load Gauge + Deep Snow Mode + Chute Safety + Crowd Count */}
        <div className="scada-card rounded-2xl p-4 space-y-3">
          <div className="flex items-center justify-between gap-2 flex-wrap">
            <div className="flex items-center gap-2">
              <Gauge
                className={`w-4 h-4 shrink-0 ${
                  augerOverload ? 'text-red-400 animate-pulse' : 'text-violet-400'
                }`}
              />
              <h2 className="text-sm font-bold text-white">
                Нагрузка шнека, глубокий снег и толпа
              </h2>
            </div>
            <span
              className={`font-mono-num text-sm font-extrabold ${
                augerOverload ? 'text-red-300' : augerLoadPct >= 65 ? 'text-amber-300' : 'text-violet-200'
              }`}
            >
              {augerLoadPct}%
            </span>
          </div>

          {/* Auger Load Gauge with 85% Warning Threshold Tick */}
          <div className="space-y-1">
            <div className="relative h-2.5 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
              <div
                className={`h-full transition-all duration-300 ${
                  augerOverload
                    ? 'bg-gradient-to-r from-amber-500 to-red-500'
                    : augerLoadPct >= 65
                      ? 'bg-gradient-to-r from-violet-500 to-amber-400'
                      : 'bg-gradient-to-r from-sky-400 to-violet-500'
                }`}
                style={{ width: `${augerLoadPct}%` }}
              />
              <div
                className="absolute top-0 bottom-0 w-0.5 bg-red-300/90"
                style={{ left: '85%' }}
                title="Порог перегрузки шнека: 85%"
              />
            </div>
            <div className="flex items-center justify-between text-[11px]">
              <span className={augerOverload ? 'text-red-300 font-semibold' : 'text-slate-400'}>
                {augerOverload
                  ? 'Перегрузка шнека (>85%) — снижение подачи'
                  : 'Нагрузка шнека (порог предупреждения 85%)'}
              </span>
              <span className="font-mono-num text-slate-400">
                Очагов снега: {deepSnowHazards.length}
              </span>
            </div>
          </div>

          {/* Stage 5 Status Badges Row */}
          <div className="flex items-center gap-2 flex-wrap pt-0.5">
            {/* Deep Snow Mode Badge */}
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[11px] font-semibold ${DEEP_SNOW_MODE_META[deepSnowMode].badgeClass}`}
            >
              {deepSnowMode !== 'normal' ? (
                <AlertTriangle className="w-3.5 h-3.5 shrink-0" />
              ) : (
                <Snowflake className="w-3.5 h-3.5 shrink-0 text-sky-300" />
              )}
              <span>{DEEP_SNOW_MODE_META[deepSnowMode].ru}</span>
            </span>

            {/* Chute Safety Auto-Deflect Badge */}
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[11px] font-semibold ${
                chuteSafetyOverride
                  ? 'bg-amber-500/20 border-amber-400/55 text-amber-100'
                  : 'bg-slate-800/80 border-slate-700 text-slate-300'
              }`}
            >
              <ShieldAlert
                className={`w-3.5 h-3.5 shrink-0 ${
                  chuteSafetyOverride ? 'text-cyan-300' : 'text-slate-400'
                }`}
              />
              <span>
                {chuteSafetyOverride
                  ? `Автоотворот жёлоба (${Math.round(telemetry.robot.chute_angle_deg)}°)`
                  : `Жёлоб штатно (${Math.round(telemetry.robot.chute_angle_deg)}°)`}
              </span>
            </span>

            {/* Crowd Count Badge */}
            <span
              className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[11px] font-semibold font-mono-num ${
                crowdCount > 0
                  ? 'bg-amber-500/20 border-amber-400/50 text-amber-100'
                  : 'bg-slate-800/80 border-slate-700 text-slate-300'
              }`}
            >
              <Users className="w-3.5 h-3.5 shrink-0" />
              <span>Толпа: {crowdCount} чел.</span>
            </span>
          </div>
        </div>
      </section>

      {/* Sim-to-Real Base & Perception ROS 2 Reference Strip */}
      <div className="rounded-xl bg-[#0B1221] border border-slate-800/90 px-4 py-2.5 flex items-center justify-between gap-3 flex-wrap text-[11px]">
        <div className="flex items-center gap-2 flex-wrap">
          <span className="font-semibold text-slate-300">DriveBase ROS 2:</span>
          {ROBOT_ROS_TOPICS.driveBase.map((t) => (
            <span key={t} className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-slate-900 text-slate-300 border border-slate-800">
              {t}
            </span>
          ))}
        </div>
        <div className="flex items-center gap-2 flex-wrap">
          <span className="font-semibold text-red-200">PerceptionDeck ROS 2:</span>
          {ROBOT_ROS_TOPICS.perceptionDeck.slice(0, 3).map((t) => (
            <span key={t} className="font-mono text-[10px] px-1.5 py-0.5 rounded bg-slate-900 text-red-200/85 border border-red-900/50">
              {t}
            </span>
          ))}
        </div>
      </div>

      {/* Interactive Zone Table */}
      <section className="scada-card rounded-2xl p-4 space-y-3.5">
        <div className="flex items-center justify-between gap-3 flex-wrap">
          <div>
            <h2 className="text-sm font-bold text-white">
              Зоны уборки · {activeSiteId === 'street_plaza' ? 'Улица · Зима (4 зоны)' : 'Кампус · Внутри (4 зоны)'}
            </h2>
            <p className="text-xs text-slate-400 mt-0.5">
              Выбрано к уборке:{' '}
              <strong className="font-mono-num text-cyan-300">
                {draftZones.filter((z) => z.enabled).length} / {draftZones.length}
              </strong>{' '}
              зон • Площадь:{' '}
              <strong className="font-mono-num text-emerald-300">{enabledArea.toFixed(0)} м²</strong>
            </p>
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            <button
              type="button"
              disabled={saving || !dirty}
              onClick={() => void handleSave()}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-cyan-600 hover:bg-cyan-500 disabled:opacity-45 text-white text-xs font-semibold transition-all"
            >
              {saving ? <Loader2 className="w-3.5 h-3.5 animate-spin" /> : <Save className="w-3.5 h-3.5" />}
              <span>Сохранить конфигурацию зон</span>
            </button>

            <button
              type="button"
              disabled={enabledZoneIds.length === 0}
              onClick={() => {
                if (enabledZoneIds.length === 0) return;
                void startQuickMission({ zoneIds: enabledZoneIds }).then(() => setActiveView('map'));
              }}
              className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 disabled:opacity-45 text-white text-xs font-bold shadow-glowEmerald transition-all"
            >
              <Play className="w-3.5 h-3.5 fill-current" />
              <span>
                {enabledZoneIds.length === 0
                  ? 'Выберите зоны'
                  : isAllSelected
                    ? `Запустить уборку (все ${enabledZoneIds.length} зоны)`
                    : `Запустить уборку (${enabledZoneIds.join(', ')})`}
              </span>
            </button>
          </div>
        </div>

        {/* 1-Click Quick Zone Presets & Individual Zone Toggle Chips */}
        <div className="flex items-center justify-between gap-2.5 flex-wrap rounded-xl bg-[#0A1120] border border-slate-800/90 px-3 py-2">
          <div className="flex items-center gap-1.5 flex-wrap">
            <span className="text-[11px] font-semibold text-slate-400 mr-1">Быстрый выбор:</span>
            <button
              type="button"
              onClick={handleSelectOnlyPrimary}
              className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition-all ${
                isOnlyPrimarySelected
                  ? 'bg-cyan-500/20 border-cyan-400/55 text-cyan-100'
                  : 'bg-slate-900 hover:bg-slate-800 border-slate-700 text-slate-300'
              }`}
            >
              Только {primaryZoneCode}
            </button>
            <button
              type="button"
              onClick={handleSelectAllZones}
              className={`px-2.5 py-1 rounded-lg text-[11px] font-semibold border transition-all ${
                isAllSelected
                  ? 'bg-cyan-500/20 border-cyan-400/55 text-cyan-100'
                  : 'bg-slate-900 hover:bg-slate-800 border-slate-700 text-slate-300'
              }`}
            >
              Все зоны
            </button>
          </div>

          <div className="flex items-center gap-1.5 flex-wrap">
            {draftZones.map((zone) => (
              <label
                key={`chip-${zone.id}`}
                className={`inline-flex items-center gap-1.5 px-2.5 py-1 rounded-lg border text-[11px] font-semibold cursor-pointer select-none transition-all ${
                  zone.enabled
                    ? 'bg-emerald-500/15 border-emerald-400/50 text-emerald-100'
                    : 'bg-slate-900/80 border-slate-800 text-slate-400 hover:border-slate-700'
                }`}
              >
                <input
                  type="checkbox"
                  checked={zone.enabled}
                  onChange={() => handleToggleZone(zone.id)}
                  className="accent-emerald-400 w-3.5 h-3.5 rounded cursor-pointer"
                />
                <span
                  className="w-2 h-2 rounded-sm shrink-0"
                  style={{ backgroundColor: zone.color }}
                />
                <span className="font-mono font-bold">{zone.code}</span>
                <span className="hidden sm:inline text-slate-300 font-normal">
                  {zone.area_m2.toFixed(0)} м²
                </span>
              </label>
            ))}
          </div>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-800 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                <th className="py-2.5 px-3">Порядок</th>
                <th className="py-2.5 px-3">Вкл</th>
                <th className="py-2.5 px-3">Код и название зоны</th>
                <th className="py-2.5 px-3">Площадь</th>
                <th className="py-2.5 px-3">Координаты (м)</th>
                <th className="py-2.5 px-3">Режим уборки по умолчанию</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/75 text-xs">
              {draftZones.map((zone, idx) => (
                <tr
                  key={zone.id}
                  className={`transition-colors ${
                    zone.enabled ? 'hover:bg-slate-800/40' : 'opacity-55 bg-slate-950/40'
                  }`}
                >
                  <td className="py-2.5 px-3 whitespace-nowrap">
                    <div className="inline-flex items-center gap-1">
                      <span className="font-mono-num font-bold text-slate-200 w-5 text-center">
                        #{idx + 1}
                      </span>
                      <button
                        type="button"
                        disabled={idx === 0}
                        onClick={() => handleMove(idx, -1)}
                        className="p-1 rounded bg-slate-800 hover:bg-slate-700 disabled:opacity-30 text-slate-300"
                        title="Выше по приоритету"
                      >
                        <ArrowUp className="w-3 h-3" />
                      </button>
                      <button
                        type="button"
                        disabled={idx === draftZones.length - 1}
                        onClick={() => handleMove(idx, 1)}
                        className="p-1 rounded bg-slate-800 hover:bg-slate-700 disabled:opacity-30 text-slate-300"
                        title="Ниже по приоритету"
                      >
                        <ArrowDown className="w-3 h-3" />
                      </button>
                    </div>
                  </td>

                  <td className="py-2.5 px-3">
                    <button
                      type="button"
                      onClick={() => handleToggleZone(zone.id)}
                      className={`w-10 h-5 rounded-full transition-colors relative border ${
                        zone.enabled
                          ? 'bg-emerald-500/30 border-emerald-400/60'
                          : 'bg-slate-800 border-slate-700'
                      }`}
                      aria-label={`Включить зону ${zone.code}`}
                    >
                      <span
                        className={`absolute top-0.5 w-3.5 h-3.5 rounded-full transition-all ${
                          zone.enabled ? 'left-5 bg-emerald-400' : 'left-0.5 bg-slate-500'
                        }`}
                      />
                    </button>
                  </td>

                  <td className="py-2.5 px-3">
                    <div className="flex items-center gap-2">
                      <span
                        className="w-2.5 h-2.5 rounded-sm shrink-0"
                        style={{ backgroundColor: zone.color }}
                      />
                      <span className="font-mono font-bold text-cyan-200">{zone.code}</span>
                      <span className="font-semibold text-slate-100">{zone.name}</span>
                    </div>
                  </td>

                  <td className="py-2.5 px-3 font-mono-num text-slate-200 whitespace-nowrap">
                    {zone.area_m2.toFixed(1)} м²
                  </td>

                  <td className="py-2.5 px-3 font-mono-num text-[11px] text-slate-400 whitespace-nowrap">
                    [{zone.rect_m[0]}, {zone.rect_m[1]}] → [{zone.rect_m[2]}, {zone.rect_m[3]}]
                  </td>

                  <td className="py-2.5 px-3">
                    <select
                      value={validModes.includes(zone.default_mode) ? zone.default_mode : validModes[1] ?? 'idle'}
                      onChange={(e) => handleModeChange(zone.id, e.target.value as CleaningMode)}
                      className="rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-100 focus:border-cyan-400"
                    >
                      {validModes.map((m) => (
                        <option key={m} value={m}>
                          {CLEANING_MODE_META[m].ru}
                        </option>
                      ))}
                    </select>
                  </td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
