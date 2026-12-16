import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  Eye,
  Flame,
  Layers,
  PanelRightOpen,
  Radar,
  Route,
  ShieldAlert,
  Tag,
  Users,
} from 'lucide-react';
import { MapInspectorCard, type MapSelection } from '../components/MapInspectorCard';
import {
  DEFAULT_MAP_LAYERS,
  SiteMapCanvas,
  type MapLayerToggles,
} from '../components/SiteMapCanvas';
import { MissionStateBadge } from '../components/StatusBadges';
import { useApp } from '../context/AppContext';
import type { IncidentRecord, MapTarget, ZoneConfig } from '../types/api';

export const MapView: React.FC = () => {
  const {
    mapData,
    telemetry,
    incidents,
    activeSiteId,
    activeLighting,
    toggleSensorHeater,
  } = useApp();

  const [layers, setLayers] = useState<MapLayerToggles>(DEFAULT_MAP_LAYERS);
  const [selection, setSelection] = useState<MapSelection | null>(null);

  const isWinter = activeSiteId === 'street_plaza';
  const siteIncidents = useMemo(
    () => incidents.filter((i) => i.site_id === activeSiteId),
    [activeSiteId, incidents]
  );

  // Pick a clean default selection on initial mount or site switch (latest incident, or primary target/zone)
  useEffect(() => {
    const firstInc = incidents.find((i) => i.site_id === activeSiteId);
    if (firstInc) {
      setSelection({ type: 'incident', incidentId: firstInc.id });
      return;
    }
    const firstTarget = mapData.targets.find((t) => !t.cleared) ?? mapData.targets[0];
    if (firstTarget) {
      setSelection({ type: 'target', targetId: firstTarget.id });
      return;
    }
    if (mapData.zones[0]) {
      setSelection({ type: 'zone', zoneId: mapData.zones[0].id });
    }
    // Only reset default when active site changes
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [activeSiteId]);

  const toggleLayer = (key: keyof MapLayerToggles) => {
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const handleSelectIncident = (inc: IncidentRecord) => {
    setSelection({ type: 'incident', incidentId: inc.id });
  };

  const handleSelectTarget = (target: MapTarget, linkedIncident: IncidentRecord | null) => {
    if (linkedIncident) {
      setSelection({ type: 'incident', incidentId: linkedIncident.id });
    } else {
      setSelection({ type: 'target', targetId: target.id });
    }
  };

  const handleSelectZone = (zone: ZoneConfig) => {
    setSelection({ type: 'zone', zoneId: zone.id });
  };

  const selectedIncidentId =
    selection?.type === 'incident' ? selection.incidentId : null;
  const selectedTargetId =
    selection?.type === 'target' ? selection.targetId : null;
  const selectedZoneId =
    selection?.type === 'zone' ? selection.zoneId : null;

  const occlusion = Math.round(telemetry.resources.sensor_occlusion_pct);
  const sensorFouled = telemetry.robot.modules.perception_snow_fouled || occlusion >= 45;

  return (
    <div className="h-[calc(100vh-5.5rem)] min-h-[620px] flex flex-col gap-2.5">
      {/* Top Map Toolbar (Go2 SCADA Single-Row Blueprint Standard) */}
      <div className="scada-card rounded-xl px-3.5 py-2 flex items-center justify-between flex-wrap xl:flex-nowrap gap-2 shrink-0">
        <div className="min-w-0">
          <h1 className="text-sm font-bold text-white flex items-center gap-2 flex-wrap">
            <span className="truncate">
              Интерактивная карта •{' '}
              {isWinter ? 'Площадь 40×28 м (Зима)' : 'Атриум 32×24 м (Пылесос)'}
            </span>
            <MissionStateBadge
              state={telemetry.mission_state}
              labelOverride={telemetry.mission_state_ru}
            />
          </h1>
          <p className="text-[11px] text-slate-400 truncate">
            Колесо мыши — масштаб, перетаскивание — панорамирование, клик по объекту или зоне — карточка инспекции.
          </p>
        </div>

        {/* Layer Toggles */}
        <div className="flex items-center gap-1 flex-wrap xl:flex-nowrap shrink-0">
          {(
            [
              { key: 'showCoverage', label: 'Покрытие', icon: Layers },
              { key: 'showPath', label: 'Маршрут', icon: Route },
              { key: 'showLidar', label: 'LiDAR', icon: Radar },
              { key: 'showZones', label: 'Зоны', icon: Tag },
              { key: 'showObstacles', label: 'Объекты', icon: Eye },
              { key: 'showIncidents', label: 'Инциденты', icon: Camera },
            ] as Array<{
              key: keyof MapLayerToggles;
              label: string;
              icon: React.ComponentType<{ className?: string }>;
            }>
          ).map(({ key, label, icon: Icon }) => {
            const on = layers[key];
            return (
              <button
                key={key}
                type="button"
                onClick={() => toggleLayer(key)}
                className={`inline-flex items-center gap-1 px-2 py-1 rounded-lg border text-[11px] font-medium whitespace-nowrap transition-colors ${
                  on
                    ? 'bg-cyan-500/15 border-cyan-400/45 text-cyan-200'
                    : 'bg-slate-900/80 border-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{label}</span>
              </button>
            );
          })}

          {!selection && (
            <button
              type="button"
              onClick={() =>
                setSelection(
                  siteIncidents[0]
                    ? { type: 'incident', incidentId: siteIncidents[0].id }
                    : mapData.zones[0]
                      ? { type: 'zone', zoneId: mapData.zones[0].id }
                      : { type: 'incidents_list' }
                )
              }
              className="inline-flex items-center gap-1 px-2 py-1 rounded-lg border bg-slate-800 hover:bg-slate-700 border-slate-700 text-[11px] font-medium text-cyan-200 whitespace-nowrap transition-colors"
              title="Открыть карточку инспекции"
            >
              <PanelRightOpen className="w-3.5 h-3.5" />
              <span>Инспектор</span>
            </button>
          )}
        </div>
      </div>

      {/* Main Split: Full-Breathing-Room 60 FPS Canvas + Right-Hand Inspection Card */}
      <div className="flex-1 min-h-0 flex gap-3.5">
        <div className="flex-1 min-w-0 flex flex-col gap-2">
          {/* Dynamic Pedestrian / Obstacle Alert Ribbon */}
          {telemetry.robot.obstacle_detected && (
            <div className="rounded-xl bg-red-950/85 border border-red-500/50 px-3.5 py-2 flex items-center justify-between gap-3 shadow-glowRed shrink-0">
              <div className="flex items-center gap-2 text-xs">
                <ShieldAlert className="w-4 h-4 text-red-400 animate-pulse shrink-0" />
                <span className="font-bold text-red-200">ПРЕПЯТСТВИЕ НА МАРШРУТЕ</span>
                <span className="text-red-300/90">
                  Безопасная остановка (дистанция{' '}
                  <strong className="font-mono-num">
                    {telemetry.robot.obstacle_distance_m?.toFixed(2) ?? '1.10'} м
                  </strong>
                  ) • Навесной модуль заблокирован по аппаратному Interlock.
                </span>
              </div>
            </div>
          )}

          {/* Stage 5 Deep Snow Wall / Chute Safety / Crowd Alert Ribbon */}
          {!telemetry.robot.obstacle_detected &&
            (telemetry.robot.deep_snow_mode === 'deep_snow_wall' ||
              telemetry.robot.chute_safety_override ||
              telemetry.robot.crowd_count > 0) && (
              <div
                className={`rounded-xl border px-3.5 py-2 flex items-center justify-between gap-3 flex-wrap shrink-0 ${
                  telemetry.robot.deep_snow_mode === 'deep_snow_wall'
                    ? 'bg-red-950/85 border-red-500/55 shadow-glowRed'
                    : 'bg-amber-950/75 border-amber-500/50'
                }`}
              >
                <div className="flex items-center gap-2 text-xs flex-wrap">
                  {telemetry.robot.deep_snow_mode === 'deep_snow_wall' ? (
                    <>
                      <AlertTriangle className="w-4 h-4 text-red-400 animate-pulse shrink-0" />
                      <span className="font-bold text-red-100">СНЕЖНЫЙ ЗАВАЛ &gt; 0.8 м</span>
                      <span className="text-red-200/90">
                        Непроходимая стена снега — эскалация оператору. Нагрузка шнека:{' '}
                        <strong className="font-mono-num">
                          {Math.round(telemetry.robot.auger_load_pct)}%
                        </strong>
                      </span>
                    </>
                  ) : (
                    <>
                      <Users className="w-4 h-4 text-amber-300 shrink-0" />
                      <span className="font-bold text-amber-100">
                        ТОЛПА НА ПЛОЩАДИ ({telemetry.robot.crowd_count} чел.)
                      </span>
                      <span className="text-amber-200/90">
                        Стоп-кольцо 1.4 м • Соц. замедление 2.5–4.0 м
                        {telemetry.robot.chute_safety_override
                          ? ` • Автоотворот жёлоба (${Math.round(telemetry.robot.chute_angle_deg)}°)`
                          : ''}
                      </span>
                    </>
                  )}
                </div>
              </div>
            )}

          {/* Sensor Snow Fouling Alert Ribbon */}
          {!telemetry.robot.obstacle_detected && sensorFouled && (
            <div className="rounded-xl bg-rose-950/80 border border-rose-500/50 px-3.5 py-2 flex items-center justify-between gap-3 shrink-0">
              <div className="flex items-center gap-2 text-xs">
                <Flame className="w-4 h-4 text-amber-300 animate-pulse shrink-0" />
                <span className="font-bold text-rose-100">
                  ЗАЛЕПЛЕНИЕ ОПТИКИ СНЕГОМ ({occlusion}%)
                </span>
                <span className="text-rose-200/85">
                  {telemetry.resources.sensor_heater_active
                    ? 'Выполняется обогрев и оттайка камер PerceptionDeck.'
                    : 'Рекомендуется включить обогрев оптики или оттайку на тёплой станции.'}
                </span>
              </div>
              <button
                type="button"
                onClick={() => void toggleSensorHeater(!telemetry.resources.sensor_heater_active)}
                className="px-2.5 py-1 rounded-lg bg-amber-500/25 hover:bg-amber-500/35 border border-amber-400/50 text-amber-100 text-[11px] font-semibold shrink-0"
              >
                {telemetry.resources.sensor_heater_active ? 'Обогрев ВКЛ' : 'Включить обогрев'}
              </button>
            </div>
          )}

          {/* 60 FPS Architectural Blueprint Canvas */}
          <div className="flex-1 min-h-0">
            <SiteMapCanvas
              mapData={mapData}
              telemetry={telemetry}
              incidents={incidents}
              lighting={activeLighting}
              layers={layers}
              selectedIncidentId={selectedIncidentId}
              selectedTargetId={selectedTargetId}
              selectedZoneId={selectedZoneId}
              onSelectIncident={handleSelectIncident}
              onSelectTarget={handleSelectTarget}
              onSelectZone={handleSelectZone}
              interactive
            />
          </div>

          {/* Compact Go2-Style Bottom Legend & Live Coordinates Bar */}
          <div className="scada-card-flat rounded-xl px-3.5 py-2 flex items-center justify-between flex-wrap gap-2.5 text-[11px] text-slate-400 shrink-0">
            <div className="flex items-center flex-wrap gap-x-3.5 gap-y-1">
              {isWinter ? (
                <>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-sm bg-slate-200/20 border border-slate-200" />
                    Сухой снег
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-sm bg-blue-500/30 border border-blue-400" />
                    Мокрый снег
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rotate-45 bg-cyan-400/30 border border-cyan-300" />
                    Наледь
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-sm border border-dashed border-orange-400 bg-orange-500/20" />
                    Объезд (конус)
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-3.5 h-2 rounded-sm bg-emerald-500/35 border border-emerald-400/60" />
                    Убрано
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-3.5 h-0.5 border-b border-dashed border-sky-400 inline-block" />
                    Змейка
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span
                      className={`w-2.5 h-2.5 rounded-full border ${
                        telemetry.robot.chute_safety_override
                          ? 'bg-amber-500/60 border-cyan-300'
                          : 'bg-violet-500/50 border-violet-300'
                      }`}
                    />
                    {telemetry.robot.chute_safety_override ? 'Автоотворот' : 'Выброс'}{' '}
                    {Math.round(telemetry.robot.chute_angle_deg)}°
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-full border border-dashed border-amber-400 bg-amber-500/25" />
                    Пешеходы (1.4 м)
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-sm bg-red-500/35 border border-red-400" />
                    Завал &gt;0.8 м
                  </span>
                </>
              ) : (
                <>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-sm bg-amber-400/30 border border-amber-400" />
                    Сухой мусор
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-sm border border-dashed border-red-400 bg-blue-500/30" />
                    Лужа (объезд)
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-2.5 h-2.5 rounded-sm border border-dashed border-orange-400 bg-orange-500/20" />
                    Рюкзак (объезд)
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-3.5 h-2 rounded-sm bg-emerald-500/35 border border-emerald-400/60" />
                    Убрано
                  </span>
                  <span className="inline-flex items-center gap-1.5">
                    <span className="w-3.5 h-0.5 border-b border-dashed border-sky-400 inline-block" />
                    Маршрут
                  </span>
                </>
              )}
            </div>

            <div className="font-mono-num text-slate-300 whitespace-nowrap">
              Док: [{mapData.dock_station.x.toFixed(1)}, {mapData.dock_station.y.toFixed(1)}] •
              CleanBot S1: [{telemetry.robot.pose.x.toFixed(2)}, {telemetry.robot.pose.y.toFixed(2)}] •{' '}
              <span className="text-emerald-300 font-semibold">
                {telemetry.coverage.coverage_pct.toFixed(1)}%
              </span>
            </div>
          </div>
        </div>

        {/* Right-Hand Interactive Inspection Card (Go2 Station Card Standard) */}
        {selection && (
          <MapInspectorCard
            mapData={mapData}
            siteIncidents={siteIncidents}
            selection={selection}
            onChangeSelection={setSelection}
            onClose={() => setSelection(null)}
          />
        )}
      </div>
    </div>
  );
};
