import React, { useState } from 'react';
import {
  Camera,
  Eye,
  Layers,
  Map as MapIcon,
  Navigation,
  Radar,
  ShieldAlert,
} from 'lucide-react';
import {
  DEFAULT_MAP_LAYERS,
  SiteMapCanvas,
  type MapLayerToggles,
} from '../components/SiteMapCanvas';
import { IncidentKindBadge, MissionStateBadge } from '../components/StatusBadges';
import { ACTION_TAKEN_RU, formatTimestamp } from '../constants/cleaner';
import { useApp } from '../context/AppContext';
import type { IncidentRecord } from '../types/api';

export const MapView: React.FC = () => {
  const {
    mapData,
    telemetry,
    incidents,
    activeSiteId,
    activeLighting,
    openIncidentLightbox,
  } = useApp();

  const [layers, setLayers] = useState<MapLayerToggles>(DEFAULT_MAP_LAYERS);
  const [selectedIncident, setSelectedIncident] = useState<IncidentRecord | null>(null);

  const isWinter = activeSiteId === 'street_plaza';
  const siteIncidents = incidents.filter((i) => i.site_id === activeSiteId);

  const toggleLayer = (key: keyof MapLayerToggles) => {
    setLayers((prev) => ({ ...prev, [key]: !prev[key] }));
  };

  const handleSelectIncident = (inc: IncidentRecord) => {
    setSelectedIncident(inc);
    openIncidentLightbox(inc);
  };

  return (
    <div className="space-y-3">
      {/* Top Toolbar */}
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div className="flex items-center gap-2.5 flex-wrap">
          <MapIcon className="w-5 h-5 text-cyan-400" />
          <h1 className="text-lg font-bold text-white">
            Интерактивная карта 60 FPS ·{' '}
            {isWinter ? 'Площадь 40×28 м (Зима)' : 'Атриум кампуса 32×24 м'}
          </h1>
          <MissionStateBadge
            state={telemetry.mission_state}
            labelOverride={telemetry.mission_state_ru}
          />
        </div>

        {/* Layer Toggle Bar */}
        <div className="flex items-center gap-1.5 flex-wrap">
          {(
            [
              { key: 'showLidar', label: 'LiDAR', icon: Radar },
              { key: 'showCoverage', label: 'Сетка', icon: Layers },
              { key: 'showZones', label: 'Зоны', icon: Eye },
              { key: 'showObstacles', label: 'Препятствия', icon: ShieldAlert },
              { key: 'showPath', label: 'Маршрут A*', icon: Navigation },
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
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-lg border text-xs font-medium transition-colors ${
                  on
                    ? 'bg-cyan-500/15 border-cyan-400/45 text-cyan-100'
                    : 'bg-slate-900 border-slate-800 text-slate-400 hover:text-slate-200'
                }`}
              >
                <Icon className="w-3.5 h-3.5" />
                <span>{label}</span>
              </button>
            );
          })}
        </div>
      </div>

      {/* Main Canvas + Right Side Legend/Incidents Panel */}
      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        <div className="xl:col-span-9 h-[680px]">
          <SiteMapCanvas
            mapData={mapData}
            telemetry={telemetry}
            incidents={incidents}
            lighting={activeLighting}
            layers={layers}
            selectedIncidentId={selectedIncident?.id ?? null}
            onSelectIncident={handleSelectIncident}
          />
        </div>

        <div className="xl:col-span-3 space-y-3 flex flex-col h-[680px]">
          {/* Site Legend */}
          <div className="scada-card rounded-xl p-3.5 space-y-2.5 shrink-0">
            <h2 className="text-xs font-bold uppercase tracking-wider text-slate-300">
              Легенда карты
            </h2>
            <div className="space-y-1.5 text-xs text-slate-300">
              {isWinter ? (
                <>
                  <div className="flex items-center gap-2">
                    <span className="w-3.5 h-3.5 rounded bg-[#9EB2C8] border border-slate-400 shrink-0" />
                    <span>Неубранный снег на площади</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-3.5 h-3.5 rounded bg-[#1A2434] border border-cyan-500/40 shrink-0" />
                    <span>Расчищенная мокрая брусчатка</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-3.5 h-3.5 rounded bg-slate-200/80 border border-dashed border-sky-400 shrink-0" />
                    <span>Зоны отвала снега (DUMP)</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-3.5 h-3.5 rounded-full bg-cyan-400/70 border border-cyan-200 shrink-0" />
                    <span>Наледь / гололёд (реагент)</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-3.5 h-3.5 rounded-full bg-orange-500 border border-orange-200 shrink-0" />
                    <span>Дорожный конус (объезд)</span>
                  </div>
                </>
              ) : (
                <>
                  <div className="flex items-center gap-2">
                    <span className="w-3.5 h-3.5 rounded bg-[#1C2940] border border-slate-500 shrink-0" />
                    <span>Керамогранит кампуса</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-3.5 h-3.5 rounded bg-emerald-500/30 border border-emerald-400/50 shrink-0" />
                    <span>Убранные клетки покрытия</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-3.5 h-3.5 rounded-full bg-amber-400/70 border border-amber-200 shrink-0" />
                    <span>Сухой мусор (всасывание)</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-3.5 h-3.5 rounded-full bg-blue-600 border border-blue-300 shrink-0" />
                    <span>Лужа wet_hazard (НЕ сосать!)</span>
                  </div>
                  <div className="flex items-center gap-2">
                    <span className="w-3.5 h-3.5 rounded-full bg-orange-500 border border-orange-200 shrink-0" />
                    <span>Крупный предмет / рюкзак</span>
                  </div>
                </>
              )}
              <div className="flex items-center gap-2 pt-1 border-t border-slate-800">
                <span className="w-3.5 h-3.5 rounded bg-violet-500 border border-violet-200 shrink-0" />
                <span>CleanBot S1 (3-модульный + выброс)</span>
              </div>
            </div>
          </div>

          {/* Clickable Incident List */}
          <div className="scada-card rounded-xl p-3.5 flex-1 min-h-0 flex flex-col gap-2">
            <div className="flex items-center justify-between">
              <h2 className="text-xs font-bold uppercase tracking-wider text-slate-300">
                Фотоинциденты на карте
              </h2>
              <span className="font-mono-num text-[11px] text-cyan-300">
                {siteIncidents.length}
              </span>
            </div>
            <p className="text-[11px] text-slate-400">
              Нажмите на маркер на карте или строку ниже, чтобы открыть сравнение «До / После».
            </p>
            <div className="flex-1 overflow-y-auto space-y-2 pr-1">
              {siteIncidents.length === 0 ? (
                <div className="text-xs text-slate-500 py-8 text-center">
                  На этой локации пока нет зафиксированных инцидентов.
                </div>
              ) : (
                siteIncidents.map((inc) => (
                  <button
                    key={inc.id}
                    type="button"
                    onClick={() => handleSelectIncident(inc)}
                    className={`w-full text-left rounded-lg border p-2.5 transition-all ${
                      selectedIncident?.id === inc.id
                        ? 'bg-cyan-500/15 border-cyan-400/50'
                        : 'bg-[#0A1120] hover:bg-slate-800/70 border-slate-800'
                    }`}
                  >
                    <div className="flex items-center justify-between gap-2">
                      <IncidentKindBadge kind={inc.kind} />
                      <span className="font-mono-num text-[10px] text-slate-500">
                        {formatTimestamp(inc.created_at)}
                      </span>
                    </div>
                    <div className="text-[11px] text-slate-300 mt-1.5 flex items-center justify-between">
                      <span>{ACTION_TAKEN_RU[inc.action_taken] ?? inc.action_taken}</span>
                      <span className="font-mono-num text-slate-400">
                        ({inc.x.toFixed(1)}, {inc.y.toFixed(1)})
                      </span>
                    </div>
                  </button>
                ))
              )}
            </div>
          </div>
        </div>
      </div>
    </div>
  );
};
