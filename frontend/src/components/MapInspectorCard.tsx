import React, { useEffect, useMemo, useState } from 'react';
import {
  AlertTriangle,
  Camera,
  Check,
  CheckCircle2,
  Eye,
  ImageOff,
  Layers,
  MapPin,
  Maximize2,
  Sparkles,
  X,
} from 'lucide-react';
import { api } from '../api/client';
import {
  ACTION_TAKEN_RU,
  CLEANING_MODE_META,
  INCIDENT_KIND_META,
  formatDateTime,
  formatTimestamp,
} from '../constants/cleaner';
import { useApp } from '../context/AppContext';
import type {
  IncidentKind,
  IncidentRecord,
  MapData,
  MapTarget,
  OperatorStatus,
  ZoneConfig,
} from '../types/api';
import { IncidentKindBadge, OperatorStatusBadge } from './StatusBadges';

export type MapSelection =
  | { type: 'incident'; incidentId: number }
  | { type: 'target'; targetId: string }
  | { type: 'zone'; zoneId: string }
  | { type: 'incidents_list' };

type PhotoTab = 'before' | 'after' | 'annotated';

const PLANNED_ACTION_BY_KIND: Record<IncidentKind, string> = {
  dry_snow: 'Уборка шнекоротором / отвалом',
  wet_snow: 'Усиленный проход (Турбо-шнек)',
  ice_patch: 'Пометка наледи (требуется реагент)',
  dry_trash: 'Сухое всасывание в бункер 35 л',
  wet_hazard: 'Объезд по A* (запрет всасывания!)',
  large_obstacle: 'Безопасный объезд препятствия по A*',
  sensor_snow_fouled: 'Обогрев оптики / оттайка на станции',
  deep_snow_wall: 'Эскалация оператору (завал > 0.8 м)',
  deferred_crowd: 'Отложить зону до ухода толпы',
};

interface MapInspectorCardProps {
  mapData: MapData;
  siteIncidents: IncidentRecord[];
  selection: MapSelection;
  onChangeSelection: (sel: MapSelection) => void;
  onClose: () => void;
}

export const MapInspectorCard: React.FC<MapInspectorCardProps> = ({
  mapData,
  siteIncidents,
  selection,
  onChangeSelection,
  onClose,
}) => {
  const { setLightbox, openIncidentLightbox, refreshIncidents, pushToast } = useApp();

  const [photoTab, setPhotoTab] = useState<PhotoTab>('before');
  const [imgFailed, setImgFailed] = useState(false);
  const [noteDraft, setNoteDraft] = useState('');
  const [reviewBusy, setReviewBusy] = useState(false);

  // Resolve active incident / target / zone cleanly
  const resolved = useMemo(() => {
    if (selection.type === 'incident') {
      const incident = siteIncidents.find((i) => i.id === selection.incidentId) ?? null;
      const target = incident
        ? mapData.targets.find(
            (t) =>
              (incident.target_id && t.id === incident.target_id) ||
              Math.hypot(t.x - incident.x, t.y - incident.y) < 0.75
          ) ?? null
        : null;
      const zone =
        mapData.zones.find((z) => z.id === (incident?.zone_id ?? target?.zone_id)) ?? null;
      return { mode: 'item' as const, incident, target, zone };
    }
    if (selection.type === 'target') {
      const target = mapData.targets.find((t) => t.id === selection.targetId) ?? null;
      const incident = target
        ? siteIncidents.find(
            (i) =>
              i.target_id === target.id || Math.hypot(i.x - target.x, i.y - target.y) < 0.75
          ) ?? null
        : null;
      const zone = mapData.zones.find((z) => z.id === target?.zone_id) ?? null;
      return { mode: 'item' as const, incident, target, zone };
    }
    if (selection.type === 'zone') {
      const zone = mapData.zones.find((z) => z.id === selection.zoneId) ?? mapData.zones[0] ?? null;
      return { mode: 'zone' as const, incident: null, target: null, zone };
    }
    return { mode: 'list' as const, incident: null, target: null, zone: null };
  }, [mapData.targets, mapData.zones, selection, siteIncidents]);

  // Pick best default photo tab when selection changes
  useEffect(() => {
    const inc = resolved.incident;
    setImgFailed(false);
    setNoteDraft(inc?.operator_note ?? '');
    if (!inc) {
      setPhotoTab('before');
      return;
    }
    if (inc.annotated_image_url) setPhotoTab('annotated');
    else if (inc.before_image_url) setPhotoTab('before');
    else if (inc.after_image_url) setPhotoTab('after');
    else setPhotoTab('before');
  }, [resolved.incident?.id, resolved.target?.id]);

  // Reset image error state when user toggles photo tab
  useEffect(() => {
    setImgFailed(false);
  }, [photoTab]);

  // Zone live coverage stats
  const zoneStats = useMemo(() => {
    const map = new Map<string, { cleaned: number; total: number; pct: number }>();
    for (const z of mapData.zones) {
      map.set(z.id, { cleaned: 0, total: 0, pct: 0 });
    }
    for (const c of mapData.coverage_cells) {
      const s = map.get(c.zone_id);
      if (!s) continue;
      s.total += 1;
      if (c.status === 'cleaned' || c.status === 'spot_turbo') {
        s.cleaned += 1;
      }
    }
    for (const s of map.values()) {
      s.pct = s.total > 0 ? (s.cleaned / s.total) * 100 : 0;
    }
    return map;
  }, [mapData.coverage_cells, mapData.zones]);

  const activePhotoUrl = useMemo(() => {
    const inc = resolved.incident;
    if (!inc) return null;
    if (photoTab === 'after') return inc.after_image_url;
    if (photoTab === 'annotated') return inc.annotated_image_url;
    return inc.before_image_url;
  }, [photoTab, resolved.incident]);

  const handleOpenFullLightbox = (inc: IncidentRecord) => {
    const hasCompare = Boolean(inc.before_image_url && inc.after_image_url);
    const meta: Array<{ label: string; value: string }> = [
      { label: 'Зона', value: inc.zone_id ?? '—' },
      { label: 'Координаты', value: `X ${inc.x.toFixed(2)} • Y ${inc.y.toFixed(2)} м` },
      { label: 'Уверенность CV', value: `${Math.round(inc.confidence * 100)}%` },
    ];
    if (inc.before_score !== null && inc.after_score !== null) {
      meta.push({
        label: 'Чистота До → После',
        value: `${Math.round(inc.before_score)}% → ${Math.round(inc.after_score)}%`,
      });
    }
    setLightbox({
      title: `Инцидент #${inc.id} · ${resolved.target?.label || inc.target_id || INCIDENT_KIND_META[inc.kind]?.ru}`,
      subtitle: `Локация: ${inc.site_id === 'street_plaza' ? 'Улица · Зима' : 'Кампус · Внутри'}`,
      beforeUrl: inc.before_image_url,
      afterUrl: inc.after_image_url,
      annotatedUrl: inc.annotated_image_url,
      initialTab:
        photoTab === 'annotated' && inc.annotated_image_url
          ? 'annotated'
          : hasCompare
            ? 'compare'
            : photoTab,
      metadata: meta,
    });
  };

  const handleReview = async (inc: IncidentRecord, operator_status: OperatorStatus) => {
    setReviewBusy(true);
    try {
      await api.reviewIncident(inc.id, {
        operator_status,
        operator_note: noteDraft.trim() || undefined,
      });
      await refreshIncidents();
      pushToast({
        type: 'success',
        title: `Инцидент #${inc.id} обновлён`,
        detail:
          operator_status === 'confirmed'
            ? 'Статус: Подтверждено диспетчером'
            : operator_status === 'false_positive'
              ? 'Статус: Ложное срабатывание'
              : 'Статус: Устранено',
      });
    } catch (err) {
      pushToast({
        type: 'error',
        title: 'Ошибка сохранения статуса',
        detail: err instanceof Error ? err.message : 'Нет ответа от сервера',
      });
    } finally {
      setReviewBusy(false);
    }
  };

  // Header metadata
  let headerTitle = 'Инспектор карты';
  let headerBadge: string | null = null;
  let headerSub = mapData.site.name;
  let accentDotColor = '#22D3EE';

  if (resolved.mode === 'item') {
    const inc = resolved.incident;
    const tgt = resolved.target;
    const kind = inc?.kind ?? tgt?.kind ?? 'dry_snow';
    accentDotColor = INCIDENT_KIND_META[kind]?.color ?? '#22D3EE';
    if (inc && tgt) {
      headerTitle = tgt.label;
      headerBadge = `#${inc.id} · ${tgt.id}`;
      headerSub = `${resolved.zone ? `Зона ${resolved.zone.code} (${resolved.zone.name})` : 'Локация'} • Фотоинцидент CV`;
    } else if (inc) {
      headerTitle = `Инцидент #${inc.id}`;
      headerBadge = inc.zone_id ? `Зона ${inc.zone_id}` : INCIDENT_KIND_META[inc.kind]?.short;
      headerSub = INCIDENT_KIND_META[inc.kind]?.ru ?? inc.kind;
    } else if (tgt) {
      headerTitle = tgt.label;
      headerBadge = tgt.id;
      headerSub = resolved.zone
        ? `Зона ${resolved.zone.code} • ${resolved.zone.name}`
        : INCIDENT_KIND_META[tgt.kind]?.ru ?? tgt.kind;
    }
  } else if (resolved.mode === 'zone' && resolved.zone) {
    headerTitle = `Зона ${resolved.zone.code}`;
    headerBadge = `Приоритет #${resolved.zone.priority}`;
    headerSub = resolved.zone.name;
    accentDotColor = resolved.zone.color;
  } else {
    headerTitle = 'Фотоинциденты CV';
    headerBadge = `${siteIncidents.length} шт.`;
    headerSub = 'Нажмите строку или маркер на карте для инспекции';
  }

  return (
    <aside className="w-[360px] shrink-0 scada-card rounded-2xl flex flex-col overflow-hidden h-full">
      {/* Header (Go2 Station Card aesthetic) */}
      <div className="px-4 py-3 border-b border-slate-800/90 flex items-start justify-between gap-2 bg-gradient-to-r from-cyan-500/10 to-transparent shrink-0">
        <div className="min-w-0">
          <div className="flex items-center gap-2 flex-wrap">
            <span
              className="w-2.5 h-2.5 rounded-full shrink-0"
              style={{ backgroundColor: accentDotColor }}
            />
            <span className="text-sm font-bold text-white leading-tight truncate">
              {headerTitle}
            </span>
            {headerBadge && (
              <span className="px-1.5 py-0.5 rounded bg-slate-800/95 border border-slate-700 font-mono-num text-[10px] text-cyan-300 shrink-0">
                {headerBadge}
              </span>
            )}
          </div>
          <div className="text-[11px] text-slate-400 mt-1 truncate">{headerSub}</div>
        </div>
        <button
          type="button"
          onClick={onClose}
          className="p-1 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800 shrink-0"
          aria-label="Скрыть карточку инспекции"
        >
          <X className="w-4 h-4" />
        </button>
      </div>

      {/* Quick Switcher Strip: Zones (E1/S1/G1/P1) + Photo Incidents */}
      <div className="px-3 py-2 border-b border-slate-800/80 bg-[#0A1120]/80 flex items-center gap-1 flex-wrap shrink-0">
        {mapData.zones.map((z) => {
          const active = selection.type === 'zone' && selection.zoneId === z.id;
          return (
            <button
              key={z.id}
              type="button"
              onClick={() => onChangeSelection({ type: 'zone', zoneId: z.id })}
              className={`px-2 py-0.5 rounded-md border text-[10px] font-mono font-bold transition-colors ${
                active
                  ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-100'
                  : 'bg-slate-900/80 border-slate-800 text-slate-400 hover:text-slate-200 hover:border-slate-700'
              }`}
              title={`${z.code}: ${z.name}`}
            >
              {z.code}
            </button>
          );
        })}
        <div className="flex-1" />
        <button
          type="button"
          onClick={() => onChangeSelection({ type: 'incidents_list' })}
          className={`inline-flex items-center gap-1 px-2 py-0.5 rounded-md border text-[10px] font-semibold transition-colors ${
            selection.type === 'incidents_list'
              ? 'bg-cyan-500/20 border-cyan-400/60 text-cyan-100'
              : 'bg-slate-900/80 border-slate-800 text-slate-300 hover:border-slate-700'
          }`}
        >
          <Camera className="w-3 h-3 text-cyan-400" />
          <span>Фото ({siteIncidents.length})</span>
        </button>
      </div>

      {/* Scrollable Inspector Body */}
      <div className="flex-1 min-h-0 overflow-y-auto p-3 space-y-2.5">
        {resolved.mode === 'item' && (resolved.incident || resolved.target) ? (
          (() => {
            const inc = resolved.incident;
            const tgt = resolved.target;
            const kind: IncidentKind = inc?.kind ?? tgt?.kind ?? 'dry_snow';
            const kindMeta = INCIDENT_KIND_META[kind] ?? INCIDENT_KIND_META.dry_snow;
            const coordX = inc?.x ?? tgt?.x ?? 0;
            const coordY = inc?.y ?? tgt?.y ?? 0;
            const hasSnowDepth =
              (kind === 'dry_snow' || kind === 'wet_snow' || kind === 'ice_patch') &&
              Boolean(tgt?.depth_cm && tgt.depth_cm > 0);

            return (
              <>
                {/* Large Embedded CV Before / After / Annotated Photo Card */}
                <div className="rounded-xl overflow-hidden bg-[#060C15] border border-slate-800">
                  {/* Photo Mode Toggle Header */}
                  <div className="px-2.5 py-1.5 bg-slate-900/90 border-b border-slate-800 flex items-center justify-between gap-2">
                    <div className="inline-flex rounded-md bg-slate-950 p-0.5 border border-slate-800">
                      {(
                        [
                          { id: 'before', label: 'До', enabled: Boolean(inc?.before_image_url) },
                          { id: 'after', label: 'После', enabled: Boolean(inc?.after_image_url) },
                          {
                            id: 'annotated',
                            label: 'CV Разметка',
                            enabled: Boolean(inc?.annotated_image_url),
                          },
                        ] as Array<{ id: PhotoTab; label: string; enabled: boolean }>
                      ).map((t) => (
                        <button
                          key={t.id}
                          type="button"
                          disabled={!t.enabled}
                          onClick={() => setPhotoTab(t.id)}
                          className={`px-2 py-0.5 rounded text-[10px] font-semibold transition-colors ${
                            photoTab === t.id && t.enabled
                              ? 'bg-cyan-600 text-white'
                              : 'text-slate-400 hover:text-slate-200 disabled:opacity-30'
                          }`}
                        >
                          {t.label}
                        </button>
                      ))}
                    </div>

                    {inc && (
                      <button
                        type="button"
                        onClick={() => handleOpenFullLightbox(inc)}
                        className="inline-flex items-center gap-1 px-2 py-0.5 rounded bg-slate-800 hover:bg-cyan-600/30 border border-slate-700 hover:border-cyan-400/50 text-[10px] font-semibold text-cyan-200 transition-colors"
                        title="Открыть сравнение До / После на весь экран"
                      >
                        <Maximize2 className="w-3 h-3" />
                        <span>Lightbox</span>
                      </button>
                    )}
                  </div>

                  {/* Embedded Photo Viewport */}
                  {inc && activePhotoUrl && !imgFailed ? (
                    <button
                      type="button"
                      onClick={() => handleOpenFullLightbox(inc)}
                      className="group relative block w-full aspect-[16/9] bg-[#04080F] overflow-hidden"
                    >
                      <img
                        src={activePhotoUrl}
                        alt={`CV кадр: ${headerTitle}`}
                        onError={() => setImgFailed(true)}
                        className="w-full h-full object-cover"
                      />
                      <div className="absolute inset-0 bg-black/0 group-hover:bg-black/45 transition-colors flex items-center justify-center">
                        <span className="opacity-0 group-hover:opacity-100 transition-opacity inline-flex items-center gap-1.5 px-3 py-1.5 rounded-lg bg-slate-950/90 text-xs font-semibold text-white border border-cyan-400/50">
                          <Eye className="w-3.5 h-3.5 text-cyan-400" />
                          Открыть «До / После»
                        </span>
                      </div>
                    </button>
                  ) : (
                    <div className="aspect-[16/9] flex flex-col items-center justify-center px-4 text-center gap-1.5 bg-[#060C15]">
                      {inc ? (
                        <>
                          <ImageOff className="w-6 h-6 text-slate-600" />
                          <span className="text-xs text-slate-400">
                            Снимок для вкладки недоступен
                          </span>
                        </>
                      ) : (
                        <>
                          <Camera className="w-6 h-6 text-cyan-500/50" />
                          <span className="text-xs font-medium text-slate-300">
                            Ожидает фиксации камерой CV
                          </span>
                          <span className="text-[11px] text-slate-500">
                            Фото «До / После» появится при подходе CleanBot S1
                          </span>
                        </>
                      )}
                    </div>
                  )}

                  {/* Coordinates + Timestamp Footer (Go2 style) */}
                  <div className="px-3 py-1.5 bg-slate-900/85 border-t border-slate-800/80 flex items-center justify-between text-[11px] text-slate-400 font-mono-num">
                    <span className="inline-flex items-center gap-1 text-slate-300">
                      <MapPin className="w-3 h-3 text-cyan-400" />({coordX.toFixed(2)},{' '}
                      {coordY.toFixed(2)}) м
                    </span>
                    <span>
                      {inc
                        ? formatDateTime(inc.created_at)
                        : tgt?.cleared
                          ? 'Расчищено'
                          : 'В плане'}
                    </span>
                  </div>
                </div>

                {/* Class + Status Badges */}
                <div className="flex items-center justify-between gap-2 flex-wrap">
                  <IncidentKindBadge kind={kind} />
                  {inc ? (
                    <OperatorStatusBadge status={inc.operator_status} />
                  ) : (
                    <span
                      className={`inline-flex items-center px-2 py-0.5 rounded-md border text-[11px] font-medium ${
                        tgt?.cleared
                          ? 'bg-emerald-500/15 border-emerald-400/40 text-emerald-200'
                          : 'bg-slate-800/80 border-slate-700 text-slate-300'
                      }`}
                    >
                      {tgt?.cleared ? 'Убрано' : 'Активный объект'}
                    </span>
                  )}
                </div>

                {/* Warning callout (Ice reagent / Wet hazard no-vacuum / Obstacle bypass) */}
                {kindMeta.warning && (
                  <div className="rounded-lg bg-amber-500/10 border border-amber-400/35 px-3 py-2 flex items-start gap-2 text-[11px] text-amber-100">
                    <AlertTriangle className="w-3.5 h-3.5 text-amber-300 shrink-0 mt-0.5" />
                    <span>{kindMeta.warning}</span>
                  </div>
                )}

                {/* Key Telemetry Specs Grid */}
                <div className="grid grid-cols-2 gap-2">
                  <div className="rounded-lg bg-[#0A1120] border border-slate-800 px-2.5 py-2">
                    <div className="text-[10px] text-slate-500">Действие системы</div>
                    <div className="text-[11px] font-semibold text-slate-100 mt-0.5 leading-snug">
                      {inc
                        ? ACTION_TAKEN_RU[inc.action_taken] ?? inc.action_taken
                        : PLANNED_ACTION_BY_KIND[kind]}
                    </div>
                  </div>
                  <div className="rounded-lg bg-[#0A1120] border border-slate-800 px-2.5 py-2">
                    <div className="text-[10px] text-slate-500">
                      {hasSnowDepth
                        ? 'Глубина / Радиус'
                        : inc
                          ? 'Уверенность CV'
                          : 'Радиус зоны'}
                    </div>
                    <div className="font-mono-num text-xs font-bold text-cyan-200 mt-0.5">
                      {hasSnowDepth && tgt
                        ? `${Math.round(tgt.depth_cm ?? 0)} см · r=${tgt.radius_m.toFixed(2)} м`
                        : inc
                          ? `${Math.round(inc.confidence * 100)}%`
                          : `r = ${(tgt?.radius_m ?? 0.5).toFixed(2)} м`}
                    </div>
                  </div>
                </div>

                {/* CV Cleanliness Score (Before -> After) */}
                {inc && (inc.before_score !== null || inc.after_score !== null) && (
                  <div className="rounded-xl bg-[#0A1120] border border-slate-800 px-3 py-2 space-y-1.5">
                    <div className="flex items-center justify-between text-xs">
                      <span className="inline-flex items-center gap-1.5 text-slate-300 font-semibold">
                        <Sparkles className="w-3.5 h-3.5 text-emerald-400" />
                        Оценка чистоты CV
                      </span>
                      <span className="font-mono-num font-bold text-emerald-300">
                        {inc.before_score !== null ? `${Math.round(inc.before_score)}%` : '—'} →{' '}
                        {inc.after_score !== null ? `${Math.round(inc.after_score)}%` : '—'}
                      </span>
                    </div>
                    {inc.before_score !== null && inc.after_score !== null && (
                      <>
                        <div className="relative h-2 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
                          <div
                            className="absolute inset-y-0 left-0 bg-slate-600/60"
                            style={{ width: `${Math.min(100, Math.max(0, inc.before_score))}%` }}
                          />
                          <div
                            className="absolute inset-y-0 left-0 bg-gradient-to-r from-cyan-400 to-emerald-400 transition-all"
                            style={{ width: `${Math.min(100, Math.max(0, inc.after_score))}%` }}
                          />
                        </div>
                        <div className="flex items-center justify-between text-[10px] font-mono-num text-slate-400">
                          <span>CV уверенность: {Math.round(inc.confidence * 100)}%</span>
                          <span className="text-emerald-300 font-semibold">
                            Δ{' '}
                            {inc.after_score - inc.before_score >= 0
                              ? `+${Math.round(inc.after_score - inc.before_score)}%`
                              : `${Math.round(inc.after_score - inc.before_score)}%`}
                          </span>
                        </div>
                      </>
                    )}
                  </div>
                )}

                {/* Operator Verification Block (for recorded incidents) */}
                {inc && (
                  <div className="rounded-xl bg-[#0A1120] border border-slate-800 px-3 py-2.5 space-y-2">
                    <div className="text-[10px] font-bold uppercase tracking-wider text-slate-400">
                      Проверка диспетчером
                    </div>
                    <input
                      type="text"
                      value={noteDraft}
                      onChange={(e) => setNoteDraft(e.target.value)}
                      placeholder={
                        inc.kind === 'ice_patch'
                          ? 'Напр.: Отправлена бригада с реагентом'
                          : 'Примечание оператора...'
                      }
                      className="w-full rounded-lg bg-slate-950/90 border border-slate-700/80 px-2.5 py-1.5 text-xs text-slate-200 placeholder:text-slate-600"
                    />
                    <div className="grid grid-cols-3 gap-1.5">
                      <button
                        type="button"
                        disabled={reviewBusy}
                        onClick={() => void handleReview(inc, 'confirmed')}
                        className="inline-flex items-center justify-center gap-1 py-1.5 px-2 rounded-lg bg-cyan-600/20 hover:bg-cyan-600/35 border border-cyan-500/45 text-cyan-200 text-[11px] font-semibold disabled:opacity-50"
                      >
                        <Check className="w-3 h-3" />
                        <span>Подтв.</span>
                      </button>
                      <button
                        type="button"
                        disabled={reviewBusy}
                        onClick={() => void handleReview(inc, 'false_positive')}
                        className="inline-flex items-center justify-center gap-1 py-1.5 px-2 rounded-lg bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-300 text-[11px] font-semibold disabled:opacity-50"
                      >
                        <X className="w-3 h-3" />
                        <span>Ложное</span>
                      </button>
                      <button
                        type="button"
                        disabled={reviewBusy}
                        onClick={() => void handleReview(inc, 'resolved')}
                        className="inline-flex items-center justify-center gap-1 py-1.5 px-2 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/35 border border-emerald-500/45 text-emerald-200 text-[11px] font-semibold disabled:opacity-50"
                      >
                        <CheckCircle2 className="w-3 h-3" />
                        <span>Устран.</span>
                      </button>
                    </div>
                  </div>
                )}

                {/* Link back to parent zone */}
                {resolved.zone && (
                  <button
                    type="button"
                    onClick={() =>
                      onChangeSelection({ type: 'zone', zoneId: resolved.zone!.id })
                    }
                    className="w-full flex items-center justify-between px-3 py-2 rounded-lg bg-slate-900/70 hover:bg-slate-800/80 border border-slate-800 text-xs text-slate-300 transition-colors"
                  >
                    <span className="inline-flex items-center gap-2">
                      <Layers className="w-3.5 h-3.5 text-cyan-400" />
                      <span>Перейти к зоне {resolved.zone.code}</span>
                    </span>
                    <span className="text-[11px] text-cyan-300">→</span>
                  </button>
                )}
              </>
            );
          })()
        ) : resolved.mode === 'zone' && resolved.zone ? (
          (() => {
            const z: ZoneConfig = resolved.zone;
            const st = zoneStats.get(z.id) ?? { cleaned: 0, total: 0, pct: 0 };
            const zoneTargets = mapData.targets.filter((t) => t.zone_id === z.id);
            const zoneExtraIncidents = siteIncidents.filter(
              (inc) =>
                inc.zone_id === z.id &&
                !zoneTargets.some(
                  (t) =>
                    t.id === inc.target_id || Math.hypot(t.x - inc.x, t.y - inc.y) < 0.75
                )
            );

            return (
              <>
                {/* Zone Stats Card */}
                <div className="rounded-xl bg-[#0A1120] border border-slate-800 p-3 space-y-2.5">
                  <div className="flex items-center justify-between">
                    <span className="text-xs font-semibold text-slate-300">Покрытие зоны</span>
                    <span className="font-mono-num text-sm font-extrabold text-emerald-300">
                      {st.pct.toFixed(1)}%
                    </span>
                  </div>
                  <div className="h-2 rounded-full bg-slate-900 border border-slate-800 overflow-hidden">
                    <div
                      className="h-full bg-gradient-to-r from-cyan-400 to-emerald-400 transition-all duration-300"
                      style={{ width: `${Math.min(100, st.pct)}%` }}
                    />
                  </div>
                  <div className="grid grid-cols-2 gap-2 pt-1 text-[11px]">
                    <div className="rounded-lg bg-slate-950/75 border border-slate-800/80 px-2.5 py-1.5">
                      <div className="text-[10px] text-slate-500">Площадь</div>
                      <div className="font-mono-num font-bold text-slate-100">
                        {z.area_m2.toFixed(1)} м²
                      </div>
                    </div>
                    <div className="rounded-lg bg-slate-950/75 border border-slate-800/80 px-2.5 py-1.5">
                      <div className="text-[10px] text-slate-500">Режим уборки</div>
                      <div className="font-semibold text-cyan-200 truncate">
                        {CLEANING_MODE_META[z.default_mode]?.short ?? z.default_mode}
                      </div>
                    </div>
                  </div>
                  <div className="flex items-center justify-between text-[10px] font-mono-num text-slate-400 pt-0.5">
                    <span>
                      Клеток: {st.cleaned} / {st.total || '—'}
                    </span>
                    <span className={z.enabled ? 'text-emerald-300' : 'text-slate-500'}>
                      {z.enabled ? 'Активна в плане' : 'Отключена'}
                    </span>
                  </div>
                </div>

                {/* Targets inside this zone */}
                <div className="space-y-2">
                  <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                    Объекты в зоне ({zoneTargets.length})
                  </div>
                  {zoneTargets.length === 0 ? (
                    <div className="rounded-xl bg-[#0A1120] border border-slate-800 p-4 text-center text-xs text-slate-500">
                      В этой зоне нет целевых объектов.
                    </div>
                  ) : (
                    zoneTargets.map((t: MapTarget) => {
                      const linked =
                        siteIncidents.find(
                          (i) =>
                            i.target_id === t.id || Math.hypot(i.x - t.x, i.y - t.y) < 0.75
                        ) ?? null;
                      return (
                        <button
                          key={t.id}
                          type="button"
                          onClick={() =>
                            linked
                              ? onChangeSelection({ type: 'incident', incidentId: linked.id })
                              : onChangeSelection({ type: 'target', targetId: t.id })
                          }
                          className="w-full text-left rounded-xl bg-[#0A1120] hover:bg-slate-800/75 border border-slate-800/90 hover:border-cyan-500/45 p-2.5 transition-all"
                        >
                          <div className="flex items-center justify-between gap-2">
                            <IncidentKindBadge kind={t.kind} />
                            <div className="flex items-center gap-1.5">
                              {linked && (
                                <span
                                  className="inline-flex items-center gap-0.5 px-1.5 py-0.5 rounded bg-cyan-500/15 border border-cyan-400/40 text-[10px] text-cyan-200 font-semibold"
                                  title="Есть фото CV До/После"
                                >
                                  <Camera className="w-2.5 h-2.5" />
                                  CV
                                </span>
                              )}
                              <span
                                className={`text-[10px] font-mono-num px-1.5 py-0.5 rounded ${
                                  t.cleared
                                    ? 'bg-emerald-500/15 text-emerald-300'
                                    : 'bg-slate-800 text-slate-300'
                                }`}
                              >
                                {t.cleared
                                  ? 'Убрано'
                                  : t.depth_cm && t.depth_cm > 0
                                    ? `${Math.round(t.depth_cm)} см`
                                    : 'План'}
                              </span>
                            </div>
                          </div>
                          <div className="text-xs font-medium text-slate-100 mt-1.5 leading-snug">
                            {t.label}
                          </div>
                          <div className="text-[10px] font-mono-num text-slate-400 mt-1 flex items-center justify-between">
                            <span>{t.id}</span>
                            <span>
                              ({t.x.toFixed(1)}, {t.y.toFixed(1)}) м
                            </span>
                          </div>
                        </button>
                      );
                    })
                  )}
                </div>

                {/* Extra non-target incidents in zone (e.g. sensor_snow_fouled) */}
                {zoneExtraIncidents.length > 0 && (
                  <div className="space-y-2">
                    <div className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                      Доп. инциденты CV ({zoneExtraIncidents.length})
                    </div>
                    {zoneExtraIncidents.map((inc) => (
                      <button
                        key={inc.id}
                        type="button"
                        onClick={() =>
                          onChangeSelection({ type: 'incident', incidentId: inc.id })
                        }
                        className="w-full text-left rounded-xl bg-[#0A1120] hover:bg-slate-800/75 border border-slate-800 hover:border-cyan-500/40 p-2.5 transition-all"
                      >
                        <div className="flex items-center justify-between gap-2">
                          <IncidentKindBadge kind={inc.kind} />
                          <span className="font-mono-num text-[10px] text-slate-500">
                            {formatTimestamp(inc.created_at)}
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-300 mt-1 flex items-center justify-between">
                          <span>{ACTION_TAKEN_RU[inc.action_taken] ?? inc.action_taken}</span>
                          <span className="font-mono-num text-slate-400">#{inc.id}</span>
                        </div>
                      </button>
                    ))}
                  </div>
                )}
              </>
            );
          })()
        ) : (
          /* Photo Incidents List View */
          <div className="space-y-2">
            {siteIncidents.length === 0 ? (
              <div className="rounded-xl bg-[#0A1120] border border-slate-800 p-6 text-center space-y-1.5">
                <Camera className="w-6 h-6 text-slate-600 mx-auto" />
                <div className="text-xs font-medium text-slate-300">
                  Нет записанных фотоинцидентов
                </div>
                <div className="text-[11px] text-slate-500">
                  Запустите уборку или демо-сценарий, либо кликните любой объект/зону на карте.
                </div>
              </div>
            ) : (
              siteIncidents.map((inc) => {
                const thumb = inc.annotated_image_url || inc.before_image_url || inc.after_image_url;
                return (
                  <div
                    key={inc.id}
                    className="rounded-xl bg-[#0A1120] hover:bg-slate-800/70 border border-slate-800 hover:border-cyan-500/45 p-2.5 transition-all"
                  >
                    <div className="flex items-start gap-2.5">
                      {thumb && (
                        <button
                          type="button"
                          onClick={() => openIncidentLightbox(inc)}
                          className="w-16 h-12 rounded-lg overflow-hidden border border-slate-700 hover:border-cyan-400 shrink-0 bg-slate-950"
                          title="Открыть фото До / После"
                        >
                          <img
                            src={thumb}
                            alt={`#${inc.id}`}
                            className="w-full h-full object-cover"
                          />
                        </button>
                      )}
                      <button
                        type="button"
                        onClick={() =>
                          onChangeSelection({ type: 'incident', incidentId: inc.id })
                        }
                        className="flex-1 min-w-0 text-left"
                      >
                        <div className="flex items-center justify-between gap-1.5">
                          <IncidentKindBadge kind={inc.kind} />
                          <span className="font-mono-num text-[10px] text-slate-500">
                            #{inc.id}
                          </span>
                        </div>
                        <div className="text-[11px] text-slate-200 mt-1 truncate">
                          {ACTION_TAKEN_RU[inc.action_taken] ?? inc.action_taken}
                        </div>
                        <div className="text-[10px] font-mono-num text-slate-400 mt-0.5 flex items-center justify-between">
                          <span>
                            {inc.zone_id ?? '—'} · ({inc.x.toFixed(1)}, {inc.y.toFixed(1)})
                          </span>
                          {inc.before_score !== null && inc.after_score !== null && (
                            <span className="text-emerald-300">
                              {Math.round(inc.before_score)}%→{Math.round(inc.after_score)}%
                            </span>
                          )}
                        </div>
                      </button>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        )}
      </div>
    </aside>
  );
};
