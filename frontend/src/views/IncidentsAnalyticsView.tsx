import React, { useMemo, useState } from 'react';
import {
  AlertTriangle,
  BarChart3,
  Check,
  CheckCircle2,
  Eye,
  Filter,
  ImageOff,
  Snowflake,
  X,
} from 'lucide-react';
import {
  Bar,
  BarChart,
  CartesianGrid,
  Cell,
  ComposedChart,
  Line,
  ResponsiveContainer,
  Tooltip,
  XAxis,
  YAxis,
} from 'recharts';
import { api } from '../api/client';
import { IncidentKindBadge, OperatorStatusBadge } from '../components/StatusBadges';
import {
  ACTION_TAKEN_RU,
  INCIDENT_KIND_META,
  formatDateTime,
} from '../constants/cleaner';
import { useApp } from '../context/AppContext';
import type { IncidentKind, IncidentRecord, OperatorStatus } from '../types/api';

const ALL_KINDS: IncidentKind[] = [
  'dry_snow',
  'wet_snow',
  'ice_patch',
  'dry_trash',
  'wet_hazard',
  'large_obstacle',
  'sensor_snow_fouled',
  'deep_snow_wall',
  'deferred_crowd',
];

const IncidentThumb: React.FC<{
  url: string | null;
  alt: string;
  onClick: () => void;
}> = ({ url, alt, onClick }) => {
  const [failed, setFailed] = useState(false);

  if (!url || failed) {
    return (
      <button
        type="button"
        onClick={onClick}
        className="w-16 h-11 rounded-lg bg-slate-900 border border-slate-800 flex items-center justify-center text-slate-600 hover:border-cyan-500/40"
        title="Открыть детали снимка"
      >
        <ImageOff className="w-4 h-4" />
      </button>
    );
  }

  return (
    <button
      type="button"
      onClick={onClick}
      className="relative group w-16 h-11 rounded-lg overflow-hidden border border-slate-700 hover:border-cyan-400 transition-colors shrink-0"
      title="Открыть До / После на весь экран"
    >
      <img
        src={url}
        alt={alt}
        onError={() => setFailed(true)}
        className="w-full h-full object-cover"
      />
      <div className="absolute inset-0 bg-black/45 opacity-0 group-hover:opacity-100 flex items-center justify-center transition-opacity">
        <Eye className="w-3.5 h-3.5 text-white" />
      </div>
    </button>
  );
};

export const IncidentsAnalyticsView: React.FC = () => {
  const {
    incidents,
    missions,
    openIncidentLightbox,
    refreshIncidents,
    pushToast,
  } = useApp();

  const [kindFilter, setKindFilter] = useState<string>('all');
  const [statusFilter, setStatusFilter] = useState<string>('all');
  const [siteFilter, setSiteFilter] = useState<string>('all');
  const [notes, setNotes] = useState<Record<number, string>>({});
  const [busyId, setBusyId] = useState<number | null>(null);

  const icePending = useMemo(
    () => incidents.filter((i) => i.kind === 'ice_patch' && i.operator_status !== 'resolved'),
    [incidents]
  );

  const filtered = useMemo(() => {
    return incidents.filter((inc) => {
      if (kindFilter !== 'all' && inc.kind !== kindFilter) return false;
      if (statusFilter !== 'all' && inc.operator_status !== statusFilter) return false;
      if (siteFilter !== 'all' && inc.site_id !== siteFilter) return false;
      return true;
    });
  }, [incidents, kindFilter, siteFilter, statusFilter]);

  // Chart 1: Breakdown by all 7 incident classes
  const classBreakdown = useMemo(() => {
    const counts = new Map<IncidentKind, number>();
    for (const k of ALL_KINDS) counts.set(k, 0);
    for (const inc of incidents) {
      counts.set(inc.kind, (counts.get(inc.kind) ?? 0) + 1);
    }
    return ALL_KINDS.map((k) => ({
      kind: k,
      name: INCIDENT_KIND_META[k].short,
      count: counts.get(k) ?? 0,
      color: INCIDENT_KIND_META[k].color,
    }));
  }, [incidents]);

  // Chart 2: Shift coverage % & snow volume (m3)
  const shiftAnalytics = useMemo(() => {
    return [...missions]
      .slice(0, 8)
      .reverse()
      .map((m) => ({
        name: `#${m.id} ${m.site_id === 'street_plaza' ? 'Зима' : 'Кампус'}`,
        coverage: Number(m.coverage_pct.toFixed(1)),
        snow_m3: Number(m.snow_cleared_m3.toFixed(1)),
        area_m2: Number(m.cleaned_area_m2.toFixed(0)),
      }));
  }, [missions]);

  const handleReview = async (inc: IncidentRecord, operator_status: OperatorStatus) => {
    setBusyId(inc.id);
    const noteText = (notes[inc.id] ?? inc.operator_note ?? '').trim();
    try {
      await api.reviewIncident(inc.id, {
        operator_status,
        operator_note: noteText || undefined,
      });
      await refreshIncidents();
      pushToast({
        type: 'success',
        title: `Инцидент #${inc.id} обновлён`,
        detail:
          operator_status === 'confirmed'
            ? 'Статус: Подтверждено оператором'
            : operator_status === 'false_positive'
              ? 'Статус: Ложное срабатывание'
              : 'Статус: Устранено',
      });
    } catch (err) {
      pushToast({
        type: 'error',
        title: 'Не удалось сохранить проверку инцидента',
        detail: err instanceof Error ? err.message : 'Нет ответа от сервера',
      });
    } finally {
      setBusyId(null);
    }
  };

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div>
          <h1 className="text-lg font-bold text-white flex items-center gap-2">
            <BarChart3 className="w-5 h-5 text-cyan-400" />
            <span>Инциденты CV и аналитика смен</span>
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            Классификация объектов pixel-only OpenCV, снимки «До / После» и верификация диспетчером.
          </p>
        </div>
        <div className="text-xs font-mono-num text-slate-300 px-3 py-1.5 rounded-lg bg-slate-900 border border-slate-800">
          Всего инцидентов: <strong className="text-cyan-300">{incidents.length}</strong>
        </div>
      </div>

      {/* Ice Patch De-icing Reagent Alert Banner */}
      {icePending.length > 0 && (
        <div className="rounded-xl bg-gradient-to-r from-cyan-950/80 via-[#0E2034] to-[#0D1729] border border-cyan-400/50 px-4 py-3 flex items-center justify-between gap-3 flex-wrap shadow-glowCyan">
          <div className="flex items-center gap-2.5">
            <div className="w-8 h-8 rounded-lg bg-cyan-500/20 border border-cyan-400/50 flex items-center justify-center shrink-0">
              <Snowflake className="w-4 h-4 text-cyan-300 animate-pulse" />
            </div>
            <div>
              <div className="text-xs font-bold text-cyan-100">
                Обнаружены участки наледи ({icePending.length} шт.) — требуется посыпка противогололёдным реагентом!
              </div>
              <div className="text-[11px] text-cyan-200/80">
                Координаты: {icePending.map((i) => `${i.zone_id || '—'} (${i.x.toFixed(1)}, ${i.y.toFixed(1)})`).join(' · ')}
              </div>
            </div>
          </div>
          <button
            type="button"
            onClick={() => setKindFilter(kindFilter === 'ice_patch' ? 'all' : 'ice_patch')}
            className="px-3 py-1.5 rounded-lg bg-cyan-600 hover:bg-cyan-500 text-white text-xs font-semibold whitespace-nowrap"
          >
            {kindFilter === 'ice_patch' ? 'Показать все классы' : 'Показать только наледь'}
          </button>
        </div>
      )}

      {/* Recharts Analytics Row */}
      <div className="grid grid-cols-1 lg:grid-cols-2 gap-4">
        <div className="scada-card rounded-2xl p-4 space-y-2">
          <h2 className="text-xs font-bold uppercase tracking-wider text-slate-300">
            Распределение инцидентов по классам CV ({ALL_KINDS.length} классов)
          </h2>
          <div className="h-[220px] w-full">
            <ResponsiveContainer width="100%" height="100%">
              <BarChart data={classBreakdown} margin={{ top: 8, right: 12, left: -16, bottom: 0 }}>
                <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                <XAxis
                  dataKey="name"
                  tick={{ fill: '#94A3B8', fontSize: 10 }}
                  axisLine={{ stroke: '#334155' }}
                  tickLine={false}
                />
                <YAxis
                  allowDecimals={false}
                  tick={{ fill: '#94A3B8', fontSize: 10 }}
                  axisLine={{ stroke: '#334155' }}
                  tickLine={false}
                />
                <Tooltip
                  contentStyle={{
                    backgroundColor: '#0D1424',
                    borderColor: '#334155',
                    borderRadius: '10px',
                    fontSize: '12px',
                    color: '#F1F5F9',
                  }}
                />
                <Bar dataKey="count" name="Инцидентов" radius={[6, 6, 0, 0]}>
                  {classBreakdown.map((entry) => (
                    <Cell key={entry.kind} fill={entry.color} />
                  ))}
                </Bar>
              </BarChart>
            </ResponsiveContainer>
          </div>
        </div>

        <div className="scada-card rounded-2xl p-4 space-y-2">
          <h2 className="text-xs font-bold uppercase tracking-wider text-slate-300">
            Покрытие (%) и объём убранного снега (м³) по сменам
          </h2>
          <div className="h-[220px] w-full">
            {shiftAnalytics.length === 0 ? (
              <div className="h-full flex items-center justify-center text-xs text-slate-500">
                Нет завершённых смен для графика.
              </div>
            ) : (
              <ResponsiveContainer width="100%" height="100%">
                <ComposedChart data={shiftAnalytics} margin={{ top: 8, right: 12, left: -12, bottom: 0 }}>
                  <CartesianGrid strokeDasharray="3 3" stroke="rgba(148,163,184,0.12)" />
                  <XAxis
                    dataKey="name"
                    tick={{ fill: '#94A3B8', fontSize: 10 }}
                    axisLine={{ stroke: '#334155' }}
                    tickLine={false}
                  />
                  <YAxis
                    yAxisId="left"
                    domain={[0, 100]}
                    tick={{ fill: '#38BDF8', fontSize: 10 }}
                    axisLine={{ stroke: '#334155' }}
                    tickLine={false}
                  />
                  <YAxis
                    yAxisId="right"
                    orientation="right"
                    tick={{ fill: '#A78BFA', fontSize: 10 }}
                    axisLine={{ stroke: '#334155' }}
                    tickLine={false}
                  />
                  <Tooltip
                    contentStyle={{
                      backgroundColor: '#0D1424',
                      borderColor: '#334155',
                      borderRadius: '10px',
                      fontSize: '12px',
                      color: '#F1F5F9',
                    }}
                  />
                  <Bar
                    yAxisId="left"
                    dataKey="coverage"
                    name="Покрытие %"
                    fill="#06B6D4"
                    radius={[5, 5, 0, 0]}
                    barSize={26}
                  />
                  <Line
                    yAxisId="right"
                    type="monotone"
                    dataKey="snow_m3"
                    name="Снег (м³)"
                    stroke="#A78BFA"
                    strokeWidth={2.5}
                    dot={{ r: 4, fill: '#A78BFA' }}
                  />
                </ComposedChart>
              </ResponsiveContainer>
            )}
          </div>
        </div>
      </div>

      {/* Filters + Table */}
      <section className="scada-card rounded-2xl p-4 space-y-3">
        <div className="flex items-center justify-between gap-3 flex-wrap">
          <div className="flex items-center gap-2 flex-wrap">
            <Filter className="w-4 h-4 text-slate-400" />
            <select
              value={siteFilter}
              onChange={(e) => setSiteFilter(e.target.value)}
              className="rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200"
            >
              <option value="all">Все локации</option>
              <option value="street_plaza">Улица · Зима (Снег)</option>
              <option value="campus_hall">Кампус · Пылесос</option>
            </select>

            <select
              value={kindFilter}
              onChange={(e) => setKindFilter(e.target.value)}
              className="rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200"
            >
              <option value="all">Все классы CV</option>
              {ALL_KINDS.map((k) => (
                <option key={k} value={k}>
                  {INCIDENT_KIND_META[k].ru}
                </option>
              ))}
            </select>

            <select
              value={statusFilter}
              onChange={(e) => setStatusFilter(e.target.value)}
              className="rounded-lg bg-slate-900 border border-slate-700 px-2.5 py-1.5 text-xs text-slate-200"
            >
              <option value="all">Все статусы проверки</option>
              <option value="pending">Ожидает проверки</option>
              <option value="confirmed">Подтверждено</option>
              <option value="false_positive">Ложное срабатывание</option>
              <option value="resolved">Устранено</option>
            </select>
          </div>

          <span className="text-xs text-slate-400">
            Показано: <strong className="font-mono-num text-slate-100">{filtered.length}</strong>
          </span>
        </div>

        <div className="overflow-x-auto">
          <table className="w-full text-left border-collapse">
            <thead>
              <tr className="border-b border-slate-800 text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                <th className="py-2.5 px-2.5">Фото</th>
                <th className="py-2.5 px-2.5">Класс и время</th>
                <th className="py-2.5 px-2.5">Локация / Зона</th>
                <th className="py-2.5 px-2.5">Действие и чистота</th>
                <th className="py-2.5 px-2.5">Статус оператора</th>
                <th className="py-2.5 px-2.5">Примечание и проверка</th>
              </tr>
            </thead>
            <tbody className="divide-y divide-slate-800/75 text-xs">
              {filtered.length === 0 ? (
                <tr>
                  <td colSpan={6} className="py-10 text-center text-slate-500">
                    Инциденты по выбранным фильтрам не найдены.
                  </td>
                </tr>
              ) : (
                filtered.map((inc) => {
                  const thumb = inc.annotated_image_url || inc.before_image_url || inc.after_image_url;
                  const isIce = inc.kind === 'ice_patch';
                  return (
                    <tr
                      key={inc.id}
                      className={`transition-colors ${
                        isIce
                          ? 'bg-cyan-950/20 hover:bg-cyan-950/35'
                          : 'hover:bg-slate-800/35'
                      }`}
                    >
                      <td className="py-2.5 px-2.5">
                        <IncidentThumb
                          url={thumb}
                          alt={`Инцидент #${inc.id}`}
                          onClick={() => openIncidentLightbox(inc)}
                        />
                      </td>

                      <td className="py-2.5 px-2.5">
                        <div className="flex items-center gap-1.5">
                          <IncidentKindBadge kind={inc.kind} />
                          {isIce && (
                            <AlertTriangle
                              className="w-3.5 h-3.5 text-cyan-300 shrink-0"
                              aria-label="Требуется реагент"
                            />
                          )}
                        </div>
                        <div className="text-[10px] font-mono-num text-slate-500 mt-1">
                          #{inc.id} • {formatDateTime(inc.created_at)} • CV {Math.round(inc.confidence * 100)}%
                        </div>
                      </td>

                      <td className="py-2.5 px-2.5 whitespace-nowrap">
                        <div className="text-slate-200 font-medium">
                          {inc.site_id === 'street_plaza' ? 'Улица · Зима' : 'Кампус · Внутри'}
                        </div>
                        <div className="text-[10px] font-mono-num text-slate-400">
                          Зона {inc.zone_id ?? '—'} · ({inc.x.toFixed(1)}, {inc.y.toFixed(1)})
                        </div>
                      </td>

                      <td className="py-2.5 px-2.5">
                        <div className="text-slate-200">
                          {ACTION_TAKEN_RU[inc.action_taken] ?? inc.action_taken}
                        </div>
                        {inc.before_score !== null && inc.after_score !== null && (
                          <div className="text-[10px] font-mono-num text-emerald-300 mt-0.5">
                            До {Math.round(inc.before_score)}% → После {Math.round(inc.after_score)}%
                          </div>
                        )}
                      </td>

                      <td className="py-2.5 px-2.5">
                        <OperatorStatusBadge status={inc.operator_status} />
                      </td>

                      <td className="py-2.5 px-2.5 min-w-[270px]">
                        <div className="flex flex-col gap-1.5">
                          <input
                            type="text"
                            value={notes[inc.id] ?? inc.operator_note ?? ''}
                            onChange={(e) =>
                              setNotes((prev) => ({ ...prev, [inc.id]: e.target.value }))
                            }
                            placeholder={
                              isIce
                                ? 'Напр.: Вызвана посыпка реагентом'
                                : 'Комментарий диспетчера...'
                            }
                            className="w-full rounded-md bg-slate-950/90 border border-slate-700/80 px-2 py-1 text-[11px] text-slate-200 placeholder:text-slate-600"
                          />
                          <div className="flex items-center gap-1">
                            <button
                              type="button"
                              disabled={busyId === inc.id}
                              onClick={() => void handleReview(inc, 'confirmed')}
                              className="inline-flex items-center gap-1 px-2 py-1 rounded bg-cyan-600/20 hover:bg-cyan-600/35 border border-cyan-500/40 text-cyan-200 text-[10px] font-semibold"
                            >
                              <Check className="w-3 h-3" />
                              <span>Подтвердить</span>
                            </button>
                            <button
                              type="button"
                              disabled={busyId === inc.id}
                              onClick={() => void handleReview(inc, 'false_positive')}
                              className="inline-flex items-center gap-1 px-2 py-1 rounded bg-slate-800 hover:bg-slate-700 border border-slate-700 text-slate-300 text-[10px] font-semibold"
                            >
                              <X className="w-3 h-3" />
                              <span>Ложное</span>
                            </button>
                            <button
                              type="button"
                              disabled={busyId === inc.id}
                              onClick={() => void handleReview(inc, 'resolved')}
                              className="inline-flex items-center gap-1 px-2 py-1 rounded bg-emerald-600/20 hover:bg-emerald-600/35 border border-emerald-500/40 text-emerald-200 text-[10px] font-semibold"
                            >
                              <CheckCircle2 className="w-3 h-3" />
                              <span>Устранено</span>
                            </button>
                          </div>
                        </div>
                      </td>
                    </tr>
                  );
                })
              )}
            </tbody>
          </table>
        </div>
      </section>
    </div>
  );
};
