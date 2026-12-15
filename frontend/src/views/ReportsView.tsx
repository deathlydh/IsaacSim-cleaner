import React, { useEffect, useState } from 'react';
import {
  Building2,
  Download,
  FileBarChart2,
  FileSpreadsheet,
  FileText,
  Loader2,
  Snowflake,
  Wrench,
} from 'lucide-react';
import { api } from '../api/client';
import { IncidentKindBadge, MissionStateBadge } from '../components/StatusBadges';
import {
  ACTION_TAKEN_RU,
  ATTACHMENT_SPECS,
  formatDateTime,
} from '../constants/cleaner';
import { useApp } from '../context/AppContext';
import type { MissionRecord, MissionReportDetail } from '../types/api';

const SERVICE_REASON_RU: Record<string, string> = {
  low_battery: 'Низкий заряд батареи (≤20%)',
  sensor_fouled: 'Оттайка залепленных датчиков',
  hopper_full: 'Автосброс бункера пылесоса (≥95%)',
  manual: 'Ручной возврат оператором',
  mission_end: 'Завершение смены',
};

export const ReportsView: React.FC = () => {
  const { missions, openIncidentLightbox } = useApp();
  const [selectedId, setSelectedId] = useState<number | null>(null);
  const [detail, setDetail] = useState<MissionReportDetail | null>(null);
  const [loadingDetail, setLoadingDetail] = useState(false);

  useEffect(() => {
    if (selectedId === null && missions.length > 0) {
      setSelectedId(missions[0].id);
    }
  }, [missions, selectedId]);

  useEffect(() => {
    if (selectedId === null) {
      setDetail(null);
      return;
    }
    let cancelled = false;
    setLoadingDetail(true);
    api
      .getMissionReport(selectedId)
      .then((res) => {
        if (!cancelled) setDetail(res);
      })
      .catch(() => {
        const fallback = missions.find((m) => m.id === selectedId);
        if (!cancelled && fallback) {
          setDetail({
            mission: fallback,
            incidents: [],
            service_cycles: [],
            zone_stats: [],
          });
        }
      })
      .finally(() => {
        if (!cancelled) setLoadingDetail(false);
      });
    return () => {
      cancelled = true;
    };
  }, [missions, selectedId]);

  const activeMission: MissionRecord | null =
    detail?.mission ?? missions.find((m) => m.id === selectedId) ?? null;

  return (
    <div className="space-y-4">
      {/* Header */}
      <div className="flex items-center justify-between gap-3 flex-wrap">
        <div>
          <h1 className="text-lg font-bold text-white flex items-center gap-2">
            <FileBarChart2 className="w-5 h-5 text-cyan-400" />
            <span>Отчёты смен и акты уборки (PDF / CSV)</span>
          </h1>
          <p className="text-xs text-slate-400 mt-0.5">
            История выполненных и активных миссий CleanBot S1 с выгрузкой актов уборки с кириллицей и фотофиксацией.
          </p>
        </div>
        <span className="text-xs font-mono-num text-slate-400">
          Смен в базе: <strong className="text-slate-100">{missions.length}</strong>
        </span>
      </div>

      <div className="grid grid-cols-1 xl:grid-cols-12 gap-4">
        {/* Left: Missions List */}
        <div className="xl:col-span-5 scada-card rounded-2xl p-3.5 space-y-2.5">
          <h2 className="text-xs font-bold uppercase tracking-wider text-slate-300 px-1">
            Журнал миссий
          </h2>

          <div className="space-y-2 max-h-[650px] overflow-y-auto pr-1">
            {missions.length === 0 ? (
              <div className="py-12 text-center text-xs text-slate-500">
                Список миссий пуст. Запустите уборку или демо-сценарий.
              </div>
            ) : (
              missions.map((m) => {
                const selected = m.id === selectedId;
                const isWinter = m.site_id === 'street_plaza';
                return (
                  <div
                    key={m.id}
                    onClick={() => setSelectedId(m.id)}
                    role="button"
                    tabIndex={0}
                    onKeyDown={(e) => {
                      if (e.key === 'Enter' || e.key === ' ') setSelectedId(m.id);
                    }}
                    className={`rounded-xl border p-3 cursor-pointer transition-all ${
                      selected
                        ? 'bg-cyan-500/12 border-cyan-400/55 shadow-glowCyan'
                        : 'bg-[#0A1120] hover:bg-slate-800/60 border-slate-800'
                    }`}
                  >
                    <div className="flex items-start justify-between gap-2">
                      <div className="min-w-0">
                        <div className="flex items-center gap-1.5">
                          {isWinter ? (
                            <Snowflake className="w-3.5 h-3.5 text-sky-300 shrink-0" />
                          ) : (
                            <Building2 className="w-3.5 h-3.5 text-violet-300 shrink-0" />
                          )}
                          <span className="text-xs font-bold text-white truncate">
                            #{m.id} · {m.name}
                          </span>
                        </div>
                        <div className="text-[10px] text-slate-400 mt-0.5 font-mono-num">
                          {formatDateTime(m.started_at || m.created_at)} •{' '}
                          {ATTACHMENT_SPECS[m.attachment_type]?.shortName ?? m.attachment_type}
                        </div>
                      </div>
                      <MissionStateBadge state={m.status} pulse={false} />
                    </div>

                    <div className="grid grid-cols-3 gap-2 mt-2.5 pt-2 border-t border-slate-800/80 text-[11px] font-mono-num">
                      <div>
                        <span className="text-slate-500 block text-[9px]">ПОКРЫТИЕ</span>
                        <span className="text-cyan-300 font-bold">{m.coverage_pct.toFixed(1)}%</span>
                      </div>
                      <div>
                        <span className="text-slate-500 block text-[9px]">
                          {isWinter ? 'СНЕГ' : 'СОБРАНО'}
                        </span>
                        <span className="text-violet-200 font-bold">
                          {isWinter
                            ? `${m.snow_cleared_m3.toFixed(1)} м³`
                            : `${m.collected_kg.toFixed(1)} кг`}
                        </span>
                      </div>
                      <div>
                        <span className="text-slate-500 block text-[9px]">ПЛОЩАДЬ</span>
                        <span className="text-emerald-300 font-bold">
                          {m.cleaned_area_m2.toFixed(0)} м²
                        </span>
                      </div>
                    </div>

                    {/* Inline quick PDF / CSV download buttons */}
                    <div
                      className="flex items-center gap-2 mt-2.5"
                      onClick={(e) => e.stopPropagation()}
                    >
                      <a
                        href={api.getMissionPdfUrl(m.id)}
                        target="_blank"
                        rel="noopener noreferrer"
                        className="flex-1 inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-rose-600/20 hover:bg-rose-600/35 border border-rose-400/40 text-rose-100 text-[11px] font-semibold transition-colors"
                      >
                        <FileText className="w-3.5 h-3.5" />
                        <span>Акт PDF</span>
                      </a>
                      <a
                        href={api.getMissionCsvUrl(m.id)}
                        download
                        className="flex-1 inline-flex items-center justify-center gap-1.5 px-2.5 py-1.5 rounded-lg bg-emerald-600/20 hover:bg-emerald-600/35 border border-emerald-400/40 text-emerald-100 text-[11px] font-semibold transition-colors"
                      >
                        <FileSpreadsheet className="w-3.5 h-3.5" />
                        <span>CSV</span>
                      </a>
                    </div>
                  </div>
                );
              })
            )}
          </div>
        </div>

        {/* Right: Detailed Shift Report Preview */}
        <div className="xl:col-span-7 scada-card rounded-2xl p-4 space-y-4">
          {!activeMission ? (
            <div className="py-24 text-center text-xs text-slate-500">
              Выберите смену слева для просмотра полного акта уборки.
            </div>
          ) : (
            <>
              <div className="flex items-start justify-between gap-3 flex-wrap pb-3 border-b border-slate-800">
                <div>
                  <div className="flex items-center gap-2 flex-wrap">
                    <h2 className="text-base font-bold text-white">
                      Акт уборки #{activeMission.id} · {activeMission.name}
                    </h2>
                    <MissionStateBadge state={activeMission.status} pulse={false} />
                  </div>
                  <p className="text-xs text-slate-400 mt-1">
                    Локация:{' '}
                    <strong className="text-slate-200">
                      {activeMission.site_id === 'street_plaza'
                        ? 'Улица · Зима (street_plaza)'
                        : 'Кампус · Внутри (campus_hall)'}
                    </strong>{' '}
                    • Модуль:{' '}
                    <strong className="text-violet-200">
                      {ATTACHMENT_SPECS[activeMission.attachment_type]?.displayName ??
                        activeMission.attachment_type}
                    </strong>
                  </p>
                </div>

                <div className="flex items-center gap-2">
                  <a
                    href={api.getMissionPdfUrl(activeMission.id)}
                    target="_blank"
                    rel="noopener noreferrer"
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-rose-600 hover:bg-rose-500 text-white text-xs font-bold transition-colors"
                  >
                    <Download className="w-3.5 h-3.5" />
                    <span>Скачать Акт PDF</span>
                  </a>
                  <a
                    href={api.getMissionCsvUrl(activeMission.id)}
                    download
                    className="inline-flex items-center gap-1.5 px-3.5 py-2 rounded-xl bg-emerald-600 hover:bg-emerald-500 text-white text-xs font-bold transition-colors"
                  >
                    <FileSpreadsheet className="w-3.5 h-3.5" />
                    <span>Выгрузить CSV</span>
                  </a>
                </div>
              </div>

              {loadingDetail ? (
                <div className="py-12 flex items-center justify-center gap-2 text-xs text-slate-400">
                  <Loader2 className="w-4 h-4 animate-spin text-cyan-400" />
                  <span>Загрузка детального отчёта смены…</span>
                </div>
              ) : (
                <>
                  {/* Shift Summary KPI Grid */}
                  <div className="grid grid-cols-2 sm:grid-cols-4 gap-3">
                    <div className="rounded-xl bg-[#0A1120] border border-slate-800 p-3">
                      <div className="text-[10px] text-slate-400">Покрытие</div>
                      <div className="font-mono-num text-lg font-extrabold text-cyan-300 mt-0.5">
                        {activeMission.coverage_pct.toFixed(1)}%
                      </div>
                      <div className="text-[10px] text-slate-500 font-mono-num">
                        {activeMission.cleaned_cells} / {activeMission.total_cells} кл.
                      </div>
                    </div>

                    <div className="rounded-xl bg-[#0A1120] border border-slate-800 p-3">
                      <div className="text-[10px] text-slate-400">Убрано площади</div>
                      <div className="font-mono-num text-lg font-extrabold text-emerald-300 mt-0.5">
                        {activeMission.cleaned_area_m2.toFixed(1)} м²
                      </div>
                      <div className="text-[10px] text-slate-500">Пропущено: {activeMission.skipped_cells}</div>
                    </div>

                    <div className="rounded-xl bg-[#0A1120] border border-slate-800 p-3">
                      <div className="text-[10px] text-slate-400">
                        {activeMission.site_id === 'street_plaza'
                          ? 'Объём снега'
                          : 'Собрано мусора'}
                      </div>
                      <div className="font-mono-num text-lg font-extrabold text-violet-300 mt-0.5">
                        {activeMission.site_id === 'street_plaza'
                          ? `${activeMission.snow_cleared_m3.toFixed(1)} м³`
                          : `${activeMission.collected_kg.toFixed(2)} кг`}
                      </div>
                      <div className="text-[10px] text-slate-500 font-mono-num">
                        {activeMission.site_id === 'street_plaza'
                          ? `${Math.round(activeMission.collected_kg)} кг`
                          : `Объектов: ${activeMission.collected_items}`}
                      </div>
                    </div>

                    <div className="rounded-xl bg-[#0A1120] border border-slate-800 p-3">
                      <div className="text-[10px] text-slate-400">Сервис / Инциденты</div>
                      <div className="font-mono-num text-lg font-extrabold text-amber-300 mt-0.5">
                        {detail?.service_cycles.length ?? activeMission.service_cycles} /{' '}
                        {detail?.incidents.length ?? activeMission.incidents_count}
                      </div>
                      <div className="text-[10px] text-slate-500">Заездов на базу / CV</div>
                    </div>
                  </div>

                  {/* Service Cycles */}
                  {detail && detail.service_cycles.length > 0 && (
                    <div className="space-y-2">
                      <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300 flex items-center gap-1.5">
                        <Wrench className="w-3.5 h-3.5 text-amber-400" />
                        <span>Циклы обслуживания на станции ({detail.service_cycles.length})</span>
                      </h3>
                      <div className="space-y-1.5">
                        {detail.service_cycles.map((sc) => (
                          <div
                            key={sc.id}
                            className="rounded-lg bg-[#0A1120] border border-slate-800 px-3 py-2 flex items-center justify-between gap-2 text-xs flex-wrap"
                          >
                            <span className="font-semibold text-slate-200">
                              {SERVICE_REASON_RU[sc.trigger_reason] ?? sc.trigger_reason}
                            </span>
                            <span className="font-mono-num text-[11px] text-slate-400">
                              Батарея {Math.round(sc.battery_before)}%→{Math.round(sc.battery_after)}%
                              {sc.occlusion_before > 0
                                ? ` · Оптика ${Math.round(sc.occlusion_before)}%→${Math.round(sc.occlusion_after)}%`
                                : ''}
                              {sc.hopper_before > 0
                                ? ` · Бункер ${Math.round(sc.hopper_before)}%→${Math.round(sc.hopper_after)}%`
                                : ''}
                            </span>
                          </div>
                        ))}
                      </div>
                    </div>
                  )}

                  {/* Mission Incidents */}
                  <div className="space-y-2">
                    <h3 className="text-xs font-bold uppercase tracking-wider text-slate-300">
                      Зафиксированные инциденты смены ({detail?.incidents.length ?? 0})
                    </h3>
                    {!detail || detail.incidents.length === 0 ? (
                      <div className="rounded-lg bg-[#0A1120] border border-slate-800 px-3 py-4 text-center text-xs text-slate-500">
                        По этой миссии фотоинциденты не зарегистрированы.
                      </div>
                    ) : (
                      <div className="grid grid-cols-1 sm:grid-cols-2 gap-2 max-h-[260px] overflow-y-auto pr-1">
                        {detail.incidents.map((inc) => (
                          <button
                            key={inc.id}
                            type="button"
                            onClick={() => openIncidentLightbox(inc)}
                            className="text-left rounded-lg bg-[#0A1120] hover:bg-slate-800/70 border border-slate-800 p-2.5 transition-colors space-y-1"
                          >
                            <div className="flex items-center justify-between gap-2">
                              <IncidentKindBadge kind={inc.kind} />
                              <span className="font-mono-num text-[10px] text-slate-500">
                                Зона {inc.zone_id ?? '—'}
                              </span>
                            </div>
                            <div className="text-[11px] text-slate-300">
                              {ACTION_TAKEN_RU[inc.action_taken] ?? inc.action_taken}
                            </div>
                            {inc.before_score !== null && inc.after_score !== null && (
                              <div className="text-[10px] font-mono-num text-emerald-300">
                                Чистота: {Math.round(inc.before_score)}% → {Math.round(inc.after_score)}% (нажмите для фото)
                              </div>
                            )}
                          </button>
                        ))}
                      </div>
                    )}
                  </div>
                </>
              )}
            </>
          )}
        </div>
      </div>
    </div>
  );
};
