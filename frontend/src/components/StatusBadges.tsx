import React from 'react';
import {
  INCIDENT_KIND_META,
  MISSION_STATE_META,
  OPERATOR_STATUS_META,
} from '../constants/cleaner';
import type { IncidentKind, MissionState, OperatorStatus } from '../types/api';

const TONE_CLASSES: Record<string, string> = {
  neutral: 'bg-slate-800/80 border-slate-700 text-slate-300',
  cyan: 'bg-cyan-500/15 border-cyan-400/40 text-cyan-200',
  emerald: 'bg-emerald-500/15 border-emerald-400/40 text-emerald-200',
  amber: 'bg-amber-500/15 border-amber-400/45 text-amber-200',
  red: 'bg-red-500/20 border-red-400/50 text-red-200',
  violet: 'bg-violet-500/20 border-violet-400/45 text-violet-200',
};

export const MissionStateBadge: React.FC<{
  state: MissionState;
  labelOverride?: string;
  pulse?: boolean;
}> = ({ state, labelOverride, pulse }) => {
  const meta = MISSION_STATE_META[state] ?? MISSION_STATE_META.idle;
  const active =
    pulse ??
    ['running', 'spot_cleaning', 'sensor_deicing', 'returning_to_station', 'servicing', 'resuming_unfinished', 'preparing'].includes(
      state
    );
  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2.5 py-0.5 rounded-full border text-[11px] font-semibold whitespace-nowrap ${
        TONE_CLASSES[meta.tone]
      }`}
    >
      <span
        className={`w-1.5 h-1.5 rounded-full ${
          meta.tone === 'emerald'
            ? 'bg-emerald-400'
            : meta.tone === 'cyan'
              ? 'bg-cyan-400'
              : meta.tone === 'amber'
                ? 'bg-amber-400'
                : meta.tone === 'red'
                  ? 'bg-red-400'
                  : meta.tone === 'violet'
                    ? 'bg-violet-400'
                    : 'bg-slate-400'
        } ${active ? 'animate-pulse' : ''}`}
      />
      <span>{labelOverride || meta.ru}</span>
    </span>
  );
};

export const IncidentKindBadge: React.FC<{ kind: IncidentKind }> = ({ kind }) => {
  const meta = INCIDENT_KIND_META[kind] ?? INCIDENT_KIND_META.dry_snow;
  return (
    <span
      className={`inline-flex items-center gap-1.5 px-2 py-0.5 rounded-md border text-[11px] font-semibold whitespace-nowrap ${meta.bgClass} ${meta.borderClass} ${meta.textClass}`}
    >
      <span
        className="w-2 h-2 rounded-full shrink-0"
        style={{ backgroundColor: meta.color }}
      />
      <span>{meta.short}</span>
    </span>
  );
};

export const OperatorStatusBadge: React.FC<{ status: OperatorStatus }> = ({ status }) => {
  const meta = OPERATOR_STATUS_META[status] ?? OPERATOR_STATUS_META.pending;
  return (
    <span
      className={`inline-flex items-center px-2 py-0.5 rounded-md border text-[11px] font-medium whitespace-nowrap ${meta.badgeClass}`}
    >
      {meta.ru}
    </span>
  );
};
