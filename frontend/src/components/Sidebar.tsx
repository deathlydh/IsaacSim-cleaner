import React from 'react';
import {
  Activity,
  AlertTriangle,
  FileBarChart2,
  LayoutDashboard,
  Layers,
  Map as MapIcon,
  ShieldCheck,
  ShieldOff,
  UserCheck,
} from 'lucide-react';
import { getInterlockExplanation } from '../constants/cleaner';
import { useApp } from '../context/AppContext';
import type { NavView } from '../types/api';

interface NavItem {
  id: NavView;
  label: string;
  sub: string;
  icon: React.ComponentType<{ className?: string }>;
}

const NAV_ITEMS: NavItem[] = [
  { id: 'overview', label: 'Обзор', sub: '3 модуля и сводка', icon: LayoutDashboard },
  { id: 'operation', label: 'Активная уборка', sub: 'Камера, шнек, Teleop', icon: Activity },
  { id: 'map', label: 'Карта 60 FPS', sub: 'Покрытие и LiDAR', icon: MapIcon },
  { id: 'zones', label: 'Зоны и модуль', sub: 'Отвал ↔ Пылесос', icon: Layers },
  { id: 'incidents', label: 'Инциденты', sub: 'CV, наледь, графики', icon: AlertTriangle },
  { id: 'reports', label: 'Отчёты смен', sub: 'Акты PDF и CSV', icon: FileBarChart2 },
];

export const Sidebar: React.FC = () => {
  const {
    activeView,
    setActiveView,
    telemetry,
    incidents,
    systemStatus,
    activeSiteId,
    activeAttachment,
  } = useApp();

  const missionLive = [
    'preparing',
    'running',
    'spot_cleaning',
    'sensor_deicing',
    'waiting_for_clear_path',
    'returning_to_station',
    'servicing',
    'resuming_unfinished',
  ].includes(telemetry.mission_state);

  const pendingIncidents = incidents.filter(
    (i) => i.operator_status === 'pending' && (i.kind === 'ice_patch' || i.kind === 'wet_hazard' || i.kind === 'large_obstacle' || i.kind === 'sensor_snow_fouled')
  ).length;

  const interlock = getInterlockExplanation(
    telemetry.robot.modules,
    telemetry.robot.estop_active,
    telemetry.robot.cleaning_mode
  );

  return (
    <aside className="w-[214px] shrink-0 bg-[#0A101E] border-r border-slate-800/90 flex flex-col justify-between py-3 px-2.5 select-none">
      <nav className="space-y-1">
        <div className="px-2.5 pb-1.5 text-[10px] font-bold uppercase tracking-widest text-slate-500">
          Экраны SCADA
        </div>
        {NAV_ITEMS.map((item) => {
          const Icon = item.icon;
          const active = activeView === item.id;
          return (
            <button
              key={item.id}
              type="button"
              onClick={() => setActiveView(item.id)}
              className={`group relative w-full flex items-center gap-2.5 px-2.5 py-2 rounded-lg text-left transition-all ${
                active
                  ? 'bg-cyan-500/15 text-cyan-100 border border-cyan-400/30 shadow-sm'
                  : 'text-slate-300 hover:bg-slate-800/70 hover:text-white border border-transparent'
              }`}
            >
              {active && (
                <span className="absolute left-0 top-1.5 bottom-1.5 w-[3px] rounded-r bg-cyan-400" />
              )}
              <Icon
                className={`w-4 h-4 shrink-0 transition-colors ${
                  active ? 'text-cyan-300' : 'text-slate-400 group-hover:text-slate-200'
                }`}
              />
              <div className="min-w-0 flex-1">
                <div className="text-[13px] font-semibold leading-tight truncate">
                  {item.label}
                </div>
                <div className="text-[10px] text-slate-500 leading-tight truncate mt-0.5">
                  {item.id === 'map'
                    ? activeSiteId === 'street_plaza'
                      ? 'Площадь 40×28 м'
                      : 'Кампус 32×24 м'
                    : item.sub}
                </div>
              </div>
              {item.id === 'operation' && missionLive && (
                <span className="w-2 h-2 rounded-full bg-emerald-400 animate-pulse shrink-0" />
              )}
              {item.id === 'incidents' && pendingIncidents > 0 && (
                <span className="px-1.5 py-0.5 rounded-full bg-cyan-500/20 border border-cyan-400/45 text-cyan-200 text-[10px] font-mono-num font-bold">
                  {pendingIncidents}
                </span>
              )}
            </button>
          );
        })}
      </nav>

      {/* Bottom compact live robot status & operator badge */}
      <div className="space-y-2 pt-3 border-t border-slate-800/80">
        <div className="px-2.5 py-2 rounded-lg bg-[#0E1629] border border-slate-800/90 space-y-1.5">
          <div className="flex items-center justify-between text-[10px]">
            <span className="text-slate-400 font-medium">Interlock модуля</span>
            <span
              className={`inline-flex items-center gap-1 font-bold ${
                interlock.ok ? 'text-emerald-400' : 'text-amber-300'
              }`}
            >
              {interlock.ok ? (
                <ShieldCheck className="w-3 h-3" />
              ) : (
                <ShieldOff className="w-3 h-3" />
              )}
              {interlock.ok ? 'OK' : 'LOCK'}
            </span>
          </div>
          <div className="text-[10px] text-violet-200/90 font-medium truncate">
            {activeAttachment === 'snow_plow_auger'
              ? 'Фиолет.: Отвал + Шнек'
              : 'Фиолет.: Пылесос 35 л'}
          </div>
          <div className="pt-1 border-t border-slate-800/80 font-mono-num text-[11px] text-slate-200 flex items-center justify-between">
            <span>X: {telemetry.robot.pose.x.toFixed(1)} м</span>
            <span>Y: {telemetry.robot.pose.y.toFixed(1)} м</span>
          </div>
          <div className="font-mono-num text-[10px] text-slate-400 flex items-center justify-between">
            <span>Курс: {Math.round(telemetry.robot.pose.yaw_deg)}°</span>
            <span>V: {Math.abs(telemetry.robot.vx).toFixed(2)} м/с</span>
          </div>
        </div>

        <div className="w-full px-2.5 py-2 rounded-lg bg-slate-900/90 border border-slate-800 flex items-center gap-2">
          <div className="w-7 h-7 rounded-md bg-cyan-500/15 border border-cyan-500/30 flex items-center justify-center shrink-0">
            <UserCheck className="w-3.5 h-3.5 text-cyan-300" />
          </div>
          <div className="min-w-0 text-left flex-1">
            <div className="text-xs font-semibold text-slate-200 truncate">
              {systemStatus.active_user.display_name}
            </div>
            <div className="text-[10px] text-slate-400 truncate">
              Outbox: <span className="font-mono-num text-slate-300">{systemStatus.outbox_pending}</span>
            </div>
          </div>
        </div>
      </div>
    </aside>
  );
};
