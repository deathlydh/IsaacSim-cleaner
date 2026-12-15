import React, { useCallback, useEffect, useRef, useState } from 'react';
import { Crosshair, Minus, Plus, RotateCcw } from 'lucide-react';
import { INCIDENT_KIND_META } from '../constants/cleaner';
import type { IncidentRecord, LightingPreset, MapData, TelemetryFrame } from '../types/api';

export interface MapLayerToggles {
  showLidar: boolean;
  showCoverage: boolean;
  showZones: boolean;
  showObstacles: boolean;
  showIncidents: boolean;
  showPath: boolean;
}

export const DEFAULT_MAP_LAYERS: MapLayerToggles = {
  showLidar: true,
  showCoverage: true,
  showZones: true,
  showObstacles: true,
  showIncidents: true,
  showPath: true,
};

interface SiteMapCanvasProps {
  mapData: MapData;
  telemetry: TelemetryFrame;
  incidents: IncidentRecord[];
  lighting: LightingPreset;
  layers?: MapLayerToggles;
  selectedIncidentId?: number | null;
  onSelectIncident?: (inc: IncidentRecord) => void;
  interactive?: boolean;
  compact?: boolean;
  className?: string;
}

export const SiteMapCanvas: React.FC<SiteMapCanvasProps> = ({
  mapData,
  telemetry,
  incidents,
  lighting,
  layers = DEFAULT_MAP_LAYERS,
  selectedIncidentId = null,
  onSelectIncident,
  interactive = true,
  compact = false,
  className = '',
}) => {
  const containerRef = useRef<HTMLDivElement | null>(null);
  const canvasRef = useRef<HTMLCanvasElement | null>(null);

  const [view, setView] = useState({ zoom: 1, panX: 0, panY: 0 });
  const viewRef = useRef(view);
  viewRef.current = view;

  const [hoverCoords, setHoverCoords] = useState<{ x: number; y: number } | null>(null);
  const [hoveredIncident, setHoveredIncident] = useState<IncidentRecord | null>(null);
  const hoveredIncidentIdRef = useRef<number | null>(null);
  hoveredIncidentIdRef.current = hoveredIncident?.id ?? null;

  // Keep accumulated recent cleaned points per site so snow reveals cobblestone smoothly in live view
  const cleanedTrailRef = useRef<Map<string, [number, number]>>(new Map());
  const prevSiteRef = useRef<string>(mapData.site.site_id);

  useEffect(() => {
    if (prevSiteRef.current !== mapData.site.site_id) {
      cleanedTrailRef.current.clear();
      prevSiteRef.current = mapData.site.site_id;
      setView({ zoom: 1, panX: 0, panY: 0 });
    }
  }, [mapData.site.site_id]);

  useEffect(() => {
    if (telemetry.site_id !== mapData.site.site_id) return;
    if (telemetry.coverage.cleaned_cells === 0) {
      cleanedTrailRef.current.clear();
      return;
    }
    for (const [cx, cy] of telemetry.coverage.recent_cleaned_xy) {
      const key = `${Math.round(cx * 2)}:${Math.round(cy * 2)}`;
      cleanedTrailRef.current.set(key, [cx, cy]);
    }
  }, [mapData.site.site_id, telemetry.coverage.cleaned_cells, telemetry.coverage.recent_cleaned_xy, telemetry.site_id]);

  const dragRef = useRef({
    dragging: false,
    moved: false,
    startX: 0,
    startY: 0,
    origPanX: 0,
    origPanY: 0,
  });

  const siteIncidents = incidents.filter((inc) => inc.site_id === mapData.site.site_id);

  const getTransform = useCallback(
    (width: number, height: number) => {
      const { x_min, x_max, y_min, y_max } = mapData.bounds_m;
      const worldW = Math.max(1, x_max - x_min);
      const worldH = Math.max(1, y_max - y_min);
      const pad = compact ? 14 : 26;
      const baseScale = Math.min((width - pad * 2) / worldW, (height - pad * 2) / worldH);
      const scale = baseScale * viewRef.current.zoom;
      const cx = width / 2 + viewRef.current.panX;
      const cy = height / 2 + viewRef.current.panY;
      const worldCx = (x_min + x_max) / 2;
      const worldCy = (y_min + y_max) / 2;

      const toScreen = (wx: number, wy: number): [number, number] => [
        cx + (wx - worldCx) * scale,
        cy - (wy - worldCy) * scale,
      ];
      const toWorld = (sx: number, sy: number): [number, number] => [
        worldCx + (sx - cx) / scale,
        worldCy - (sy - cy) / scale,
      ];
      return { scale, toScreen, toWorld };
    },
    [compact, mapData.bounds_m]
  );

  // Main 60 FPS high-DPI canvas render loop
  useEffect(() => {
    let rafId = 0;

    const draw = (now: number) => {
      const canvas = canvasRef.current;
      const container = containerRef.current;
      if (!canvas || !container) {
        rafId = window.requestAnimationFrame(draw);
        return;
      }

      const rect = container.getBoundingClientRect();
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      const w = Math.max(100, Math.floor(rect.width));
      const h = Math.max(100, Math.floor(rect.height));

      if (canvas.width !== Math.floor(w * dpr) || canvas.height !== Math.floor(h * dpr)) {
        canvas.width = Math.floor(w * dpr);
        canvas.height = Math.floor(h * dpr);
      }

      const ctx = canvas.getContext('2d');
      if (!ctx) {
        rafId = window.requestAnimationFrame(draw);
        return;
      }

      const isWinter = mapData.site.site_id === 'street_plaza';
      const pulse = 0.5 + 0.5 * Math.sin(now / 260);

      ctx.save();
      ctx.scale(dpr, dpr);

      // Outer backdrop
      ctx.fillStyle = lighting === 'night' ? '#04070E' : '#070B14';
      ctx.fillRect(0, 0, w, h);

      const { scale, toScreen } = getTransform(w, h);
      const { x_min, x_max, y_min, y_max } = mapData.bounds_m;
      const [x0, yTop] = toScreen(x_min, y_max);
      const [x1, yBot] = toScreen(x_max, y_min);
      const mapW = x1 - x0;
      const mapH = yBot - yTop;

      // 1. Base ground surface
      if (isWinter) {
        // Snow-covered winter plaza surface modulated by lighting
        ctx.fillStyle =
          lighting === 'night'
            ? '#273449'
            : lighting === 'dusk'
              ? '#52657F'
              : '#9EB2C8';
        ctx.fillRect(x0, yTop, mapW, mapH);

        // Subtle snow texture grain bands
        ctx.fillStyle =
          lighting === 'night'
            ? 'rgba(203, 213, 225, 0.04)'
            : 'rgba(255, 255, 255, 0.08)';
        for (let gy = Math.ceil(y_min); gy < y_max; gy += 2) {
          const [, sy] = toScreen(0, gy);
          ctx.fillRect(x0, sy, mapW, Math.max(1, scale * 0.45));
        }
      } else {
        // Campus porcelain hall floor
        ctx.fillStyle =
          lighting === 'night'
            ? '#0E1525'
            : lighting === 'dusk'
              ? '#152036'
              : '#1C2940';
        ctx.fillRect(x0, yTop, mapW, mapH);
      }

      // Metric floor grid (2m outdoor, 1.5m porcelain indoor)
      const gridStep = isWinter ? 2 : 2;
      ctx.strokeStyle = isWinter
        ? lighting === 'day'
          ? 'rgba(30, 41, 59, 0.14)'
          : 'rgba(226, 232, 240, 0.09)'
        : 'rgba(148, 163, 184, 0.11)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      for (let gx = Math.ceil(x_min / gridStep) * gridStep; gx <= x_max; gx += gridStep) {
        const [sx] = toScreen(gx, 0);
        ctx.moveTo(sx, yTop);
        ctx.lineTo(sx, yBot);
      }
      for (let gy = Math.ceil(y_min / gridStep) * gridStep; gy <= y_max; gy += gridStep) {
        const [, sy] = toScreen(0, gy);
        ctx.moveTo(x0, sy);
        ctx.lineTo(x1, sy);
      }
      ctx.stroke();

      // 2. Snow dump zones on edges (winter only)
      if (isWinter && mapData.snow_dump_zones.length > 0) {
        for (const dz of mapData.snow_dump_zones) {
          const [dx0, dy0, dx1, dy1] = dz.rect_m;
          const [sx0, syTop] = toScreen(dx0, dy1);
          const [sx1, syBot] = toScreen(dx1, dy0);
          ctx.save();
          ctx.fillStyle =
            lighting === 'night'
              ? 'rgba(148, 163, 184, 0.34)'
              : 'rgba(241, 245, 249, 0.72)';
          ctx.strokeStyle = 'rgba(56, 189, 248, 0.75)';
          ctx.lineWidth = 1.5;
          ctx.setLineDash([5, 3]);
          ctx.fillRect(sx0, syTop, sx1 - sx0, syBot - syTop);
          ctx.strokeRect(sx0, syTop, sx1 - sx0, syBot - syTop);
          ctx.setLineDash([]);

          if (!compact) {
            ctx.font = '700 9.5px Inter, Segoe UI, sans-serif';
            ctx.fillStyle = lighting === 'day' ? '#0F172A' : '#E0F2FE';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(dz.label.toUpperCase(), (sx0 + sx1) / 2, (syTop + syBot) / 2);
          }
          ctx.restore();
        }
      }

      // 3. Functional cleaning zones (fills first; borders + readable tags drawn after coverage tiles)
      if (layers.showZones) {
        for (const z of mapData.zones) {
          const [zx0, zy0, zx1, zy1] = z.rect_m;
          const [sx0, syTop] = toScreen(zx0, zy1);
          const [sx1, syBot] = toScreen(zx1, zy0);

          ctx.save();
          ctx.fillStyle = z.enabled
            ? `${z.color}${isWinter ? '1A' : '14'}`
            : 'rgba(15, 23, 42, 0.45)';
          ctx.fillRect(sx0, syTop, sx1 - sx0, syBot - syTop);
          ctx.restore();
        }
      }

      // 4. Coverage cells — in winter, cleaned cells reveal DARK WET COBBLESTONE underneath snow!
      if (layers.showCoverage) {
        const cellSizeM = isWinter ? 0.75 : 0.6;
        const cellPx = Math.max(4, cellSizeM * scale);
        const half = cellPx / 2;

        const drawCleanedCell = (wx: number, wy: number, turbo = false) => {
          const [sx, sy] = toScreen(wx, wy);
          if (isWinter) {
            // Dark wet cobblestone revealed under snow!
            ctx.fillStyle = turbo ? '#152236' : '#1A2434';
            ctx.fillRect(sx - half, sy - half, cellPx + 0.6, cellPx + 0.6);
            // Cobblestone paver mortar micro-lines
            ctx.strokeStyle = 'rgba(148, 163, 184, 0.16)';
            ctx.lineWidth = 0.6;
            ctx.strokeRect(sx - half + 0.5, sy - half + 0.5, cellPx - 1, cellPx - 1);
            // Subtle wet sheen highlight
            ctx.fillStyle = 'rgba(56, 189, 248, 0.08)';
            ctx.fillRect(sx - half + 1, sy - half + 1, cellPx * 0.45, cellPx * 0.35);
          } else {
            // Polished clean campus porcelain tile
            ctx.fillStyle = turbo
              ? 'rgba(16, 185, 129, 0.28)'
              : 'rgba(16, 185, 129, 0.18)';
            ctx.fillRect(sx - half, sy - half, cellPx, cellPx);
            ctx.strokeStyle = 'rgba(52, 211, 153, 0.22)';
            ctx.lineWidth = 0.6;
            ctx.strokeRect(sx - half, sy - half, cellPx, cellPx);
          }
        };

        for (const cell of mapData.coverage_cells) {
          if (cell.status === 'cleaned' || cell.status === 'spot_turbo') {
            drawCleanedCell(cell.x, cell.y, cell.status === 'spot_turbo');
          } else if (cell.status === 'ice_flagged') {
            const [sx, sy] = toScreen(cell.x, cell.y);
            ctx.fillStyle = 'rgba(34, 211, 238, 0.38)';
            ctx.fillRect(sx - half, sy - half, cellPx, cellPx);
          } else if (cell.status === 'skipped_obstacle') {
            const [sx, sy] = toScreen(cell.x, cell.y);
            ctx.fillStyle = 'rgba(249, 115, 22, 0.25)';
            ctx.fillRect(sx - half, sy - half, cellPx, cellPx);
          }
        }

        // Also overlay live WS cleaned trail immediately between map refreshes
        for (const [cx, cy] of cleanedTrailRef.current.values()) {
          drawCleanedCell(cx, cy, false);
        }
      }

      // 4b. Zone outlines & crisp zone tag pills rendered above coverage tiles
      if (layers.showZones) {
        for (const z of mapData.zones) {
          const [zx0, zy0, zx1, zy1] = z.rect_m;
          const [sx0, syTop] = toScreen(zx0, zy1);
          const [sx1, syBot] = toScreen(zx1, zy0);
          const zoneW = sx1 - sx0;
          const isCurrentZone = telemetry.coverage.current_zone_id === z.id;

          ctx.save();
          ctx.strokeStyle = isCurrentZone
            ? z.color
            : z.enabled
              ? `${z.color}99`
              : 'rgba(100, 116, 139, 0.40)';
          ctx.lineWidth = isCurrentZone ? 2.2 : 1.3;
          ctx.setLineDash(isCurrentZone ? [] : [5, 4]);
          ctx.strokeRect(sx0, syTop, zoneW, syBot - syTop);
          ctx.setLineDash([]);

          ctx.font = compact
            ? '700 9px JetBrains Mono, monospace'
            : '700 10px Inter, Segoe UI, sans-serif';
          const fullText = compact ? z.code : `${z.code} · ${z.name}`;
          const maxPillW = Math.max(36, zoneW - 10);
          let tagText = fullText;
          if (ctx.measureText(tagText).width + 10 > maxPillW) {
            tagText = z.code;
          }
          const tw = Math.min(maxPillW, ctx.measureText(tagText).width + 10);
          ctx.fillStyle = 'rgba(8, 12, 21, 0.84)';
          ctx.beginPath();
          ctx.roundRect(sx0 + 5, syTop + 5, tw, 16, 4);
          ctx.fill();
          ctx.fillStyle = z.enabled ? z.color : '#94A3B8';
          ctx.textAlign = 'left';
          ctx.textBaseline = 'middle';
          ctx.fillText(tagText, sx0 + 10, syTop + 13.5);
          ctx.restore();
        }
      }

      // 5. Static obstacles (lamps, snow planters, benches, bins, columns, coffee kiosk)
      if (layers.showObstacles) {
        for (const ob of mapData.static_obstacles) {
          const [sx0, syTop] = toScreen(ob.x - ob.w / 2, ob.y + ob.h / 2);
          const [sx1, syBot] = toScreen(ob.x + ob.w / 2, ob.y - ob.h / 2);
          const rw = Math.max(4, sx1 - sx0);
          const rh = Math.max(4, syBot - syTop);
          const ocx = (sx0 + sx1) / 2;
          const ocy = (syTop + syBot) / 2;

          ctx.save();
          if (ob.kind === 'street_lamp') {
            // Warm glow cone at dusk/night!
            if (lighting === 'night' || lighting === 'dusk') {
              const glowR = scale * (lighting === 'night' ? 4.2 : 2.8);
              const grad = ctx.createRadialGradient(ocx, ocy, 2, ocx, ocy, glowR);
              grad.addColorStop(0, lighting === 'night' ? 'rgba(251, 191, 36, 0.38)' : 'rgba(251, 191, 36, 0.20)');
              grad.addColorStop(1, 'rgba(251, 191, 36, 0)');
              ctx.fillStyle = grad;
              ctx.beginPath();
              ctx.arc(ocx, ocy, glowR, 0, Math.PI * 2);
              ctx.fill();
            }
            ctx.beginPath();
            ctx.arc(ocx, ocy, Math.max(4, rw * 0.65), 0, Math.PI * 2);
            ctx.fillStyle = lighting === 'day' ? '#475569' : '#FBBF24';
            ctx.fill();
            ctx.lineWidth = 1.5;
            ctx.strokeStyle = '#FDE68A';
            ctx.stroke();
          } else if (ob.kind === 'tree_planter' || ob.kind === 'planter') {
            ctx.fillStyle = '#334155';
            ctx.strokeStyle = '#64748B';
            ctx.lineWidth = 1.2;
            ctx.fillRect(sx0, syTop, rw, rh);
            ctx.strokeRect(sx0, syTop, rw, rh);
            // Foliage / snow-dusted crown
            ctx.beginPath();
            ctx.arc(ocx, ocy, Math.min(rw, rh) * 0.36, 0, Math.PI * 2);
            ctx.fillStyle = isWinter ? '#64748B' : '#15803D';
            ctx.fill();
            if (isWinter) {
              ctx.beginPath();
              ctx.arc(ocx - 2, ocy - 2, Math.min(rw, rh) * 0.22, 0, Math.PI * 2);
              ctx.fillStyle = 'rgba(241, 245, 249, 0.78)';
              ctx.fill();
            }
          } else if (ob.kind === 'kiosk') {
            ctx.fillStyle = '#3B2F2F';
            ctx.strokeStyle = '#F59E0B';
            ctx.lineWidth = 1.6;
            ctx.fillRect(sx0, syTop, rw, rh);
            ctx.strokeRect(sx0, syTop, rw, rh);
          } else if (ob.kind === 'column') {
            ctx.fillStyle = '#475569';
            ctx.strokeStyle = '#94A3B8';
            ctx.lineWidth = 1.5;
            ctx.fillRect(sx0, syTop, rw, rh);
            ctx.strokeRect(sx0, syTop, rw, rh);
          } else if (ob.kind === 'bench') {
            ctx.fillStyle = '#78350F';
            ctx.strokeStyle = '#D97706';
            ctx.lineWidth = 1.2;
            ctx.fillRect(sx0, syTop, rw, rh);
            ctx.strokeRect(sx0, syTop, rw, rh);
          } else {
            ctx.fillStyle = '#334155';
            ctx.strokeStyle = '#94A3B8';
            ctx.lineWidth = 1.1;
            ctx.fillRect(sx0, syTop, rw, rh);
            ctx.strokeRect(sx0, syTop, rw, rh);
          }

          if (!compact && rw > 36 && rh > 16) {
            ctx.font = '600 8.5px Inter, Segoe UI, sans-serif';
            ctx.fillStyle = '#F1F5F9';
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(ob.label, ocx, ocy);
          }
          ctx.restore();
        }
      }

      // 6. Active site targets (snow drifts, ice patches, traffic cone, dry trash, wet_hazard puddle, backpack)
      for (const t of mapData.targets) {
        if (t.cleared) continue;
        const [tx, ty] = toScreen(t.x, t.y);
        const radPx = Math.max(compact ? 5 : 8, t.radius_m * scale);
        ctx.save();

        if (t.kind === 'dry_snow') {
          const g = ctx.createRadialGradient(tx, ty, 2, tx, ty, radPx);
          g.addColorStop(0, 'rgba(255, 255, 255, 0.92)');
          g.addColorStop(1, 'rgba(226, 232, 240, 0.25)');
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.arc(tx, ty, radPx, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = 'rgba(255, 255, 255, 0.7)';
          ctx.lineWidth = 1;
          ctx.stroke();
        } else if (t.kind === 'wet_snow') {
          const g = ctx.createRadialGradient(tx, ty, 2, tx, ty, radPx);
          g.addColorStop(0, 'rgba(96, 165, 250, 0.72)');
          g.addColorStop(1, 'rgba(59, 130, 246, 0.18)');
          ctx.fillStyle = g;
          ctx.beginPath();
          ctx.arc(tx, ty, radPx, 0, Math.PI * 2);
          ctx.fill();
          ctx.strokeStyle = '#60A5FA';
          ctx.lineWidth = 1.4;
          ctx.stroke();
        } else if (t.kind === 'ice_patch') {
          // Glossy cyan ice warning polygon + pulsing halo
          ctx.beginPath();
          ctx.arc(tx, ty, radPx + pulse * 3, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(34, 211, 238, ${0.18 + pulse * 0.14})`;
          ctx.fill();

          ctx.beginPath();
          ctx.arc(tx, ty, radPx * 0.85, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(34, 211, 238, 0.55)';
          ctx.fill();
          ctx.lineWidth = 2;
          ctx.strokeStyle = '#67E8F9';
          ctx.stroke();

          ctx.fillStyle = '#083344';
          ctx.font = '800 10px Inter, sans-serif';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText('❄', tx, ty + 0.5);
        } else if (t.kind === 'wet_hazard') {
          // Blue avoid-zone puddle (NO VACUUM!)
          ctx.beginPath();
          ctx.ellipse(tx, ty, radPx * 1.15, radPx * 0.85, 0.3, 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(37, 99, 235, 0.55)';
          ctx.fill();
          ctx.strokeStyle = '#60A5FA';
          ctx.lineWidth = 2;
          ctx.setLineDash([4, 3]);
          ctx.stroke();
          ctx.setLineDash([]);

          ctx.fillStyle = '#EFF6FF';
          ctx.font = '800 9.5px Inter, sans-serif';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText('💧', tx, ty + 0.5);
        } else if (t.kind === 'large_obstacle') {
          // Orange warning triangle / traffic cone or backpack
          ctx.beginPath();
          ctx.arc(tx, ty, Math.max(8, radPx), 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(249, 115, 22, 0.30)';
          ctx.fill();
          ctx.strokeStyle = '#FB923C';
          ctx.lineWidth = 2;
          ctx.stroke();

          ctx.beginPath();
          ctx.moveTo(tx, ty - 7);
          ctx.lineTo(tx + 6, ty + 5);
          ctx.lineTo(tx - 6, ty + 5);
          ctx.closePath();
          ctx.fillStyle = '#F97316';
          ctx.fill();
          ctx.strokeStyle = '#FFF7ED';
          ctx.lineWidth = 1.2;
          ctx.stroke();
        } else {
          // dry_trash
          ctx.beginPath();
          ctx.arc(tx, ty, Math.max(5, radPx), 0, Math.PI * 2);
          ctx.fillStyle = 'rgba(251, 191, 36, 0.45)';
          ctx.fill();
          ctx.strokeStyle = '#FBBF24';
          ctx.lineWidth = 1.5;
          ctx.stroke();
        }

        ctx.restore();
      }

      // 7. Outer site perimeter wall
      ctx.strokeStyle = isWinter ? '#475569' : '#64748B';
      ctx.lineWidth = 2.5;
      ctx.strokeRect(x0, yTop, mapW, mapH);

      // 8. Service Dock Station
      {
        const [dx, dy] = toScreen(mapData.dock_station.x, mapData.dock_station.y);
        ctx.save();
        ctx.fillStyle = telemetry.resources.charging || telemetry.robot.servicing
          ? 'rgba(16, 185, 129, 0.35)'
          : isWinter
            ? 'rgba(245, 158, 11, 0.24)'
            : 'rgba(16, 185, 129, 0.22)';
        ctx.strokeStyle = isWinter ? '#F59E0B' : '#10B981';
        ctx.lineWidth = 2;
        ctx.beginPath();
        ctx.roundRect(dx - 13, dy - 13, 26, 26, 6);
        ctx.fill();
        ctx.stroke();

        ctx.fillStyle = isWinter ? '#FDE68A' : '#6EE7B7';
        ctx.font = '700 12px Inter, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('⚡', dx, dy + 0.5);

        if (!compact) {
          ctx.font = '700 9px JetBrains Mono, monospace';
          ctx.fillStyle = isWinter ? '#FDE68A' : '#6EE7B7';
          ctx.fillText(isWinter ? 'ТЁПЛАЯ БАЗА' : 'ДОК-СТАНЦИЯ', dx, dy + 22);
        }
        ctx.restore();
      }

      // 9. Planned A* active path
      if (layers.showPath && telemetry.robot.active_path.length >= 2) {
        ctx.save();
        ctx.strokeStyle = '#22D3EE';
        ctx.lineWidth = compact ? 2 : 2.8;
        ctx.shadowColor = 'rgba(34, 211, 238, 0.5)';
        ctx.shadowBlur = 7;
        ctx.setLineDash([6, 4]);
        ctx.beginPath();
        telemetry.robot.active_path.forEach(([px, py], i) => {
          const [sx, sy] = toScreen(px, py);
          if (i === 0) ctx.moveTo(sx, sy);
          else ctx.lineTo(sx, sy);
        });
        ctx.stroke();
        ctx.restore();
      }

      // 10. 90-ray LiDAR fan + hit points
      if (layers.showLidar && telemetry.robot.lidar_points.length > 0) {
        const [rx, ry] = toScreen(telemetry.robot.pose.x, telemetry.robot.pose.y);
        ctx.save();
        // Subtle scan rays
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.10)';
        ctx.lineWidth = 0.8;
        ctx.beginPath();
        for (let i = 0; i < telemetry.robot.lidar_points.length; i += 2) {
          const [lx, ly] = telemetry.robot.lidar_points[i];
          const [sx, sy] = toScreen(lx, ly);
          ctx.moveTo(rx, ry);
          ctx.lineTo(sx, sy);
        }
        ctx.stroke();

        // Crisp LiDAR return dots
        ctx.fillStyle = 'rgba(34, 211, 238, 0.85)';
        for (const [lx, ly] of telemetry.robot.lidar_points) {
          const [sx, sy] = toScreen(lx, ly);
          ctx.fillRect(sx - 1.5, sy - 1.5, 3, 3);
        }
        ctx.restore();
      }

      // 11. Clickable Incident Markers (opening Before/After Photo Lightbox!)
      if (layers.showIncidents) {
        for (const inc of siteIncidents) {
          const [ix, iy] = toScreen(inc.x, inc.y);
          const meta = INCIDENT_KIND_META[inc.kind] ?? INCIDENT_KIND_META.dry_snow;
          const isSelected = selectedIncidentId === inc.id;
          const isHovered = hoveredIncidentIdRef.current === inc.id;
          const r = compact ? 5 : isSelected || isHovered ? 9.5 : 7.5;

          ctx.save();
          if (isSelected || inc.kind === 'ice_patch' || inc.kind === 'wet_hazard') {
            ctx.beginPath();
            ctx.arc(ix, iy, r + 4 + pulse * 3, 0, Math.PI * 2);
            ctx.fillStyle = `${meta.color}28`;
            ctx.fill();
          }

          ctx.beginPath();
          ctx.arc(ix, iy, r, 0, Math.PI * 2);
          ctx.fillStyle = '#090D16';
          ctx.fill();
          ctx.lineWidth = isSelected ? 2.6 : 2;
          ctx.strokeStyle = isSelected ? '#FFFFFF' : meta.color;
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(ix, iy, r * 0.48, 0, Math.PI * 2);
          ctx.fillStyle = meta.color;
          ctx.fill();

          if (!compact && (isSelected || isHovered || inc.kind === 'ice_patch' || inc.kind === 'wet_hazard' || inc.kind === 'large_obstacle')) {
            const label = `#${inc.id} ${meta.short}`;
            ctx.font = '700 9px Inter, sans-serif';
            const tw = ctx.measureText(label).width + 8;
            ctx.fillStyle = 'rgba(8, 12, 21, 0.88)';
            ctx.beginPath();
            ctx.roundRect(ix - tw / 2, iy - r - 18, tw, 14, 3);
            ctx.fill();
            ctx.fillStyle = meta.color;
            ctx.textAlign = 'center';
            ctx.textBaseline = 'middle';
            ctx.fillText(label, ix, iy - r - 11);
          }
          ctx.restore();
        }
      }

      // 12. Dynamic obstacle / pedestrian alert ring in front of robot
      if (telemetry.robot.obstacle_detected) {
        const rad = (telemetry.robot.pose.yaw_deg * Math.PI) / 180;
        const dist = telemetry.robot.obstacle_distance_m ?? 1.1;
        const ox = telemetry.robot.pose.x + Math.cos(rad) * dist;
        const oy = telemetry.robot.pose.y + Math.sin(rad) * dist;
        const [osx, osy] = toScreen(ox, oy);
        const safetyR = Math.max(16, 1.2 * scale);

        ctx.save();
        ctx.beginPath();
        ctx.arc(osx, osy, safetyR, 0, Math.PI * 2);
        ctx.fillStyle = `rgba(239, 68, 68, ${0.16 + pulse * 0.12})`;
        ctx.fill();
        ctx.strokeStyle = '#F87171';
        ctx.lineWidth = 2;
        ctx.setLineDash([5, 4]);
        ctx.stroke();
        ctx.setLineDash([]);

        ctx.beginPath();
        ctx.arc(osx, osy, 7, 0, Math.PI * 2);
        ctx.fillStyle = '#EF4444';
        ctx.fill();
        ctx.fillStyle = '#FFFFFF';
        ctx.font = '800 9px Inter, sans-serif';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText('!', osx, osy + 0.5);
        ctx.restore();
      }

      // 13. Live CleanBot S1 Robot Silhouette (Black DriveBase + Red Perception + Violet Attachment + Chute Cone)
      {
        const [rx, ry] = toScreen(telemetry.robot.pose.x, telemetry.robot.pose.y);
        const headingCanvasRad = (-telemetry.robot.pose.yaw_deg * Math.PI) / 180;
        const robotLen = Math.max(compact ? 14 : 20, 1.05 * scale);
        const robotW = Math.max(compact ? 10 : 14, 0.78 * scale);
        const isSnowModule = telemetry.attachment_type === 'snow_plow_auger';

        ctx.save();
        ctx.translate(rx, ry);
        ctx.rotate(headingCanvasRad);

        // Snow discharge chute throw cone (when winter auger active!)
        if (isSnowModule && telemetry.robot.auger_active) {
          const chuteRad = (-telemetry.robot.chute_angle_deg * Math.PI) / 180;
          const throwLen = Math.max(24, 3.2 * scale);
          const halfSpread = (16 * Math.PI) / 180;
          ctx.save();
          ctx.translate(robotLen * 0.42, 0);
          ctx.rotate(chuteRad);
          const coneGrad = ctx.createRadialGradient(0, 0, 2, 0, 0, throwLen);
          coneGrad.addColorStop(0, 'rgba(224, 242, 254, 0.78)');
          coneGrad.addColorStop(0.55, 'rgba(139, 92, 246, 0.32)');
          coneGrad.addColorStop(1, 'rgba(139, 92, 246, 0.0)');
          ctx.fillStyle = coneGrad;
          ctx.beginPath();
          ctx.moveTo(0, 0);
          ctx.arc(0, 0, throwLen, -halfSpread, halfSpread);
          ctx.closePath();
          ctx.fill();
          ctx.restore();
        }

        // Outer LED / E-STOP status halo
        ctx.beginPath();
        ctx.arc(0, 0, robotLen * 0.85, 0, Math.PI * 2);
        ctx.strokeStyle = telemetry.robot.estop_active
          ? '#EF4444'
          : telemetry.robot.modules.attachment_active
            ? `rgba(167, 139, 250, ${0.45 + pulse * 0.4})`
            : `rgba(34, 211, 238, ${0.35 + pulse * 0.3})`;
        ctx.lineWidth = 1.8;
        ctx.stroke();

        // Module 1: Black 4WD DriveBase + 4 wheels
        ctx.fillStyle = '#1E293B';
        ctx.strokeStyle = '#94A3B8';
        ctx.lineWidth = 1.2;
        ctx.beginPath();
        ctx.roundRect(-robotLen * 0.55, -robotW * 0.48, robotLen * 0.9, robotW * 0.96, 3);
        ctx.fill();
        ctx.stroke();

        // 4 wheel blocks
        ctx.fillStyle = '#0F172A';
        const wheelL = robotLen * 0.28;
        const wheelW = Math.max(2.5, robotW * 0.18);
        ctx.fillRect(-robotLen * 0.48, -robotW * 0.58, wheelL, wheelW);
        ctx.fillRect(robotLen * 0.05, -robotW * 0.58, wheelL, wheelW);
        ctx.fillRect(-robotLen * 0.48, robotW * 0.58 - wheelW, wheelL, wheelW);
        ctx.fillRect(robotLen * 0.05, robotW * 0.58 - wheelW, wheelL, wheelW);

        // Module 2: Red PerceptionDeck on top
        ctx.fillStyle = telemetry.robot.modules.perception_snow_fouled ? '#F43F5E' : '#DC2626';
        ctx.strokeStyle = '#FCA5A5';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(-robotLen * 0.36, -robotW * 0.32, robotLen * 0.62, robotW * 0.64, 2.5);
        ctx.fill();
        ctx.stroke();

        // 360 LiDAR puck
        ctx.beginPath();
        ctx.arc(robotLen * 0.02, 0, Math.max(2.5, robotW * 0.16), 0, Math.PI * 2);
        ctx.fillStyle = '#38BDF8';
        ctx.fill();

        // Module 3: Violet Front CleaningAttachment
        const attW = isSnowModule ? robotW * 1.22 : robotW * 1.02;
        const attL = robotLen * 0.34;
        ctx.fillStyle = telemetry.robot.modules.attachment_active ? '#8B5CF6' : '#6D28D9';
        ctx.strokeStyle = '#DDD6FE';
        ctx.lineWidth = 1.3;
        ctx.beginPath();
        ctx.roundRect(robotLen * 0.34, -attW / 2, attL, attW, 2.5);
        ctx.fill();
        ctx.stroke();

        if (!isSnowModule && telemetry.robot.brushes_active) {
          // Twin rotating side brush rings
          const spin = (now / 150) % (Math.PI * 2);
          ctx.strokeStyle = '#C4B5FD';
          ctx.lineWidth = 1.2;
          for (const side of [-1, 1]) {
            ctx.beginPath();
            ctx.arc(robotLen * 0.55, side * attW * 0.36, Math.max(3, robotW * 0.2), spin, spin + Math.PI * 1.3);
            ctx.stroke();
          }
        }

        // Heading nose arrow
        ctx.beginPath();
        ctx.moveTo(robotLen * 0.72 + 5, 0);
        ctx.lineTo(robotLen * 0.72 - 1, -3.5);
        ctx.lineTo(robotLen * 0.72 - 1, 3.5);
        ctx.closePath();
        ctx.fillStyle = '#FFFFFF';
        ctx.fill();

        ctx.restore();
      }

      ctx.restore();
      rafId = window.requestAnimationFrame(draw);
    };

    rafId = window.requestAnimationFrame(draw);
    return () => window.cancelAnimationFrame(rafId);
  }, [
    compact,
    getTransform,
    layers,
    lighting,
    mapData,
    selectedIncidentId,
    siteIncidents,
    telemetry,
  ]);

  const findIncidentAt = (clientX: number, clientY: number): IncidentRecord | null => {
    if (!layers.showIncidents) return null;
    const canvas = canvasRef.current;
    if (!canvas) return null;
    const rect = canvas.getBoundingClientRect();
    const sx = clientX - rect.left;
    const sy = clientY - rect.top;
    const { toScreen } = getTransform(rect.width, rect.height);
    let best: IncidentRecord | null = null;
    let bestDist = 18;
    for (const inc of siteIncidents) {
      const [px, py] = toScreen(inc.x, inc.y);
      const d = Math.hypot(px - sx, py - sy);
      if (d < bestDist) {
        bestDist = d;
        best = inc;
      }
    }
    return best;
  };

  const handlePointerDown = (e: React.PointerEvent<HTMLCanvasElement>) => {
    if (!interactive) return;
    dragRef.current = {
      dragging: true,
      moved: false,
      startX: e.clientX,
      startY: e.clientY,
      origPanX: view.panX,
      origPanY: view.panY,
    };
    (e.target as HTMLElement).setPointerCapture(e.pointerId);
  };

  const handlePointerMove = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const canvas = canvasRef.current;
    if (canvas) {
      const rect = canvas.getBoundingClientRect();
      const { toWorld } = getTransform(rect.width, rect.height);
      const [wx, wy] = toWorld(e.clientX - rect.left, e.clientY - rect.top);
      setHoverCoords({ x: wx, y: wy });
      setHoveredIncident(findIncidentAt(e.clientX, e.clientY));
    }

    if (!interactive || !dragRef.current.dragging) return;
    const dx = e.clientX - dragRef.current.startX;
    const dy = e.clientY - dragRef.current.startY;
    if (Math.hypot(dx, dy) > 4) dragRef.current.moved = true;
    setView((prev) => ({
      ...prev,
      panX: dragRef.current.origPanX + dx,
      panY: dragRef.current.origPanY + dy,
    }));
  };

  const handlePointerUp = (e: React.PointerEvent<HTMLCanvasElement>) => {
    const wasMoved = dragRef.current.moved;
    dragRef.current.dragging = false;
    if (!wasMoved && onSelectIncident) {
      const hit = findIncidentAt(e.clientX, e.clientY);
      if (hit) onSelectIncident(hit);
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    if (!interactive) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.12 : 0.89;
    setView((prev) => ({
      ...prev,
      zoom: Math.min(3.5, Math.max(0.65, prev.zoom * factor)),
    }));
  };

  const centerOnRobot = () => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const { x_min, x_max, y_min, y_max } = mapData.bounds_m;
    const baseScale = Math.min((rect.width - 52) / (x_max - x_min), (rect.height - 52) / (y_max - y_min));
    const zoom = Math.max(1.5, view.zoom);
    const scale = baseScale * zoom;
    const worldCx = (x_min + x_max) / 2;
    const worldCy = (y_min + y_max) / 2;
    setView({
      zoom,
      panX: -(telemetry.robot.pose.x - worldCx) * scale,
      panY: (telemetry.robot.pose.y - worldCy) * scale,
    });
  };

  return (
    <div
      ref={containerRef}
      className={`relative w-full h-full overflow-hidden rounded-xl border border-slate-800/90 bg-[#070B14] select-none ${className}`}
    >
      <canvas
        ref={canvasRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={() => {
          dragRef.current.dragging = false;
          setHoverCoords(null);
          setHoveredIncident(null);
        }}
        onWheel={handleWheel}
        className={`w-full h-full block ${
          hoveredIncident
            ? 'cursor-pointer'
            : interactive
              ? 'cursor-grab active:cursor-grabbing'
              : 'cursor-default'
        }`}
      />

      {/* Hover coordinates / incident tooltip */}
      {!compact && hoverCoords && (
        <div className="pointer-events-none absolute bottom-2.5 left-3 px-2.5 py-1 rounded-md bg-slate-950/90 border border-slate-800 text-[11px] font-mono-num text-slate-300">
          X: {hoverCoords.x.toFixed(2)} м • Y: {hoverCoords.y.toFixed(2)} м
          {hoveredIncident
            ? ` • Клик: фотоинцидент #${hoveredIncident.id} (${INCIDENT_KIND_META[hoveredIncident.kind]?.short ?? hoveredIncident.kind})`
            : ''}
        </div>
      )}

      {/* Zoom / Fit / Center Controls */}
      {interactive && !compact && (
        <div className="absolute bottom-2.5 right-3 flex items-center gap-1 rounded-lg bg-slate-950/90 border border-slate-800 p-1">
          <button
            type="button"
            onClick={() => setView((v) => ({ ...v, zoom: Math.min(3.5, v.zoom * 1.2) }))}
            className="p-1.5 rounded hover:bg-slate-800 text-slate-300 hover:text-white"
            title="Приблизить"
          >
            <Plus className="w-3.5 h-3.5" />
          </button>
          <span className="font-mono-num text-[11px] text-slate-400 px-1 min-w-[40px] text-center">
            {Math.round(view.zoom * 100)}%
          </span>
          <button
            type="button"
            onClick={() => setView((v) => ({ ...v, zoom: Math.max(0.65, v.zoom * 0.84) }))}
            className="p-1.5 rounded hover:bg-slate-800 text-slate-300 hover:text-white"
            title="Отдалить"
          >
            <Minus className="w-3.5 h-3.5" />
          </button>
          <div className="w-px h-4 bg-slate-800 mx-0.5" />
          <button
            type="button"
            onClick={centerOnRobot}
            className="p-1.5 rounded hover:bg-slate-800 text-cyan-300 hover:text-cyan-200"
            title="Центрировать на роботе"
          >
            <Crosshair className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setView({ zoom: 1, panX: 0, panY: 0 })}
            className="inline-flex items-center gap-1 px-2 py-1 rounded hover:bg-slate-800 text-[11px] text-slate-300 hover:text-white"
            title="Вместить всю карту"
          >
            <RotateCcw className="w-3 h-3" />
            <span>Вся карта</span>
          </button>
        </div>
      )}
    </div>
  );
};
