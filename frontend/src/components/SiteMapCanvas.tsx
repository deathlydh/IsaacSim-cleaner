import React, { useCallback, useEffect, useMemo, useRef, useState } from 'react';
import { Crosshair, Maximize, Minus, Plus, RotateCcw } from 'lucide-react';
import { INCIDENT_KIND_META } from '../constants/cleaner';
import type {
  DeepSnowHazard,
  IncidentRecord,
  LightingPreset,
  MapData,
  MapTarget,
  PedestrianTelemetry,
  StaticObstacle,
  TelemetryFrame,
  ZoneConfig,
} from '../types/api';
import {
  LabelPlacer,
  buildPlannedSnakePaths,
  drawArchitecturalBlueprint,
  drawCleanBotRobot,
  drawCrowdPedestrians,
  drawDeepSnowHazards,
  drawDockStation,
  drawStandaloneIncidentPin,
  drawStaticObstacles,
  drawTargetMarker,
  drawZoneHeaders,
} from './map/mapBlueprint';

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
  selectedTargetId?: string | null;
  selectedZoneId?: string | null;
  onSelectIncident?: (inc: IncidentRecord) => void;
  onSelectTarget?: (target: MapTarget, linkedIncident: IncidentRecord | null) => void;
  onSelectZone?: (zone: ZoneConfig) => void;
  interactive?: boolean;
  compact?: boolean;
  className?: string;
}

type HoverEntity =
  | { type: 'pedestrian'; pedestrian: PedestrianTelemetry; sx: number; sy: number }
  | { type: 'deep_snow'; hazard: DeepSnowHazard; sx: number; sy: number }
  | { type: 'incident'; incident: IncidentRecord; sx: number; sy: number }
  | { type: 'target'; target: MapTarget; linkedIncident: IncidentRecord | null; sx: number; sy: number }
  | { type: 'obstacle'; obstacle: StaticObstacle; sx: number; sy: number }
  | { type: 'zone'; zone: ZoneConfig; sx: number; sy: number }
  | null;

const OBSTACLE_KIND_RU: Record<string, string> = {
  street_lamp: 'Уличный фонарь',
  tree_planter: 'Заснеженная клумба',
  planter: 'Кашпо с растением',
  bench: 'Скамейка',
  trash_bin: 'Урна',
  column: 'Несущая колонна',
  kiosk: 'Кофе-поинт',
};

export const SiteMapCanvas: React.FC<SiteMapCanvasProps> = ({
  mapData,
  telemetry,
  incidents,
  lighting,
  layers = DEFAULT_MAP_LAYERS,
  selectedIncidentId = null,
  selectedTargetId = null,
  selectedZoneId = null,
  onSelectIncident,
  onSelectTarget,
  onSelectZone,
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
  const [hoverEntity, setHoverEntity] = useState<HoverEntity>(null);
  const hoverEntityRef = useRef<HoverEntity>(null);
  hoverEntityRef.current = hoverEntity;

  // Ordered live cleaned pass points & solid robot traveled trail
  const cleanedTrailListRef = useRef<[number, number][]>([]);
  const cleanedTrailKeysRef = useRef<Set<string>>(new Set());
  const robotTrailRef = useRef<[number, number][]>([]);
  const prevSiteRef = useRef<string>(mapData.site.site_id);

  useEffect(() => {
    if (prevSiteRef.current !== mapData.site.site_id) {
      cleanedTrailListRef.current = [];
      cleanedTrailKeysRef.current.clear();
      robotTrailRef.current = [];
      prevSiteRef.current = mapData.site.site_id;
      setView({ zoom: 1, panX: 0, panY: 0 });
      setHoverEntity(null);
    }
  }, [mapData.site.site_id]);

  // Accumulate live cleaned coordinates from WS between map refreshes
  useEffect(() => {
    if (telemetry.site_id !== mapData.site.site_id) return;
    if (telemetry.coverage.cleaned_cells === 0) {
      cleanedTrailListRef.current = [];
      cleanedTrailKeysRef.current.clear();
      return;
    }
    for (const [cx, cy] of telemetry.coverage.recent_cleaned_xy) {
      const key = `${Math.round(cx * 2)}:${Math.round(cy * 2)}`;
      if (!cleanedTrailKeysRef.current.has(key)) {
        cleanedTrailKeysRef.current.add(key);
        cleanedTrailListRef.current.push([cx, cy]);
        if (cleanedTrailListRef.current.length > 1200) {
          cleanedTrailListRef.current.shift();
        }
      }
    }
  }, [
    mapData.site.site_id,
    telemetry.coverage.cleaned_cells,
    telemetry.coverage.recent_cleaned_xy,
    telemetry.site_id,
  ]);

  // Track continuous robot traveled trail behind CleanBot S1
  useEffect(() => {
    if (telemetry.site_id !== mapData.site.site_id) return;
    const { x, y } = telemetry.robot.pose;
    const trail = robotTrailRef.current;
    if (trail.length === 0) {
      trail.push([x, y]);
      return;
    }
    const last = trail[trail.length - 1];
    const dist = Math.hypot(x - last[0], y - last[1]);
    // Reset trail if teleported back to dock after reset
    if (dist > 8.0) {
      robotTrailRef.current = [[x, y]];
      return;
    }
    if (dist >= 0.14) {
      trail.push([x, y]);
      if (trail.length > 500) {
        trail.shift();
      }
    }
  }, [mapData.site.site_id, telemetry.robot.pose, telemetry.site_id]);

  const dragRef = useRef({
    dragging: false,
    moved: false,
    startX: 0,
    startY: 0,
    origPanX: 0,
    origPanY: 0,
  });

  // Memoize site incidents, target<->incident linkage, zone coverage stats, and planned boustrophedon snake
  const siteIncidents = useMemo(
    () => incidents.filter((inc) => inc.site_id === mapData.site.site_id),
    [incidents, mapData.site.site_id]
  );

  const { targetIncidentMap, standaloneIncidents } = useMemo(() => {
    const tMap = new Map<string, IncidentRecord>();
    const linkedIds = new Set<number>();

    // Sort newest first so the latest incident wins per target / coordinate
    const sortedInc = [...siteIncidents].sort((a, b) => b.id - a.id);

    // Match incidents to targets (mark ALL incidents on an active target as linked so zero duplicate pins overlap!)
    for (const inc of sortedInc) {
      const matchedTarget =
        (inc.target_id
          ? mapData.targets.find((t) => t.id === inc.target_id)
          : undefined) ??
        mapData.targets.find((t) => Math.hypot(inc.x - t.x, inc.y - t.y) < 0.9);

      if (matchedTarget) {
        if (!tMap.has(matchedTarget.id)) {
          tMap.set(matchedTarget.id, inc);
        }
        if (!matchedTarget.cleared) {
          linkedIds.add(inc.id);
        }
      }
    }

    // Deduplicate remaining standalone pins within 0.65 m (newest incident per spot wins)
    const standalone: IncidentRecord[] = [];
    for (const inc of sortedInc) {
      if (linkedIds.has(inc.id)) continue;
      const dup = standalone.some((s) => Math.hypot(s.x - inc.x, s.y - inc.y) < 0.65);
      if (!dup) {
        standalone.push(inc);
      }
    }

    return { targetIncidentMap: tMap, standaloneIncidents: standalone };
  }, [mapData.targets, siteIncidents]);

  const zoneCoverageMap = useMemo(() => {
    const stats = new Map<string, { cleaned: number; total: number }>();
    for (const z of mapData.zones) {
      stats.set(z.id, { cleaned: 0, total: 0 });
    }
    for (const c of mapData.coverage_cells) {
      const entry = stats.get(c.zone_id);
      if (!entry) continue;
      entry.total += 1;
      if (c.status === 'cleaned' || c.status === 'spot_turbo') {
        entry.cleaned += 1;
      }
    }
    return stats;
  }, [mapData.coverage_cells, mapData.zones]);

  const plannedSnake = useMemo(() => buildPlannedSnakePaths(mapData), [mapData]);

  // Pre-sort cleaned coverage cells per zone so smooth emerald pass bands render in O(N) at 60 FPS
  const cleanedPolylines = useMemo(() => {
    const isWinter = mapData.site.site_id === 'street_plaza';
    const cellM = isWinter ? 0.75 : 0.6;
    const maxStep = cellM * 1.65;

    const normalRuns: Array<[number, number][]> = [];
    const turboRuns: Array<[number, number][]> = [];
    const flaggedIce: Array<[number, number]> = [];
    const skippedObs: Array<[number, number]> = [];

    const byZone = new Map<string, typeof mapData.coverage_cells>();
    for (const c of mapData.coverage_cells) {
      if (c.status === 'ice_flagged') {
        flaggedIce.push([c.x, c.y]);
        continue;
      }
      if (c.status === 'skipped_obstacle') {
        skippedObs.push([c.x, c.y]);
        continue;
      }
      if (c.status !== 'cleaned' && c.status !== 'spot_turbo') continue;
      const arr = byZone.get(c.zone_id);
      if (arr) arr.push(c);
      else byZone.set(c.zone_id, [c]);
    }

    for (const cells of byZone.values()) {
      cells.sort((a, b) => a.cell_index - b.cell_index);
      let run: [number, number][] = [];
      let runTurbo = false;

      const flush = () => {
        if (run.length === 0) return;
        if (runTurbo) turboRuns.push(run);
        else normalRuns.push(run);
        run = [];
      };

      for (const c of cells) {
        const isTurbo = c.status === 'spot_turbo';
        const pt: [number, number] = [c.x, c.y];
        if (run.length === 0) {
          run = [pt];
          runTurbo = isTurbo;
        } else {
          const prev = run[run.length - 1];
          const d = Math.hypot(pt[0] - prev[0], pt[1] - prev[1]);
          if (d <= maxStep && isTurbo === runTurbo) {
            run.push(pt);
          } else {
            flush();
            run = [pt];
            runTurbo = isTurbo;
          }
        }
      }
      flush();
    }

    return { normalRuns, turboRuns, flaggedIce, skippedObs, cellM };
  }, [mapData.coverage_cells, mapData.site.site_id]);

  const getTransform = useCallback(
    (width: number, height: number) => {
      const { x_min, x_max, y_min, y_max } = mapData.bounds_m;
      const worldW = Math.max(1, x_max - x_min);
      const worldH = Math.max(1, y_max - y_min);
      const padLeft = compact ? 10 : 18;
      const padRight = compact ? 10 : 30;
      const padTop = compact ? 10 : 30;
      const padBottom = compact ? 10 : 28;
      const availW = Math.max(60, width - padLeft - padRight);
      const availH = Math.max(60, height - padTop - padBottom);
      const baseScale = Math.min(availW / worldW, availH / worldH);
      const scale = baseScale * viewRef.current.zoom;
      const cx = padLeft + availW / 2 + viewRef.current.panX;
      const cy = padTop + availH / 2 + viewRef.current.panY;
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

  // Main 60 FPS high-DPI SCADA canvas render loop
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
      const { scale, toScreen } = getTransform(w, h);

      ctx.save();
      ctx.scale(dpr, dpr);

      // Initialize collision-free label placer inside canvas safe frame
      const placer = new LabelPlacer(
        6,
        6,
        w - 6,
        compact ? h - 6 : h - 38
      );

      // Register critical marker cores as label keep-outs so NO pill covers an icon
      const [dockSx, dockSy] = toScreen(mapData.dock_station.x, mapData.dock_station.y);
      placer.addKeepout(dockSx - 18, dockSy - 18, 36, 36);
      const [robSx, robSy] = toScreen(telemetry.robot.pose.x, telemetry.robot.pose.y);
      placer.addKeepout(robSx - 20, robSy - 20, 40, 40);
      for (const t of mapData.targets) {
        if (t.cleared) continue;
        const [tx, ty] = toScreen(t.x, t.y);
        const kr = Math.max(12, Math.min(24, t.radius_m * scale * 0.72));
        placer.addKeepout(tx - kr, ty - kr, kr * 2, kr * 2);
      }
      for (const hz of telemetry.robot.deep_snow_hazards) {
        const [hx, hy] = toScreen(hz.x, hz.y);
        const kr = Math.max(12, Math.min(28, hz.radius_m * scale * 0.75));
        placer.addKeepout(hx - kr, hy - kr, kr * 2, kr * 2);
      }
      for (const ped of telemetry.robot.pedestrians) {
        if (ped.active === false) continue;
        const [px, py] = toScreen(ped.x, ped.y);
        placer.addKeepout(px - 12, py - 12, 24, 24);
      }

      // 1. Dark Architectural Blueprint (#08111b) + Metric Grid + Site Architecture + Rulers
      drawArchitecturalBlueprint(
        ctx,
        mapData,
        toScreen,
        scale,
        w,
        h,
        lighting,
        compact,
        placer
      );

      // 2. Restrained Translucent Zone Tints (uncleaned area — NEVER blinding white/gray!)
      if (layers.showZones) {
        const hoveredZoneId =
          hoverEntityRef.current?.type === 'zone' ? hoverEntityRef.current.zone.id : null;
        for (const z of mapData.zones) {
          const [zx0, zy0, zx1, zy1] = z.rect_m;
          const [sx0, syTop] = toScreen(zx0, zy1);
          const [sx1, syBot] = toScreen(zx1, zy0);
          const zw = sx1 - sx0;
          const zh = syBot - syTop;
          const isSel = selectedZoneId === z.id;
          const isHov = hoveredZoneId === z.id;

          ctx.save();
          if (!z.enabled) {
            ctx.fillStyle = 'rgba(15, 23, 42, 0.32)';
          } else if (isSel) {
            ctx.fillStyle = `${z.color}1C`;
          } else if (isHov) {
            ctx.fillStyle = `${z.color}14`;
          } else {
            ctx.fillStyle = isWinter ? 'rgba(56, 189, 248, 0.045)' : 'rgba(16, 185, 129, 0.032)';
          }
          ctx.fillRect(sx0, syTop, zw, zh);

          // Ultra-fine subtle coverage stripe reference lines inside active zones
          if (layers.showCoverage && z.enabled && scale >= 13 && !compact) {
            const stripeM = isWinter ? 1.5 : 1.2;
            ctx.strokeStyle = isWinter
              ? 'rgba(148, 163, 184, 0.045)'
              : 'rgba(148, 163, 184, 0.035)';
            ctx.lineWidth = 0.8;
            ctx.beginPath();
            for (let gy = zy0 + stripeM; gy < zy1; gy += stripeM) {
              const [, sy] = toScreen(0, gy);
              ctx.moveTo(sx0 + 2, sy);
              ctx.lineTo(sx1 - 2, sy);
            }
            ctx.stroke();
          }
          ctx.restore();
        }
      }

      // 3. Smooth Emerald / Cyan-Mint Cleaned Pass Bands (ZERO square mud!)
      if (layers.showCoverage) {
        const bandWidthPx = Math.max(compact ? 4 : 7, cleanedPolylines.cellM * 0.96 * scale);

        const strokePassRuns = (
          runs: Array<[number, number][]>,
          fillStroke: string,
          centerStroke: string
        ) => {
          if (runs.length === 0) return;
          // Single combined Canvas path -> uniform semi-transparent alpha even at bends!
          ctx.save();
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          ctx.lineWidth = bandWidthPx;
          ctx.strokeStyle = fillStroke;
          ctx.beginPath();
          for (const run of runs) {
            if (run.length === 1) {
              const [sx, sy] = toScreen(run[0][0], run[0][1]);
              ctx.moveTo(sx, sy);
              ctx.lineTo(sx + 0.1, sy);
            } else {
              for (let i = 0; i < run.length; i++) {
                const [sx, sy] = toScreen(run[i][0], run[i][1]);
                if (i === 0) ctx.moveTo(sx, sy);
                else ctx.lineTo(sx, sy);
              }
            }
          }
          ctx.stroke();

          // Crisp soft mint pass-center track line so the operator immediately sees neat passes
          if (!compact) {
            ctx.lineWidth = 1.1;
            ctx.strokeStyle = centerStroke;
            ctx.stroke();
          }
          ctx.restore();
        };

        strokePassRuns(
          cleanedPolylines.normalRuns,
          'rgba(16, 185, 129, 0.20)',
          'rgba(52, 211, 153, 0.24)'
        );
        strokePassRuns(
          cleanedPolylines.turboRuns,
          'rgba(45, 212, 191, 0.28)',
          'rgba(103, 232, 249, 0.36)'
        );

        // Live WS cleaned trail between `/map` refreshes (grouped into continuous runs)
        const livePts = cleanedTrailListRef.current;
        if (livePts.length > 0) {
          const liveRuns: Array<[number, number][]> = [];
          const maxStep = cleanedPolylines.cellM * 2.2;
          let cur: [number, number][] = [];
          for (const pt of livePts) {
            if (cur.length === 0) {
              cur = [pt];
            } else {
              const prev = cur[cur.length - 1];
              if (Math.hypot(pt[0] - prev[0], pt[1] - prev[1]) <= maxStep) {
                cur.push(pt);
              } else {
                liveRuns.push(cur);
                cur = [pt];
              }
            }
          }
          if (cur.length > 0) liveRuns.push(cur);
          strokePassRuns(
            liveRuns,
            'rgba(20, 184, 166, 0.22)',
            'rgba(45, 212, 191, 0.32)'
          );
        }

        // Flagged ice cells & skipped obstacle cells (clean architectural markers)
        const cellPx = Math.max(4, cleanedPolylines.cellM * 0.85 * scale);
        if (cleanedPolylines.flaggedIce.length > 0) {
          ctx.save();
          ctx.fillStyle = 'rgba(34, 211, 238, 0.20)';
          ctx.strokeStyle = 'rgba(34, 211, 238, 0.55)';
          ctx.lineWidth = 1;
          for (const [fx, fy] of cleanedPolylines.flaggedIce) {
            const [sx, sy] = toScreen(fx, fy);
            ctx.fillRect(sx - cellPx / 2, sy - cellPx / 2, cellPx, cellPx);
            ctx.strokeRect(sx - cellPx / 2, sy - cellPx / 2, cellPx, cellPx);
          }
          ctx.restore();
        }
        if (cleanedPolylines.skippedObs.length > 0) {
          ctx.save();
          ctx.fillStyle = 'rgba(249, 115, 22, 0.14)';
          ctx.strokeStyle = 'rgba(251, 146, 60, 0.42)';
          ctx.lineWidth = 0.9;
          for (const [ox, oy] of cleanedPolylines.skippedObs) {
            const [sx, sy] = toScreen(ox, oy);
            ctx.fillRect(sx - cellPx / 2, sy - cellPx / 2, cellPx, cellPx);
            ctx.strokeRect(sx - cellPx / 2, sy - cellPx / 2, cellPx, cellPx);
          }
          ctx.restore();
        }
      }

      // 4. Always-Visible Planned Boustrophedon Snake Trajectory + Solid Traveled Trail + Active A* Path
      if (layers.showPath) {
        // 4a. Inter-zone & dock transit connectors
        if (plannedSnake.transitSegments.length > 0) {
          ctx.save();
          ctx.strokeStyle = 'rgba(148, 163, 184, 0.24)';
          ctx.lineWidth = 1.1;
          ctx.setLineDash([3, 5]);
          ctx.beginPath();
          for (const seg of plannedSnake.transitSegments) {
            seg.forEach(([px, py], i) => {
              const [sx, sy] = toScreen(px, py);
              if (i === 0) ctx.moveTo(sx, sy);
              else ctx.lineTo(sx, sy);
            });
          }
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.restore();
        }

        // 4b. Planned boustrophedon snake path across active zones (always visible!)
        if (plannedSnake.zoneSegments.length > 0) {
          ctx.save();
          ctx.lineWidth = compact ? 0.95 : 1.15;
          ctx.setLineDash([4, 4]);
          for (const seg of plannedSnake.zoneSegments) {
            ctx.strokeStyle = 'rgba(56, 189, 248, 0.28)';
            ctx.beginPath();
            seg.points.forEach(([px, py], i) => {
              const [sx, sy] = toScreen(px, py);
              if (i === 0) ctx.moveTo(sx, sy);
              else ctx.lineTo(sx, sy);
            });
            ctx.stroke();
          }
          ctx.setLineDash([]);
          ctx.restore();
        }

        // 4c. Solid glowing traveled trail behind the robot
        const trail = robotTrailRef.current;
        if (trail.length >= 2) {
          ctx.save();
          ctx.strokeStyle = 'rgba(52, 211, 153, 0.85)';
          ctx.lineWidth = compact ? 1.8 : 2.5;
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          ctx.shadowColor = 'rgba(16, 185, 129, 0.55)';
          ctx.shadowBlur = 7;
          ctx.beginPath();
          trail.forEach(([px, py], i) => {
            const [sx, sy] = toScreen(px, py);
            if (i === 0) ctx.moveTo(sx, sy);
            else ctx.lineTo(sx, sy);
          });
          ctx.stroke();
          ctx.restore();
        }

        // 4d. Live A* dynamic navigation path
        if (telemetry.robot.active_path.length >= 2) {
          ctx.save();
          ctx.strokeStyle = telemetry.robot.obstacle_detected ? '#F59E0B' : '#22D3EE';
          ctx.lineWidth = compact ? 1.8 : 2.6;
          ctx.lineCap = 'round';
          ctx.lineJoin = 'round';
          ctx.shadowColor = telemetry.robot.obstacle_detected
            ? 'rgba(245, 158, 11, 0.55)'
            : 'rgba(34, 211, 238, 0.6)';
          ctx.shadowBlur = 8;
          ctx.setLineDash([7, 4]);
          ctx.lineDashOffset = -(now / 35) % 22;
          ctx.beginPath();
          telemetry.robot.active_path.forEach(([px, py], i) => {
            const [sx, sy] = toScreen(px, py);
            if (i === 0) ctx.moveTo(sx, sy);
            else ctx.lineTo(sx, sy);
          });
          ctx.stroke();
          ctx.setLineDash([]);
          ctx.restore();
        }
      }

      // 5. Static Architectural Obstacles (planters, columns, coffee kiosk, slatted benches, street lamps, bins)
      if (layers.showObstacles) {
        const hoveredObsId =
          hoverEntityRef.current?.type === 'obstacle' ? hoverEntityRef.current.obstacle.id : null;
        drawStaticObstacles(
          ctx,
          mapData,
          toScreen,
          scale,
          lighting,
          compact,
          hoveredObsId,
          placer
        );
      }

      // 6. Zone Borders & Collision-Free Architectural Corner Headers
      if (layers.showZones) {
        drawZoneHeaders(
          ctx,
          mapData.zones,
          zoneCoverageMap,
          telemetry.coverage.current_zone_id,
          selectedZoneId,
          toScreen,
          compact,
          placer
        );
      }

      // 7. Glowing Service Dock Station (DOCK_WINTER amber / DOCK_CAMPUS emerald)
      drawDockStation(ctx, mapData, telemetry, toScreen, scale, compact, pulse, placer);

      // 8. 90-ray Subtle LiDAR Fan + Crisp Hit Return Dots
      if (layers.showLidar && telemetry.robot.lidar_points.length > 0) {
        const [rx, ry] = toScreen(telemetry.robot.pose.x, telemetry.robot.pose.y);
        ctx.save();
        ctx.strokeStyle = 'rgba(34, 211, 238, 0.08)';
        ctx.lineWidth = 0.8;
        ctx.beginPath();
        for (let i = 0; i < telemetry.robot.lidar_points.length; i += 2) {
          const [lx, ly] = telemetry.robot.lidar_points[i];
          const [sx, sy] = toScreen(lx, ly);
          ctx.moveTo(rx, ry);
          ctx.lineTo(sx, sy);
        }
        ctx.stroke();

        ctx.fillStyle = 'rgba(34, 211, 238, 0.88)';
        for (const [lx, ly] of telemetry.robot.lidar_points) {
          const [sx, sy] = toScreen(lx, ly);
          ctx.fillRect(sx - 1.4, sy - 1.4, 2.8, 2.8);
        }
        ctx.restore();
      }

      // 9. Crisp Vector Targets (with linked incident camera pip) + Standalone Incident Pins
      const hoveredTargetId =
        hoverEntityRef.current?.type === 'target' ? hoverEntityRef.current.target.id : null;
      const hoveredIncId =
        hoverEntityRef.current?.type === 'incident' ? hoverEntityRef.current.incident.id : null;

      for (const target of mapData.targets) {
        if (target.cleared) continue;
        const linked = layers.showIncidents ? targetIncidentMap.get(target.id) ?? null : null;
        const isSel =
          selectedTargetId === target.id ||
          (linked !== null && selectedIncidentId === linked.id);
        const isHov = hoveredTargetId === target.id;
        drawTargetMarker(
          ctx,
          target,
          linked,
          mapData.site.site_id,
          toScreen,
          scale,
          compact,
          isSel,
          isHov,
          pulse,
          placer
        );
      }

      if (layers.showIncidents) {
        for (const inc of standaloneIncidents) {
          const isSel = selectedIncidentId === inc.id;
          const isHov = hoveredIncId === inc.id;
          drawStandaloneIncidentPin(ctx, inc, toScreen, compact, isSel, isHov, pulse, placer);
        }
      }

      // 9.5 Stage 5 Deep Snow Hazards (drift amber/violet mounds + wall bold red hazard markers)
      if (telemetry.robot.deep_snow_hazards.length > 0) {
        drawDeepSnowHazards(
          ctx,
          telemetry.robot.deep_snow_hazards,
          toScreen,
          scale,
          compact,
          pulse,
          placer
        );
      }

      // 10. Stage 5 Active Crowd Pedestrians (dashed 1.4 m safety stop ring + 2.5–4.0 m social slowdown hint)
      const activePedestrians = telemetry.robot.pedestrians.filter((p) => p.active !== false);
      if (activePedestrians.length > 0) {
        drawCrowdPedestrians(
          ctx,
          activePedestrians,
          telemetry.robot.pose,
          toScreen,
          scale,
          compact,
          now,
          pulse,
          placer
        );
      }

      // 10b. Legacy Dynamic Single Pedestrian / Obstacle Safety Ring in Front of Robot (when no crowd ped is right there)
      if (telemetry.robot.obstacle_detected) {
        const rad = (telemetry.robot.pose.yaw_deg * Math.PI) / 180;
        const dist = telemetry.robot.obstacle_distance_m ?? 1.1;
        const ox = telemetry.robot.pose.x + Math.cos(rad) * dist;
        const oy = telemetry.robot.pose.y + Math.sin(rad) * dist;
        const coveredByCrowdPed = activePedestrians.some(
          (p) => Math.hypot(p.x - ox, p.y - oy) < 1.2
        );
        if (!coveredByCrowdPed) {
          const [osx, osy] = toScreen(ox, oy);
          const safetyR = Math.max(16, 1.4 * scale);

          ctx.save();
          ctx.beginPath();
          ctx.arc(osx, osy, safetyR, 0, Math.PI * 2);
          ctx.fillStyle = `rgba(239, 68, 68, ${0.14 + pulse * 0.14})`;
          ctx.fill();
          ctx.strokeStyle = '#F87171';
          ctx.lineWidth = 2;
          ctx.setLineDash([5, 4]);
          ctx.stroke();
          ctx.setLineDash([]);

          // Expanding radar pulse ring
          const expandR = safetyR * (0.65 + ((now % 1400) / 1400) * 0.55);
          const expandAlpha = 1 - (now % 1400) / 1400;
          ctx.beginPath();
          ctx.arc(osx, osy, expandR, 0, Math.PI * 2);
          ctx.strokeStyle = `rgba(239, 68, 68, ${expandAlpha * 0.7})`;
          ctx.lineWidth = 1.4;
          ctx.stroke();

          ctx.beginPath();
          ctx.arc(osx, osy, 8, 0, Math.PI * 2);
          ctx.fillStyle = '#EF4444';
          ctx.fill();
          ctx.strokeStyle = '#FEE2E2';
          ctx.lineWidth = 1.5;
          ctx.stroke();

          ctx.fillStyle = '#FFFFFF';
          ctx.font = '800 10px Inter, sans-serif';
          ctx.textAlign = 'center';
          ctx.textBaseline = 'middle';
          ctx.fillText('!', osx, osy + 0.5);
          ctx.restore();
        }
      }

      // 11. Live CleanBot S1 (3-Module Silhouette + FOV Cone + Conditional Animated Snow Ejection Stream)
      drawCleanBotRobot(ctx, telemetry, toScreen, scale, lighting, compact, now, pulse, placer);

      ctx.restore();
      rafId = window.requestAnimationFrame(draw);
    };

    rafId = window.requestAnimationFrame(draw);
    return () => window.cancelAnimationFrame(rafId);
  }, [
    cleanedPolylines,
    compact,
    getTransform,
    layers,
    lighting,
    mapData,
    plannedSnake,
    selectedIncidentId,
    selectedTargetId,
    selectedZoneId,
    standaloneIncidents,
    targetIncidentMap,
    telemetry,
    zoneCoverageMap,
  ]);

  // Priority Hit-Testing: Standalone Incidents -> Active Targets -> Obstacles -> Zones
  const hitTestAt = useCallback(
    (clientX: number, clientY: number): HoverEntity => {
      const canvas = canvasRef.current;
      if (!canvas) return null;
      const rect = canvas.getBoundingClientRect();
      const sx = clientX - rect.left;
      const sy = clientY - rect.top;
      const { scale, toScreen, toWorld } = getTransform(rect.width, rect.height);

      // 0a. Active Crowd Pedestrians
      for (const ped of telemetry.robot.pedestrians) {
        if (ped.active === false) continue;
        const [px, py] = toScreen(ped.x, ped.y);
        if (Math.hypot(px - sx, py - sy) <= Math.max(14, 0.7 * scale)) {
          return { type: 'pedestrian', pedestrian: ped, sx, sy };
        }
      }

      // 0b. Deep Snow Hazards
      for (const hz of telemetry.robot.deep_snow_hazards) {
        const [hx, hy] = toScreen(hz.x, hz.y);
        const hitR = Math.max(18, Math.min(40, hz.radius_m * scale + 4));
        if (Math.hypot(hx - sx, hy - sy) <= hitR) {
          return { type: 'deep_snow', hazard: hz, sx, sy };
        }
      }

      // 1. Standalone incidents
      if (layers.showIncidents) {
        let bestInc: IncidentRecord | null = null;
        let bestD = 18;
        for (const inc of standaloneIncidents) {
          const [px, py] = toScreen(inc.x, inc.y);
          const d = Math.hypot(px - sx, py - sy);
          if (d < bestD) {
            bestD = d;
            bestInc = inc;
          }
        }
        if (bestInc) {
          return { type: 'incident', incident: bestInc, sx, sy };
        }
      }

      // 2. Active targets (with optional linked incident!)
      {
        let bestTarget: MapTarget | null = null;
        let bestD = Infinity;
        for (const t of mapData.targets) {
          if (t.cleared) continue;
          const [px, py] = toScreen(t.x, t.y);
          const hitR = Math.max(18, Math.min(34, t.radius_m * scale + 5));
          const d = Math.hypot(px - sx, py - sy);
          if (d <= hitR && d < bestD) {
            bestD = d;
            bestTarget = t;
          }
        }
        if (bestTarget) {
          const linked = layers.showIncidents
            ? targetIncidentMap.get(bestTarget.id) ?? null
            : null;
          return { type: 'target', target: bestTarget, linkedIncident: linked, sx, sy };
        }
      }

      // 3. Static obstacles (for crisp hover tooltip)
      if (layers.showObstacles) {
        for (const ob of mapData.static_obstacles) {
          const [x0, yTop] = toScreen(ob.x - ob.w / 2, ob.y + ob.h / 2);
          const [x1, yBot] = toScreen(ob.x + ob.w / 2, ob.y - ob.h / 2);
          const pad = 6;
          if (sx >= x0 - pad && sx <= x1 + pad && sy >= yTop - pad && sy <= yBot + pad) {
            return { type: 'obstacle', obstacle: ob, sx, sy };
          }
        }
      }

      // 4. Zones
      if (layers.showZones) {
        const [wx, wy] = toWorld(sx, sy);
        for (const z of mapData.zones) {
          const [zx0, zy0, zx1, zy1] = z.rect_m;
          if (wx >= zx0 && wx <= zx1 && wy >= zy0 && wy <= zy1) {
            return { type: 'zone', zone: z, sx, sy };
          }
        }
      }

      return null;
    },
    [
      getTransform,
      layers.showIncidents,
      layers.showObstacles,
      layers.showZones,
      mapData.static_obstacles,
      mapData.targets,
      mapData.zones,
      standaloneIncidents,
      targetIncidentMap,
      telemetry.robot.deep_snow_hazards,
      telemetry.robot.pedestrians,
    ]
  );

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
      setHoverEntity(hitTestAt(e.clientX, e.clientY));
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
    if (wasMoved) return;

    const hit = hitTestAt(e.clientX, e.clientY);
    if (!hit) return;

    if (hit.type === 'incident') {
      onSelectIncident?.(hit.incident);
    } else if (hit.type === 'target') {
      if (onSelectTarget) {
        onSelectTarget(hit.target, hit.linkedIncident);
      } else if (hit.linkedIncident && onSelectIncident) {
        onSelectIncident(hit.linkedIncident);
      }
    } else if (hit.type === 'zone') {
      onSelectZone?.(hit.zone);
    }
  };

  const handleWheel = (e: React.WheelEvent<HTMLCanvasElement>) => {
    if (!interactive) return;
    e.preventDefault();
    const factor = e.deltaY < 0 ? 1.14 : 0.88;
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
    const baseScale = Math.min(
      (rect.width - 48) / (x_max - x_min),
      (rect.height - 58) / (y_max - y_min)
    );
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

  const isClickableHover =
    hoverEntity !== null &&
    (hoverEntity.type === 'incident' ||
      hoverEntity.type === 'target' ||
      (hoverEntity.type === 'zone' && Boolean(onSelectZone)));

  // Hover floating tooltip text for obstacles & targets (keeps blueprint clean!)
  const hoverTooltip = useMemo(() => {
    if (!hoverEntity || compact) return null;
    if (hoverEntity.type === 'pedestrian') {
      const p = hoverEntity.pedestrian;
      const distStr = p.distance_m !== null ? `${p.distance_m.toFixed(1)} м` : '—';
      return {
        title: `Пешеход ${p.id}`,
        sub: `Дистанция: ${distStr} • Стоп-кольцо 1.4 м`,
        sx: hoverEntity.sx,
        sy: hoverEntity.sy,
      };
    }
    if (hoverEntity.type === 'deep_snow') {
      const h = hoverEntity.hazard;
      const isWall = h.kind === 'wall' || h.depth_m >= 0.8;
      return {
        title: isWall ? 'Снежный завал > 0.8 м (стена)' : 'Глубокий сугроб (надкусывание)',
        sub: `Глубина ${h.depth_m.toFixed(2)} м • r=${h.radius_m.toFixed(2)} м • (${h.x.toFixed(1)}, ${h.y.toFixed(1)})`,
        sx: hoverEntity.sx,
        sy: hoverEntity.sy,
      };
    }
    if (hoverEntity.type === 'obstacle') {
      return {
        title: hoverEntity.obstacle.label,
        sub: `${OBSTACLE_KIND_RU[hoverEntity.obstacle.kind] ?? hoverEntity.obstacle.kind} • (${hoverEntity.obstacle.x.toFixed(1)}, ${hoverEntity.obstacle.y.toFixed(1)}) м`,
        sx: hoverEntity.sx,
        sy: hoverEntity.sy,
      };
    }
    if (hoverEntity.type === 'target') {
      const meta = INCIDENT_KIND_META[hoverEntity.target.kind];
      const isSnowIce =
        hoverEntity.target.kind === 'dry_snow' ||
        hoverEntity.target.kind === 'wet_snow' ||
        hoverEntity.target.kind === 'ice_patch';
      const depth =
        isSnowIce && hoverEntity.target.depth_cm && hoverEntity.target.depth_cm > 0
          ? ` • ${Math.round(hoverEntity.target.depth_cm)} см`
          : '';
      return {
        title: hoverEntity.target.label,
        sub: `${meta?.short ?? hoverEntity.target.kind}${depth} • Клик для инспекции`,
        sx: hoverEntity.sx,
        sy: hoverEntity.sy,
      };
    }
    if (hoverEntity.type === 'incident') {
      const meta = INCIDENT_KIND_META[hoverEntity.incident.kind];
      return {
        title: `Инцидент #${hoverEntity.incident.id} · ${meta?.short ?? hoverEntity.incident.kind}`,
        sub: `CV ${Math.round(hoverEntity.incident.confidence * 100)}% • Клик: фото До / После`,
        sx: hoverEntity.sx,
        sy: hoverEntity.sy,
      };
    }
    return null;
  }, [compact, hoverEntity]);

  return (
    <div
      ref={containerRef}
      className={`relative w-full h-full overflow-hidden rounded-xl border border-slate-800/90 bg-[#060C15] select-none ${className}`}
    >
      <canvas
        ref={canvasRef}
        onPointerDown={handlePointerDown}
        onPointerMove={handlePointerMove}
        onPointerUp={handlePointerUp}
        onPointerLeave={() => {
          dragRef.current.dragging = false;
          setHoverCoords(null);
          setHoverEntity(null);
        }}
        onWheel={handleWheel}
        className={`w-full h-full block ${
          isClickableHover
            ? 'cursor-pointer'
            : interactive
              ? 'cursor-grab active:cursor-grabbing'
              : 'cursor-default'
        }`}
      />

      {/* Crisp Floating Hover Tooltip for Obstacles / Targets / Incidents */}
      {hoverTooltip && (
        <div
          className="pointer-events-none absolute z-20 px-2.5 py-1.5 rounded-lg bg-[#08111B]/95 border border-cyan-500/40 shadow-lg backdrop-blur-sm max-w-[240px]"
          style={{
            left: Math.min(
              Math.max(10, hoverTooltip.sx + 14),
              (containerRef.current?.clientWidth ?? 600) - 250
            ),
            top: Math.max(10, hoverTooltip.sy - 46),
          }}
        >
          <div className="text-[11px] font-semibold text-slate-100 leading-tight truncate">
            {hoverTooltip.title}
          </div>
          <div className="text-[10px] font-mono-num text-cyan-300/90 mt-0.5 truncate">
            {hoverTooltip.sub}
          </div>
        </div>
      )}

      {/* Bottom-left live coordinates HUD */}
      {!compact && hoverCoords && (
        <div className="pointer-events-none absolute bottom-2.5 left-3 px-2.5 py-1 rounded-md bg-[#060C15]/90 border border-slate-800/90 text-[11px] font-mono-num text-slate-300">
          X: {hoverCoords.x.toFixed(2)} м • Y: {hoverCoords.y.toFixed(2)} м
          {hoverEntity?.type === 'zone'
            ? ` • Зона ${hoverEntity.zone.code} (${hoverEntity.zone.name})`
            : ''}
        </div>
      )}

      {/* Bottom-right Go2-style Zoom / Center / Reset Controls */}
      {interactive && !compact && (
        <div className="absolute bottom-2.5 right-3 flex items-center gap-1 rounded-lg bg-[#060C15]/92 border border-slate-800 p-1 shadow-lg">
          <button
            type="button"
            onClick={() => setView((v) => ({ ...v, zoom: Math.min(3.5, v.zoom * 1.2) }))}
            className="p-1.5 rounded hover:bg-slate-800 text-slate-300 hover:text-white transition-colors"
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
            className="p-1.5 rounded hover:bg-slate-800 text-slate-300 hover:text-white transition-colors"
            title="Отдалить"
          >
            <Minus className="w-3.5 h-3.5" />
          </button>
          <div className="w-px h-4 bg-slate-800 mx-0.5" />
          <button
            type="button"
            onClick={centerOnRobot}
            className="p-1.5 rounded hover:bg-slate-800 text-cyan-300 hover:text-cyan-200 transition-colors"
            title="Центрировать на роботе"
          >
            <Crosshair className="w-3.5 h-3.5" />
          </button>
          <button
            type="button"
            onClick={() => setView({ zoom: 1, panX: 0, panY: 0 })}
            className="inline-flex items-center gap-1 px-2 py-1 rounded hover:bg-slate-800 text-[11px] text-slate-300 hover:text-white transition-colors"
            title="Сбросить вид"
          >
            <RotateCcw className="w-3 h-3" />
            <span>Сброс</span>
          </button>
        </div>
      )}

      {compact && (onSelectIncident || onSelectTarget || onSelectZone) && (
        <div className="pointer-events-none absolute top-2 right-2 inline-flex items-center gap-1 px-2 py-0.5 rounded bg-[#060C15]/85 border border-slate-800 text-[10px] text-slate-300">
          <Maximize className="w-3 h-3 text-cyan-400" />
          <span>Клик по объекту</span>
        </div>
      )}
    </div>
  );
};
