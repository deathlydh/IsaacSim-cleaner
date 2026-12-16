import { INCIDENT_KIND_META } from '../../constants/cleaner';
import type {
  DeepSnowHazard,
  IncidentKind,
  IncidentRecord,
  LightingPreset,
  MapData,
  MapTarget,
  PedestrianTelemetry,
  RobotPose,
  StaticObstacle,
  TelemetryFrame,
  ZoneConfig,
} from '../../types/api';

export type ScreenFn = (wx: number, wy: number) => [number, number];

export interface Rect2D {
  x: number;
  y: number;
  w: number;
  h: number;
}

/**
 * Deterministic 2D AABB collision-free label placement engine.
 * Keeps every placed label inside canvas bounds and prevents overlaps with
 * previously placed labels and registered icon keep-out boxes.
 */
export class LabelPlacer {
  private readonly placed: Rect2D[] = [];
  private readonly keepouts: Rect2D[] = [];

  constructor(
    private readonly minX: number,
    private readonly minY: number,
    private readonly maxX: number,
    private readonly maxY: number
  ) {}

  addKeepout(x: number, y: number, w: number, h: number): void {
    this.keepouts.push({ x, y, w, h });
  }

  private overlaps(a: Rect2D, b: Rect2D, pad: number): boolean {
    return !(
      a.x + a.w + pad <= b.x ||
      b.x + b.w + pad <= a.x ||
      a.y + a.h + pad <= b.y ||
      b.y + b.h + pad <= a.y
    );
  }

  private fits(rect: Rect2D, pad: number, checkKeepouts: boolean): boolean {
    if (
      rect.x < this.minX ||
      rect.y < this.minY ||
      rect.x + rect.w > this.maxX ||
      rect.y + rect.h > this.maxY
    ) {
      return false;
    }
    for (const r of this.placed) {
      if (this.overlaps(rect, r, pad)) return false;
    }
    if (checkKeepouts) {
      for (const k of this.keepouts) {
        if (this.overlaps(rect, k, 1)) return false;
      }
    }
    return true;
  }

  /** Try an ordered list of candidate boxes; reserve & return the first collision-free one. */
  placeFirst(candidates: Rect2D[], pad = 3, checkKeepouts = true): Rect2D | null {
    for (const raw of candidates) {
      const clamped: Rect2D = {
        x: Math.max(this.minX, Math.min(this.maxX - raw.w, raw.x)),
        y: Math.max(this.minY, Math.min(this.maxY - raw.h, raw.y)),
        w: raw.w,
        h: raw.h,
      };
      if (this.fits(clamped, pad, checkKeepouts)) {
        this.placed.push(clamped);
        return clamped;
      }
    }
    return null;
  }

  /** Place a pill around an anchor point (ax, ay) with radius clearance rPx. */
  placeAround(
    ax: number,
    ay: number,
    rPx: number,
    w: number,
    h: number,
    prefer: 'top' | 'bottom' | 'right' | 'left' = 'top',
    allowIgnoreKeepouts = false
  ): Rect2D | null {
    const gap = 5;
    const slots: Record<'top' | 'bottom' | 'right' | 'left', Rect2D> = {
      top: { x: ax - w / 2, y: ay - rPx - h - gap, w, h },
      bottom: { x: ax - w / 2, y: ay + rPx + gap, w, h },
      right: { x: ax + rPx + gap, y: ay - h / 2, w, h },
      left: { x: ax - rPx - w - gap, y: ay - h / 2, w, h },
    };
    const diag: Rect2D[] = [
      { x: ax + rPx * 0.72 + 3, y: ay - rPx * 0.72 - h - 2, w, h },
      { x: ax - rPx * 0.72 - w - 3, y: ay - rPx * 0.72 - h - 2, w, h },
      { x: ax + rPx * 0.72 + 3, y: ay + rPx * 0.72 + 2, w, h },
      { x: ax - rPx * 0.72 - w - 3, y: ay + rPx * 0.72 + 2, w, h },
    ];
    const order: Array<'top' | 'bottom' | 'right' | 'left'> =
      prefer === 'bottom'
        ? ['bottom', 'top', 'right', 'left']
        : prefer === 'right'
          ? ['right', 'top', 'bottom', 'left']
          : prefer === 'left'
            ? ['left', 'top', 'bottom', 'right']
            : ['top', 'bottom', 'right', 'left'];

    const primary = [...order.map((k) => slots[k]), ...diag];
    const found = this.placeFirst(primary, 3, true);
    if (found) return found;

    // Second ring slightly farther out
    const farGap = gap + 10;
    const farCandidates: Rect2D[] = [
      { x: ax - w / 2, y: ay - rPx - h - farGap, w, h },
      { x: ax - w / 2, y: ay + rPx + farGap, w, h },
      { x: ax + rPx + farGap, y: ay - h / 2, w, h },
      { x: ax - rPx - w - farGap, y: ay - h / 2, w, h },
    ];
    const farFound = this.placeFirst(farCandidates, 2, true);
    if (farFound) return farFound;

    if (allowIgnoreKeepouts) {
      return this.placeFirst(primary, 2, false);
    }
    return null;
  }

  /** Force-register a box (e.g. an already-drawn zone header) so nothing overlaps it later. */
  reserve(rect: Rect2D): void {
    this.placed.push(rect);
  }
}

export interface PlannedSnakeData {
  zoneSegments: Array<{ zoneId: string; color: string; points: [number, number][] }>;
  transitSegments: Array<[number, number][]>;
}

function pointHitsObstacle(
  x: number,
  y: number,
  obstacles: StaticObstacle[],
  clearance: number
): boolean {
  for (const ob of obstacles) {
    const dx = Math.max(0, Math.abs(x - ob.x) - ob.w * 0.5);
    const dy = Math.max(0, Math.abs(y - ob.y) - ob.h * 0.5);
    if (Math.hypot(dx, dy) < clearance) return true;
  }
  return false;
}

/**
 * Extracts exact boustrophedon snake polylines from backend `coverage_cells`
 * (or synthesizes matching clean snake rows when running offline/fallback).
 */
export function buildPlannedSnakePaths(mapData: MapData): PlannedSnakeData {
  const isWinter = mapData.site.site_id === 'street_plaza';
  const cellM = isWinter ? 0.75 : 0.6;
  const clearance = isWinter ? 0.52 : 0.44;
  const enabledZones = [...mapData.zones]
    .filter((z) => z.enabled)
    .sort((a, b) => a.priority - b.priority || a.order_index - b.order_index);

  const zoneColorMap = new Map(mapData.zones.map((z) => [z.id, z.color]));
  const zoneSegments: PlannedSnakeData['zoneSegments'] = [];
  const zoneEndpoints: Array<{ start: [number, number]; end: [number, number] }> = [];

  if (mapData.coverage_cells.length > 0) {
    const byZone = new Map<string, typeof mapData.coverage_cells>();
    for (const cell of mapData.coverage_cells) {
      const list = byZone.get(cell.zone_id);
      if (list) list.push(cell);
      else byZone.set(cell.zone_id, [cell]);
    }

    for (const zone of enabledZones) {
      const cells = byZone.get(zone.id);
      if (!cells || cells.length === 0) continue;
      cells.sort((a, b) => a.cell_index - b.cell_index);

      // Build simplified interior boustrophedon lines + perimeter outline cleanly
      // Split whenever consecutive cells jump further than ~2.1x cellM
      const maxStep = cellM * 2.15;
      let current: [number, number][] = [];
      let zoneFirst: [number, number] | null = null;
      let zoneLast: [number, number] | null = null;

      for (const c of cells) {
        const pt: [number, number] = [c.x, c.y];
        if (!zoneFirst) zoneFirst = pt;
        zoneLast = pt;
        if (current.length === 0) {
          current.push(pt);
        } else {
          const prev = current[current.length - 1];
          const d = Math.hypot(pt[0] - prev[0], pt[1] - prev[1]);
          if (d <= maxStep) {
            current.push(pt);
          } else {
            if (current.length >= 2) {
              zoneSegments.push({
                zoneId: zone.id,
                color: zoneColorMap.get(zone.id) ?? '#38bdf8',
                points: current,
              });
            }
            current = [pt];
          }
        }
      }
      if (current.length >= 2) {
        zoneSegments.push({
          zoneId: zone.id,
          color: zoneColorMap.get(zone.id) ?? '#38bdf8',
          points: current,
        });
      }
      if (zoneFirst && zoneLast) {
        zoneEndpoints.push({ start: zoneFirst, end: zoneLast });
      }
    }
  } else {
    // Offline fallback: synthesize crisp boustrophedon snake rows inside each enabled zone
    const stripeSpacing = isWinter ? 1.5 : 1.25;
    for (const zone of enabledZones) {
      const [x0, y0, x1, y1] = zone.rect_m;
      const margin = Math.max(0.55, cellM * 0.75);
      const pts: [number, number][] = [];
      let rowIdx = 0;
      for (let y = y0 + margin; y <= y1 - margin + 0.01; y += stripeSpacing) {
        const rowPts: [number, number][] = [];
        const stepX = 0.85;
        for (let x = x0 + margin; x <= x1 - margin + 0.01; x += stepX) {
          if (!pointHitsObstacle(x, y, mapData.static_obstacles, clearance)) {
            rowPts.push([x, y]);
          }
        }
        if (rowPts.length >= 2) {
          if (rowIdx % 2 === 1) rowPts.reverse();
          pts.push(...rowPts);
          rowIdx += 1;
        }
      }
      if (pts.length >= 2) {
        zoneSegments.push({
          zoneId: zone.id,
          color: zone.color,
          points: pts,
        });
        zoneEndpoints.push({ start: pts[0], end: pts[pts.length - 1] });
      }
    }
  }

  // Inter-zone & dock transit connectors
  const transitSegments: Array<[number, number][]> = [];
  const dockPt: [number, number] = [mapData.dock_station.x, mapData.dock_station.y];
  const approachPt: [number, number] = [
    mapData.dock_station.approach_x ?? mapData.dock_station.x + 2,
    mapData.dock_station.approach_y ?? mapData.dock_station.y,
  ];
  if (zoneEndpoints.length > 0) {
    transitSegments.push([dockPt, approachPt, zoneEndpoints[0].start]);
    for (let i = 0; i < zoneEndpoints.length - 1; i++) {
      transitSegments.push([zoneEndpoints[i].end, zoneEndpoints[i + 1].start]);
    }
  }

  return { zoneSegments, transitSegments };
}

/** Simple deterministic hash [0, 1) from string seed so faceted contours never jitter */
function seededRand(seed: string, idx: number): number {
  let h = 2166136261 ^ idx;
  for (let i = 0; i < seed.length; i++) {
    h ^= seed.charCodeAt(i);
    h = Math.imul(h, 16777619);
  }
  return ((h >>> 0) % 1000) / 1000;
}

/** Draws clipped 45-degree diagonal architectural hatching inside the current clip path. */
function drawDiagonalHatch(
  ctx: CanvasRenderingContext2D,
  x: number,
  y: number,
  w: number,
  h: number,
  step: number,
  strokeStyle: string,
  lineWidth = 1
): void {
  ctx.save();
  ctx.strokeStyle = strokeStyle;
  ctx.lineWidth = lineWidth;
  ctx.beginPath();
  const span = w + h;
  for (let d = -h; d < span; d += step) {
    ctx.moveTo(x + d, y);
    ctx.lineTo(x + d - h, y + h);
  }
  ctx.stroke();
  ctx.restore();
}

/** Draw crisp vector 6-arm snowflake glyph (no blurry emoji). */
function drawVectorSnowflake(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  r: number,
  color: string,
  lineWidth = 1.4
): void {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.strokeStyle = color;
  ctx.lineWidth = lineWidth;
  ctx.lineCap = 'round';
  ctx.beginPath();
  for (let i = 0; i < 6; i++) {
    const a = (i * Math.PI) / 3;
    const ex = Math.cos(a) * r;
    const ey = Math.sin(a) * r;
    ctx.moveTo(0, 0);
    ctx.lineTo(ex, ey);
    // Tiny crystal chevrons on each arm
    const bLen = r * 0.34;
    const bx = Math.cos(a) * r * 0.62;
    const by = Math.sin(a) * r * 0.62;
    ctx.moveTo(bx, by);
    ctx.lineTo(bx + Math.cos(a + 0.72) * bLen, by + Math.sin(a + 0.72) * bLen);
    ctx.moveTo(bx, by);
    ctx.lineTo(bx + Math.cos(a - 0.72) * bLen, by + Math.sin(a - 0.72) * bLen);
  }
  ctx.stroke();
  ctx.restore();
}

/** Draw crisp vector water droplet glyph. */
function drawVectorDroplet(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  r: number,
  fill: string,
  stroke: string
): void {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.beginPath();
  ctx.moveTo(0, -r * 1.15);
  ctx.bezierCurveTo(r * 0.9, -r * 0.1, r * 0.9, r * 0.85, 0, r * 0.95);
  ctx.bezierCurveTo(-r * 0.9, r * 0.85, -r * 0.9, -r * 0.1, 0, -r * 1.15);
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.strokeStyle = stroke;
  ctx.lineWidth = 1.1;
  ctx.stroke();
  ctx.restore();
}

/** Draw crisp vector lightning bolt glyph. */
function drawVectorBolt(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  size: number,
  fill: string
): void {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.beginPath();
  ctx.moveTo(size * 0.12, -size * 0.65);
  ctx.lineTo(-size * 0.44, size * 0.06);
  ctx.lineTo(-size * 0.04, size * 0.06);
  ctx.lineTo(-size * 0.18, size * 0.68);
  ctx.lineTo(size * 0.45, -size * 0.08);
  ctx.lineTo(size * 0.04, -size * 0.08);
  ctx.closePath();
  ctx.fillStyle = fill;
  ctx.fill();
  ctx.restore();
}

/** Draw crisp vector coffee cup silhouette for Кофе-поинт. */
function drawVectorCoffeeCup(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  size: number
): void {
  ctx.save();
  ctx.translate(cx, cy);
  ctx.strokeStyle = '#FCD34D';
  ctx.fillStyle = 'rgba(245, 158, 11, 0.28)';
  ctx.lineWidth = 1.3;
  // Cup body
  ctx.beginPath();
  ctx.roundRect(-size * 0.48, -size * 0.22, size * 0.78, size * 0.68, [1, 1, 3, 3]);
  ctx.fill();
  ctx.stroke();
  // Cup handle
  ctx.beginPath();
  ctx.arc(size * 0.34, size * 0.1, size * 0.22, -Math.PI * 0.45, Math.PI * 0.45);
  ctx.stroke();
  // Saucer
  ctx.beginPath();
  ctx.moveTo(-size * 0.58, size * 0.55);
  ctx.lineTo(size * 0.45, size * 0.55);
  ctx.stroke();
  // Steam wisps
  ctx.strokeStyle = 'rgba(253, 224, 71, 0.75)';
  ctx.lineWidth = 1;
  for (const sx of [-size * 0.22, size * 0.04]) {
    ctx.beginPath();
    ctx.moveTo(sx, -size * 0.34);
    ctx.quadraticCurveTo(sx - 2, -size * 0.54, sx + 1, -size * 0.72);
    ctx.stroke();
  }
  ctx.restore();
}

/** Draw crisp vector orange traffic cone silhouette. */
function drawVectorTrafficCone(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  r: number
): void {
  ctx.save();
  ctx.translate(cx, cy);
  // Base plate
  ctx.fillStyle = '#EA580C';
  ctx.strokeStyle = '#FDBA74';
  ctx.lineWidth = 1.1;
  ctx.beginPath();
  ctx.roundRect(-r * 0.78, r * 0.38, r * 1.56, r * 0.34, 1.5);
  ctx.fill();
  ctx.stroke();

  // Cone silhouette
  ctx.beginPath();
  ctx.moveTo(-r * 0.18, -r * 0.85);
  ctx.lineTo(r * 0.18, -r * 0.85);
  ctx.lineTo(r * 0.62, r * 0.42);
  ctx.lineTo(-r * 0.62, r * 0.42);
  ctx.closePath();
  ctx.fillStyle = '#F97316';
  ctx.fill();
  ctx.strokeStyle = '#FFF7ED';
  ctx.lineWidth = 1.1;
  ctx.stroke();

  // White reflective band
  ctx.beginPath();
  ctx.moveTo(-r * 0.36, -r * 0.24);
  ctx.lineTo(r * 0.36, -r * 0.24);
  ctx.lineTo(r * 0.46, r * 0.06);
  ctx.lineTo(-r * 0.46, r * 0.06);
  ctx.closePath();
  ctx.fillStyle = '#F8FAFC';
  ctx.fill();
  ctx.restore();
}

/** Draw crisp vector backpack silhouette (indoor campus obstacle). */
function drawVectorBackpack(
  ctx: CanvasRenderingContext2D,
  cx: number,
  cy: number,
  r: number
): void {
  ctx.save();
  ctx.translate(cx, cy);
  // Top handle
  ctx.strokeStyle = '#FDBA74';
  ctx.lineWidth = 1.5;
  ctx.beginPath();
  ctx.arc(0, -r * 0.56, r * 0.26, Math.PI, 0);
  ctx.stroke();

  // Main pack body
  ctx.fillStyle = '#EA580C';
  ctx.strokeStyle = '#FFEDD5';
  ctx.lineWidth = 1.2;
  ctx.beginPath();
  ctx.roundRect(-r * 0.62, -r * 0.54, r * 1.24, r * 1.18, [5, 5, 3, 3]);
  ctx.fill();
  ctx.stroke();

  // Front zippered pocket
  ctx.fillStyle = '#C2410C';
  ctx.strokeStyle = '#FED7AA';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(-r * 0.42, r * 0.02, r * 0.84, r * 0.48, 2);
  ctx.fill();
  ctx.stroke();

  // Zipper accent line
  ctx.beginPath();
  ctx.moveTo(-r * 0.34, r * 0.14);
  ctx.lineTo(r * 0.34, r * 0.14);
  ctx.strokeStyle = '#FFF7ED';
  ctx.stroke();
  ctx.restore();
}

/** Draw crisp compact pill badge at an already-validated Rect2D. */
export function drawPill(
  ctx: CanvasRenderingContext2D,
  rect: Rect2D,
  text: string,
  opts: {
    bg?: string;
    border?: string;
    textColor?: string;
    font?: string;
    radius?: number;
  } = {}
): void {
  const {
    bg = 'rgba(8, 17, 27, 0.92)',
    border = 'rgba(148, 163, 184, 0.35)',
    textColor = '#E2E8F0',
    font = '700 9.5px JetBrains Mono, Inter, monospace',
    radius = 4,
  } = opts;
  ctx.save();
  ctx.fillStyle = bg;
  ctx.strokeStyle = border;
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.roundRect(rect.x, rect.y, rect.w, rect.h, radius);
  ctx.fill();
  ctx.stroke();
  ctx.font = font;
  ctx.fillStyle = textColor;
  ctx.textAlign = 'center';
  ctx.textBaseline = 'middle';
  ctx.fillText(text, rect.x + rect.w / 2, rect.y + rect.h / 2 + 0.5);
  ctx.restore();
}

/**
 * Draws the true dark architectural SCADA blueprint base (#08111b),
 * 1m minor / 5m major grid, edge meter scale rulers, North/scale bar,
 * and explicit site-specific architectural structures for BOTH sites.
 */
export function drawArchitecturalBlueprint(
  ctx: CanvasRenderingContext2D,
  mapData: MapData,
  toScreen: ScreenFn,
  scale: number,
  canvasW: number,
  canvasH: number,
  lighting: LightingPreset,
  compact: boolean,
  placer: LabelPlacer
): void {
  const isWinter = mapData.site.site_id === 'street_plaza';
  const { x_min, x_max, y_min, y_max } = mapData.bounds_m;
  const [x0, yTop] = toScreen(x_min, y_max);
  const [x1, yBot] = toScreen(x_max, y_min);
  const mapW = x1 - x0;
  const mapH = yBot - yTop;

  // 1. Outer deep SCADA void + crisp #08111b architectural blueprint interior
  ctx.fillStyle = lighting === 'night' ? '#050A12' : '#060C15';
  ctx.fillRect(0, 0, canvasW, canvasH);

  ctx.fillStyle =
    lighting === 'night' ? '#060E18' : lighting === 'dusk' ? '#07101A' : '#08111B';
  ctx.fillRect(x0, yTop, mapW, mapH);

  // Subtle blueprint vignette edge depth (zero muddiness)
  const floorGrad = ctx.createLinearGradient(x0, yTop, x1, yBot);
  floorGrad.addColorStop(0, isWinter ? 'rgba(56, 189, 248, 0.03)' : 'rgba(16, 185, 129, 0.025)');
  floorGrad.addColorStop(1, 'rgba(15, 23, 42, 0.02)');
  ctx.fillStyle = floorGrad;
  ctx.fillRect(x0, yTop, mapW, mapH);

  // 2. Metric Grid: 1 m minor + 5 m major (clipped strictly inside site bounds)
  ctx.save();
  ctx.beginPath();
  ctx.rect(x0, yTop, mapW, mapH);
  ctx.clip();

  // 1 m minor grid (shown when pixels-per-meter >= 11 so lines never turn muddy)
  if (scale >= 11) {
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.042)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    for (let gx = Math.ceil(x_min); gx <= Math.floor(x_max); gx += 1) {
      if (gx % 5 === 0) continue;
      const [sx] = toScreen(gx, 0);
      ctx.moveTo(sx, yTop);
      ctx.lineTo(sx, yBot);
    }
    for (let gy = Math.ceil(y_min); gy <= Math.floor(y_max); gy += 1) {
      if (gy % 5 === 0) continue;
      const [, sy] = toScreen(0, gy);
      ctx.moveTo(x0, sy);
      ctx.lineTo(x1, sy);
    }
    ctx.stroke();
  }

  // 5 m major grid + origin crosshairs
  ctx.strokeStyle = 'rgba(148, 163, 184, 0.11)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  for (let gx = Math.ceil(x_min / 5) * 5; gx <= x_max; gx += 5) {
    const [sx] = toScreen(gx, 0);
    ctx.moveTo(sx, yTop);
    ctx.lineTo(sx, yBot);
  }
  for (let gy = Math.ceil(y_min / 5) * 5; gy <= y_max; gy += 5) {
    const [, sy] = toScreen(0, gy);
    ctx.moveTo(x0, sy);
    ctx.lineTo(x1, sy);
  }
  ctx.stroke();

  // Subtle origin 0,0 architectural axis ticks
  const [ox, oy] = toScreen(0, 0);
  ctx.strokeStyle = 'rgba(56, 189, 248, 0.16)';
  ctx.lineWidth = 1;
  ctx.beginPath();
  ctx.moveTo(ox - 6, oy);
  ctx.lineTo(ox + 6, oy);
  ctx.moveTo(ox, oy - 6);
  ctx.lineTo(ox, oy + 6);
  ctx.stroke();

  // 3. Site-specific interior architectural features
  if (isWinter) {
    // --- STREET PLAZA (40 x 28 m) ---
    // Central pedestrian alley (P1) architectural curbs (y = 4.35 & y = 11.55)
    const [alleyX0] = toScreen(-17.8, 0);
    const [alleyX1] = toScreen(17.8, 0);
    const [, curbS] = toScreen(0, 4.35);
    const [, curbN] = toScreen(0, 11.55);

    ctx.strokeStyle = 'rgba(148, 163, 184, 0.34)';
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    ctx.moveTo(alleyX0, curbS);
    ctx.lineTo(alleyX1, curbS);
    ctx.moveTo(alleyX0, curbN);
    ctx.lineTo(alleyX1, curbN);
    ctx.stroke();

    // Subtle double curb accent on alley borders
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.14)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(alleyX0, curbS + 2.5);
    ctx.lineTo(alleyX1, curbS + 2.5);
    ctx.moveTo(alleyX0, curbN - 2.5);
    ctx.lineTo(alleyX1, curbN - 2.5);
    ctx.stroke();

    // Tactile guiding strips (matching build_street_plaza.py: alley south y=4.15, north y=11.72, entrance x=-7.3)
    const [, tacS] = toScreen(0, 4.12);
    const [, tacN] = toScreen(0, 11.75);
    const [tacEntX, tacEntTop] = toScreen(-7.3, 3.0);
    const [, tacEntBot] = toScreen(-7.3, -8.0);

    ctx.save();
    ctx.strokeStyle = 'rgba(245, 158, 11, 0.38)';
    ctx.lineWidth = Math.max(1.4, Math.min(3, scale * 0.14));
    ctx.setLineDash([4, 4]);
    ctx.beginPath();
    ctx.moveTo(alleyX0, tacS);
    ctx.lineTo(alleyX1, tacS);
    ctx.moveTo(alleyX0, tacN);
    ctx.lineTo(alleyX1, tacN);
    ctx.moveTo(tacEntX, tacEntTop);
    ctx.lineTo(tacEntX, tacEntBot);
    ctx.stroke();
    ctx.setLineDash([]);
    ctx.restore();

    // Snow Dump Zones (DUMP_SOUTH & DUMP_NORTH) with diagonal architectural hatching
    for (const dz of mapData.snow_dump_zones) {
      const [dx0, dy0, dx1, dy1] = dz.rect_m;
      const [sx0, syTop] = toScreen(dx0, dy1);
      const [sx1, syBot] = toScreen(dx1, dy0);
      const dw = sx1 - sx0;
      const dh = syBot - syTop;

      ctx.save();
      ctx.fillStyle = 'rgba(14, 116, 144, 0.13)';
      ctx.fillRect(sx0, syTop, dw, dh);

      // Clipped crisp 45-degree diagonal hatching
      ctx.beginPath();
      ctx.rect(sx0, syTop, dw, dh);
      ctx.clip();
      drawDiagonalHatch(ctx, sx0, syTop, dw, dh, compact ? 7 : 9, 'rgba(56, 189, 248, 0.24)', 1);
      ctx.restore();

      // Dashed architectural dump zone frame
      ctx.save();
      ctx.strokeStyle = 'rgba(56, 189, 248, 0.62)';
      ctx.lineWidth = 1.3;
      ctx.setLineDash([5, 3]);
      ctx.strokeRect(sx0, syTop, dw, dh);
      ctx.setLineDash([]);

      // Subtle centered dump label pill
      if (!compact && dw > 90 && dh > 16) {
        const shortLabel = dz.id === 'DUMP_SOUTH' ? 'DUMP_SOUTH · ОТВАЛ СНЕГА' : 'DUMP_NORTH · СБРОС СНЕГА';
        ctx.font = '700 8.5px JetBrains Mono, monospace';
        const tw = ctx.measureText(shortLabel).width + 12;
        const lh = 14;
        const rect = placer.placeFirst(
          [{ x: (sx0 + sx1) / 2 - tw / 2, y: (syTop + syBot) / 2 - lh / 2, w: tw, h: lh }],
          2,
          false
        );
        if (rect) {
          drawPill(ctx, rect, shortLabel, {
            bg: 'rgba(8, 17, 27, 0.86)',
            border: 'rgba(56, 189, 248, 0.4)',
            textColor: '#7DD3FC',
            font: '700 8.5px JetBrains Mono, monospace',
            radius: 3,
          });
        }
      }
      ctx.restore();
    }
  } else {
    // --- CAMPUS HALL (32 x 24 m) ---
    // Corridor / atrium architectural divider floor seam at y = 4.25
    const [cX0, cY] = toScreen(-15.5, 4.25);
    const [cX1] = toScreen(15.5, 4.25);
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.22)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([8, 5]);
    ctx.beginPath();
    ctx.moveTo(cX0, cY);
    ctx.lineTo(cX1, cY);
    ctx.stroke();
    ctx.setLineDash([]);

    // Entrance vestibule floor mat hatching inside V1 by West entrance door
    const [matX0, matYTop] = toScreen(-15.8, -1.2);
    const [matX1, matYBot] = toScreen(-14.6, -4.4);
    ctx.save();
    ctx.fillStyle = 'rgba(56, 189, 248, 0.08)';
    ctx.fillRect(matX0, matYTop, matX1 - matX0, matYBot - matYTop);
    ctx.beginPath();
    ctx.rect(matX0, matYTop, matX1 - matX0, matYBot - matYTop);
    ctx.clip();
    drawDiagonalHatch(
      ctx,
      matX0,
      matYTop,
      matX1 - matX0,
      matYBot - matYTop,
      5,
      'rgba(56, 189, 248, 0.2)',
      0.8
    );
    ctx.restore();
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.35)';
    ctx.lineWidth = 1;
    ctx.strokeRect(matX0, matYTop, matX1 - matX0, matYBot - matYTop);
  }

  ctx.restore(); // end interior clip

  // 4. Exterior Architectural Perimeter Walls, Facades, Glazing & Main Entrance Doors
  if (isWinter) {
    // Outer plaza perimeter curb
    ctx.strokeStyle = '#475569';
    ctx.lineWidth = 2.2;
    ctx.strokeRect(x0, yTop, mapW, mapH);

    // Subtle outer curb outline
    ctx.strokeStyle = 'rgba(100, 116, 139, 0.35)';
    ctx.lineWidth = 1;
    ctx.strokeRect(x0 - 3, yTop - 3, mapW + 6, mapH + 6);

    // South Campus Building Facade Wall along y = -14.0 (below yBot)
    const wallThickPx = Math.max(compact ? 4 : 7, Math.min(11, scale * 0.42));
    ctx.save();
    ctx.fillStyle = '#1E293B';
    ctx.strokeStyle = '#64748B';
    ctx.lineWidth = 1.4;
    ctx.fillRect(x0 - 2, yBot, mapW + 4, wallThickPx);
    ctx.strokeRect(x0 - 2, yBot, mapW + 4, wallThickPx);

    // Window bay glazing ticks embedded in the south building facade wall
    ctx.fillStyle = 'rgba(56, 189, 248, 0.45)';
    for (const wx of [-16, -12, -8, -4, 0, 4, 8, 12, 16]) {
      const [ws0] = toScreen(wx - 1.1, y_min);
      const [ws1] = toScreen(wx + 1.1, y_min);
      ctx.fillRect(ws0, yBot + 2, ws1 - ws0, Math.max(2, wallThickPx - 4));
    }
    if (!compact) {
      const facText = 'ФАСАД КОРПУСА КАМПУСА';
      ctx.font = '700 8px JetBrains Mono, monospace';
      const tw = ctx.measureText(facText).width + 10;
      const facRect = placer.placeFirst(
        [{ x: (x0 + x1) / 2 - tw / 2, y: yBot + wallThickPx + 3, w: tw, h: 12 }],
        1,
        false
      );
      if (facRect) {
        ctx.fillStyle = 'rgba(148, 163, 184, 0.72)';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'middle';
        ctx.fillText(facText, facRect.x + facRect.w / 2, facRect.y + facRect.h / 2);
      }
    }
    ctx.restore();

    // West Edge Main Entrance Portal ("Главный вход") facing E1 at x = -20, y = -2.5
    const [doorX, doorTopY] = toScreen(x_min, -0.5);
    const [, doorBotY] = toScreen(x_min, -4.5);
    const doorMidY = (doorTopY + doorBotY) / 2;
    const leafR = Math.min(24, (doorBotY - doorTopY) * 0.46);

    ctx.save();
    // Break perimeter wall line cleanly for doorway opening
    ctx.fillStyle = '#08111B';
    ctx.fillRect(doorX - 4, doorTopY, 8, doorBotY - doorTopY);

    // Glowing entrance portal frame
    ctx.strokeStyle = '#38BDF8';
    ctx.lineWidth = 2.4;
    ctx.beginPath();
    ctx.moveTo(doorX - 3, doorTopY);
    ctx.lineTo(doorX + 3, doorTopY);
    ctx.moveTo(doorX - 3, doorBotY);
    ctx.lineTo(doorX + 3, doorBotY);
    ctx.stroke();

    // Architectural double door swing arcs opening into E1
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.65)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(doorX, doorTopY);
    ctx.lineTo(doorX + leafR, doorTopY);
    ctx.arc(doorX, doorTopY, leafR, 0, Math.PI * 0.48);
    ctx.stroke();

    ctx.beginPath();
    ctx.moveTo(doorX, doorBotY);
    ctx.lineTo(doorX + leafR, doorBotY);
    ctx.arc(doorX, doorBotY, leafR, 0, -Math.PI * 0.48, true);
    ctx.stroke();

    // Crisp vertical entrance tag next to doorway
    if (!compact) {
      const entText = 'ГЛАВНЫЙ ВХОД';
      ctx.font = '700 8.5px JetBrains Mono, monospace';
      const tw = ctx.measureText(entText).width + 10;
      const rect = placer.placeFirst(
        [
          { x: doorX + leafR + 5, y: doorMidY - 7, w: tw, h: 14 },
          { x: doorX + 6, y: doorTopY - 17, w: tw, h: 14 },
          { x: doorX + 6, y: doorBotY + 4, w: tw, h: 14 },
        ],
        3,
        true
      );
      if (rect) {
        drawPill(ctx, rect, entText, {
          bg: 'rgba(8, 25, 42, 0.92)',
          border: 'rgba(56, 189, 248, 0.55)',
          textColor: '#BAE6FD',
          font: '700 8.5px JetBrains Mono, monospace',
          radius: 3,
        });
      }
    }
    ctx.restore();
  } else {
    // --- CAMPUS HALL EXTERIOR WALLS ---
    const wallT = compact ? 3.5 : 5;
    // South & West solid structural plaster walls
    ctx.save();
    ctx.fillStyle = '#243247';
    ctx.strokeStyle = '#64748B';
    ctx.lineWidth = 1.4;
    // South wall
    ctx.fillRect(x0 - wallT, yBot, mapW + wallT * 2, wallT);
    ctx.strokeRect(x0 - wallT, yBot, mapW + wallT * 2, wallT);
    // West wall
    ctx.fillRect(x0 - wallT, yTop - wallT, wallT, mapH + wallT * 2);
    ctx.strokeRect(x0 - wallT, yTop - wallT, wallT, mapH + wallT * 2);

    // North & East Panoramic Glass Curtain Walls (double cyan glazing lines + mullion ticks)
    ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
    ctx.lineWidth = 1.5;
    // North outer + inner glass lines
    ctx.beginPath();
    ctx.moveTo(x0, yTop);
    ctx.lineTo(x1, yTop);
    ctx.moveTo(x0, yTop - 4);
    ctx.lineTo(x1, yTop - 4);
    // East outer + inner glass lines
    ctx.moveTo(x1, yTop);
    ctx.lineTo(x1, yBot);
    ctx.moveTo(x1 + 4, yTop);
    ctx.lineTo(x1 + 4, yBot);
    ctx.stroke();

    // Subtle glass tint fill between double lines
    ctx.fillStyle = 'rgba(56, 189, 248, 0.14)';
    ctx.fillRect(x0, yTop - 4, mapW, 4);
    ctx.fillRect(x1, yTop, 4, mapH);

    // Architectural mullions every 4 m
    ctx.fillStyle = '#94A3B8';
    for (let mx = -14; mx <= 14; mx += 4) {
      const [sx] = toScreen(mx, y_max);
      ctx.fillRect(sx - 1.5, yTop - 5.5, 3, 7);
    }
    for (let my = -10; my <= 10; my += 4) {
      const [, sy] = toScreen(x_max, my);
      ctx.fillRect(x1 - 1.5, sy - 1.5, 7, 3);
    }

    // Main Entrance Doors on West wall facing V1 (y = -4.4..-1.2)
    const [doorX, doorTopY] = toScreen(x_min, -1.2);
    const [, doorBotY] = toScreen(x_min, -4.4);
    const doorMidY = (doorTopY + doorBotY) / 2;
    const leafR = Math.min(22, (doorBotY - doorTopY) * 0.46);

    ctx.fillStyle = '#08111B';
    ctx.fillRect(doorX - wallT - 1, doorTopY, wallT + 3, doorBotY - doorTopY);
    ctx.strokeStyle = '#38BDF8';
    ctx.lineWidth = 2;
    ctx.beginPath();
    ctx.moveTo(doorX - wallT, doorTopY);
    ctx.lineTo(doorX + 2, doorTopY);
    ctx.moveTo(doorX - wallT, doorBotY);
    ctx.lineTo(doorX + 2, doorBotY);
    ctx.stroke();

    ctx.strokeStyle = 'rgba(56, 189, 248, 0.72)';
    ctx.lineWidth = 1.2;
    ctx.beginPath();
    ctx.moveTo(doorX, doorTopY);
    ctx.lineTo(doorX + leafR, doorTopY);
    ctx.arc(doorX, doorTopY, leafR, 0, Math.PI * 0.48);
    ctx.stroke();
    ctx.beginPath();
    ctx.moveTo(doorX, doorBotY);
    ctx.lineTo(doorX + leafR, doorBotY);
    ctx.arc(doorX, doorBotY, leafR, 0, -Math.PI * 0.48, true);
    ctx.stroke();

    if (!compact) {
      const entText = 'ГЛАВНЫЙ ВХОД';
      ctx.font = '700 8.5px JetBrains Mono, monospace';
      const tw = ctx.measureText(entText).width + 10;
      const rect = placer.placeFirst(
        [
          { x: doorX + leafR + 6, y: doorMidY - 7, w: tw, h: 14 },
          { x: doorX + 6, y: doorTopY - 17, w: tw, h: 14 },
        ],
        3,
        true
      );
      if (rect) {
        drawPill(ctx, rect, entText, {
          bg: 'rgba(8, 25, 42, 0.92)',
          border: 'rgba(56, 189, 248, 0.55)',
          textColor: '#BAE6FD',
          font: '700 8.5px JetBrains Mono, monospace',
          radius: 3,
        });
      }

      // Subtle glazing label at top right outside north wall
      const glassText = 'ПАНОРАМНОЕ ОСТЕКЛЕНИЕ';
      ctx.font = '600 8px JetBrains Mono, monospace';
      const gtw = ctx.measureText(glassText).width + 6;
      const gRect = placer.placeFirst(
        [{ x: x1 - gtw, y: yTop - 19, w: gtw, h: 12 }],
        2,
        false
      );
      if (gRect) {
        ctx.fillStyle = 'rgba(56, 189, 248, 0.65)';
        ctx.textAlign = 'right';
        ctx.textBaseline = 'middle';
        ctx.fillText(glassText, x1 - 2, gRect.y + gRect.h / 2);
      }
    }
    ctx.restore();
  }

  // 5. Edge Metric Scale Rulers (X along top edge, Y along left/right edge) + North/Scale Bar
  if (!compact) {
    ctx.save();
    ctx.font = '500 9px JetBrains Mono, monospace';
    ctx.fillStyle = 'rgba(148, 163, 184, 0.52)';
    ctx.strokeStyle = 'rgba(148, 163, 184, 0.30)';
    ctx.lineWidth = 1;

    // Top X-axis meter ticks every 5 m
    ctx.textAlign = 'center';
    ctx.textBaseline = 'bottom';
    for (let gx = Math.ceil(x_min / 5) * 5; gx <= x_max; gx += 5) {
      const [sx] = toScreen(gx, y_max);
      if (sx < 18 || sx > canvasW - 18) continue;
      ctx.beginPath();
      ctx.moveTo(sx, yTop - 4);
      ctx.lineTo(sx, yTop - 8);
      ctx.stroke();
      const label = `${gx}м`;
      const tw = ctx.measureText(label).width;
      const r = placer.placeFirst([{ x: sx - tw / 2, y: yTop - 20, w: tw, h: 11 }], 2, false);
      if (r) {
        ctx.fillText(label, sx, yTop - 9);
      }
    }

    // Right Y-axis meter ticks every 5 m (keeps west entrance portal completely clean)
    ctx.textAlign = 'left';
    ctx.textBaseline = 'middle';
    const rulerX = x1 + (isWinter ? 4 : 6);
    for (let gy = Math.ceil(y_min / 5) * 5; gy <= y_max; gy += 5) {
      const [, sy] = toScreen(x_max, gy);
      if (sy < 16 || sy > canvasH - 36) continue;
      ctx.beginPath();
      ctx.moveTo(rulerX, sy);
      ctx.lineTo(rulerX + 4, sy);
      ctx.stroke();
      const label = `${gy}`;
      if (rulerX + 24 < canvasW) {
        ctx.fillText(label, rulerX + 6, sy + 0.5);
      }
    }

    // Compact North Arrow (N) + Metric Scale Bar tucked cleanly in top-right outer margin
    const scaleMeters = scale >= 14 ? 5 : 10;
    const barPx = Math.round(scaleMeters * scale);
    if (barPx >= 28 && barPx <= 140) {
      const hudX = canvasW - barPx - 56;
      const hudY = 6;
      if (hudX > 140) {
        ctx.fillStyle = 'rgba(6, 12, 21, 0.84)';
        ctx.strokeStyle = 'rgba(71, 85, 105, 0.45)';
        ctx.lineWidth = 1;
        ctx.beginPath();
        ctx.roundRect(hudX - 7, hudY, barPx + 50, 20, 5);
        ctx.fill();
        ctx.stroke();

        // Scale bar alternating segments
        const halfBar = barPx / 2;
        ctx.fillStyle = '#94A3B8';
        ctx.fillRect(hudX, hudY + 12.5, halfBar, 3);
        ctx.fillStyle = 'rgba(148, 163, 184, 0.25)';
        ctx.fillRect(hudX + halfBar, hudY + 12.5, halfBar, 3);
        ctx.strokeStyle = '#64748B';
        ctx.strokeRect(hudX, hudY + 12.5, barPx, 3);

        ctx.font = '600 8px JetBrains Mono, monospace';
        ctx.fillStyle = '#94A3B8';
        ctx.textAlign = 'left';
        ctx.textBaseline = 'top';
        ctx.fillText('0', hudX, hudY + 2.5);
        ctx.textAlign = 'right';
        ctx.fillText(`${scaleMeters} м`, hudX + barPx, hudY + 2.5);

        // North compass arrow
        const nx = hudX + barPx + 22;
        const ny = hudY + 9;
        ctx.beginPath();
        ctx.moveTo(nx, ny - 6);
        ctx.lineTo(nx + 4, ny + 3.5);
        ctx.lineTo(nx, ny + 1);
        ctx.lineTo(nx - 4, ny + 3.5);
        ctx.closePath();
        ctx.fillStyle = '#38BDF8';
        ctx.fill();
        ctx.font = '700 7.5px JetBrains Mono, monospace';
        ctx.fillStyle = '#BAE6FD';
        ctx.textAlign = 'center';
        ctx.textBaseline = 'top';
        ctx.fillText('N', nx, ny + 3);

        placer.reserve({ x: hudX - 9, y: hudY - 2, w: barPx + 54, h: 24 });
      }
    }

    ctx.restore();
  }
}

/**
 * Draws zone headers in crisp corner architectural positions (like Go2's ПРИЁМКА / ЭЛЕКТРОЩИТОВАЯ)
 * using the collision-free LabelPlacer.
 */
export function drawZoneHeaders(
  ctx: CanvasRenderingContext2D,
  zones: ZoneConfig[],
  zoneCoverageMap: Map<string, { cleaned: number; total: number }>,
  currentZoneId: string | null,
  selectedZoneId: string | null,
  toScreen: ScreenFn,
  compact: boolean,
  placer: LabelPlacer
): void {
  for (const z of zones) {
    const [zx0, zy0, zx1, zy1] = z.rect_m;
    const [sx0, syTop] = toScreen(zx0, zy1);
    const [sx1, syBot] = toScreen(zx1, zy0);
    const zoneW = sx1 - sx0;
    const zoneH = syBot - syTop;
    const isCurrent = currentZoneId === z.id;
    const isSelected = selectedZoneId === z.id;

    // Crisp architectural zone boundary
    ctx.save();
    ctx.strokeStyle = isSelected
      ? '#22D3EE'
      : isCurrent
        ? z.color
        : z.enabled
          ? `${z.color}66`
          : 'rgba(100, 116, 139, 0.30)';
    ctx.lineWidth = isSelected ? 2.2 : isCurrent ? 1.8 : 1.1;
    ctx.setLineDash(isSelected || isCurrent ? [] : [5, 4]);
    ctx.strokeRect(sx0, syTop, zoneW, zoneH);
    ctx.setLineDash([]);

    // Corner architectural bracket ticks for clean CAD look
    const tick = Math.min(8, zoneW * 0.12, zoneH * 0.12);
    ctx.strokeStyle = isSelected ? '#22D3EE' : `${z.color}AA`;
    ctx.lineWidth = 1.6;
    ctx.beginPath();
    // TL
    ctx.moveTo(sx0, syTop + tick);
    ctx.lineTo(sx0, syTop);
    ctx.lineTo(sx0 + tick, syTop);
    // TR
    ctx.moveTo(sx1 - tick, syTop);
    ctx.lineTo(sx1, syTop);
    ctx.lineTo(sx1, syTop + tick);
    // BL
    ctx.moveTo(sx0, syBot - tick);
    ctx.lineTo(sx0, syBot);
    ctx.lineTo(sx0 + tick, syBot);
    // BR
    ctx.moveTo(sx1 - tick, syBot);
    ctx.lineTo(sx1, syBot);
    ctx.lineTo(sx1, syBot - tick);
    ctx.stroke();

    // Compact crisp zone architectural header (prefer cleanest corner per zone!)
    const cov = zoneCoverageMap.get(z.id);
    const pct = cov && cov.total > 0 ? Math.round((cov.cleaned / cov.total) * 100) : null;
    const shortTitle = z.name.split('(')[0].trim().toUpperCase();

    ctx.font = compact
      ? '700 8.5px JetBrains Mono, Inter, sans-serif'
      : '700 10px Inter, Segoe UI, sans-serif';

    const maxW = Math.max(38, zoneW - 14);
    let label = compact ? z.code : `${z.code} · ${shortTitle}`;
    if (!compact && pct !== null && pct > 0) {
      const withPct = `${label}  ${pct}%`;
      if (ctx.measureText(withPct).width + 14 <= maxW) {
        label = withPct;
      }
    }
    if (ctx.measureText(label).width + 14 > maxW) {
      label = pct !== null && pct > 0 && !compact ? `${z.code} · ${pct}%` : z.code;
    }

    const tw = Math.min(maxW, ctx.measureText(label).width + 14);
    const th = compact ? 14 : 17;
    const inset = 6;

    // Preferred corner based on site layout so labels sit in completely open space
    const cornerTL: Rect2D = { x: sx0 + inset, y: syTop + inset, w: tw, h: th };
    const cornerTR: Rect2D = { x: sx1 - tw - inset, y: syTop + inset, w: tw, h: th };
    const cornerBL: Rect2D = { x: sx0 + inset, y: syBot - th - inset, w: tw, h: th };
    const cornerBR: Rect2D = { x: sx1 - tw - inset, y: syBot - th - inset, w: tw, h: th };

    const preferredOrder: Rect2D[] =
      z.id === 'G1'
        ? [cornerTR, cornerTL, cornerBR, cornerBL]
        : z.id === 'A1'
          ? [cornerBL, cornerTL, cornerBR, cornerTR]
          : z.id === 'K1'
            ? [cornerBR, cornerTL, cornerTR, cornerBL]
            : [cornerTL, cornerTR, cornerBL, cornerBR];

    const placed =
      placer.placeFirst(preferredOrder, 3, true) ??
      placer.placeFirst(preferredOrder, 2, false);

    if (placed) {
      drawPill(ctx, placed, label, {
        bg: isSelected ? 'rgba(6, 182, 212, 0.22)' : 'rgba(8, 17, 27, 0.86)',
        border: isSelected ? '#22D3EE' : `${z.color}66`,
        textColor: z.enabled ? (isSelected ? '#E0F2FE' : z.color) : '#64748B',
        font: compact
          ? '700 8.5px JetBrains Mono, Inter, sans-serif'
          : '700 10px Inter, Segoe UI, sans-serif',
        radius: 4,
      });
    }
    ctx.restore();
  }
}

/**
 * Draws static architectural obstacles with refined CAD symbolism
 * (no cluttered overlapping text — hover tooltip shows full obstacle info).
 */
export function drawStaticObstacles(
  ctx: CanvasRenderingContext2D,
  mapData: MapData,
  toScreen: ScreenFn,
  scale: number,
  lighting: LightingPreset,
  compact: boolean,
  hoveredObstacleId: string | null,
  placer: LabelPlacer
): void {
  const isWinter = mapData.site.site_id === 'street_plaza';

  for (const ob of mapData.static_obstacles) {
    const [sx0, syTop] = toScreen(ob.x - ob.w / 2, ob.y + ob.h / 2);
    const [sx1, syBot] = toScreen(ob.x + ob.w / 2, ob.y - ob.h / 2);
    const rw = Math.max(6, sx1 - sx0);
    const rh = Math.max(6, syBot - syTop);
    const ocx = (sx0 + sx1) / 2;
    const ocy = (syTop + syBot) / 2;
    const isHovered = hoveredObstacleId === ob.id;

    ctx.save();
    if (ob.kind === 'street_lamp') {
      // Restrained architectural warm street lamp glow node
      const glowMult = lighting === 'night' ? 3.2 : lighting === 'dusk' ? 2.2 : 1.3;
      const glowR = Math.max(12, scale * glowMult);
      const grad = ctx.createRadialGradient(ocx, ocy, 1, ocx, ocy, glowR);
      grad.addColorStop(
        0,
        lighting === 'night'
          ? 'rgba(251, 191, 36, 0.34)'
          : lighting === 'dusk'
            ? 'rgba(251, 191, 36, 0.22)'
            : 'rgba(251, 191, 36, 0.14)'
      );
      grad.addColorStop(1, 'rgba(251, 191, 36, 0)');
      ctx.fillStyle = grad;
      ctx.beginPath();
      ctx.arc(ocx, ocy, glowR, 0, Math.PI * 2);
      ctx.fill();

      // Concentric architectural luminaire node
      const nodeR = Math.max(4, Math.min(7, rw * 0.45));
      ctx.beginPath();
      ctx.arc(ocx, ocy, nodeR + 2.5, 0, Math.PI * 2);
      ctx.strokeStyle = isHovered ? '#FDE68A' : 'rgba(251, 191, 36, 0.55)';
      ctx.lineWidth = 1.2;
      ctx.stroke();

      ctx.beginPath();
      ctx.arc(ocx, ocy, nodeR, 0, Math.PI * 2);
      ctx.fillStyle = '#FBBF24';
      ctx.fill();
      ctx.beginPath();
      ctx.arc(ocx, ocy, nodeR * 0.42, 0, Math.PI * 2);
      ctx.fillStyle = '#FEF9C3';
      ctx.fill();
    } else if (ob.kind === 'tree_planter' || ob.kind === 'planter') {
      // Architectural double-lined granite planter frame
      ctx.fillStyle = '#111C2D';
      ctx.strokeStyle = isHovered ? '#94A3B8' : '#475569';
      ctx.lineWidth = 1.5;
      ctx.beginPath();
      ctx.roundRect(sx0, syTop, rw, rh, 3);
      ctx.fill();
      ctx.stroke();

      // Inner recessed border
      const inset = Math.max(2.5, Math.min(rw, rh) * 0.12);
      ctx.strokeStyle = 'rgba(100, 116, 139, 0.45)';
      ctx.lineWidth = 0.9;
      ctx.strokeRect(sx0 + inset, syTop + inset, rw - inset * 2, rh - inset * 2);

      // Stylized architectural tree crown rings (clean concentric scalloped CAD circles)
      const crownR = Math.min(rw, rh) * 0.36;
      ctx.beginPath();
      ctx.arc(ocx, ocy, crownR, 0, Math.PI * 2);
      ctx.fillStyle = isWinter ? 'rgba(56, 189, 248, 0.12)' : 'rgba(16, 185, 129, 0.18)';
      ctx.fill();
      ctx.strokeStyle = isWinter ? 'rgba(125, 211, 252, 0.65)' : 'rgba(52, 211, 153, 0.72)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([3, 2]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Inner stylized crown ring
      ctx.beginPath();
      ctx.arc(ocx, ocy, crownR * 0.56, 0, Math.PI * 2);
      ctx.strokeStyle = isWinter ? 'rgba(224, 242, 254, 0.5)' : 'rgba(110, 231, 183, 0.65)';
      ctx.lineWidth = 1;
      ctx.stroke();

      // Tiny center trunk dot
      ctx.beginPath();
      ctx.arc(ocx, ocy, Math.max(1.8, crownR * 0.15), 0, Math.PI * 2);
      ctx.fillStyle = isWinter ? '#CBD5E1' : '#34D399';
      ctx.fill();
    } else if (ob.kind === 'column') {
      // Structural architectural column with crisp X cross-hatch fill
      ctx.fillStyle = '#1E293B';
      ctx.strokeStyle = isHovered ? '#E2E8F0' : '#94A3B8';
      ctx.lineWidth = 1.6;
      ctx.fillRect(sx0, syTop, rw, rh);
      ctx.strokeRect(sx0, syTop, rw, rh);

      // Architectural structural cross-hatch (X + inner diamond)
      ctx.strokeStyle = 'rgba(148, 163, 184, 0.65)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(sx0, syTop);
      ctx.lineTo(sx1, syBot);
      ctx.moveTo(sx1, syTop);
      ctx.lineTo(sx0, syBot);
      ctx.stroke();

      ctx.beginPath();
      ctx.rect(sx0, syTop, rw, rh);
      ctx.clip();
      drawDiagonalHatch(ctx, sx0, syTop, rw, rh, 5, 'rgba(148, 163, 184, 0.28)', 0.8);
    } else if (ob.kind === 'kiosk') {
      // Кофе-поинт architectural counter silhouette + coffee cup icon
      ctx.fillStyle = 'rgba(42, 28, 22, 0.92)';
      ctx.strokeStyle = isHovered ? '#FDE68A' : '#F59E0B';
      ctx.lineWidth = 1.6;
      ctx.beginPath();
      ctx.roundRect(sx0, syTop, rw, rh, 4);
      ctx.fill();
      ctx.stroke();

      // Service counter front edge accent (west side facing K1)
      ctx.fillStyle = 'rgba(245, 158, 11, 0.35)';
      ctx.fillRect(sx0 + 1, syTop + 2, Math.max(3, rw * 0.18), rh - 4);

      // Backbar partition line (east side)
      ctx.strokeStyle = 'rgba(251, 191, 36, 0.35)';
      ctx.lineWidth = 1;
      ctx.beginPath();
      ctx.moveTo(sx1 - rw * 0.25, syTop + 3);
      ctx.lineTo(sx1 - rw * 0.25, syBot - 3);
      ctx.stroke();

      // Crisp vector coffee cup mark
      drawVectorCoffeeCup(ctx, ocx - rw * 0.05, ocy, Math.max(7, Math.min(13, rw * 0.34)));

      // Clean non-overlapping Кофе-поинт label
      if (!compact) {
        const text = 'КОФЕ-ПОИНТ';
        ctx.font = '700 8.5px JetBrains Mono, monospace';
        const tw = ctx.measureText(text).width + 10;
        const rect = placer.placeAround(ocx, ocy, Math.max(rw, rh) * 0.5, tw, 14, 'top', false);
        if (rect) {
          drawPill(ctx, rect, text, {
            bg: 'rgba(28, 19, 12, 0.92)',
            border: 'rgba(245, 158, 11, 0.55)',
            textColor: '#FDE68A',
            font: '700 8.5px JetBrains Mono, monospace',
            radius: 3,
          });
        }
      }
    } else if (ob.kind === 'bench') {
      // Architectural slatted bench rectangle
      ctx.fillStyle = 'rgba(30, 24, 18, 0.92)';
      ctx.strokeStyle = isHovered ? '#FBBF24' : 'rgba(217, 119, 6, 0.78)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.roundRect(sx0, syTop, rw, rh, 2);
      ctx.fill();
      ctx.stroke();

      // 3 crisp architectural wooden slats
      ctx.strokeStyle = 'rgba(245, 158, 11, 0.45)';
      ctx.lineWidth = 0.9;
      const slats = 3;
      ctx.beginPath();
      if (rw >= rh) {
        for (let i = 1; i <= slats; i++) {
          const ly = syTop + (rh * i) / (slats + 1);
          ctx.moveTo(sx0 + 3, ly);
          ctx.lineTo(sx1 - 3, ly);
        }
        // End-cap armrest brackets
        ctx.moveTo(sx0 + 3, syTop + 1);
        ctx.lineTo(sx0 + 3, syBot - 1);
        ctx.moveTo(sx1 - 3, syTop + 1);
        ctx.lineTo(sx1 - 3, syBot - 1);
      } else {
        for (let i = 1; i <= slats; i++) {
          const lx = sx0 + (rw * i) / (slats + 1);
          ctx.moveTo(lx, syTop + 3);
          ctx.lineTo(lx, syBot - 3);
        }
      }
      ctx.stroke();
    } else if (ob.kind === 'trash_bin') {
      // Crisp octagonal/rounded-square bin marker with inner lid cross
      const br = Math.max(4.5, Math.min(8, Math.min(rw, rh) * 0.55));
      ctx.fillStyle = '#1E293B';
      ctx.strokeStyle = isHovered ? '#CBD5E1' : '#64748B';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.roundRect(ocx - br, ocy - br, br * 2, br * 2, 3);
      ctx.fill();
      ctx.stroke();

      ctx.strokeStyle = 'rgba(148, 163, 184, 0.55)';
      ctx.lineWidth = 0.9;
      ctx.beginPath();
      ctx.arc(ocx, ocy, br * 0.48, 0, Math.PI * 2);
      ctx.stroke();
    } else {
      ctx.fillStyle = '#1E293B';
      ctx.strokeStyle = '#64748B';
      ctx.lineWidth = 1.2;
      ctx.fillRect(sx0, syTop, rw, rh);
      ctx.strokeRect(sx0, syTop, rw, rh);
    }

    ctx.restore();
  }
}

/**
 * Draws the Service Dock Station (DOCK_WINTER warm amber / DOCK_CAMPUS emerald)
 * with architectural U-bay, custom vector icon (bolt / hopper+bolt), and collision-free label.
 */
export function drawDockStation(
  ctx: CanvasRenderingContext2D,
  mapData: MapData,
  telemetry: TelemetryFrame,
  toScreen: ScreenFn,
  scale: number,
  compact: boolean,
  pulse: number,
  placer: LabelPlacer
): void {
  const isWinter = mapData.site.site_id === 'street_plaza';
  const [dx, dy] = toScreen(mapData.dock_station.x, mapData.dock_station.y);
  const charging = telemetry.resources.charging || telemetry.robot.servicing;
  const accent = isWinter ? '#F59E0B' : '#10B981';
  const accentLight = isWinter ? '#FDE68A' : '#6EE7B7';
  const half = compact ? 11 : Math.max(13, Math.min(18, scale * 0.72));

  ctx.save();

  // Warm ambient glow halo
  const haloR = half * (charging ? 2.4 + pulse * 0.5 : 1.9);
  const halo = ctx.createRadialGradient(dx, dy, 2, dx, dy, haloR);
  halo.addColorStop(
    0,
    isWinter
      ? `rgba(245, 158, 11, ${charging ? 0.36 : 0.22})`
      : `rgba(16, 185, 129, ${charging ? 0.36 : 0.22})`
  );
  halo.addColorStop(1, 'rgba(0, 0, 0, 0)');
  ctx.fillStyle = halo;
  ctx.beginPath();
  ctx.arc(dx, dy, haloR, 0, Math.PI * 2);
  ctx.fill();

  // Approach guide ticks toward approach_x
  if (!compact && mapData.dock_station.approach_x !== undefined && mapData.dock_station.approach_y !== undefined) {
    const [ax, ay] = toScreen(mapData.dock_station.approach_x, mapData.dock_station.approach_y);
    ctx.strokeStyle = isWinter ? 'rgba(245, 158, 11, 0.35)' : 'rgba(16, 185, 129, 0.35)';
    ctx.lineWidth = 1.2;
    ctx.setLineDash([3, 3]);
    ctx.beginPath();
    ctx.moveTo(dx + half, dy);
    ctx.lineTo(ax, ay);
    ctx.stroke();
    ctx.setLineDash([]);
  }

  // Architectural dock pad + U-bay opening to +X
  ctx.fillStyle = isWinter ? 'rgba(245, 158, 11, 0.16)' : 'rgba(16, 185, 129, 0.16)';
  ctx.strokeStyle = accent;
  ctx.lineWidth = 1.8;
  ctx.beginPath();
  ctx.roundRect(dx - half, dy - half, half * 2, half * 2, 5);
  ctx.fill();
  ctx.stroke();

  // Heavy back-wall charge rail on west side (-X)
  ctx.fillStyle = accent;
  ctx.fillRect(dx - half, dy - half + 3, 3.5, half * 2 - 6);

  // Vector icon inside dock: Winter -> charging bolt; Campus -> hopper silhouette + bolt
  if (isWinter) {
    drawVectorBolt(ctx, dx + 1, dy, half * 0.78, accentLight);
  } else {
    // Compact hopper rectangle + bolt
    ctx.strokeStyle = accentLight;
    ctx.lineWidth = 1.2;
    ctx.strokeRect(dx - half * 0.45, dy - half * 0.42, half * 0.44, half * 0.84);
    drawVectorBolt(ctx, dx + half * 0.3, dy, half * 0.62, accentLight);
  }

  if (!compact) {
    const label = isWinter ? 'ТЁПЛАЯ ДОК-СТАНЦИЯ' : 'ДОК ПЫЛЕСОСА';
    ctx.font = '700 8.5px JetBrains Mono, monospace';
    const tw = ctx.measureText(label).width + 10;
    const rect = placer.placeAround(dx, dy, half, tw, 14, 'bottom', true);
    if (rect) {
      drawPill(ctx, rect, label, {
        bg: 'rgba(8, 17, 27, 0.92)',
        border: `${accent}88`,
        textColor: accentLight,
        font: '700 8.5px JetBrains Mono, monospace',
        radius: 3,
      });
    }
  }
  ctx.restore();
}

/**
 * Draws a crisp vector target marker (ZERO blurry radial bubbles!)
 * with linked incident camera pip & collision-free depth/safety badges.
 */
export function drawTargetMarker(
  ctx: CanvasRenderingContext2D,
  target: MapTarget,
  linkedIncident: IncidentRecord | null,
  siteId: string,
  toScreen: ScreenFn,
  scale: number,
  compact: boolean,
  isSelected: boolean,
  isHovered: boolean,
  pulse: number,
  placer: LabelPlacer
): void {
  const [tx, ty] = toScreen(target.x, target.y);
  const baseRad = Math.max(compact ? 7 : 11, Math.min(compact ? 16 : 32, target.radius_m * scale));

  ctx.save();

  // Selection / hover outer halo
  if (isSelected || isHovered) {
    ctx.beginPath();
    ctx.arc(tx, ty, baseRad + (isSelected ? 7 + pulse * 2.5 : 5), 0, Math.PI * 2);
    ctx.fillStyle = isSelected ? 'rgba(34, 211, 238, 0.18)' : 'rgba(226, 232, 240, 0.12)';
    ctx.fill();
    ctx.strokeStyle = isSelected ? '#22D3EE' : 'rgba(226, 232, 240, 0.55)';
    ctx.lineWidth = isSelected ? 2 : 1.2;
    ctx.stroke();
  }

  const drawFacetedPoly = (sides: number, jitterAmt: number, rotOffset = 0) => {
    ctx.beginPath();
    for (let i = 0; i < sides; i++) {
      const a = rotOffset + (i * Math.PI * 2) / sides;
      const jr = baseRad * (1 - jitterAmt * 0.5 + seededRand(target.id, i) * jitterAmt);
      const px = tx + Math.cos(a) * jr;
      const py = ty + Math.sin(a) * jr;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
  };

  if (target.kind === 'dry_snow') {
    // Crisp faceted polygon contour with light icy-white outline + snowflake glyph
    drawFacetedPoly(7, 0.28, 0.2);
    ctx.fillStyle = 'rgba(226, 232, 240, 0.11)';
    ctx.fill();
    ctx.strokeStyle = isSelected ? '#FFFFFF' : 'rgba(226, 232, 240, 0.85)';
    ctx.lineWidth = isSelected ? 2 : 1.5;
    ctx.stroke();

    // Inner contour elevation line
    ctx.save();
    ctx.translate(tx, ty);
    ctx.scale(0.64, 0.64);
    ctx.translate(-tx, -ty);
    drawFacetedPoly(7, 0.28, 0.2);
    ctx.strokeStyle = 'rgba(226, 232, 240, 0.30)';
    ctx.lineWidth = 1;
    ctx.stroke();
    ctx.restore();

    drawVectorSnowflake(ctx, tx, ty, Math.max(4.5, Math.min(8, baseRad * 0.38)), '#F1F5F9', 1.3);

    if (!compact && target.depth_cm && target.depth_cm > 0) {
      const badge = `${Math.round(target.depth_cm)} см`;
      ctx.font = '700 8.5px JetBrains Mono, monospace';
      const tw = ctx.measureText(badge).width + 8;
      const rect = placer.placeAround(tx, ty, baseRad, tw, 14, 'bottom', isSelected);
      if (rect) {
        drawPill(ctx, rect, badge, {
          bg: 'rgba(15, 23, 42, 0.90)',
          border: 'rgba(226, 232, 240, 0.45)',
          textColor: '#F1F5F9',
          font: '700 8.5px JetBrains Mono, monospace',
          radius: 3,
        });
      }
    }
  } else if (target.kind === 'wet_snow') {
    // Crisp faceted polygon with deep cobalt-blue outline + snowflake + droplet accent
    drawFacetedPoly(7, 0.26, 0.6);
    ctx.fillStyle = 'rgba(37, 99, 235, 0.18)';
    ctx.fill();
    ctx.strokeStyle = isSelected ? '#93C5FD' : '#3B82F6';
    ctx.lineWidth = isSelected ? 2.2 : 1.7;
    ctx.stroke();

    const glyphR = Math.max(4.5, Math.min(7.5, baseRad * 0.34));
    drawVectorSnowflake(ctx, tx - glyphR * 0.45, ty, glyphR * 0.85, '#93C5FD', 1.2);
    drawVectorDroplet(ctx, tx + glyphR * 0.72, ty + 1, glyphR * 0.58, '#60A5FA', '#EFF6FF');

    if (!compact && target.depth_cm && target.depth_cm > 0) {
      const badge = `${Math.round(target.depth_cm)} см`;
      ctx.font = '700 8.5px JetBrains Mono, monospace';
      const tw = ctx.measureText(badge).width + 8;
      const rect = placer.placeAround(tx, ty, baseRad, tw, 14, 'bottom', isSelected);
      if (rect) {
        drawPill(ctx, rect, badge, {
          bg: 'rgba(15, 29, 58, 0.92)',
          border: 'rgba(96, 165, 250, 0.6)',
          textColor: '#BFDBFE',
          font: '700 8.5px JetBrains Mono, monospace',
          radius: 3,
        });
      }
    }
  } else if (target.kind === 'ice_patch') {
    // Crisp cyan diamond/crystal glyph with cleanly clipped diagonal ice hatching
    const dr = Math.max(compact ? 8 : 13, baseRad * 0.92);
    const traceDiamond = () => {
      ctx.beginPath();
      ctx.moveTo(tx, ty - dr);
      ctx.lineTo(tx + dr * 1.05, ty);
      ctx.lineTo(tx, ty + dr);
      ctx.lineTo(tx - dr * 1.05, ty);
      ctx.closePath();
    };

    traceDiamond();
    ctx.fillStyle = 'rgba(6, 182, 212, 0.22)';
    ctx.fill();

    // Clipped crisp diagonal ice hatching (does NOT leak outside diamond!)
    ctx.save();
    traceDiamond();
    ctx.clip();
    drawDiagonalHatch(
      ctx,
      tx - dr * 1.15,
      ty - dr * 1.05,
      dr * 2.3,
      dr * 2.1,
      5,
      'rgba(103, 232, 249, 0.50)',
      1
    );
    ctx.restore();

    // Re-trace crisp diamond outline AFTER restore (drawDiagonalHatch replaces current path)
    traceDiamond();
    ctx.strokeStyle = isSelected ? '#A5F3FC' : '#22D3EE';
    ctx.lineWidth = isSelected ? 2.4 : 1.8;
    ctx.stroke();

    // Crisp 4-point ice crystal star in center
    const cr = Math.max(3.5, Math.min(6, dr * 0.35));
    ctx.beginPath();
    ctx.moveTo(tx, ty - cr);
    ctx.lineTo(tx + cr * 0.35, ty - cr * 0.35);
    ctx.lineTo(tx + cr, ty);
    ctx.lineTo(tx + cr * 0.35, ty + cr * 0.35);
    ctx.lineTo(tx, ty + cr);
    ctx.lineTo(tx - cr * 0.35, ty + cr * 0.35);
    ctx.lineTo(tx - cr, ty);
    ctx.lineTo(tx - cr * 0.35, ty - cr * 0.35);
    ctx.closePath();
    ctx.fillStyle = '#ECFEFF';
    ctx.fill();

    if (!compact) {
      const badge = 'НАЛЕДЬ';
      ctx.font = '700 8.5px JetBrains Mono, monospace';
      const tw = ctx.measureText(badge).width + 8;
      const rect = placer.placeAround(tx, ty, dr, tw, 14, 'top', true);
      if (rect) {
        drawPill(ctx, rect, badge, {
          bg: 'rgba(8, 38, 52, 0.94)',
          border: '#22D3EE',
          textColor: '#A5F3FC',
          font: '700 8.5px JetBrains Mono, monospace',
          radius: 3,
        });
      }
    }
  } else if (target.kind === 'wet_hazard') {
    // Crisp blue wave/droplet contour inside a red/amber dashed «ОБЪЕЗД» safety frame
    const boxR = Math.max(compact ? 10 : 15, baseRad * 1.15);
    ctx.fillStyle = 'rgba(239, 68, 68, 0.08)';
    ctx.fillRect(tx - boxR, ty - boxR, boxR * 2, boxR * 2);
    ctx.strokeStyle = '#F87171';
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(tx - boxR, ty - boxR, boxR * 2, boxR * 2);
    ctx.setLineDash([]);

    // Organic puddle wave contour inside
    const pr = boxR * 0.68;
    ctx.beginPath();
    ctx.ellipse(tx, ty + 1, pr, pr * 0.72, -0.2, 0, Math.PI * 2);
    ctx.fillStyle = 'rgba(37, 99, 235, 0.42)';
    ctx.fill();
    ctx.strokeStyle = '#60A5FA';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Crisp wave + droplet accent
    drawVectorDroplet(ctx, tx, ty - 1, Math.max(3.8, pr * 0.48), '#3B82F6', '#DBEAFE');

    if (!compact) {
      const badge = 'ОБЪЕЗД · ЛУЖА';
      ctx.font = '700 8.5px JetBrains Mono, monospace';
      const tw = ctx.measureText(badge).width + 8;
      const rect = placer.placeAround(tx, ty, boxR, tw, 14, 'top', true);
      if (rect) {
        drawPill(ctx, rect, badge, {
          bg: 'rgba(69, 10, 10, 0.94)',
          border: '#F87171',
          textColor: '#FECACA',
          font: '700 8.5px JetBrains Mono, monospace',
          radius: 3,
        });
      }
    }
  } else if (target.kind === 'large_obstacle') {
    // Explicit crisp traffic cone OR backpack silhouette inside dashed «ОБЪЕЗД» safety frame
    const boxR = Math.max(compact ? 10 : 15, baseRad * 1.15);
    ctx.fillStyle = 'rgba(249, 115, 22, 0.10)';
    ctx.fillRect(tx - boxR, ty - boxR, boxR * 2, boxR * 2);
    ctx.strokeStyle = '#FB923C';
    ctx.lineWidth = 1.6;
    ctx.setLineDash([4, 3]);
    ctx.strokeRect(tx - boxR, ty - boxR, boxR * 2, boxR * 2);
    ctx.setLineDash([]);

    const isBackpack =
      siteId === 'campus_hall' || target.label.toLowerCase().includes('рюкзак');
    if (isBackpack) {
      drawVectorBackpack(ctx, tx, ty, boxR * 0.64);
    } else {
      drawVectorTrafficCone(ctx, tx, ty, boxR * 0.68);
    }

    if (!compact) {
      const badge = 'ОБЪЕЗД';
      ctx.font = '700 8.5px JetBrains Mono, monospace';
      const tw = ctx.measureText(badge).width + 8;
      const rect = placer.placeAround(tx, ty, boxR, tw, 14, 'top', true);
      if (rect) {
        drawPill(ctx, rect, badge, {
          bg: 'rgba(67, 20, 7, 0.94)',
          border: '#FB923C',
          textColor: '#FED7AA',
          font: '700 8.5px JetBrains Mono, monospace',
          radius: 3,
        });
      }
    }
  } else {
    // dry_trash: crisp amber geometric debris frame + scatter shards
    const r = Math.max(compact ? 6.5 : 10, baseRad * 0.88);
    ctx.beginPath();
    for (let i = 0; i < 6; i++) {
      const a = (i * Math.PI) / 3 + Math.PI / 6;
      const px = tx + Math.cos(a) * r;
      const py = ty + Math.sin(a) * r;
      if (i === 0) ctx.moveTo(px, py);
      else ctx.lineTo(px, py);
    }
    ctx.closePath();
    ctx.fillStyle = 'rgba(245, 158, 11, 0.14)';
    ctx.fill();
    ctx.strokeStyle = isSelected ? '#FDE68A' : '#FBBF24';
    ctx.lineWidth = 1.5;
    ctx.stroke();

    // Crisp geometric debris pieces inside
    ctx.fillStyle = '#FCD34D';
    ctx.fillRect(tx - r * 0.36, ty - r * 0.28, r * 0.32, r * 0.32);
    ctx.beginPath();
    ctx.moveTo(tx + r * 0.18, ty - r * 0.35);
    ctx.lineTo(tx + r * 0.44, ty + r * 0.18);
    ctx.lineTo(tx - r * 0.06, ty + r * 0.18);
    ctx.closePath();
    ctx.fill();
    ctx.fillStyle = '#F59E0B';
    ctx.fillRect(tx - r * 0.32, ty + r * 0.16, r * 0.24, r * 0.22);
  }

  // Camera / CV incident indicator pip when this target already has a captured incident record
  if (linkedIncident) {
    const pipX = tx + Math.max(8, baseRad * 0.72);
    const pipY = ty - Math.max(8, baseRad * 0.72);
    ctx.beginPath();
    ctx.arc(pipX, pipY, compact ? 3.5 : 4.8, 0, Math.PI * 2);
    ctx.fillStyle = '#08111B';
    ctx.fill();
    ctx.strokeStyle = '#22D3EE';
    ctx.lineWidth = 1.5;
    ctx.stroke();
    ctx.beginPath();
    ctx.arc(pipX, pipY, compact ? 1.5 : 2.1, 0, Math.PI * 2);
    ctx.fillStyle = '#22D3EE';
    ctx.fill();
  }

  ctx.restore();
}

/**
 * Draws Go2-style crisp circular incident pin for incidents that are standalone
 * (cleared targets or sensor_snow_fouled events), ensuring zero duplication with active targets.
 */
export function drawStandaloneIncidentPin(
  ctx: CanvasRenderingContext2D,
  inc: IncidentRecord,
  toScreen: ScreenFn,
  compact: boolean,
  isSelected: boolean,
  isHovered: boolean,
  pulse: number,
  placer: LabelPlacer
): void {
  const [ix, iy] = toScreen(inc.x, inc.y);
  const meta = INCIDENT_KIND_META[inc.kind as IncidentKind] ?? INCIDENT_KIND_META.dry_snow;
  const r = compact ? 5.5 : isSelected || isHovered ? 9.5 : 7.5;

  ctx.save();
  if (isSelected || inc.kind === 'ice_patch' || inc.kind === 'wet_hazard' || inc.kind === 'sensor_snow_fouled') {
    ctx.beginPath();
    ctx.arc(ix, iy, r + 4 + pulse * 3, 0, Math.PI * 2);
    ctx.fillStyle = `${meta.color}2A`;
    ctx.fill();
  }

  const isClearedAction =
    inc.action_taken === 'cleared_plow' ||
    inc.action_taken === 'cleared_blower' ||
    inc.action_taken === 'vacuumed' ||
    inc.action_taken === 'heater_cleared';
  const ringColor = isSelected ? '#22D3EE' : isClearedAction ? '#10B981' : meta.color;

  // Crisp Go2-style dual-ring node (emerald ring for cleared photo-incidents)
  ctx.beginPath();
  ctx.arc(ix, iy, r, 0, Math.PI * 2);
  ctx.fillStyle = '#08111B';
  ctx.fill();
  ctx.lineWidth = isSelected ? 2.6 : 2;
  ctx.strokeStyle = ringColor;
  ctx.stroke();

  ctx.beginPath();
  ctx.arc(ix, iy, r * 0.45, 0, Math.PI * 2);
  ctx.fillStyle = isClearedAction ? '#34D399' : meta.color;
  ctx.fill();

  if (!compact && (isSelected || isHovered || inc.kind === 'ice_patch' || inc.kind === 'wet_hazard' || inc.kind === 'sensor_snow_fouled')) {
    const label = `#${inc.id} ${meta.short}`;
    ctx.font = '700 9px JetBrains Mono, Inter, monospace';
    const tw = ctx.measureText(label).width + 10;
    const rect = placer.placeAround(ix, iy, r, tw, 15, 'top', isSelected || isHovered);
    if (rect) {
      drawPill(ctx, rect, label, {
        bg: isSelected ? 'rgba(6, 182, 212, 0.92)' : 'rgba(8, 17, 27, 0.92)',
        border: isSelected ? '#67E8F9' : `${meta.color}88`,
        textColor: isSelected ? '#08111B' : meta.color,
        font: '700 9px JetBrains Mono, Inter, monospace',
        radius: 3,
      });
    }
  }
  ctx.restore();
}

/**
 * Renders Stage 5 Deep Snow Hazards:
 * - `drift` (0.3-0.65 m): amber/violet faceted snow mound contour with topographic depth ring
 * - `wall` (>0.8 m / deep_snow_wall): bold red hazard zone, diagonal warning hatch, `!` triangle & warning label
 */
export function drawDeepSnowHazards(
  ctx: CanvasRenderingContext2D,
  hazards: DeepSnowHazard[],
  toScreen: ScreenFn,
  scale: number,
  compact: boolean,
  pulse: number,
  placer: LabelPlacer
): void {
  if (!hazards || hazards.length === 0) return;

  for (const h of hazards) {
    const [hx, hy] = toScreen(h.x, h.y);
    const rPx = Math.max(compact ? 10 : 18, h.radius_m * scale);
    const isWall = h.kind === 'wall' || h.depth_m >= 0.8;

    ctx.save();
    if (isWall) {
      // Bold red impassable snow wall hazard zone (> 0.8 m)
      const sides = 10;
      const buildWallPath = (radiusMult: number) => {
        ctx.beginPath();
        for (let i = 0; i < sides; i++) {
          const ang = (i * Math.PI * 2) / sides;
          const jitter = 0.86 + seededRand(h.id, i) * 0.24;
          const px = hx + Math.cos(ang) * rPx * radiusMult * jitter;
          const py = hy + Math.sin(ang) * rPx * radiusMult * jitter;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.closePath();
      };

      // Outer pulsing danger exclusion halo
      ctx.beginPath();
      ctx.arc(hx, hy, rPx * 1.18 + pulse * 3, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(248, 113, 113, ${(0.38 + pulse * 0.35).toFixed(2)})`;
      ctx.lineWidth = 1.6;
      ctx.setLineDash([5, 4]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Clipped red hazard body with warning diagonal hatching
      buildWallPath(1.0);
      ctx.fillStyle = `rgba(220, 38, 38, ${(0.22 + pulse * 0.10).toFixed(2)})`;
      ctx.fill();

      ctx.save();
      ctx.clip();
      drawDiagonalHatch(
        ctx,
        hx - rPx * 1.2,
        hy - rPx * 1.2,
        rPx * 2.4,
        rPx * 2.4,
        compact ? 6 : 8,
        'rgba(252, 165, 165, 0.28)',
        1.1
      );
      ctx.restore();

      // Thick red hazard border
      buildWallPath(1.0);
      ctx.strokeStyle = '#EF4444';
      ctx.lineWidth = compact ? 1.8 : 2.4;
      ctx.stroke();

      // Bold center warning triangle + exclamation mark
      const triR = compact ? 6 : 9;
      ctx.beginPath();
      ctx.moveTo(hx, hy - triR);
      ctx.lineTo(hx + triR * 0.92, hy + triR * 0.72);
      ctx.lineTo(hx - triR * 0.92, hy + triR * 0.72);
      ctx.closePath();
      ctx.fillStyle = '#EF4444';
      ctx.fill();
      ctx.strokeStyle = '#FEE2E2';
      ctx.lineWidth = 1.3;
      ctx.stroke();

      ctx.fillStyle = '#FFFFFF';
      ctx.font = compact ? '800 8px Inter, sans-serif' : '800 10px Inter, sans-serif';
      ctx.textAlign = 'center';
      ctx.textBaseline = 'middle';
      ctx.fillText('!', hx, hy + 1);

      if (!compact) {
        const badge = `ЗАВАЛ ${h.depth_m.toFixed(2)}м · СТОП`;
        const font = '700 8.5px JetBrains Mono, monospace';
        ctx.font = font;
        const tw = ctx.measureText(badge).width + 10;
        const rect = placer.placeAround(hx, hy, rPx * 1.05, tw, 15, 'top', true);
        if (rect) {
          drawPill(ctx, rect, badge, {
            bg: 'rgba(127, 29, 29, 0.95)',
            border: '#F87171',
            textColor: '#FEE2E2',
            font,
            radius: 3,
          });
        }
      }
    } else {
      // Deep snow drift (0.3-0.65 m): amber/violet faceted mound contour
      const sides = 12;
      const buildDriftPath = (radiusMult: number) => {
        ctx.beginPath();
        for (let i = 0; i < sides; i++) {
          const ang = (i * Math.PI * 2) / sides;
          const jitter = 0.84 + seededRand(h.id, i + 7) * 0.28;
          const px = hx + Math.cos(ang) * rPx * radiusMult * jitter;
          const py = hy + Math.sin(ang) * rPx * radiusMult * jitter;
          if (i === 0) ctx.moveTo(px, py);
          else ctx.lineTo(px, py);
        }
        ctx.closePath();
      };

      const grad = ctx.createRadialGradient(hx, hy, rPx * 0.1, hx, hy, rPx * 1.15);
      grad.addColorStop(0, 'rgba(168, 85, 247, 0.30)');
      grad.addColorStop(0.55, 'rgba(245, 158, 11, 0.18)');
      grad.addColorStop(1, 'rgba(245, 158, 11, 0.04)');

      buildDriftPath(1.0);
      ctx.fillStyle = grad;
      ctx.fill();
      ctx.strokeStyle = '#F59E0B';
      ctx.lineWidth = compact ? 1.3 : 1.8;
      ctx.setLineDash([5, 3]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Inner topographic violet contour ring indicating snow mound crest
      buildDriftPath(0.62);
      ctx.strokeStyle = 'rgba(192, 132, 252, 0.82)';
      ctx.lineWidth = compact ? 1.0 : 1.35;
      ctx.stroke();

      // Crisp snowflake crest icon
      drawVectorSnowflake(ctx, hx, hy, compact ? 4.5 : 6.2, '#FDE68A', compact ? 1.0 : 1.25);

      if (!compact) {
        const badge = `СУГРОБ ${h.depth_m.toFixed(2)}м`;
        const font = '700 8.5px JetBrains Mono, monospace';
        ctx.font = font;
        const tw = ctx.measureText(badge).width + 10;
        const rect = placer.placeAround(hx, hy, rPx * 1.02, tw, 15, 'top', true);
        if (rect) {
          drawPill(ctx, rect, badge, {
            bg: 'rgba(46, 16, 101, 0.92)',
            border: '#F59E0B',
            textColor: '#FDE68A',
            font,
            radius: 3,
          });
        }
      }
    }
    ctx.restore();
  }
}

/**
 * Renders all active Stage 5 crowd pedestrians with:
 * - Dashed 1.4 m safety stop ring (red pulsing when robot <= 1.6 m, amber otherwise)
 * - 2.5–4.0 m social slowdown hint halo when robot is nearby (<= 5.0 m)
 * - Crisp top-down human silhouette + collision-free distance/ID pill
 */
export function drawCrowdPedestrians(
  ctx: CanvasRenderingContext2D,
  pedestrians: PedestrianTelemetry[],
  robotPose: RobotPose,
  toScreen: ScreenFn,
  scale: number,
  compact: boolean,
  now: number,
  pulse: number,
  placer: LabelPlacer
): void {
  if (!pedestrians || pedestrians.length === 0) return;

  const [rx, ry] = toScreen(robotPose.x, robotPose.y);

  for (const ped of pedestrians) {
    if (ped.active === false) continue;
    const [px, py] = toScreen(ped.x, ped.y);
    const distM =
      ped.distance_m !== null && Number.isFinite(ped.distance_m)
        ? ped.distance_m
        : Math.hypot(ped.x - robotPose.x, ped.y - robotPose.y);
    const inStopZone = distM <= 1.6;
    const inSocialZone = distM <= 4.5;

    ctx.save();

    // 1. Social slowdown hint ring (2.5–4.0 m envelope -> 3.0 m ring) when robot is nearby
    if (inSocialZone) {
      const socialR = Math.max(compact ? 22 : 34, 3.0 * scale);
      ctx.beginPath();
      ctx.arc(px, py, socialR, 0, Math.PI * 2);
      ctx.fillStyle = inStopZone ? 'rgba(239, 68, 68, 0.05)' : 'rgba(251, 191, 36, 0.055)';
      ctx.fill();
      ctx.strokeStyle = inStopZone ? 'rgba(248, 113, 113, 0.42)' : 'rgba(251, 191, 36, 0.42)';
      ctx.lineWidth = 1.1;
      ctx.setLineDash([6, 5]);
      ctx.stroke();
      ctx.setLineDash([]);

      // Subtle live proximity line from robot to nearby pedestrian
      if (!compact && distM <= 4.0) {
        ctx.beginPath();
        ctx.moveTo(rx, ry);
        ctx.lineTo(px, py);
        ctx.strokeStyle = inStopZone ? 'rgba(248, 113, 113, 0.55)' : 'rgba(251, 191, 36, 0.35)';
        ctx.lineWidth = 1;
        ctx.setLineDash([3, 4]);
        ctx.stroke();
        ctx.setLineDash([]);
      }
    }

    // 2. Dashed 1.4 m safety stop ring around every active pedestrian
    const stopR = Math.max(compact ? 11 : 17, 1.4 * scale);
    ctx.beginPath();
    ctx.arc(px, py, stopR, 0, Math.PI * 2);
    ctx.fillStyle = inStopZone
      ? `rgba(239, 68, 68, ${(0.16 + pulse * 0.14).toFixed(2)})`
      : 'rgba(245, 158, 11, 0.10)';
    ctx.fill();
    ctx.strokeStyle = inStopZone ? '#F87171' : '#FBBF24';
    ctx.lineWidth = inStopZone ? 2.0 : 1.4;
    ctx.setLineDash([5, 4]);
    ctx.stroke();
    ctx.setLineDash([]);

    if (inStopZone) {
      const expandR = stopR * (0.7 + ((now % 1300) / 1300) * 0.45);
      const expandAlpha = 1 - (now % 1300) / 1300;
      ctx.beginPath();
      ctx.arc(px, py, expandR, 0, Math.PI * 2);
      ctx.strokeStyle = `rgba(239, 68, 68, ${(expandAlpha * 0.65).toFixed(2)})`;
      ctx.lineWidth = 1.3;
      ctx.stroke();
    }

    // 3. Crisp top-down pedestrian silhouette (shoulders + head + facing chevron)
    const yawRad = (-ped.yaw_deg * Math.PI) / 180;
    const bodyR = compact ? 4.2 : 6.2;
    ctx.save();
    ctx.translate(px, py);
    ctx.rotate(yawRad);

    // Shoulders capsule
    ctx.fillStyle = inStopZone ? '#EF4444' : '#F59E0B';
    ctx.strokeStyle = '#08111B';
    ctx.lineWidth = 1.4;
    ctx.beginPath();
    ctx.ellipse(0, 0, bodyR * 0.65, bodyR * 1.15, 0, 0, Math.PI * 2);
    ctx.fill();
    ctx.stroke();

    // Head dot
    ctx.beginPath();
    ctx.arc(bodyR * 0.12, 0, bodyR * 0.56, 0, Math.PI * 2);
    ctx.fillStyle = '#FEF3C7';
    ctx.fill();
    ctx.strokeStyle = '#08111B';
    ctx.lineWidth = 1.1;
    ctx.stroke();

    // Facing direction pip
    ctx.beginPath();
    ctx.moveTo(bodyR * 1.15, 0);
    ctx.lineTo(bodyR * 0.65, -bodyR * 0.38);
    ctx.lineTo(bodyR * 0.65, bodyR * 0.38);
    ctx.closePath();
    ctx.fillStyle = inStopZone ? '#FECACA' : '#FDE68A';
    ctx.fill();
    ctx.restore();

    // 4. Compact collision-free pedestrian pill
    if (!compact) {
      const label = inSocialZone
        ? `${ped.id} · ${distM.toFixed(1)}м`
        : `${ped.id} (1.4м)`;
      const font = '700 8.5px JetBrains Mono, monospace';
      ctx.font = font;
      const tw = ctx.measureText(label).width + 8;
      const rect = placer.placeAround(px, py, Math.max(10, bodyR + 5), tw, 14, 'top', inStopZone);
      if (rect) {
        drawPill(ctx, rect, label, {
          bg: inStopZone ? 'rgba(127, 29, 29, 0.94)' : 'rgba(69, 26, 3, 0.90)',
          border: inStopZone ? '#F87171' : '#F59E0B',
          textColor: inStopZone ? '#FEE2E2' : '#FEF3C7',
          font,
          radius: 3,
        });
      }
    }

    ctx.restore();
  }
}

/**
 * Draws CleanBot S1:
 * - Forward FOV camera / headlight cone
 * - Safe chute discharge vector / deflection arrow (highlighted amber/cyan when chute_safety_override=true)
 * - Animated dashed snowflake ejection stream when robot.auger_active === true
 * - Crisp 3-module top-down silhouette (Black DriveBase + 4 wheels + E-STOP dot, Red PerceptionDeck + LiDAR puck, Violet Front CleaningAttachment)
 */
export function drawCleanBotRobot(
  ctx: CanvasRenderingContext2D,
  telemetry: TelemetryFrame,
  toScreen: ScreenFn,
  scale: number,
  lighting: LightingPreset,
  compact: boolean,
  now: number,
  pulse: number,
  placer?: LabelPlacer
): void {
  const [rx, ry] = toScreen(telemetry.robot.pose.x, telemetry.robot.pose.y);
  const headingCanvasRad = (-telemetry.robot.pose.yaw_deg * Math.PI) / 180;
  // Preserve true 1.42 x 0.92 m robot proportions with crisp minimum pixel legibility
  const robotLen = Math.max(compact ? 16 : 24, 1.42 * scale);
  const robotW = Math.max(compact ? 11 : 16, 0.92 * scale);
  const isSnowModule = telemetry.attachment_type === 'snow_plow_auger';
  const chuteOverride = Boolean(telemetry.robot.chute_safety_override);
  const showSnowEjection =
    isSnowModule &&
    telemetry.robot.auger_active === true &&
    !telemetry.robot.docked &&
    !telemetry.robot.estop_active;
  const showChuteVector =
    isSnowModule &&
    !telemetry.robot.docked &&
    !telemetry.robot.estop_active &&
    (chuteOverride || showSnowEjection || telemetry.robot.cleaning_mode !== 'idle');
  const chuteRad = (-telemetry.robot.chute_angle_deg * Math.PI) / 180;
  const chuteOriginLocalX = robotLen * 0.32;
  const throwLen = Math.max(compact ? 24 : 38, (chuteOverride ? 3.6 : 3.3) * scale);

  ctx.save();
  ctx.translate(rx, ry);
  ctx.rotate(headingCanvasRad);

  // 1. Forward FOV Camera / Headlight Cone
  const fovLen = Math.max(compact ? 24 : 38, (lighting === 'night' ? 4.4 : 3.2) * scale);
  const fovHalf = (27 * Math.PI) / 180;
  const fovGrad = ctx.createRadialGradient(robotLen * 0.25, 0, 3, robotLen * 0.25, 0, fovLen);
  if (lighting === 'night' || lighting === 'dusk') {
    fovGrad.addColorStop(0, 'rgba(224, 242, 254, 0.34)');
    fovGrad.addColorStop(0.55, 'rgba(56, 189, 248, 0.14)');
    fovGrad.addColorStop(1, 'rgba(56, 189, 248, 0.0)');
  } else {
    fovGrad.addColorStop(0, 'rgba(34, 211, 238, 0.26)');
    fovGrad.addColorStop(0.6, 'rgba(34, 211, 238, 0.08)');
    fovGrad.addColorStop(1, 'rgba(34, 211, 238, 0.0)');
  }
  ctx.beginPath();
  ctx.moveTo(robotLen * 0.22, 0);
  ctx.arc(robotLen * 0.22, 0, fovLen, -fovHalf, fovHalf);
  ctx.closePath();
  ctx.fillStyle = fovGrad;
  ctx.fill();

  // 2. Safe Chute Discharge Vector / Deflection Arrow & Animated Snowflake Ejection Stream
  if (showChuteVector) {
    ctx.save();
    ctx.translate(chuteOriginLocalX, 0);

    // Subtle curved deflection indicator arc when chute_safety_override is active
    if (chuteOverride) {
      ctx.save();
      ctx.strokeStyle = `rgba(245, 158, 11, ${(0.55 + pulse * 0.35).toFixed(2)})`;
      ctx.lineWidth = compact ? 1.2 : 1.7;
      ctx.setLineDash([3, 3]);
      ctx.beginPath();
      const arcR = Math.max(12, robotLen * 0.56);
      const startA = chuteRad >= 0 ? 0 : chuteRad;
      const endA = chuteRad >= 0 ? chuteRad : 0;
      ctx.arc(0, 0, arcR, startA, endA);
      ctx.stroke();
      ctx.setLineDash([]);
      ctx.restore();
    }

    ctx.rotate(chuteRad);

    if (chuteOverride) {
      // Highlighted Amber/Cyan Safe Deflection Arrow pointing away from pedestrians
      const dashOffset = -(now / 22) % 18;
      ctx.save();
      ctx.lineCap = 'round';
      ctx.shadowColor = 'rgba(245, 158, 11, 0.65)';
      ctx.shadowBlur = 9;
      ctx.strokeStyle = '#F59E0B';
      ctx.lineWidth = compact ? 2.6 : 3.6;
      ctx.beginPath();
      ctx.moveTo(3, 0);
      ctx.lineTo(throwLen - 3, 0);
      ctx.stroke();

      ctx.shadowBlur = 0;
      ctx.strokeStyle = '#22D3EE';
      ctx.lineWidth = compact ? 1.3 : 1.8;
      ctx.setLineDash([6, 4]);
      ctx.lineDashOffset = dashOffset;
      ctx.beginPath();
      ctx.moveTo(3, 0);
      ctx.lineTo(throwLen - 2, 0);
      ctx.stroke();
      ctx.setLineDash([]);

      // Bold dual-tone arrowhead
      ctx.beginPath();
      ctx.moveTo(throwLen + 3, 0);
      ctx.lineTo(throwLen - 7, -5.2);
      ctx.lineTo(throwLen - 4.5, 0);
      ctx.lineTo(throwLen - 7, 5.2);
      ctx.closePath();
      ctx.fillStyle = '#F59E0B';
      ctx.fill();
      ctx.strokeStyle = '#67E8F9';
      ctx.lineWidth = 1.1;
      ctx.stroke();
      ctx.restore();
    } else if (!showSnowEjection) {
      // Subtle standby aiming vector when snow mode selected (stationary / interlocked)
      const aimLen = throwLen * 0.62;
      ctx.strokeStyle = 'rgba(125, 211, 252, 0.45)';
      ctx.lineWidth = 1.2;
      ctx.setLineDash([4, 4]);
      ctx.beginPath();
      ctx.moveTo(3, 0);
      ctx.lineTo(aimLen, 0);
      ctx.stroke();
      ctx.setLineDash([]);

      ctx.strokeStyle = 'rgba(125, 211, 252, 0.65)';
      ctx.lineWidth = 1.2;
      ctx.beginPath();
      ctx.moveTo(aimLen - 4.5, -2.8);
      ctx.lineTo(aimLen, 0);
      ctx.lineTo(aimLen - 4.5, 2.8);
      ctx.stroke();
    }

    if (showSnowEjection) {
      const streamAngles = [-0.18, 0, 0.18];
      const dashOffset = -(now / 26) % 18;

      // Three clean animated dashed streamlines
      ctx.lineCap = 'round';
      streamAngles.forEach((ang, idx) => {
        const isCenter = idx === 1;
        const len = isCenter ? throwLen : throwLen * 0.88;
        ctx.strokeStyle = chuteOverride
          ? isCenter
            ? 'rgba(103, 232, 249, 0.92)'
            : 'rgba(251, 191, 36, 0.55)'
          : isCenter
            ? 'rgba(224, 242, 254, 0.86)'
            : 'rgba(125, 211, 252, 0.46)';
        ctx.lineWidth = isCenter ? (compact ? 1.2 : 1.55) : compact ? 0.85 : 1.05;
        ctx.setLineDash(isCenter ? [4, 4] : [3, 5]);
        ctx.lineDashOffset = isCenter ? dashOffset : dashOffset * 0.85;
        ctx.beginPath();
        ctx.moveTo(2, 0);
        ctx.lineTo(Math.cos(ang) * len, Math.sin(ang) * len);
        ctx.stroke();
      });
      ctx.setLineDash([]);

      if (!chuteOverride) {
        // Crisp direction chevron at the tip of the center ejection line
        const tipX = throwLen;
        ctx.strokeStyle = 'rgba(224, 242, 254, 0.90)';
        ctx.lineWidth = compact ? 1.1 : 1.4;
        ctx.beginPath();
        ctx.moveTo(tipX - 5, -3.2);
        ctx.lineTo(tipX, 0);
        ctx.lineTo(tipX - 5, 3.2);
        ctx.stroke();
      }

      // Animated flying snowflakes + fine ice crystals drifting outward along the ejection stream
      const flakeCount = compact ? 3 : 5;
      for (let i = 0; i < flakeCount; i++) {
        const phase = ((now / 720) + i / flakeCount) % 1;
        const dist = throwLen * (0.16 + phase * 0.80);
        const spreadSign = i % 2 === 0 ? 1 : -1;
        const spreadFactor = i === 0 ? 0 : (0.06 + (i % 3) * 0.05) * spreadSign;
        const fx = Math.cos(spreadFactor) * dist;
        const fy = Math.sin(spreadFactor) * dist + Math.sin(phase * Math.PI * 2 + i) * 1.4;
        const alpha = Math.max(0.18, Math.sin(phase * Math.PI));
        const flakeR = compact ? 2.1 : 2.8 + (1 - phase) * 1.3;

        ctx.save();
        ctx.globalAlpha = alpha * 0.92;
        drawVectorSnowflake(
          ctx,
          fx,
          fy,
          flakeR,
          chuteOverride ? '#FEF08A' : i % 2 === 0 ? '#F0F9FF' : '#BAE6FD',
          compact ? 0.85 : 1.05
        );
        ctx.restore();
      }

      // Fine flying snow spray dots interspersed along the dashed stream
      const dotCount = compact ? 4 : 7;
      for (let j = 0; j < dotCount; j++) {
        const dp = ((now / 520) + j / dotCount + 0.13) % 1;
        const dd = throwLen * (0.12 + dp * 0.84);
        const da = ((j % 5) - 2) * 0.075;
        const dx = Math.cos(da) * dd;
        const dy = Math.sin(da) * dd;
        ctx.fillStyle = chuteOverride
          ? `rgba(103, 232, 249, ${(Math.sin(dp * Math.PI) * 0.82).toFixed(2)})`
          : `rgba(224, 242, 254, ${(Math.sin(dp * Math.PI) * 0.78).toFixed(2)})`;
        ctx.beginPath();
        ctx.arc(dx, dy, compact ? 0.9 : 1.25, 0, Math.PI * 2);
        ctx.fill();
      }
    }

    ctx.restore();
  }

  // 3. Localization / Interlock Status Ring
  ctx.beginPath();
  ctx.arc(0, 0, robotLen * 0.68, 0, Math.PI * 2);
  ctx.strokeStyle = telemetry.robot.estop_active
    ? '#EF4444'
    : telemetry.robot.modules.perception_snow_fouled
      ? `rgba(244, 63, 94, ${0.55 + pulse * 0.4})`
      : telemetry.robot.modules.attachment_active
        ? `rgba(167, 139, 250, ${0.48 + pulse * 0.35})`
        : `rgba(34, 211, 238, ${0.38 + pulse * 0.3})`;
  ctx.lineWidth = 1.6;
  ctx.stroke();

  // 4. Module 1: Black 4WD DriveBase + 4 Treaded Wheels + Rear E-STOP dot
  const baseX = -robotLen * 0.48;
  const baseL = robotLen * 0.68;
  const baseW = robotW * 0.76;

  // 4 Rugged Wheels
  const wheelL = robotLen * 0.25;
  const wheelW = Math.max(2.6, robotW * 0.17);
  ctx.fillStyle = '#0B111D';
  ctx.strokeStyle = '#64748B';
  ctx.lineWidth = 0.8;
  const wheelPositions: Array<[number, number]> = [
    [-robotLen * 0.42, -robotW * 0.50],
    [-robotLen * 0.04, -robotW * 0.50],
    [-robotLen * 0.42, robotW * 0.50 - wheelW],
    [-robotLen * 0.04, robotW * 0.50 - wheelW],
  ];
  for (const [wx, wy] of wheelPositions) {
    ctx.beginPath();
    ctx.roundRect(wx, wy, wheelL, wheelW, 1.5);
    ctx.fill();
    ctx.stroke();
  }

  // Aluminum-trimmed dark chassis
  ctx.fillStyle = '#182234';
  ctx.strokeStyle = '#94A3B8';
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.roundRect(baseX, -baseW / 2, baseL, baseW, 3);
  ctx.fill();
  ctx.stroke();

  // Visible yellow/red E-STOP mushroom dot at rear left corner (matching concept_render_proto.jpg)
  ctx.beginPath();
  ctx.arc(baseX + 3.2, -baseW * 0.28, Math.max(1.8, robotW * 0.09), 0, Math.PI * 2);
  ctx.fillStyle = '#FACC15';
  ctx.fill();
  ctx.beginPath();
  ctx.arc(baseX + 3.2, -baseW * 0.28, Math.max(1.1, robotW * 0.055), 0, Math.PI * 2);
  ctx.fillStyle = '#EF4444';
  ctx.fill();

  // 5. Module 2: Red PerceptionDeck on Top + 360° Cyan LiDAR Puck + Heated Front Optics
  const percX = -robotLen * 0.30;
  const percL = robotLen * 0.44;
  const percW = robotW * 0.52;
  ctx.fillStyle = telemetry.robot.modules.perception_snow_fouled ? '#E11D48' : '#DC2626';
  ctx.strokeStyle = telemetry.resources.sensor_heater_active ? '#FBBF24' : '#FCA5A5';
  ctx.lineWidth = telemetry.resources.sensor_heater_active ? 1.5 : 1;
  ctx.beginPath();
  ctx.roundRect(percX, -percW / 2, percL, percW, 2.5);
  ctx.fill();
  ctx.stroke();

  // 360 LiDAR puck
  ctx.beginPath();
  ctx.arc(percX + percL * 0.58, 0, Math.max(2.4, robotW * 0.14), 0, Math.PI * 2);
  ctx.fillStyle = '#08111B';
  ctx.fill();
  ctx.strokeStyle = '#22D3EE';
  ctx.lineWidth = 1.3;
  ctx.stroke();
  ctx.beginPath();
  ctx.arc(percX + percL * 0.58, 0, Math.max(1.1, robotW * 0.06), 0, Math.PI * 2);
  ctx.fillStyle = '#67E8F9';
  ctx.fill();

  // 6. Module 3: Violet Front CleaningAttachment
  const attX = robotLen * 0.20;
  const attL = robotLen * 0.30;
  const attW = isSnowModule ? robotW * 1.06 : robotW * 0.88;
  ctx.fillStyle = telemetry.robot.modules.attachment_active ? '#8B5CF6' : '#6D28D9';
  ctx.strokeStyle = '#DDD6FE';
  ctx.lineWidth = 1.3;
  ctx.beginPath();
  ctx.roundRect(attX, -attW / 2, attL, attW, [1.5, 3, 3, 1.5]);
  ctx.fill();
  ctx.stroke();

  if (isSnowModule) {
    // Snow plow cutting edge + auger bar lines + twin LED headlight pips
    ctx.strokeStyle = 'rgba(221, 214, 254, 0.72)';
    ctx.lineWidth = 1;
    ctx.beginPath();
    ctx.moveTo(attX + attL * 0.55, -attW * 0.42);
    ctx.lineTo(attX + attL * 0.55, attW * 0.42);
    ctx.stroke();

    // Twin front LED headlight pips
    ctx.fillStyle = '#FEF9C3';
    ctx.fillRect(attX + attL - 1.5, -attW * 0.36, 2, 2);
    ctx.fillRect(attX + attL - 1.5, attW * 0.36 - 2, 2, 2);

    // Chute nozzle turret dot
    ctx.beginPath();
    ctx.arc(attX + attL * 0.38, 0, Math.max(2, robotW * 0.1), 0, Math.PI * 2);
    ctx.fillStyle = '#C4B5FD';
    ctx.fill();
  } else if (telemetry.robot.brushes_active) {
    // Spinning side brushes for indoor_vacuum
    const spin = (now / 150) % (Math.PI * 2);
    ctx.strokeStyle = '#DDD6FE';
    ctx.lineWidth = 1.3;
    for (const side of [-1, 1]) {
      ctx.beginPath();
      ctx.arc(
        attX + attL * 0.65,
        side * attW * 0.38,
        Math.max(3, robotW * 0.18),
        spin,
        spin + Math.PI * 1.35
      );
      ctx.stroke();
    }
  }

  // Crisp white nose heading chevron
  ctx.beginPath();
  ctx.moveTo(attX + attL + 5.5, 0);
  ctx.lineTo(attX + attL + 0.5, -3.5);
  ctx.lineTo(attX + attL + 0.5, 3.5);
  ctx.closePath();
  ctx.fillStyle = '#FFFFFF';
  ctx.fill();

  ctx.restore();

  // Compact upright chute label in screen space (auto-deflect OR active snow ejection)
  if ((showSnowEjection || chuteOverride) && !compact) {
    const chuteScreenX = rx + Math.cos(headingCanvasRad) * chuteOriginLocalX;
    const chuteScreenY = ry + Math.sin(headingCanvasRad) * chuteOriginLocalX;
    const worldThrowRad = headingCanvasRad + chuteRad;
    const labelAnchorX = chuteScreenX + Math.cos(worldThrowRad) * (throwLen + 12);
    const labelAnchorY = chuteScreenY + Math.sin(worldThrowRad) * (throwLen + 12);

    ctx.save();
    const chuteDeg = Math.round(telemetry.robot.chute_angle_deg);
    const degStr = chuteDeg >= 0 ? `+${chuteDeg}°` : `${chuteDeg}°`;
    const labelText = chuteOverride ? `АВТООТВОРОТ ${degStr}` : `Выброс ${degStr}`;
    const font = '700 8.5px Inter, JetBrains Mono, sans-serif';
    ctx.font = font;
    const tw = ctx.measureText(labelText).width + 10;
    const th = 14;
    const idealRect: Rect2D = {
      x: labelAnchorX - tw / 2,
      y: labelAnchorY - th / 2,
      w: tw,
      h: th,
    };
    const placedRect = placer
      ? (placer.placeFirst(
          [
            idealRect,
            { x: chuteScreenX + Math.cos(worldThrowRad) * (throwLen * 0.65) - tw / 2, y: chuteScreenY + Math.sin(worldThrowRad) * (throwLen * 0.65) - th - 6, w: tw, h: th },
            { x: chuteScreenX + Math.cos(worldThrowRad) * (throwLen * 0.65) - tw / 2, y: chuteScreenY + Math.sin(worldThrowRad) * (throwLen * 0.65) + 6, w: tw, h: th },
          ],
          2,
          false
        ) ?? idealRect)
      : idealRect;

    drawPill(ctx, placedRect, labelText, {
      bg: chuteOverride ? 'rgba(69, 26, 3, 0.94)' : 'rgba(8, 17, 27, 0.88)',
      border: chuteOverride ? '#F59E0B' : 'rgba(125, 211, 252, 0.55)',
      textColor: chuteOverride ? '#FEF08A' : '#E0F2FE',
      font,
      radius: 3,
    });
    ctx.restore();
  }
}
