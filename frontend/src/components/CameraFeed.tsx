import React, { useEffect, useRef, useState } from 'react';
import {
  Camera,
  Eye,
  EyeOff,
  Flame,
  Maximize2,
  OctagonAlert,
  RefreshCw,
  ShieldAlert,
} from 'lucide-react';
import { CAMERA_ROLE_META, CAMERA_ROLE_ORDER } from '../constants/cleaner';
import { useApp } from '../context/AppContext';
import type { CameraRole } from '../types/api';

const BLANK_GIF =
  'data:image/gif;base64,R0lGODlhAQABAIAAAAAAAP///yH5BAEAAAAALAAAAAABAAEAAAIBRAA7';

interface CameraFeedProps {
  compact?: boolean;
  className?: string;
}

export const CameraFeed: React.FC<CameraFeedProps> = ({ compact = false, className = '' }) => {
  const { telemetry, systemStatus, wsTelemetryConnected, activeCamera, switchCamera, setLightbox } = useApp();
  const [overlay, setOverlay] = useState(true);
  // Default to chained double-buffered latest.jpg so Chrome never leaks MJPEG sockets or renders broken icons
  const [transport, setTransport] = useState<'jpg' | 'mjpeg'>('jpg');
  const [displaySrc, setDisplaySrc] = useState<string | null>(null);
  const [frameFailed, setFrameFailed] = useState(false);
  const [retrySeed, setRetrySeed] = useState(0);

  const cameraRole: CameraRole = activeCamera;
  const mjpegRef = useRef<HTMLImageElement | null>(null);
  const sidRef = useRef<string>(`${Date.now()}-${Math.random().toString(36).slice(2, 6)}`);
  const overlayParam = overlay ? '1' : '0';

  const handleSelectCamera = (cam: CameraRole) => {
    setFrameFailed(false);
    setRetrySeed((k) => k + 1);
    void switchCamera(cam);
  };

  // Safe double-buffered JPG polling
  useEffect(() => {
    if (transport !== 'jpg') return;
    let cancelled = false;
    let timerId: number | null = null;
    let seq = 0;
    let errors = 0;
    let activeImg: HTMLImageElement | null = null;
    const intervalMs = compact ? 600 : systemStatus.active_mode === 'isaac' ? 160 : 240;

    const loadNext = () => {
      if (cancelled) return;
      seq += 1;
      const url = `/api/v1/camera/latest.jpg?overlay=${overlayParam}&camera=${cameraRole}&t=${Date.now()}_${seq}`;
      const loader = new Image();
      activeImg = loader;

      loader.onload = () => {
        if (cancelled) return;
        errors = 0;
        setDisplaySrc(url);
        setFrameFailed(false);
        timerId = window.setTimeout(loadNext, intervalMs);
      };

      loader.onerror = () => {
        if (cancelled) return;
        errors += 1;
        if (errors >= 2) {
          setFrameFailed(true);
        }
        timerId = window.setTimeout(loadNext, 1600);
      };

      loader.src = url;
    };

    loadNext();

    return () => {
      cancelled = true;
      if (timerId !== null) window.clearTimeout(timerId);
      if (activeImg) {
        activeImg.onload = null;
        activeImg.onerror = null;
        activeImg.src = BLANK_GIF;
        activeImg = null;
      }
    };
  }, [cameraRole, compact, overlayParam, retrySeed, systemStatus.active_mode, transport]);

  // Clean MJPEG teardown
  useEffect(() => {
    if (transport !== 'mjpeg') return;
    const el = mjpegRef.current;
    return () => {
      if (el) el.src = BLANK_GIF;
    };
  }, [cameraRole, overlayParam, retrySeed, transport]);

  const mjpegUrl = `/api/v1/camera/stream?overlay=${overlayParam}&camera=${cameraRole}&sid=${sidRef.current}_${retrySeed}`;
  const occlusion = Math.round(telemetry.resources.sensor_occlusion_pct);
  const cvOcclusion = Math.round(telemetry.cv.sensor_occlusion_pct);
  const fouled = telemetry.robot.modules.perception_snow_fouled || occlusion >= 45;
  const watchdogOk = telemetry.robot.watchdog_ok;
  const watchdogAgeMs = Math.round(telemetry.robot.watchdog_age_ms);
  const isIsaacMode = systemStatus.active_mode === 'isaac';
  const isLiveRtx =
    isIsaacMode &&
    systemStatus.isaac_connected &&
    (wsTelemetryConnected ? telemetry.robot.camera_live_rtx : systemStatus.camera_live_rtx);
  const cvBackendRaw =
    telemetry.cv.backend_active ||
    telemetry.cv.engine ||
    systemStatus.cv_backend_active ||
    'opencv_pixel_v1';
  const isOnnxActive = cvBackendRaw.toLowerCase().includes('onnx');

  const handleOpenFullscreen = () => {
    const ts = Date.now();
    setLightbox({
      title: `Камера CleanBot S1 (${CAMERA_ROLE_META[cameraRole].ru})`,
      subtitle: `${telemetry.mission_state_ru} • Освещение: ${telemetry.lighting}`,
      beforeUrl: `/api/v1/camera/latest.jpg?overlay=0&camera=${cameraRole}&t=${ts}`,
      annotatedUrl: `/api/v1/camera/latest.jpg?overlay=1&camera=${cameraRole}&t=${ts}`,
      initialTab: overlay ? 'annotated' : 'before',
      metadata: [
        {
          label: 'Камера',
          value: CAMERA_ROLE_META[cameraRole].ru,
        },
        {
          label: 'Позиция',
          value: `X=${telemetry.robot.pose.x.toFixed(2)} Y=${telemetry.robot.pose.y.toFixed(2)} м`,
        },
        { label: 'Залепление оптики', value: `${cvOcclusion}%` },
        { label: 'Чистота CV', value: `${Math.round(telemetry.cv.last_cleanliness_score)}%` },
        { label: 'CV-движок', value: isOnnxActive ? 'ONNX YOLO' : 'OpenCV CPU' },
      ],
    });
  };

  return (
    <div
      className={`relative rounded-xl overflow-hidden bg-[#050912] border border-slate-800/90 flex flex-col ${className}`}
    >
      {/* Camera Top HUD */}
      <div className="px-3 py-2 bg-[#0C1425]/95 border-b border-slate-800/80 flex items-center justify-between gap-2 flex-wrap">
        <div className="flex items-center gap-2 min-w-0">
          <Camera className="w-3.5 h-3.5 text-cyan-400 shrink-0" />
          {/* 4-Camera Switcher: Front / Left / Right / Floor */}
          <div
            className="inline-flex rounded-lg bg-slate-900 p-0.5 border border-slate-700/80"
            role="group"
            aria-label="Переключение 4 камер робота"
          >
            {CAMERA_ROLE_ORDER.map((cam) => (
              <button
                key={cam}
                type="button"
                onClick={() => handleSelectCamera(cam)}
                title={CAMERA_ROLE_META[cam].ru}
                className={`px-2 py-0.5 rounded-md text-[11px] font-semibold transition-colors whitespace-nowrap ${
                  cameraRole === cam
                    ? 'bg-cyan-600 text-white'
                    : 'text-slate-400 hover:text-slate-200'
                }`}
              >
                {CAMERA_ROLE_META[cam].short}
              </button>
            ))}
          </div>

          <span
            className={`hidden sm:inline-flex items-center gap-1 px-2 py-0.5 rounded-md text-[10px] font-bold border whitespace-nowrap ${
              isLiveRtx
                ? 'bg-emerald-500/15 border-emerald-400/45 text-emerald-200'
                : 'bg-amber-500/15 border-amber-400/40 text-amber-200'
            }`}
          >
            <span
              className={`w-1.5 h-1.5 rounded-full ${
                isLiveRtx ? 'bg-emerald-400 animate-pulse' : 'bg-amber-400'
              }`}
            />
            {isLiveRtx
              ? 'ISAAC 3D · LIVE'
              : isIsaacMode
                ? 'ОЖИДАНИЕ RTX :8765'
                : 'MOCK CV · STREAM'}
          </span>
        </div>

        <div className="flex items-center gap-1.5 shrink-0">
          {!compact && (
            <button
              type="button"
              onClick={() => {
                setFrameFailed(false);
                setTransport((m) => (m === 'jpg' ? 'mjpeg' : 'jpg'));
                setRetrySeed((k) => k + 1);
              }}
              title="Переключить режим видеопотока (JPG / MJPEG stream)"
              className="px-2 py-1 rounded-md border border-slate-700 bg-slate-800/80 hover:bg-slate-700 text-[10px] font-mono text-slate-300"
            >
              {transport === 'jpg' ? 'JPG' : 'MJPEG'}
            </button>
          )}

          <button
            type="button"
            onClick={() => {
              setOverlay((v) => !v);
              setFrameFailed(false);
            }}
            className={`inline-flex items-center gap-1 px-2 py-1 rounded-md border text-[11px] font-medium transition-colors ${
              overlay
                ? 'bg-cyan-500/15 border-cyan-400/40 text-cyan-200'
                : 'bg-slate-800/80 border-slate-700 text-slate-400 hover:text-slate-200'
            }`}
          >
            {overlay ? <Eye className="w-3 h-3" /> : <EyeOff className="w-3 h-3" />}
            <span>CV {overlay ? 'ВКЛ' : 'ВЫКЛ'}</span>
          </button>

          {!compact && (
            <button
              type="button"
              onClick={handleOpenFullscreen}
              className="p-1 rounded-md bg-slate-800/80 hover:bg-slate-700 border border-slate-700 text-slate-300"
              title="Открыть кадр на весь экран"
            >
              <Maximize2 className="w-3.5 h-3.5" />
            </button>
          )}
        </div>
      </div>

      {/* Viewport */}
      <div className="relative w-full bg-[#04070F] flex items-center justify-center overflow-hidden aspect-[16/9]">
        {transport === 'mjpeg' && !frameFailed ? (
          <img
            ref={mjpegRef}
            key={`mjpeg-${cameraRole}-${overlayParam}-${retrySeed}`}
            src={mjpegUrl}
            alt="Видеопоток камеры CleanBot S1"
            className="w-full h-full object-cover"
            onLoad={() => setFrameFailed(false)}
            onError={() => setTransport('jpg')}
          />
        ) : !frameFailed && displaySrc ? (
          <img
            src={displaySrc}
            alt="Видеопоток камеры CleanBot S1"
            className="w-full h-full object-cover"
          />
        ) : !frameFailed ? (
          <div className="flex flex-col items-center justify-center text-center p-6 scada-grid-bg w-full h-full">
            <Camera className="w-7 h-7 text-cyan-400/60 animate-pulse mb-2" />
            <div className="text-xs text-slate-400">Подключение к камере CleanBot S1…</div>
          </div>
        ) : (
          <div className="flex flex-col items-center justify-center text-center p-6 scada-grid-bg w-full h-full">
            <Camera className="w-8 h-8 text-slate-600 mb-2" />
            <div className="text-xs font-semibold text-slate-300">
              Ожидание видеопотока ({CAMERA_ROLE_META[cameraRole].short})
            </div>
            <div className="text-[11px] text-slate-500 mt-1 max-w-xs">
              Канал /api/v1/camera/stream подключится автоматически при запуске бэкенда.
            </div>
            <button
              type="button"
              onClick={() => {
                setFrameFailed(false);
                setRetrySeed((k) => k + 1);
              }}
              className="mt-3 inline-flex items-center gap-1.5 px-2.5 py-1 rounded-md bg-slate-800 hover:bg-slate-700 text-xs text-cyan-300 border border-slate-700"
            >
              <RefreshCw className="w-3 h-3" />
              <span>Повторить</span>
            </button>
          </div>
        )}

        {/* Reticles */}
        <div className="pointer-events-none absolute inset-2.5">
          <div className="absolute top-0 left-0 w-3.5 h-3.5 border-t-2 border-l-2 border-cyan-400/50" />
          <div className="absolute top-0 right-0 w-3.5 h-3.5 border-t-2 border-r-2 border-cyan-400/50" />
          <div className="absolute bottom-0 left-0 w-3.5 h-3.5 border-b-2 border-l-2 border-cyan-400/50" />
          <div className="absolute bottom-0 right-0 w-3.5 h-3.5 border-b-2 border-r-2 border-cyan-400/50" />
        </div>

        {/* Critical safety & sensor fouling banners */}
        {telemetry.robot.estop_active && (
          <div className="pointer-events-none absolute inset-x-4 top-3 px-3 py-1.5 rounded-lg bg-red-600/90 border border-red-300/60 text-white text-xs font-bold flex items-center justify-center gap-2 shadow-glowRed">
            <OctagonAlert className="w-4 h-4 shrink-0" />
            <span>E-STOP АКТИВЕН — ПРИВОД И НАВЕСНОЙ МОДУЛЬ ЗАБЛОКИРОВАНЫ</span>
          </div>
        )}

        {!telemetry.robot.estop_active && !watchdogOk && (
          <div className="pointer-events-none absolute inset-x-4 top-3 px-3 py-1.5 rounded-lg bg-red-600/90 border border-red-300/60 text-white text-xs font-bold flex items-center justify-center gap-2 shadow-glowRed">
            <OctagonAlert className="w-4 h-4 shrink-0 animate-pulse" />
            <span>
              WATCHDOG STOP ({watchdogAgeMs >= 500 ? `${watchdogAgeMs} мс` : '>500 мс'}) — ПРИВОД И INTERLOCK ОСТАНОВЛЕНЫ
            </span>
          </div>
        )}

        {!telemetry.robot.estop_active && watchdogOk && fouled && (
          <div className="pointer-events-none absolute inset-x-4 top-3 px-3 py-1.5 rounded-lg bg-rose-600/90 border border-rose-300/60 text-white text-xs font-bold flex items-center justify-center gap-2">
            <Flame className="w-4 h-4 shrink-0 animate-pulse" />
            <span>
              ЗАЛЕПЛЕНИЕ ОПТИКИ МОКРЫМ СНЕГОМ: {occlusion}%
              {telemetry.resources.sensor_heater_active ? ' • ОБОГРЕВ АКТИВЕН' : ' • ТРЕБУЕТСЯ ОБОГРЕВ'}
            </span>
          </div>
        )}

        {!telemetry.robot.estop_active && watchdogOk && !fouled && telemetry.robot.obstacle_detected && (
          <div className="pointer-events-none absolute inset-x-4 top-3 px-3 py-1.5 rounded-lg bg-amber-600/90 border border-amber-300/60 text-white text-xs font-bold flex items-center justify-center gap-2">
            <ShieldAlert className="w-4 h-4 shrink-0" />
            <span>
              ПРЕПЯТСТВИЕ / ПЕШЕХОД {telemetry.robot.obstacle_distance_m?.toFixed(2) ?? '1.10'} м • INTERLOCK СТОП
            </span>
          </div>
        )}

        {/* Bottom HUD */}
        <div className="pointer-events-none absolute bottom-2 left-2.5 right-2.5 flex items-center justify-between gap-2 text-[10px] font-mono-num">
          <div className="px-2 py-0.5 rounded bg-black/70 backdrop-blur-sm text-slate-200 border border-white/10">
            {CAMERA_ROLE_META[cameraRole].short} • {overlay ? 'CV ВКЛ' : 'RAW'} •{' '}
            {isOnnxActive ? 'ONNX YOLO' : 'OpenCV CPU'} • {Math.round(telemetry.cv.processing_ms)} мс • Чистота{' '}
            {Math.round(telemetry.cv.last_cleanliness_score)}%
          </div>
          <div className="px-2 py-0.5 rounded bg-black/70 backdrop-blur-sm text-cyan-300 border border-cyan-400/20">
            X {telemetry.robot.pose.x.toFixed(1)} • Y {telemetry.robot.pose.y.toFixed(1)} •{' '}
            {Math.round(telemetry.robot.pose.yaw_deg)}°
          </div>
        </div>
      </div>
    </div>
  );
};
