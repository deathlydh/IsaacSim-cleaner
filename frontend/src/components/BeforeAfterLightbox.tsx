import React, { useEffect, useState } from 'react';
import {
  Columns2,
  Eye,
  Image as ImageIcon,
  ImageOff,
  RotateCcw,
  X,
  ZoomIn,
  ZoomOut,
} from 'lucide-react';
import { useApp } from '../context/AppContext';

type TabMode = 'before' | 'after' | 'annotated' | 'compare';

const SafeLightboxImage: React.FC<{
  src?: string | null;
  alt: string;
  zoom: number;
  label?: string;
}> = ({ src, alt, zoom, label }) => {
  const [failed, setFailed] = useState(false);

  useEffect(() => {
    setFailed(false);
  }, [src]);

  if (!src || failed) {
    return (
      <div className="w-full h-64 rounded-xl bg-slate-900/90 border border-slate-800 flex flex-col items-center justify-center text-slate-500 p-4">
        <ImageOff className="w-7 h-7 mb-2 opacity-60" />
        <span className="text-xs font-medium">{label ? `${label}: снимок недоступен` : 'Снимок недоступен'}</span>
      </div>
    );
  }

  return (
    <div className="relative flex flex-col items-center justify-center overflow-hidden rounded-xl border border-slate-800 bg-[#050810]">
      {label && (
        <span className="absolute top-2 left-2 z-10 px-2 py-0.5 rounded bg-black/75 border border-white/15 text-[11px] font-semibold text-slate-100">
          {label}
        </span>
      )}
      <img
        src={src}
        alt={alt}
        onError={() => setFailed(true)}
        style={{ transform: `scale(${zoom})`, transformOrigin: 'center center' }}
        className="max-h-[62vh] max-w-full object-contain transition-transform duration-150 select-none"
      />
    </div>
  );
};

export const BeforeAfterLightbox: React.FC = () => {
  const { lightbox, setLightbox } = useApp();
  const [tab, setTab] = useState<TabMode>('compare');
  const [zoom, setZoom] = useState(1);

  useEffect(() => {
    if (!lightbox) return;
    const hasCompare = Boolean(lightbox.beforeUrl && lightbox.afterUrl);
    setTab(
      lightbox.initialTab ??
        (hasCompare
          ? 'compare'
          : lightbox.annotatedUrl
            ? 'annotated'
            : lightbox.beforeUrl
              ? 'before'
              : 'after')
    );
    setZoom(1);
  }, [lightbox]);

  useEffect(() => {
    if (!lightbox) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === 'Escape') setLightbox(null);
      if (e.key === '+' || e.key === '=') setZoom((z) => Math.min(3, +(z + 0.25).toFixed(2)));
      if (e.key === '-') setZoom((z) => Math.max(0.5, +(z - 0.25).toFixed(2)));
    };
    window.addEventListener('keydown', onKey);
    return () => window.removeEventListener('keydown', onKey);
  }, [lightbox, setLightbox]);

  if (!lightbox) return null;

  const hasCompare = Boolean(lightbox.beforeUrl && lightbox.afterUrl);

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center p-4">
      <div
        className="absolute inset-0 bg-black/80 backdrop-blur-md"
        onClick={() => setLightbox(null)}
      />

      <div className="relative w-full max-w-5xl max-h-[92vh] rounded-2xl bg-[#0D1426] border border-slate-700/80 shadow-2xl flex flex-col overflow-hidden">
        {/* Header */}
        <div className="px-5 py-3.5 border-b border-slate-800 flex items-center justify-between gap-3 flex-wrap">
          <div>
            <h3 className="text-sm font-bold text-white">{lightbox.title}</h3>
            {lightbox.subtitle && (
              <p className="text-xs text-slate-400 mt-0.5">{lightbox.subtitle}</p>
            )}
          </div>

          <div className="flex items-center gap-2 flex-wrap">
            <div className="inline-flex rounded-lg bg-slate-900 p-0.5 border border-slate-700/80">
              {hasCompare && (
                <button
                  type="button"
                  onClick={() => setTab('compare')}
                  className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${
                    tab === 'compare' ? 'bg-cyan-600 text-white' : 'text-slate-400 hover:text-slate-200'
                  }`}
                >
                  <Columns2 className="w-3.5 h-3.5" />
                  <span>До / После</span>
                </button>
              )}
              <button
                type="button"
                disabled={!lightbox.beforeUrl}
                onClick={() => setTab('before')}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${
                  tab === 'before'
                    ? 'bg-cyan-600 text-white'
                    : 'text-slate-400 hover:text-slate-200 disabled:opacity-35'
                }`}
              >
                <ImageIcon className="w-3.5 h-3.5" />
                <span>До</span>
              </button>
              <button
                type="button"
                disabled={!lightbox.afterUrl}
                onClick={() => setTab('after')}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${
                  tab === 'after'
                    ? 'bg-cyan-600 text-white'
                    : 'text-slate-400 hover:text-slate-200 disabled:opacity-35'
                }`}
              >
                <ImageIcon className="w-3.5 h-3.5" />
                <span>После</span>
              </button>
              <button
                type="button"
                disabled={!lightbox.annotatedUrl}
                onClick={() => setTab('annotated')}
                className={`inline-flex items-center gap-1 px-2.5 py-1 rounded-md text-xs font-medium transition-colors ${
                  tab === 'annotated'
                    ? 'bg-cyan-600 text-white'
                    : 'text-slate-400 hover:text-slate-200 disabled:opacity-35'
                }`}
              >
                <Eye className="w-3.5 h-3.5" />
                <span>Разметка CV</span>
              </button>
            </div>

            <div className="inline-flex items-center gap-1 rounded-lg bg-slate-900 px-1.5 py-1 border border-slate-700/80">
              <button
                type="button"
                onClick={() => setZoom((z) => Math.max(0.5, +(z - 0.25).toFixed(2)))}
                className="p-1 text-slate-300 hover:text-white rounded hover:bg-slate-800"
                title="Уменьшить"
              >
                <ZoomOut className="w-3.5 h-3.5" />
              </button>
              <span className="font-mono-num text-xs text-slate-200 min-w-[42px] text-center">
                {Math.round(zoom * 100)}%
              </span>
              <button
                type="button"
                onClick={() => setZoom((z) => Math.min(3, +(z + 0.25).toFixed(2)))}
                className="p-1 text-slate-300 hover:text-white rounded hover:bg-slate-800"
                title="Увеличить"
              >
                <ZoomIn className="w-3.5 h-3.5" />
              </button>
              <button
                type="button"
                onClick={() => setZoom(1)}
                className="p-1 text-slate-400 hover:text-white rounded hover:bg-slate-800"
                title="Сбросить масштаб"
              >
                <RotateCcw className="w-3.5 h-3.5" />
              </button>
            </div>

            <button
              type="button"
              onClick={() => setLightbox(null)}
              className="p-1.5 rounded-lg text-slate-400 hover:text-white hover:bg-slate-800"
              aria-label="Закрыть просмотр"
            >
              <X className="w-5 h-5" />
            </button>
          </div>
        </div>

        {/* Viewport */}
        <div className="flex-1 bg-[#060A13] overflow-auto p-4 min-h-[340px] flex items-center justify-center">
          {tab === 'compare' && hasCompare ? (
            <div className="grid grid-cols-1 md:grid-cols-2 gap-4 w-full">
              <SafeLightboxImage
                src={lightbox.beforeUrl}
                alt={`${lightbox.title} — До уборки`}
                zoom={zoom}
                label="ДО УБОРКИ"
              />
              <SafeLightboxImage
                src={lightbox.afterUrl}
                alt={`${lightbox.title} — После уборки`}
                zoom={zoom}
                label="ПОСЛЕ УБОРКИ"
              />
            </div>
          ) : (
            <SafeLightboxImage
              src={
                tab === 'annotated'
                  ? lightbox.annotatedUrl || lightbox.beforeUrl
                  : tab === 'after'
                    ? lightbox.afterUrl || lightbox.beforeUrl
                    : lightbox.beforeUrl || lightbox.annotatedUrl
              }
              alt={lightbox.title}
              zoom={zoom}
              label={
                tab === 'annotated'
                  ? 'РАЗМЕТКА CV'
                  : tab === 'after'
                    ? 'ПОСЛЕ УБОРКИ'
                    : 'ДО УБОРКИ'
              }
            />
          )}
        </div>

        {/* Metadata bar */}
        {lightbox.metadata && lightbox.metadata.length > 0 && (
          <div className="px-5 py-3 bg-[#10182B] border-t border-slate-800 flex items-center justify-between flex-wrap gap-3">
            <div className="flex items-center flex-wrap gap-x-5 gap-y-1.5">
              {lightbox.metadata.map((m) => (
                <div key={m.label} className="text-xs">
                  <span className="text-slate-500 mr-1.5">{m.label}:</span>
                  <span className="font-mono-num text-slate-200 font-medium">{m.value}</span>
                </div>
              ))}
            </div>
            <span className="text-[11px] text-slate-500">Esc: закрыть • +/-: масштаб</span>
          </div>
        )}
      </div>
    </div>
  );
};
