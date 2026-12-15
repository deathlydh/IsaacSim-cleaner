import React from 'react';
import { AlertOctagon, AlertTriangle, CheckCircle2, Info, X } from 'lucide-react';
import { useApp } from '../context/AppContext';

export const ToastContainer: React.FC = () => {
  const { toasts, dismissToast } = useApp();
  if (toasts.length === 0) return null;

  return (
    <div className="fixed bottom-4 right-4 z-50 flex flex-col gap-2 max-w-sm w-full pointer-events-none">
      {toasts.map((t) => {
        const style =
          t.type === 'success'
            ? {
                border: 'border-emerald-500/40 bg-[#0D1F1D]/95',
                icon: <CheckCircle2 className="w-4 h-4 text-emerald-400 shrink-0 mt-0.5" />,
              }
            : t.type === 'error'
              ? {
                  border: 'border-red-500/50 bg-[#231016]/95',
                  icon: <AlertOctagon className="w-4 h-4 text-red-400 shrink-0 mt-0.5" />,
                }
              : t.type === 'warning'
                ? {
                    border: 'border-amber-500/45 bg-[#221A0E]/95',
                    icon: <AlertTriangle className="w-4 h-4 text-amber-400 shrink-0 mt-0.5" />,
                  }
                : {
                    border: 'border-cyan-500/40 bg-[#0D1A2B]/95',
                    icon: <Info className="w-4 h-4 text-cyan-400 shrink-0 mt-0.5" />,
                  };

        return (
          <div
            key={t.id}
            className={`pointer-events-auto rounded-xl border px-3.5 py-2.5 shadow-2xl backdrop-blur-md flex items-start gap-2.5 ${style.border}`}
          >
            {style.icon}
            <div className="min-w-0 flex-1">
              <div className="text-xs font-semibold text-slate-100 leading-snug">{t.title}</div>
              {t.detail && (
                <div className="text-[11px] text-slate-300/90 mt-0.5 leading-snug">{t.detail}</div>
              )}
            </div>
            <button
              type="button"
              onClick={() => dismissToast(t.id)}
              className="text-slate-400 hover:text-white p-0.5"
              aria-label="Скрыть уведомление"
            >
              <X className="w-3.5 h-3.5" />
            </button>
          </div>
        );
      })}
    </div>
  );
};
