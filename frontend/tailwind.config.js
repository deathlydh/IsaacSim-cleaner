/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{ts,tsx}'],
  theme: {
    extend: {
      colors: {
        scada: {
          bg: '#080C15',
          surface: '#101727',
          elevated: '#141D32',
          panel: '#0D1424',
          cyan: '#06B6D4',
          emerald: '#10B981',
          amber: '#F59E0B',
          crimson: '#EF4444',
          violet: '#8B5CF6',
        },
      },
      fontFamily: {
        sans: ['Inter', 'Segoe UI', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'Consolas', 'ui-monospace', 'SFMono-Regular', 'monospace'],
      },
      boxShadow: {
        scada: '0 8px 28px -8px rgba(0, 0, 0, 0.68), inset 0 1px 0 0 rgba(255, 255, 255, 0.04)',
        glowCyan: '0 0 20px rgba(6, 182, 212, 0.25)',
        glowViolet: '0 0 22px rgba(139, 92, 246, 0.28)',
        glowRed: '0 0 24px rgba(239, 68, 68, 0.45)',
        glowAmber: '0 0 18px rgba(245, 158, 11, 0.35)',
        glowEmerald: '0 0 18px rgba(16, 185, 129, 0.28)',
      },
      keyframes: {
        pulseSlow: {
          '0%, 100%': { opacity: '1' },
          '50%': { opacity: '0.55' },
        },
      },
      animation: {
        'pulse-slow': 'pulseSlow 2.2s cubic-bezier(0.4, 0, 0.6, 1) infinite',
      },
    },
  },
  plugins: [],
};
