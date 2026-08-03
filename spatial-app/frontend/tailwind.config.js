/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: {
        surface: '#0f1117',
        'surface-1': '#1e293b',
        'surface-2': '#334155',
        border: '#334155',
        accent: '#38bdf8',
        'accent-purple': '#818cf8',
        'accent-violet': '#a78bfa',
        muted: '#94a3b8',
        danger: '#f87171',
      },
    },
  },
  plugins: [],
}
