import { defineConfig } from 'vite';
import react from '@vitejs/plugin-react';

// In development the Vite server proxies /api to Flask, so the app uses
// same-origin URLs everywhere. In production Flask serves frontend/dist.
const backend = process.env.AEROCLASSIFY_BACKEND || 'http://127.0.0.1:5000';

export default defineConfig({
  plugins: [react()],
  server: {
    port: 5173,
    proxy: { '/api': backend },
  },
  build: {
    sourcemap: false,
    chunkSizeWarningLimit: 600,
  },
});
