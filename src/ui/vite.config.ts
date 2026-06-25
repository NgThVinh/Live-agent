import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';
import { fileURLToPath } from 'url';
import { dirname, resolve } from 'path';

const __filename = fileURLToPath(import.meta.url);
const __dirname = dirname(__filename);

// Build output stays inside the React project at ./dist, alongside
// src/. The FastAPI app mounts this directory at /ui/.
//
// The dev-server `/api` proxy is the *server-side* counterpart to the
// client's `VITE_API_BASE_URL` (see src/ui/.env.example). When the env
// var is set, both the client fetch (via `import.meta.env`) AND the
// Vite proxy forward to the same backend — the debug UI at /debug and
// the practitioner UI at / both work without separate configuration.
const proxyTarget = process.env.VITE_API_BASE_URL?.trim() || 'http://localhost:8000';

export default defineConfig(({ mode }) => {
  // loadEnv lets us read .env / .env.local at config time so the
  // server.proxy above can match the client behaviour.
  loadEnv(mode, __dirname, '');
  return {
    plugins: [react()],
    build: {
      outDir: resolve(__dirname, 'dist'),
      emptyOutDir: true,
      assetsDir: 'assets',
      rollupOptions: {
        input: resolve(__dirname, 'index.html'),
      },
    },
    server: {
      port: 5173,
      proxy: {
        '/api': {
          target: proxyTarget,
          changeOrigin: true,
          ws: true,
        },
      },
    },
    base: './',
  };
});

