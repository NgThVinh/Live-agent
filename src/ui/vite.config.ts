import { defineConfig, loadEnv } from 'vite';
import react from '@vitejs/plugin-react';
import { fileURLToPath } from 'url';
import { dirname, resolve } from 'path';
import { readFileSync } from 'fs';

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
function resolveProxyTarget(): string {
  const explicit = process.env.VITE_API_BASE_URL?.trim();
  if (explicit) return explicit;
  // Fall back to the backend's own port: read .env (or .env.local) for
  // APP_PORT. The backend binds to 0.0.0.0:{APP_PORT} per src/config/app.py
  // defaults, so localhost:{APP_PORT} reaches it.
  for (const file of ['.env.local', '.env']) {
    try {
      const text = readFileSync(resolve(__dirname, '..', '..', file), 'utf8');
      const m = text.match(/^\s*APP_PORT\s*=\s*(\d+)\s*$/m);
      if (m) return `http://localhost:${m[1]}`;
    } catch {
      // file missing — try the next one
    }
  }
  return 'http://localhost:8000';
}

const proxyTarget = resolveProxyTarget();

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
          // `silent` suppresses http-proxy's default `console.error` on
          // upstream WS teardown races (the "[vite] ws proxy socket
          // error" EPIPE noise you see when switching sessions). The
          // error is benign — the client has already closed cleanly,
          // and vite is just writing the close-frame to an upstream
          // socket the backend has already torn down.
          silent: true,
        },
      },
    },
    base: './',
  };
});
