// Main entry. Loads LiveKit client SDK from a CDN (the original HTML
// uses the UMD build) and renders the routed App.

import React from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Routes, Route, Navigate } from 'react-router-dom';
import App from './App';
import './styles/globals.css';

const baseUrl = (import.meta.env.VITE_API_BASE_URL as string) ?? '';

// Inject the LiveKit UMD build before mounting. Exposes `LivekitClient`
// on `window`. Non-fatal if it fails — the rest of the UI still works
// and mic / file playback will surface a toast if you try to use them.
function loadLiveKit(): Promise<void> {
  return new Promise((resolve, reject) => {
    if (window.LivekitClient) { resolve(); return; }
    const s = document.createElement('script');
    s.src = 'https://unpkg.com/livekit-client@2.5.7/dist/livekit-client.umd.js';
    s.async = true;
    s.onload = () => resolve();
    s.onerror = () => reject(new Error('failed to load livekit-client'));
    document.head.appendChild(s);
  });
}

loadLiveKit()
  .catch((e) => {
    console.warn('LiveKit SDK load failed', e);
  })
  .finally(() => {
    const root = createRoot(document.getElementById('root')!);
    root.render(
      <React.StrictMode>
        <BrowserRouter>
          <Routes>
            <Route path="/" element={<Navigate replace to="/debug" />} />
            <Route path="/debug" element={<App baseUrl={baseUrl} />} />
            <Route path="*" element={<Navigate replace to="/debug" />} />
          </Routes>
        </BrowserRouter>
      </React.StrictMode>,
    );
  });
