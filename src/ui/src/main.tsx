// Main entry. Loads LiveKit client SDK from a CDN (the original HTML
// uses the UMD build) and renders the App.

import React from 'react';
import ReactDOM from 'react-dom/client';
import App from './App';
import './styles/globals.css';

// Inject the LiveKit UMD build before mounting. Exposes `LivekitClient`
// on `window`.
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
    // Non-fatal — the rest of the UI still works without LiveKit.
    // Mic / file playback will surface a toast if you try to use them.
    console.warn('LiveKit SDK load failed', e);
  })
  .finally(() => {
    ReactDOM.createRoot(document.getElementById('root')!).render(
      <React.StrictMode>
        <App />
      </React.StrictMode>
    );
  });
