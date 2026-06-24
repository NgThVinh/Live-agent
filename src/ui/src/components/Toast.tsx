// Toast — small notification at the bottom of the viewport.

import { useEffect } from 'react';
import { useStore, clearToast } from '../hooks/useTelemetryStore';

export function Toast() {
  const toast = useStore((s) => s.toast);
  useEffect(() => {
    if (!toast) return;
    const id = setTimeout(() => clearToast(), 2000);
    return () => clearTimeout(id);
  }, [toast?.id]);
  return (
    <div className={`toast ${toast ? 'show' : ''}`} id="toast">
      {toast?.msg || ''}
    </div>
  );
}
