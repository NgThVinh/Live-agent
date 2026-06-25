import { useCallback, useEffect, useState } from 'react';
import type { FormSummary } from '../types/forms';

/** Fetch the form catalog from the backend. */
export function useFormCatalog() {
  const [forms, setForms] = useState<FormSummary[]>([]);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const refresh = useCallback(async () => {
    setLoading(true);
    try {
      const r = await fetch('/api/v1/forms');
      if (!r.ok) {
        setError(`failed: ${r.status}`);
        setForms([]);
        return;
      }
      const data = await r.json();
      setForms(data.forms ?? []);
      setError(null);
    } catch (e) {
      setError(String(e));
      setForms([]);
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => { void refresh(); }, [refresh]);
  return { forms, loading, error, refresh };
}