import { useCallback, useEffect, useState } from 'react';

import { api } from '../lib/api';
import type { AppConfig } from '../types';

export interface ConfigState {
  config: AppConfig | null;
  loading: boolean;
  error: string | null;
  reload: () => Promise<AppConfig | null>;
}

/** Loads gesture config + model metadata from the backend. */
export function useConfig(): ConfigState {
  const [config, setConfig] = useState<AppConfig | null>(null);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState<string | null>(null);

  const reload = useCallback(async (): Promise<AppConfig | null> => {
    setLoading(true);
    try {
      const next = await api.config();
      setConfig(next);
      setError(null);
      return next;
    } catch (err) {
      setError(err instanceof Error ? err.message : 'Could not load configuration.');
      return null;
    } finally {
      setLoading(false);
    }
  }, []);

  useEffect(() => {
    void reload();
  }, [reload]);

  return { config, loading, error, reload };
}
