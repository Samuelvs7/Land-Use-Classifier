import { createContext, useCallback, useContext, useEffect, useMemo, useState } from 'react';
import { getJson } from '../api';

const BackendContext = createContext(null);

const HISTORY_KEY = 'aeroclassify.history';
const HISTORY_LIMIT = 12;

function loadHistory() {
  try {
    return JSON.parse(sessionStorage.getItem(HISTORY_KEY)) || [];
  } catch {
    return [];
  }
}

function saveHistory(items) {
  try {
    sessionStorage.setItem(HISTORY_KEY, JSON.stringify(items));
  } catch {
    // Storage full or blocked: history simply isn't persisted.
  }
}

function useResource(path) {
  const [state, setState] = useState({ data: null, error: null, loading: true });

  const load = useCallback(
    (signal) => {
      setState((s) => ({ ...s, loading: true, error: null }));
      return getJson(path, { signal })
        .then((data) => setState({ data, error: null, loading: false }))
        .catch((error) => {
          if (error.name !== 'AbortError') setState({ data: null, error, loading: false });
        });
    },
    [path],
  );

  useEffect(() => {
    const controller = new AbortController();
    load(controller.signal);
    return () => controller.abort();
  }, [load]);

  return [state, load];
}

export function BackendProvider({ children }) {
  const [health, reloadHealth] = useResource('/api/health');
  const [models, reloadModels] = useResource('/api/models');
  const [metrics, reloadMetrics] = useResource('/api/metrics');
  const [preferredModel, setPreferredModel] = useState(null);
  const [history, setHistory] = useState(loadHistory);

  const refresh = useCallback(() => {
    reloadHealth();
    reloadModels();
    reloadMetrics();
  }, [reloadHealth, reloadModels, reloadMetrics]);

  const addHistory = useCallback((entry) => {
    setHistory((prev) => {
      const next = [entry, ...prev].slice(0, HISTORY_LIMIT);
      saveHistory(next);
      return next;
    });
  }, []);

  const clearHistory = useCallback(() => {
    setHistory([]);
    saveHistory([]);
  }, []);

  const value = useMemo(() => {
    const modelList = models.data?.models || [];
    return {
      health,
      models,
      metrics,
      modelList,
      availableModels: modelList.filter((m) => m.available),
      evaluation: metrics.data?.evaluation || null,
      split: metrics.data?.split || null,
      figures: metrics.data?.figures || {},
      upload: models.data?.upload || { max_mb: 10, extensions: ['jpg', 'jpeg', 'png', 'tif', 'tiff'] },
      preferredModel,
      setPreferredModel,
      history,
      addHistory,
      clearHistory,
      refresh,
    };
  }, [health, models, metrics, preferredModel, history, addHistory, clearHistory, refresh]);

  return <BackendContext.Provider value={value}>{children}</BackendContext.Provider>;
}

export function useBackend() {
  const ctx = useContext(BackendContext);
  if (!ctx) throw new Error('useBackend must be used inside <BackendProvider>');
  return ctx;
}

/** 'ready' | 'degraded' | 'unavailable' | 'offline' | 'loading' */
export function useServerStatus() {
  const { health } = useBackend();
  if (health.loading && !health.data) return 'loading';
  if (health.error) return 'offline';
  return health.data?.status || 'offline';
}
