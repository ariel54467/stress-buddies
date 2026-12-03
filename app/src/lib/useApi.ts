"use client";

import { useCallback, useEffect, useRef, useState } from "react";

type Result<T> = { key: string; data?: T; error?: unknown };

/**
 * Load data for a key (null = don't load yet). Changing the key or calling reload() loads again; the old
 * data stays on screen while the new request runs, so lists don't flash empty.
 */
export function useApi<T>(key: string | null, load: () => Promise<T>) {
  const loadRef = useRef(load);
  useEffect(() => {
    loadRef.current = load;
  });
  const [nonce, setNonce] = useState(0);
  const [res, setRes] = useState<Result<T> | null>(null);
  const fullKey = key === null ? null : `${key}#${nonce}`;

  useEffect(() => {
    if (fullKey === null) return;
    let alive = true;
    loadRef.current().then(
      (data) => {
        if (alive) setRes({ key: fullKey, data });
      },
      (error) => {
        if (alive) setRes((r) => ({ key: fullKey, data: r?.data, error }));
      },
    );
    return () => {
      alive = false;
    };
  }, [fullKey]);

  const reload = useCallback(() => setNonce((n) => n + 1), []);
  const mutate = useCallback((fn: (d: T | undefined) => T | undefined) => {
    setRes((r) => (r ? { ...r, data: fn(r.data) } : r));
  }, []);
  return {
    data: res?.data,
    error: res && res.key === fullKey ? res.error : undefined,
    loading: fullKey !== null && res?.key !== fullKey,
    reload,
    mutate,
  };
}
