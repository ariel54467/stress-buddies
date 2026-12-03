"use client";

// Who is using the app, kept in localStorage. useSession() reads it with useSyncExternalStore, so the
// server render and the first client render agree (ready = false) and every tab updates on sign-in/out.

import { useMemo, useSyncExternalStore } from "react";

export type Session = { userId: string; name: string; token?: string };

const KEY = "sb.session";
const SERVER = "\u0000server";
const listeners = new Set<() => void>();

function subscribe(cb: () => void) {
  listeners.add(cb);
  const onStorage = (e: StorageEvent) => {
    if (e.key === KEY) cb();
  };
  window.addEventListener("storage", onStorage);
  return () => {
    listeners.delete(cb);
    window.removeEventListener("storage", onStorage);
  };
}

function snapshot(): string {
  try {
    return localStorage.getItem(KEY) ?? "";
  } catch {
    return "";
  }
}

function parse(raw: string): Session | null {
  if (!raw) return null;
  try {
    const s = JSON.parse(raw) as Session;
    return s && typeof s.userId === "string" && s.userId ? s : null;
  } catch {
    return null;
  }
}

export function readSession(): Session | null {
  return typeof window === "undefined" ? null : parse(snapshot());
}

export function saveSession(s: Session | null) {
  try {
    if (s) localStorage.setItem(KEY, JSON.stringify(s));
    else localStorage.removeItem(KEY);
  } catch {
    /* private mode */
  }
  listeners.forEach((cb) => cb());
}

export function useSession(): { session: Session | null; ready: boolean } {
  const raw = useSyncExternalStore(subscribe, snapshot, () => SERVER);
  return useMemo(() => (raw === SERVER ? { session: null, ready: false } : { session: parse(raw), ready: true }), [raw]);
}

/** Inside the app shell a session always exists (the shell renders pages only when signed in). */
export function useUser(): Session {
  const { session } = useSession();
  return session ?? { userId: "", name: "" };
}
