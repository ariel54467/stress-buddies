// Typed client for the Stress Buddies FastAPI (proxied at /api by next.config.ts).

import type { LangChoice } from "./i18n";
import { readSession, saveSession } from "./session";
import type {
  AuthOut,
  BuddyHome,
  BuddyLang,
  ChatOut,
  ChatTurn,
  CheckinOut,
  CoachOut,
  ConceptCatalogOut,
  DocumentListOut,
  DocumentOut,
  FeedbackIn,
  Health,
  MasteryOut,
  MoodOut,
  NextReviewsOut,
  ProgressOut,
  QuizAnswerOut,
  QuizGenOut,
  QuizOut,
  SettingsIn,
  SettingsOut,
} from "./types";

export const API_BASE = "/api";
export const EXPIRED_KEY = "sb.expired"; // set when the server ended the session (shown on the login screen)

export class ApiError extends Error {
  constructor(
    public status: number, // 0 = the API could not be reached
    public detail: string,
  ) {
    super(detail || `HTTP ${status}`);
    this.name = "ApiError";
  }
}

type Query = Record<string, string | number | boolean | null | undefined>;

function url(path: string, query?: Query) {
  const qs = new URLSearchParams();
  for (const [k, v] of Object.entries(query ?? {})) if (v !== undefined && v !== null) qs.set(k, String(v));
  const s = qs.toString();
  return `${API_BASE}${path}${s ? `?${s}` : ""}`;
}

function detailOf(body: unknown): string {
  if (body && typeof body === "object" && "detail" in body) {
    const d = (body as { detail: unknown }).detail;
    if (typeof d === "string") return d;
    if (Array.isArray(d)) return d.map((e) => (e && typeof e === "object" && "msg" in e ? String(e.msg) : "")).join("; ");
  }
  return "";
}

async function request<T>(
  method: string,
  path: string,
  opts: { query?: Query; json?: unknown; form?: FormData; signal?: AbortSignal } = {},
): Promise<T> {
  const headers: Record<string, string> = {};
  const token = readSession()?.token;
  if (token) headers.Authorization = `Bearer ${token}`;
  let body: BodyInit | undefined;
  if (opts.json !== undefined) {
    headers["Content-Type"] = "application/json";
    body = JSON.stringify(opts.json);
  } else if (opts.form) {
    body = opts.form;
  }
  let res: Response;
  try {
    res = await fetch(url(path, opts.query), { method, headers, body, signal: opts.signal, cache: "no-store" });
  } catch (err) {
    if (err instanceof DOMException && err.name === "AbortError") throw err;
    throw new ApiError(0, "network");
  }
  const text = await res.text();
  let data: unknown = null;
  try {
    data = text ? JSON.parse(text) : null;
  } catch {
    data = null;
  }
  if (res.status === 401 && readSession()) {
    // (also for a session without a token, e.g. from before accounts existed: it can't work any more)
    // the token expired or was revoked: sign out here; the app shell sends the user to the login screen
    try {
      sessionStorage.setItem(EXPIRED_KEY, "1");
    } catch {
      /* private mode */
    }
    saveSession(null);
  }
  // the dev proxy answers 500 with an HTML/empty body when the API is down
  if (!res.ok) throw new ApiError(res.status === 500 && data === null ? 0 : res.status, detailOf(data) || res.statusText);
  return data as T;
}

const get = <T>(path: string, query?: Query, signal?: AbortSignal) => request<T>("GET", path, { query, signal });
const post = <T>(path: string, json: unknown) => request<T>("POST", path, { json });

export const api = {
  health: () => get<Health>("/health"),

  // accounts (M10)
  signup: (body: { username: string; password: string; name: string; invite_code?: string }) =>
    post<AuthOut>("/auth/signup", body),
  login: (username: string, password: string) => post<AuthOut>("/auth/login", { username, password }),
  logout: () => request<null>("POST", "/auth/logout"),
  changePassword: (current: string, next: string) =>
    request<null>("PUT", "/auth/password", { json: { current, new: next } }),
  feedback: (user_id: string, body: FeedbackIn) => post<{ id: number }>("/feedback", { user_id, ...body }),
  deleteAccount: () => request<{ user_id: string; deleted: Record<string, number> }>("DELETE", "/auth/account"),

  // study brain
  nextReviews: (user_id: string, horizon_days = 7, limit = 50) =>
    get<NextReviewsOut>("/next_reviews", { user_id, horizon_days, limit }),
  mastery: (user_id: string) => get<MasteryOut>("/mastery", { user_id }),

  // mood brain, progress, coach
  settings: (user_id: string) => get<SettingsOut>("/settings", { user_id }),
  saveSettings: (body: SettingsIn) => request<SettingsOut>("PUT", "/settings", { json: body }),
  checkin: (user_id: string, energy: number, stress: number) => post<CheckinOut>("/checkin", { user_id, energy, stress }),
  mood: (user_id: string) => get<MoodOut>("/mood", { user_id }),
  deleteMood: (user_id: string) =>
    request<{ checkins_deleted: number; signals_deleted: number }>("DELETE", "/mood", { query: { user_id } }),
  progress: (user_id: string) => get<ProgressOut>("/progress", { user_id }),
  coach: (user_id: string, extra: Record<string, unknown> = {}) => post<CoachOut>("/coach", { user_id, ...extra }),

  // notes, chat, quizzes
  documents: (user_id: string) => get<DocumentListOut>("/documents", { user_id }),
  upload: (user_id: string, file: File, course?: string) => {
    const form = new FormData();
    form.set("user_id", user_id);
    if (course) form.set("course", course);
    form.set("file", file);
    return request<DocumentOut>("POST", "/documents", { form });
  },
  deleteDocument: (user_id: string, id: number) =>
    request<{ chunks_deleted: number; questions_deleted: number }>("DELETE", `/documents/${id}`, { query: { user_id } }),
  makeQuiz: (user_id: string, id: number) => post<QuizGenOut>(`/documents/${id}/quiz`, { user_id }),
  concepts: (user_id: string) => get<ConceptCatalogOut>("/concepts", { user_id }),
  chat: (user_id: string, message: string, history: ChatTurn[], document_ids?: number[], lang: LangChoice = "auto") =>
    post<ChatOut>("/chat", {
      user_id,
      message,
      history,
      lang,
      document_ids: document_ids?.length ? document_ids : null,
    }),
  nextQuiz: (user_id: string, n: number, concept_id?: string) =>
    get<QuizOut>("/quiz/next", { user_id, n, concept_id }),
  answer: (
    user_id: string,
    question_id: number,
    a: { choice?: number; answer?: string; response_time?: number; lang?: LangChoice },
  ) => post<QuizAnswerOut>("/quiz/answer", { user_id, question_id, ...a }),

  // the buddy (M9): greeting, check-in -> session length, plan, nudges, wins
  buddyHome: (user_id: string, body: { lang: BuddyLang; name: string; energy?: number; stress?: number }) =>
    post<BuddyHome>("/buddy/home", { user_id, ...body }),
};
