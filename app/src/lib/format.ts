import type { ConceptCatalogItem } from "./types";

export const pct = (x: number | null | undefined, digits = 0) =>
  x === null || x === undefined || Number.isNaN(x) ? "–" : `${(x * 100).toFixed(digits)}%`;

/** "ee2210:op-amp-basics" -> "Op amp basics" when the catalog has no name for it */
export function prettyConcept(id: string) {
  const slug = id.includes(":") ? id.slice(id.indexOf(":") + 1) : id;
  const words = slug.replace(/[-_]+/g, " ").trim();
  return words ? words[0].toUpperCase() + words.slice(1) : id;
}

export function conceptNames(items: ConceptCatalogItem[] | undefined): (id: string) => string {
  const map = new Map((items ?? []).map((c) => [c.concept_id, c.name]));
  return (id) => map.get(id) ?? prettyConcept(id);
}

/** user-typed name -> a stable user id for the API (letters, digits, - and _) */
export function toUserId(name: string) {
  const ascii = name
    .trim()
    .toLowerCase()
    .normalize("NFKD")
    .replace(/[̀-ͯ]/g, "")
    .replace(/[^a-z0-9_-]+/g, "-")
    .replace(/^-+|-+$/g, "");
  return ascii.slice(0, 64);
}

const DAY_MS = 86_400_000;

/** "today", "tomorrow", "Friday", "Dec 20" */
export function dayLabel(iso: string, now = new Date(), locale = "en") {
  const d = new Date(iso);
  const start = (x: Date) => new Date(x.getFullYear(), x.getMonth(), x.getDate()).getTime();
  const days = Math.round((start(d) - start(now)) / DAY_MS);
  const zh = locale.startsWith("zh");
  if (days <= 0) return zh ? "今天" : "today";
  if (days === 1) return zh ? "明天" : "tomorrow";
  if (days < 7) return d.toLocaleDateString(zh ? "zh-TW" : "en", { weekday: "long" });
  return d.toLocaleDateString(zh ? "zh-TW" : "en", { month: "short", day: "numeric" });
}

export function daysUntil(dateIso: string, now = new Date()) {
  const [y, m, d] = dateIso.split("-").map(Number);
  const target = new Date(y, m - 1, d).getTime();
  const today = new Date(now.getFullYear(), now.getMonth(), now.getDate()).getTime();
  return Math.round((target - today) / DAY_MS);
}

export function greetingHour(now = new Date()) {
  const h = now.getHours();
  return h < 5 ? "night" : h < 12 ? "morning" : h < 18 ? "afternoon" : "evening";
}

/** coach minutes -> quiz length: about 2 minutes a question, 3 to 20 questions */
export function questionsFor(minutes: number | null | undefined) {
  return Math.max(3, Math.min(20, Math.round((minutes ?? 10) / 2)));
}
