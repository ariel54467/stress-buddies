"use client";

import Link from "next/link";
import { useState, useSyncExternalStore } from "react";
import { ErrorNote } from "@/components/ErrorNote";
import { SupportCard } from "@/components/SupportCard";
import { Button, ButtonLink, Card, CardSkeleton, Chip, Meter, Skeleton, cx } from "@/components/ui";
import { api } from "@/lib/api";
import { conceptNames, dayLabel, pct } from "@/lib/format";
import { useBuddyLang, useLang, useT } from "@/lib/i18n";
import { useUser } from "@/lib/session";
import type { BuddyHome } from "@/lib/types";
import { useApi } from "@/lib/useApi";

const DAILY_CAP = 10; // same cap as the coach and the quiz queue

// ---------------------------------------------------------------- today's check-in (kept for the day)
type Checkin = { date: string; energy: number; stress: number; stored: boolean; reply: string | null };
const checkinListeners = new Set<() => void>();
const todayStr = () => new Date().toLocaleDateString("en-CA"); // YYYY-MM-DD, local
const checkinKey = (uid: string) => `sb.checkin.${uid}`;

function readCheckinRaw(uid: string) {
  try {
    return localStorage.getItem(checkinKey(uid)) ?? "";
  } catch {
    return "";
  }
}

function useCheckin(uid: string): [Checkin | null, (c: Checkin | null) => void] {
  const raw = useSyncExternalStore(
    (cb) => {
      checkinListeners.add(cb);
      return () => checkinListeners.delete(cb);
    },
    () => readCheckinRaw(uid),
    () => "",
  );
  let value: Checkin | null = null;
  try {
    const c = raw ? (JSON.parse(raw) as Checkin) : null;
    value = c && c.date === todayStr() ? c : null;
  } catch {
    value = null;
  }
  const set = (c: Checkin | null) => {
    try {
      if (c) localStorage.setItem(checkinKey(uid), JSON.stringify(c));
      else localStorage.removeItem(checkinKey(uid));
    } catch {
      /* private mode */
    }
    checkinListeners.forEach((cb) => cb());
  };
  return [value, set];
}

export default function TodayPage() {
  const t = useT();
  const { ui } = useLang();
  const lang = useBuddyLang();
  const user = useUser();
  const uid = user.userId;
  const [checkin, setCheckin] = useCheckin(uid);
  // a check-in that mood tracking did NOT store is re-sent for today's plan (used, never saved)
  const transient = checkin && !checkin.stored ? { energy: checkin.energy, stress: checkin.stress } : {};
  const home = useApi(`buddy:${uid}:${lang}:${checkin ? `${checkin.energy}${checkin.stress}` : "-"}`, () =>
    api.buddyHome(uid, { lang, name: user.name, ...transient }),
  );
  const docs = useApi(`docs:${uid}`, () => api.documents(uid));
  const reviews = useApi(`reviews:${uid}`, () => api.nextReviews(uid, 7, 200));
  const concepts = useApi(`concepts:${uid}`, () => api.concepts(uid));
  const [breakTaken, setBreakTaken] = useState(false);
  const [redo, setRedo] = useState(false); // "Change": ask again even if the server has today's check-in
  const name = conceptNames(concepts.data?.items);
  // a topic whose generated questions all failed validation has nothing to quiz on: point to its page instead
  const catalog = new Map((concepts.data?.items ?? []).map((c) => [c.concept_id, c]));
  const quizzable = (id: string) => (catalog.get(id)?.n_questions ?? 1) > 0;
  const firstPage = (id: string) => catalog.get(id)?.documents[0]?.pages[0];

  const items = reviews.data?.items ?? [];
  const due = items.filter((r) => r.due).sort((a, b) => a.p_recall_now - b.p_recall_now).slice(0, DAILY_CAP);
  const soon = items
    .filter((r) => !r.due)
    .sort((a, b) => a.next_review_at.localeCompare(b.next_review_at))
    .slice(0, 5);
  const b = home.data;
  const noDocs = docs.data && docs.data.items.length === 0;
  const showCheckin = b && !checkin && (redo || b.checkin.done_today !== true);

  return (
    <div className="space-y-4">
      {!b ? (
        <div className="space-y-2" aria-busy>
          <Skeleton className="h-8 w-2/3" />
          <Skeleton className="h-4 w-1/2" />
        </div>
      ) : (
        <div>
          <h1 className="text-2xl font-bold tracking-tight">{b.greeting}</h1>
          <p className="mt-1 text-sm text-ink-2">{b.headline}</p>
        </div>
      )}
      {home.error !== undefined && <ErrorNote error={home.error} onRetry={home.reload} />}

      {noDocs && (
        <Card className="border-brand/40">
          <h2 className="text-lg font-semibold">{t.today.firstTitle}</h2>
          <p className="mt-1 text-sm text-ink-2">{t.today.firstBody}</p>
          <ButtonLink href="/me#notes" size="lg" className="mt-4">
            📄 {t.today.firstCta}
          </ButtonLink>
        </Card>
      )}

      {showCheckin && (
        <CheckinCard
          prompt={b.checkin.prompt}
          onPick={async (energy, stress) => {
            const r = await api.buddyHome(uid, { lang, name: user.name, energy, stress });
            setCheckin({ date: todayStr(), energy, stress, stored: r.checkin.stored, reply: r.checkin.reply });
            setRedo(false);
          }}
        />
      )}
      {checkin && (b?.checkin.reply ?? checkin.reply) && (
        <div className="flex items-start gap-2">
          <div className="flex-1 rounded-2xl rounded-tl-md border border-line bg-card px-3.5 py-2.5 text-sm">
            <span className="mr-1" aria-hidden>
              {batteryEmoji(checkin.energy)}
            </span>
            {/* the server's reply is in today's language; the saved one is a fallback while loading */}
            {b?.checkin.reply ?? checkin.reply}
          </div>
          <button
            className="shrink-0 pt-2 text-xs text-ink-2 underline"
            onClick={() => {
              setRedo(true);
              setCheckin(null);
            }}
          >
            {t.today.changeCheckin}
          </button>
        </div>
      )}

      {b && <PlanCard b={b} noDocs={!!noDocs} breakTaken={breakTaken} onBreak={() => setBreakTaken(true)} />}
      {!b && home.error === undefined && <CardSkeleton lines={3} />}

      {b && b.nudges.length > 0 && (
        <Card className="border-warn/50">
          <ul className="space-y-4">
            {b.nudges.map((n) => (
              <li key={n.concept_id}>
                <p className="font-medium">{n.message}</p>
                <p className="mt-1 text-xs text-ink-2">
                  <span className="font-semibold">ℹ️ {t.today.whyShown}:</span> {n.why}
                </p>
                {quizzable(n.concept_id) ? (
                  <ButtonLink
                    href={`/quiz?concept=${encodeURIComponent(n.concept_id)}&n=2`}
                    variant="soft"
                    size="sm"
                    className="mt-2"
                  >
                    ⏱ {t.today.nudgeCta}
                  </ButtonLink>
                ) : (
                  firstPage(n.concept_id) && <p className="mt-2 text-sm text-brand">{t.today.reread(firstPage(n.concept_id)!)}</p>
                )}
              </li>
            ))}
          </ul>
        </Card>
      )}

      {b && b.wins.length > 0 && (
        <Card>
          <h2 className="mb-2 text-sm font-semibold uppercase tracking-wide text-flame">🔥 {t.today.winsTitle}</h2>
          <ul className="space-y-1.5 text-sm">
            {b.wins.map((w, i) => (
              <li key={`${w.kind}-${w.concept_id ?? i}`}>{w.message}</li>
            ))}
          </ul>
        </Card>
      )}

      {/* the forgetting model's full review queue */}
      {!noDocs && (
        <Card>
          <h2 className="text-lg font-semibold">{t.today.reviewsTitle}</h2>
          <p className="mb-3 text-xs text-ink-2">{t.today.reviewsLead}</p>
          {reviews.error ? (
            <ErrorNote error={reviews.error} onRetry={reviews.reload} />
          ) : reviews.loading && !reviews.data ? (
            <div className="space-y-2">
              <div className="h-10 animate-pulse rounded-xl bg-muted" />
              <div className="h-10 animate-pulse rounded-xl bg-muted" />
            </div>
          ) : items.length === 0 ? (
            <p className="text-sm text-ink-2">{t.today.noAnswersYet}</p>
          ) : due.length === 0 ? (
            <p className="text-sm text-ink-2">{t.today.allCaughtUp}</p>
          ) : (
            <ul className="space-y-3">
              {due.map((r) => (
                <li key={r.concept_id} className="flex items-center gap-3">
                  <div className="min-w-0 flex-1">
                    <div className="truncate text-sm font-medium">{name(r.concept_id)}</div>
                    <Meter value={r.p_recall_now} label={t.today.remember(pct(r.p_recall_now))} className="mt-1.5" />
                    <div className="mt-1 text-xs text-ink-2">{t.today.remember(pct(r.p_recall_now))}</div>
                  </div>
                  {quizzable(r.concept_id) ? (
                    <Link
                      href={`/quiz?concept=${encodeURIComponent(r.concept_id)}&n=3`}
                      className="shrink-0 rounded-xl bg-brand-soft px-3 py-2 text-sm font-semibold text-brand"
                    >
                      {t.today.review}
                    </Link>
                  ) : (
                    firstPage(r.concept_id) && (
                      <span className="shrink-0 text-xs text-ink-2">{t.today.reread(firstPage(r.concept_id)!)}</span>
                    )
                  )}
                </li>
              ))}
            </ul>
          )}
          {soon.length > 0 && (
            <div className="mt-4 border-t border-line pt-3">
              <h3 className="mb-1 text-sm font-semibold">{t.today.soonTitle}</h3>
              <ul className="space-y-1 text-sm">
                {soon.map((r) => (
                  <li key={r.concept_id} className="flex justify-between gap-3">
                    <span className="truncate">{name(r.concept_id)}</span>
                    <span className="shrink-0 text-ink-2">
                      {/* not due yet, so "today" means later today */}
                      {dayLabel(r.next_review_at, new Date(), ui) === dayLabel(new Date().toISOString(), new Date(), ui)
                        ? t.today.laterToday
                        : t.today.soonItem(dayLabel(r.next_review_at, new Date(), ui))}
                    </span>
                  </li>
                ))}
              </ul>
            </div>
          )}
        </Card>
      )}
      {docs.error !== undefined && <ErrorNote error={docs.error} onRetry={docs.reload} />}
    </div>
  );
}

function PlanCard({ b, noDocs, breakTaken, onBreak }: { b: BuddyHome; noDocs: boolean; breakTaken: boolean; onBreak: () => void }) {
  const t = useT();
  const rec = b.plan;
  if (rec.kind === "support" && rec.support) return <SupportCard support={rec.support} title={t.chat.supportTitle} />;
  const s = rec.session;
  return (
    <Card>
      <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-brand">{t.today.planTitle}</div>
      <p className="text-lg font-medium leading-snug">{rec.message}</p>
      <div className="mt-3 flex flex-wrap gap-1.5">
        {s.label && <Chip className="bg-brand-soft text-brand">{s.label}</Chip>}
        {rec.method_name && <Chip>{rec.method_name}</Chip>}
        {rec.then && <Chip>☕ {t.today.then(rec.then)}</Chip>}
      </div>
      {rec.focus_names.length > 0 && (
        <p className="mt-3 text-sm">
          <span className="text-ink-2">{t.today.focus}: </span>
          {rec.focus_names.slice(0, 5).join(", ")}
        </p>
      )}
      {rec.reasons.length > 0 && (
        <p className="mt-1 text-xs text-ink-2">
          {t.today.why}: {rec.reasons.filter(Boolean).join(" · ")}
        </p>
      )}
      {!noDocs && (
        <div className="mt-4">
          {s.kind === "quick" || s.kind === "full" ? (
            <ButtonLink href={`/quiz?n=${s.questions}`} size="lg">
              ▶ {t.today.start(s.minutes ?? 10)}
            </ButtonLink>
          ) : breakTaken ? (
            <ButtonLink href="/quiz?n=5" size="lg" variant="soft">
              {t.today.studyAnyway}
            </ButtonLink>
          ) : (
            <Button size="lg" variant="soft" onClick={onBreak}>
              {t.today.breakOk}
            </Button>
          )}
        </div>
      )}
    </Card>
  );
}

const batteryEmoji = (e: number) => (e <= 2 ? "🪫" : "🔋");

function Battery({ level }: { level: number }) {
  // 1 = empty, 5 = full: the bars picture the choice, the label under it says it in words
  return (
    <svg viewBox="0 0 28 16" className="h-5 w-9" aria-hidden>
      <rect x="1" y="1" width="23" height="14" rx="3" fill="none" stroke="currentColor" strokeWidth="1.5" />
      <rect x="25" y="5" width="2" height="6" rx="1" fill="currentColor" />
      {Array.from({ length: level - 1 }, (_, i) => (
        <rect key={i} x={3.5 + i * 5} y="3.5" width="4" height="9" rx="1" className={level <= 2 ? "fill-bad" : "fill-good"} />
      ))}
    </svg>
  );
}

function CheckinCard({ prompt, onPick }: { prompt: string; onPick: (energy: number, stress: number) => Promise<void> }) {
  const t = useT();
  const [stress, setStress] = useState(3);
  const [busy, setBusy] = useState<number | null>(null);
  const [error, setError] = useState<unknown>(null);
  return (
    <Card>
      <h2 className="font-semibold">{prompt}</h2>
      <div className="mt-3 grid grid-cols-5 gap-1.5" role="group" aria-label={prompt}>
        {[1, 2, 3, 4, 5].map((e) => (
          <button
            key={e}
            disabled={busy !== null}
            onClick={async () => {
              setBusy(e);
              setError(null);
              try {
                await onPick(e, stress);
              } catch (err) {
                setError(err);
              } finally {
                setBusy(null);
              }
            }}
            className={cx(
              "flex flex-col items-center gap-1 rounded-xl border border-line py-2 text-[11px] text-ink-2 transition hover:border-brand disabled:opacity-60",
              busy === e && "border-brand bg-brand-soft",
            )}
            aria-label={`${e}/5 ${t.today.energy[e - 1]}`}
          >
            <Battery level={e} />
            {t.today.energy[e - 1]}
          </button>
        ))}
      </div>
      <div className="mt-3 flex items-center gap-2 text-xs">
        <span className="text-ink-2">{t.today.stressQ}</span>
        {[1, 3, 5].map((s) => (
          <button
            key={s}
            onClick={() => setStress(s)}
            aria-pressed={stress === s}
            className={cx("rounded-full border px-2.5 py-1", stress === s ? "border-brand bg-brand-soft text-brand" : "border-line text-ink-2")}
          >
            {t.today.stress[s]}
          </button>
        ))}
      </div>
      <p className="mt-2 text-[11px] text-ink-2">{t.today.checkinPrivacy}</p>
      {error !== null && <ErrorNote error={error} className="mt-2" />}
    </Card>
  );
}
