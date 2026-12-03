"use client";

import { ErrorNote } from "@/components/ErrorNote";
import { Card, CardSkeleton, Meter, PageTitle, StatTile, cx } from "@/components/ui";
import { api } from "@/lib/api";
import { conceptNames, pct } from "@/lib/format";
import { useT } from "@/lib/i18n";
import { useUser } from "@/lib/session";
import { useApi } from "@/lib/useApi";

export default function ProgressPage() {
  const t = useT();
  const { userId: uid } = useUser();
  const progress = useApi(`progress:${uid}`, () => api.progress(uid));
  const mastery = useApi(`mastery:${uid}`, () => api.mastery(uid));
  const concepts = useApi(`concepts:${uid}`, () => api.concepts(uid));
  // every concept's recall now (a horizon of 100 years = the whole table)
  const recall = useApi(`recall:${uid}`, () => api.nextReviews(uid, 36500, 500));
  const name = conceptNames(concepts.data?.items);
  const error = progress.error ?? mastery.error ?? recall.error;

  if (error)
    return (
      <>
        <PageTitle>{t.progress.title}</PageTitle>
        <ErrorNote
          error={error}
          onRetry={() => {
            progress.reload();
            mastery.reload();
            recall.reload();
          }}
        />
      </>
    );

  const p = progress.data?.progress;
  const recallNow = new Map((recall.data?.items ?? []).map((r) => [r.concept_id, r.p_recall_now]));
  const rows = [...(mastery.data?.items ?? [])].sort((a, b) => a.mastery - b.mastery);
  const practised = new Set(rows.map((r) => r.concept_id));
  const notStarted = (concepts.data?.items ?? []).filter((c) => !practised.has(c.concept_id));
  const change = p?.accuracy_change_pp;

  return (
    <div className="space-y-4">
      <PageTitle>{t.progress.title}</PageTitle>
      {!p ? (
        <CardSkeleton lines={2} />
      ) : (
        <>
          <div className="grid grid-cols-3 gap-2">
            <StatTile label={t.progress.score} value={p.score} sub={t.progress.scoreSub} />
            <StatTile
              label={t.progress.streak}
              value={
                <span>
                  <span aria-hidden>{p.streak_days > 0 ? "🔥" : "💤"}</span> {p.streak_days}
                </span>
              }
              sub={t.progress.streakDays(p.streak_days)}
            />
            <StatTile
              label={t.progress.accuracy}
              value={pct(p.week.accuracy)}
              sub={
                change === null || change === undefined ? (
                  t.progress.noLast
                ) : (
                  <span className={cx(change > 0 && "text-good-ink", change < 0 && "text-bad-ink")}>
                    {t.progress.vsLast(change)}
                  </span>
                )
              }
            />
          </div>
          <Card>
            <div className="flex items-center justify-between gap-2">
              <span className="font-semibold">{t.progress.trend[p.trend.label] ?? p.trend.label}</span>
            </div>
            <p className="mt-1 text-sm">{p.headline}</p>
            <p className="mt-1 text-xs text-ink-2">{t.progress.trendHelp[p.trend.label]}</p>
          </Card>
        </>
      )}

      <Card>
        <h2 className="text-lg font-semibold">{t.progress.masteryTitle}</h2>
        <p className="mb-3 text-xs text-ink-2">{t.progress.masteryLead}</p>
        {!mastery.data ? (
          <div className="space-y-2">
            <div className="h-10 animate-pulse rounded-xl bg-muted" />
            <div className="h-10 animate-pulse rounded-xl bg-muted" />
          </div>
        ) : rows.length === 0 ? (
          <p className="text-sm text-ink-2">{t.progress.nothing}</p>
        ) : (
          <ul className="space-y-3">
            {rows.map((r) => (
              <li key={r.concept_id}>
                <div className="flex items-baseline justify-between gap-3 text-sm">
                  <span className="truncate font-medium">{name(r.concept_id)}</span>
                  <span className="shrink-0 tabular-nums">
                    {r.mastered && <span className="mr-2 text-xs font-semibold text-good-ink">{t.progress.mastered}</span>}
                    {pct(r.mastery)}
                  </span>
                </div>
                <Meter value={r.mastery} label={`${name(r.concept_id)} ${t.quiz.mastery}`} className="mt-1.5" />
                <div className="mt-1 text-xs text-ink-2">
                  {t.progress.row(r.n_answers, pct(r.accuracy), pct(recallNow.get(r.concept_id)))}
                </div>
              </li>
            ))}
          </ul>
        )}
        {notStarted.length > 0 && (
          <details className="mt-4 border-t border-line pt-3 text-sm">
            <summary className="cursor-pointer text-ink-2">{t.progress.notStarted(notStarted.length)}</summary>
            <ul className="mt-2 list-disc space-y-0.5 pl-5 text-ink-2">
              {notStarted.map((c) => (
                <li key={c.concept_id}>{c.name}</li>
              ))}
            </ul>
          </details>
        )}
      </Card>
      <p className="px-1 text-xs text-ink-2">{t.progress.howScore}</p>
      <Card>
        <details>
          <summary className="cursor-pointer font-semibold">{t.progress.howTitle}</summary>
          <ul className="mt-3 list-disc space-y-2 pl-5 text-sm text-ink-2">
            {t.progress.how.map((line) => (
              <li key={line}>{line}</li>
            ))}
          </ul>
        </details>
      </Card>
    </div>
  );
}
