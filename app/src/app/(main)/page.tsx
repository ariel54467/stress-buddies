"use client";

import Link from "next/link";
import { useState } from "react";
import { ErrorNote } from "@/components/ErrorNote";
import { SupportCard } from "@/components/SupportCard";
import { ButtonLink, Card, CardSkeleton, Chip, Meter } from "@/components/ui";
import { api } from "@/lib/api";
import { conceptNames, dayLabel, daysUntil, greetingHour, pct, questionsFor } from "@/lib/format";
import { useLang, useT } from "@/lib/i18n";
import { useUser } from "@/lib/session";
import { useApi } from "@/lib/useApi";

const DAILY_CAP = 10; // same cap as the coach and the quiz queue

export default function TodayPage() {
  const t = useT();
  const { ui } = useLang();
  const user = useUser();
  const uid = user.userId;
  const docs = useApi(`docs:${uid}`, () => api.documents(uid));
  const coach = useApi(`coach:${uid}`, () => api.coach(uid));
  const reviews = useApi(`reviews:${uid}`, () => api.nextReviews(uid, 7, 200));
  const concepts = useApi(`concepts:${uid}`, () => api.concepts(uid));
  const settings = useApi(`settings:${uid}`, () => api.settings(uid));
  const [breakTaken, setBreakTaken] = useState(false);
  const name = conceptNames(concepts.data?.items);

  const items = reviews.data?.items ?? [];
  const due = items.filter((r) => r.due).sort((a, b) => a.p_recall_now - b.p_recall_now).slice(0, DAILY_CAP);
  const soon = items
    .filter((r) => !r.due)
    .sort((a, b) => a.next_review_at.localeCompare(b.next_review_at))
    .slice(0, 5);
  const examDays = settings.data?.exam_date ? daysUntil(settings.data.exam_date) : null;
  const rec = coach.data?.recommendation;
  const noDocs = docs.data && docs.data.items.length === 0;

  return (
    <div className="space-y-4">
      <div>
        <h1 className="text-2xl font-bold tracking-tight">
          {t.today.greet[greetingHour()]}, {user.name} 👋
        </h1>
        {examDays !== null && examDays >= 0 && <p className="mt-1 font-medium text-brand">{t.today.examIn(examDays)}</p>}
        {coach.data?.inputs.progress_headline && (
          <p className="mt-1 text-sm text-ink-2">{coach.data.inputs.progress_headline}</p>
        )}
      </div>

      {noDocs && (
        <Card className="border-brand/40">
          <h2 className="text-lg font-semibold">{t.today.firstTitle}</h2>
          <p className="mt-1 text-sm text-ink-2">{t.today.firstBody}</p>
          <ButtonLink href="/me#notes" size="lg" className="mt-4">
            📄 {t.today.firstCta}
          </ButtonLink>
        </Card>
      )}

      {/* the coach: one suggestion, and why */}
      {coach.error ? (
        <ErrorNote error={coach.error} onRetry={coach.reload} />
      ) : !rec ? (
        <CardSkeleton lines={3} />
      ) : rec.kind === "support" && rec.support ? (
        <SupportCard support={rec.support} title={t.chat.supportTitle} />
      ) : (
        <Card>
          <div className="mb-1 text-xs font-semibold uppercase tracking-wide text-brand">{t.today.planTitle}</div>
          <p className="text-lg font-medium leading-snug">{rec.message}</p>
          <div className="mt-3 flex flex-wrap gap-1.5">
            {rec.method_name && <Chip>{rec.method_name}</Chip>}
            {rec.minutes != null && <Chip>⏱ {t.common.minutes(rec.minutes)}</Chip>}
            {rec.then && <Chip>☕ {t.today.then(rec.then)}</Chip>}
          </div>
          {rec.focus.length > 0 && (
            <p className="mt-3 text-sm">
              <span className="text-ink-2">{t.today.focus}: </span>
              {rec.focus.slice(0, 5).map(name).join(", ")}
            </p>
          )}
          {rec.reasons.length > 0 && (
            <p className="mt-1 text-xs text-ink-2">
              {t.today.why}: {rec.reasons.filter(Boolean).join(" · ")}
            </p>
          )}
          {!noDocs && (
            <div className="mt-4">
              {rec.kind === "study" ? (
                <ButtonLink href={`/quiz?n=${questionsFor(rec.minutes)}`} size="lg">
                  ▶ {t.today.start(rec.minutes ?? 10)}
                </ButtonLink>
              ) : breakTaken ? (
                <ButtonLink href="/quiz?n=5" size="lg" variant="soft">
                  {t.today.studyAnyway}
                </ButtonLink>
              ) : (
                <button
                  onClick={() => setBreakTaken(true)}
                  className="w-full rounded-xl bg-brand-soft px-5 py-3.5 font-semibold text-brand"
                >
                  {t.today.breakOk}
                </button>
              )}
            </div>
          )}
        </Card>
      )}

      {/* the forgetting model's review queue */}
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
                  <Link
                    href={`/quiz?concept=${encodeURIComponent(r.concept_id)}&n=3`}
                    className="shrink-0 rounded-xl bg-brand-soft px-3 py-2 text-sm font-semibold text-brand"
                  >
                    {t.today.review}
                  </Link>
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
