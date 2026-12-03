"use client";

import Link from "next/link";
import { useSearchParams } from "next/navigation";
import { Suspense, useEffect, useRef, useState } from "react";
import { ErrorNote } from "@/components/ErrorNote";
import { Button, ButtonLink, Card, CardSkeleton, Chip, EmptyState, PageTitle, cx } from "@/components/ui";
import { api } from "@/lib/api";
import { dayLabel, pct } from "@/lib/format";
import { useBuddyLang, useLang, useT, type Dict } from "@/lib/i18n";
import { useUser } from "@/lib/session";
import type { QuizAnswerOut, QuizItem } from "@/lib/types";
import { useApi } from "@/lib/useApi";

export default function QuizPage() {
  return (
    <Suspense fallback={<CardSkeleton lines={4} />}>
      <Quiz />
    </Suspense>
  );
}

function Quiz() {
  const t = useT();
  const params = useSearchParams();
  const concept = params.get("concept") ?? undefined;
  const n = Math.max(1, Math.min(20, Number(params.get("n")) || 5));
  const { userId: uid } = useUser();
  const [round, setRound] = useState(0);
  const docs = useApi(`docs:${uid}`, () => api.documents(uid));
  const quiz = useApi(`quiz:${uid}:${concept ?? ""}:${n}:${round}`, () => api.nextQuiz(uid, n, concept));
  const [making, setMaking] = useState(false);
  const [makeError, setMakeError] = useState<unknown>(null);

  const without = (docs.data?.items ?? []).filter((d) => d.n_questions === 0);

  async function makeQuestions() {
    setMaking(true);
    setMakeError(null);
    try {
      for (const d of without) await api.makeQuiz(uid, d.id);
      docs.reload();
      setRound((r) => r + 1);
    } catch (err) {
      setMakeError(err);
    } finally {
      setMaking(false);
    }
  }

  const title = concept && quiz.data?.items[0] ? t.quiz.single(quiz.data.items[0].concept_name) : t.quiz.title;
  const header = <PageTitle>{title}</PageTitle>;

  if (quiz.error || docs.error)
    return (
      <>
        {header}
        <ErrorNote
          error={quiz.error ?? docs.error}
          onRetry={() => {
            docs.reload();
            quiz.reload();
          }}
        />
      </>
    );
  if (!quiz.data || !docs.data || quiz.loading)
    return (
      <>
        {header}
        <CardSkeleton lines={4} />
      </>
    );
  if (docs.data.items.length === 0)
    return (
      <>
        {header}
        <EmptyState emoji="📄" title={t.quiz.noDocs}>
          <p className="text-sm text-ink-2">{t.quiz.noDocsBody}</p>
          <ButtonLink href="/me#notes" className="mt-2">
            {t.quiz.upload}
          </ButtonLink>
        </EmptyState>
      </>
    );
  if (quiz.data.items.length === 0)
    return (
      <>
        {header}
        {concept ? (
          <EmptyState emoji="🤷" title={t.quiz.noneForTopic}>
            <p className="text-sm text-ink-2">{t.quiz.noneForTopicBody}</p>
            <ButtonLink href="/quiz" variant="soft" className="mt-2">
              {t.quiz.allTopics}
            </ButtonLink>
          </EmptyState>
        ) : without.length > 0 ? (
          <EmptyState emoji="✍️" title={t.quiz.makeTitle}>
            <p className="text-sm text-ink-2">{t.quiz.makeBody(without.length)}</p>
            <Button className="mt-2" busy={making} onClick={makeQuestions}>
              {making ? t.quiz.making : t.quiz.make}
            </Button>
            {makeError !== null && <ErrorNote error={makeError} className="mt-2 text-left" />}
          </EmptyState>
        ) : (
          <EmptyState emoji="🎉" title={t.quiz.noneLeft}>
            <p className="text-sm text-ink-2">{t.quiz.noneLeftBody}</p>
            <ButtonLink href="/" variant="soft" className="mt-2">
              {t.quiz.toToday}
            </ButtonLink>
          </EmptyState>
        )}
      </>
    );

  return (
    <>
      {header}
      <Session key={round} uid={uid} items={quiz.data.items} onAgain={() => setRound((r) => r + 1)} />
    </>
  );
}

type Done = { item: QuizItem; out: QuizAnswerOut };

/** "Why this question": the queue's reason with the model's own numbers (M10: explain the ML in the UI). */
function whyText(item: QuizItem, t: Dict) {
  switch (item.reason_kind) {
    case "review":
      return t.quiz.why.review(pct(item.p_recall === null ? null : 1 - item.p_recall));
    case "weak":
      return t.quiz.why.weak(pct(item.mastery));
    case "new":
      return t.quiz.why.new(item.page);
    case "fresh":
      return t.quiz.why.fresh;
    default:
      return t.quiz.why.practice(pct(item.mastery));
  }
}

const FAR_DAYS = 60;
const daysAhead = (iso: string) => (Date.parse(iso) - Date.now()) / 86_400_000;

const now = () => performance.now();
/** seconds since `start`, one decimal: the response time the forgetting model uses */
const secondsSince = (start: number) => Math.round((now() - start) / 100) / 10;

function Session({ uid, items, onAgain }: { uid: string; items: QuizItem[]; onAgain: () => void }) {
  const t = useT();
  const lang = useBuddyLang(); // the setting, or (auto) how you write
  const { ui } = useLang();
  const [index, setIndex] = useState(0);
  const [done, setDone] = useState<Done[]>([]);
  const [current, setCurrent] = useState<{ out: QuizAnswerOut; choice?: number } | null>(null);
  const [text, setText] = useState("");
  const [busy, setBusy] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const shownAt = useRef(0);

  useEffect(() => {
    shownAt.current = now();
  }, [index]);

  if (index >= items.length) return <Summary done={done} onAgain={onAgain} />;
  const item = items[index];

  async function submit(a: { choice?: number; answer?: string }) {
    if (busy || current) return;
    setBusy(true);
    setError(null);
    try {
      const out = await api.answer(uid, item.question_id, {
        ...a,
        response_time: secondsSince(shownAt.current),
        lang,
      });
      setCurrent({ out, choice: a.choice });
      setDone((d) => [...d, { item, out }]);
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  function next() {
    setCurrent(null);
    setText("");
    setIndex((i) => i + 1);
  }

  const out = current?.out;
  return (
    <div className="space-y-4">
      <div>
        <div className="mb-1.5 flex justify-between text-xs text-ink-2">
          <span>{t.quiz.progress(index + 1, items.length)}</span>
          <span>
            {done.filter((d) => d.out.correct).length} ✅
          </span>
        </div>
        <div className="flex gap-1" aria-hidden>
          {items.map((it, i) => (
            <div
              key={it.question_id}
              className={cx(
                "h-1.5 flex-1 rounded-full",
                i < done.length ? (done[i].out.correct ? "bg-good" : "bg-bad") : i === index ? "bg-brand" : "bg-muted",
              )}
            />
          ))}
        </div>
      </div>

      <Card>
        <div className="mb-2 flex flex-wrap items-center gap-1.5">
          <Chip className="bg-brand-soft text-brand">{item.concept_name}</Chip>
        </div>
        <p className="mb-3 text-xs text-ink-2">
          <span className="font-semibold">ℹ️ {t.quiz.whyThis}:</span> {whyText(item, t)}
        </p>
        <h2 className="whitespace-pre-line text-lg font-medium leading-snug">{item.question}</h2>

        {item.kind === "mcq" ? (
          <ul className="mt-4 space-y-2">
            {item.options.map((opt, i) => {
              const isAnswer = out && out.answer_index === i;
              const isWrongPick = out && current?.choice === i && !out.correct;
              return (
                <li key={i}>
                  <button
                    disabled={!!out || busy}
                    onClick={() => submit({ choice: i })}
                    className={cx(
                      "flex w-full items-start gap-3 rounded-xl border px-3 py-3 text-left text-sm transition",
                      !out && "border-line hover:border-brand hover:bg-brand-soft/40",
                      isAnswer && "border-good bg-good/10",
                      isWrongPick && "border-bad bg-bad/10",
                      out && !isAnswer && !isWrongPick && "border-line opacity-60",
                    )}
                  >
                    <span className="mt-px font-semibold text-ink-2">{"ABCD"[i]}</span>
                    <span className="flex-1">{opt}</span>
                    {isAnswer && <span aria-label="correct">✅</span>}
                    {isWrongPick && <span aria-label="your answer">❌</span>}
                  </button>
                </li>
              );
            })}
          </ul>
        ) : (
          <form
            className="mt-4 space-y-2"
            onSubmit={(e) => {
              e.preventDefault();
              if (text.trim()) void submit({ answer: text.trim() });
            }}
          >
            <textarea
              value={text}
              onChange={(e) => setText(e.target.value)}
              disabled={!!out || busy}
              rows={3}
              maxLength={500}
              placeholder={t.quiz.typeAnswer}
              className="w-full rounded-xl border border-line bg-page px-3 py-2 text-base outline-none focus:border-brand"
            />
            {!out && (
              <div className="flex gap-2">
                <Button type="submit" busy={busy} disabled={!text.trim()} className="flex-1">
                  {t.quiz.check}
                </Button>
                <Button type="button" variant="ghost" disabled={busy} onClick={() => submit({ answer: t.quiz.dontKnow })}>
                  {t.quiz.dontKnow}
                </Button>
              </div>
            )}
          </form>
        )}
        {error !== null && <ErrorNote error={error} className="mt-3" />}
      </Card>

      {out && (
        <Card className={out.correct ? "border-good/50" : "border-bad/40"} aria-live="polite">
          <div className="text-lg font-semibold">{out.buddy?.message ?? (out.correct ? t.quiz.right : t.quiz.wrong)}</div>
          {out.feedback && <p className="mt-1 text-sm">{out.feedback}</p>}
          {!out.correct && (
            <p className="mt-2 text-sm">
              <span className="font-semibold">{t.quiz.answerWas}: </span>
              {out.correct_answer}
            </p>
          )}
          {out.explanation && <p className="mt-2 text-sm text-ink-2">{out.explanation}</p>}
          <p className="mt-3 text-xs text-ink-2">
            📄 {t.quiz.source}: {out.citation.document_title} · {t.common.page(out.citation.page)}
          </p>
          <p className="mt-2 text-xs text-ink-2">
            {daysAhead(out.logged.next_review_at) > FAR_DAYS
              ? t.quiz.nextReviewFar
              : t.quiz.nextReview(dayLabel(out.logged.next_review_at, new Date(), ui))}
          </p>
          <div className="mt-3 grid grid-cols-2 gap-2 text-center">
            <div className="rounded-xl bg-muted p-2">
              <div className="text-xs text-ink-2">{t.quiz.recallNow}</div>
              <div className="font-semibold">{pct(out.logged.p_recall_now)}</div>
            </div>
            <div className="rounded-xl bg-muted p-2">
              <div className="text-xs text-ink-2">{t.quiz.mastery}</div>
              <div className="font-semibold">{pct(out.logged.mastery)}</div>
            </div>
          </div>
          <Button size="lg" className="mt-4" onClick={next} autoFocus>
            {index + 1 < items.length ? t.quiz.next : t.quiz.results}
          </Button>
        </Card>
      )}
    </div>
  );
}

function Summary({ done, onAgain }: { done: Done[]; onAgain: () => void }) {
  const t = useT();
  const right = done.filter((d) => d.out.correct).length;
  return (
    <div className="space-y-4">
      <Card className="text-center">
        <div className="text-4xl" aria-hidden>
          {right === done.length ? "🏆" : right >= done.length / 2 ? "🔥" : "💪"}
        </div>
        <h2 className="mt-2 text-2xl font-bold">{t.quiz.doneTitle(right, done.length)}</h2>
        <p className="mt-1 text-sm text-ink-2">{right >= done.length * 0.7 ? t.quiz.doneGreat : t.quiz.doneOk}</p>
        <Link href="/me#feedback" className="mt-2 inline-block text-xs text-brand underline">
          {t.me.tellMe}
        </Link>
      </Card>
      <Card>
        <ul className="space-y-2 text-sm">
          {done.map((d) => (
            <li key={d.item.question_id} className="flex items-center justify-between gap-3">
              <span className="truncate">
                {d.out.correct ? "✅" : "❌"} {d.item.concept_name}
              </span>
              <span className="shrink-0 text-xs text-ink-2">
                {t.quiz.mastery} {pct(d.out.logged.mastery)}
              </span>
            </li>
          ))}
        </ul>
      </Card>
      <div className="grid grid-cols-2 gap-2">
        <Button variant="soft" onClick={onAgain}>
          {t.quiz.again}
        </Button>
        <ButtonLink href="/">{t.quiz.toToday}</ButtonLink>
      </div>
    </div>
  );
}
