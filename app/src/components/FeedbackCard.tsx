"use client";

import { useState } from "react";
import { api } from "@/lib/api";
import { useBuddyLang, useT } from "@/lib/i18n";
import type { FeedbackIn } from "@/lib/types";
import { ErrorNote } from "./ErrorNote";
import { Button, Card, cx } from "./ui";

/** The beta's three questions from the plan: helpful? annoying? too casual? (+ a comment). */
export function FeedbackCard({ userId }: { userId: string }) {
  const t = useT();
  const lang = useBuddyLang();
  const [fb, setFb] = useState<FeedbackIn>({});
  const [busy, setBusy] = useState(false);
  const [sent, setSent] = useState(false);
  const [error, setError] = useState<unknown>(null);
  const empty = !fb.helpful && !fb.annoying && !fb.tone && !fb.comment?.trim();

  async function send() {
    setBusy(true);
    setError(null);
    try {
      await api.feedback(userId, { ...fb, comment: fb.comment?.trim() ?? "", lang });
      setSent(true);
      setFb({});
    } catch (err) {
      setError(err);
    } finally {
      setBusy(false);
    }
  }

  const scale = (key: "helpful" | "annoying", label: string) => (
    <div>
      <div className="mb-1 text-sm font-medium">{label}</div>
      <div className="flex gap-1.5" role="radiogroup" aria-label={label}>
        {[1, 2, 3, 4, 5].map((v) => (
          <button
            key={v}
            role="radio"
            aria-checked={fb[key] === v}
            aria-label={`${label} ${v}/5`}
            onClick={() => setFb((f) => ({ ...f, [key]: v }))}
            className={cx(
              "h-9 flex-1 rounded-lg border text-sm font-semibold",
              fb[key] === v ? "border-brand bg-brand text-brand-ink" : "border-line text-ink-2",
            )}
          >
            {v}
          </button>
        ))}
      </div>
      <div className="mt-0.5 flex justify-between text-[11px] text-ink-2">
        <span>{t.me.scale[0]}</span>
        <span>{t.me.scale[4]}</span>
      </div>
    </div>
  );

  return (
    <Card id="feedback" className="scroll-mt-20 space-y-3">
      <div>
        <h2 className="text-lg font-semibold">{t.me.feedback}</h2>
        <p className="text-xs text-ink-2">{t.me.feedbackLead}</p>
      </div>
      {scale("helpful", t.me.helpful)}
      {scale("annoying", t.me.annoying)}
      <div>
        <div className="mb-1 text-sm font-medium">{t.me.tone}</div>
        <div className="flex gap-1.5" role="radiogroup" aria-label={t.me.tone}>
          {(["too_casual", "just_right", "too_formal"] as const).map((v) => (
            <button
              key={v}
              role="radio"
              aria-checked={fb.tone === v}
              onClick={() => setFb((f) => ({ ...f, tone: v }))}
              className={cx(
                "flex-1 rounded-lg border px-2 py-1.5 text-sm",
                fb.tone === v ? "border-brand bg-brand-soft text-brand" : "border-line text-ink-2",
              )}
            >
              {t.me.tones[v]}
            </button>
          ))}
        </div>
      </div>
      <textarea
        value={fb.comment ?? ""}
        onChange={(e) => setFb((f) => ({ ...f, comment: e.target.value }))}
        placeholder={t.me.comment}
        aria-label={t.me.comment}
        maxLength={1000}
        rows={2}
        className="w-full rounded-xl border border-line bg-page px-3 py-2 text-base outline-none focus:border-brand"
      />
      <Button onClick={send} busy={busy} disabled={empty}>
        {t.me.send}
      </Button>
      {sent && (
        <p className="text-sm text-good-ink" aria-live="polite">
          {t.me.thanks}
        </p>
      )}
      {error !== null && <ErrorNote error={error} />}
    </Card>
  );
}
