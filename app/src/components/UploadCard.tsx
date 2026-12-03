"use client";

import { useRef, useState } from "react";
import { ApiError, api } from "@/lib/api";
import { useT } from "@/lib/i18n";
import type { DocumentOut } from "@/lib/types";
import { ErrorNote } from "./ErrorNote";
import { Button, Spinner } from "./ui";

type Step = "idle" | "reading" | "quiz" | "done";

// the API's MAX_UPLOAD_MB (and next.config.ts proxyClientMaxBodySize): say "too big" before uploading
export const MAX_UPLOAD_BYTES = 30 * 1024 * 1024;

/** Pick a PDF -> upload (text, chunks, embeddings) -> make its quiz questions right away. */
export function UploadCard({
  userId,
  courses,
  onDone,
}: {
  userId: string;
  courses: string[];
  onDone: (doc: DocumentOut) => void;
}) {
  const t = useT();
  const fileRef = useRef<HTMLInputElement>(null);
  const [course, setCourse] = useState("");
  const [step, setStep] = useState<Step>("idle");
  const [msg, setMsg] = useState("");
  const [error, setError] = useState<unknown>(null);

  async function upload(file: File) {
    setError(null);
    setMsg("");
    if (file.size > MAX_UPLOAD_BYTES) {
      setError(new ApiError(413, "too big"));
      if (fileRef.current) fileRef.current.value = "";
      return;
    }
    setStep("reading");
    try {
      const doc = await api.upload(userId, file, course.trim() || undefined);
      let questions = doc.n_questions;
      if (!questions) {
        setStep("quiz");
        questions = (await api.makeQuiz(userId, doc.id)).n_questions;
      }
      setStep("done");
      setMsg(doc.created ? t.me.uploaded(doc.n_pages, questions) : t.me.already);
      onDone({ ...doc, n_questions: questions });
    } catch (err) {
      setStep("idle");
      setError(err);
    } finally {
      if (fileRef.current) fileRef.current.value = "";
    }
  }

  const busy = step === "reading" || step === "quiz";
  return (
    <div className="space-y-3">
      <input
        list="sb-courses"
        value={course}
        onChange={(e) => setCourse(e.target.value)}
        placeholder={t.me.course}
        maxLength={64}
        disabled={busy}
        className="w-full rounded-xl border border-line bg-page px-3 py-2.5 text-sm outline-none focus:border-brand"
      />
      <datalist id="sb-courses">
        {courses.map((c) => (
          <option key={c} value={c} />
        ))}
      </datalist>
      <input
        ref={fileRef}
        type="file"
        accept="application/pdf,.pdf"
        className="hidden"
        onChange={(e) => {
          const f = e.target.files?.[0];
          if (f) void upload(f);
        }}
      />
      <Button size="lg" busy={busy} onClick={() => fileRef.current?.click()}>
        {busy ? (step === "reading" ? t.me.uploading : t.me.makingQuiz) : `📄 ${t.me.choose}`}
      </Button>
      {busy && (
        <p className="flex items-center gap-2 text-xs text-ink-2" aria-live="polite">
          <Spinner className="h-3 w-3" /> {step === "reading" ? t.me.uploading : t.quiz.making}
        </p>
      )}
      {msg && !busy && (
        <p className="text-sm text-good-ink" aria-live="polite">
          ✓ {msg}
        </p>
      )}
      {error !== null && <ErrorNote error={error} />}
    </div>
  );
}
