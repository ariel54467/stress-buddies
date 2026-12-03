"use client";

import { Fragment, useEffect, useRef, useState } from "react";
import { ErrorNote } from "@/components/ErrorNote";
import { SupportCard } from "@/components/SupportCard";
import { Button, ButtonLink, Card, EmptyState, PageTitle, Spinner, cx } from "@/components/ui";
import { api } from "@/lib/api";
import { rememberWriting, useLang, useT } from "@/lib/i18n";
import { useUser } from "@/lib/session";
import type { ChatOut, ChatTurn, Citation } from "@/lib/types";
import { useApi } from "@/lib/useApi";

type Msg = { id: number; role: "user" | "assistant"; content: string; out?: ChatOut; error?: unknown };

const HISTORY_TURNS = 6;

// chat text stays in this browser tab only (sessionStorage); the server never stores it
function loadChat(key: string): Msg[] {
  if (typeof window === "undefined") return [];
  try {
    return (JSON.parse(sessionStorage.getItem(key) ?? "[]") as Msg[]).filter((m) => !m.error);
  } catch {
    return [];
  }
}

export default function ChatPage() {
  const t = useT();
  const { choice } = useLang();
  const { userId: uid } = useUser();
  const storeKey = `sb.chat.${uid}`;
  const docs = useApi(`docs:${uid}`, () => api.documents(uid));
  const concepts = useApi(`concepts:${uid}`, () => api.concepts(uid));
  const [msgs, setMsgs] = useState<Msg[]>(() => loadChat(storeKey));
  const [input, setInput] = useState("");
  const [busy, setBusy] = useState(false);
  const [only, setOnly] = useState<number[]>([]);
  const endRef = useRef<HTMLDivElement>(null);

  useEffect(() => {
    try {
      sessionStorage.setItem(storeKey, JSON.stringify(msgs.filter((m) => !m.error)));
    } catch {
      /* storage full / private mode */
    }
    endRef.current?.scrollIntoView({ behavior: "smooth", block: "end" });
  }, [msgs, storeKey]);

  async function send(text: string) {
    const message = text.trim();
    if (!message || busy) return;
    const history: ChatTurn[] = msgs
      .filter((m) => !m.error)
      .slice(-HISTORY_TURNS)
      .map((m) => ({ role: m.role, content: m.content }));
    const id = Date.now();
    setMsgs((m) => [...m, { id, role: "user", content: message }]);
    setInput("");
    setBusy(true);
    try {
      const out = await api.chat(uid, message, history, only, choice);
      if (choice === "auto") rememberWriting(out.language); // "auto" = the buddy follows how you write
      setMsgs((m) => [...m, { id: id + 1, role: "assistant", content: out.answer, out }]);
    } catch (error) {
      setMsgs((m) => [...m, { id: id + 1, role: "assistant", content: "", error }]);
    } finally {
      setBusy(false);
    }
  }

  const documents = docs.data?.items ?? [];
  const suggestions = (concepts.data?.items ?? []).slice(1, 4).map((c) => t.chat.suggest(c.name));

  return (
    <div className="flex flex-col">
      <PageTitle
        right={
          msgs.length > 0 && (
            <Button variant="ghost" size="sm" onClick={() => setMsgs([])}>
              {t.chat.clear}
            </Button>
          )
        }
      >
        {t.chat.title}
      </PageTitle>

      {documents.length > 1 && (
        <div className="-mx-4 mb-3 flex gap-2 overflow-x-auto px-4 pb-1">
          <FilterChip active={only.length === 0} onClick={() => setOnly([])}>
            {t.chat.all}
          </FilterChip>
          {documents.map((d) => (
            <FilterChip
              key={d.id}
              active={only.includes(d.id)}
              onClick={() => setOnly((o) => (o.includes(d.id) ? o.filter((x) => x !== d.id) : [...o, d.id]))}
            >
              {d.title}
            </FilterChip>
          ))}
        </div>
      )}

      {docs.error ? (
        <ErrorNote error={docs.error} onRetry={docs.reload} />
      ) : docs.data && documents.length === 0 ? (
        <EmptyState emoji="📄" title={t.chat.emptyTitle}>
          <p className="text-sm text-ink-2">{t.chat.noDocs}</p>
          <ButtonLink href="/me#notes" className="mt-2">
            {t.quiz.upload}
          </ButtonLink>
        </EmptyState>
      ) : msgs.length === 0 ? (
        <Card className="text-center">
          <div className="text-3xl" aria-hidden>
            💬
          </div>
          <h2 className="mt-1 font-semibold">{t.chat.emptyTitle}</h2>
          <p className="mt-1 text-sm text-ink-2">{t.chat.emptyBody}</p>
          <div className="mt-3 flex flex-wrap justify-center gap-2">
            {suggestions.map((s) => (
              <button
                key={s}
                onClick={() => send(s)}
                className="rounded-full border border-line px-3 py-1.5 text-sm hover:border-brand"
              >
                {s}
              </button>
            ))}
          </div>
        </Card>
      ) : null}

      <ol className="mt-2 space-y-3" aria-live="polite">
        {msgs.map((m) =>
          m.role === "user" ? (
            <li key={m.id} className="flex justify-end">
              <div className="max-w-[85%] whitespace-pre-line rounded-2xl rounded-br-md bg-brand px-3.5 py-2.5 text-sm text-brand-ink">
                {m.content}
              </div>
            </li>
          ) : (
            <li key={m.id} className="flex justify-start">
              {m.error ? (
                <ErrorNote error={m.error} className="max-w-[90%]" />
              ) : m.out?.mode === "support" && m.out.support ? (
                <div className="max-w-[95%]">
                  <SupportCard support={m.out.support} title={t.chat.supportTitle} />
                </div>
              ) : (
                <BuddyAnswer out={m.out!} />
              )}
            </li>
          ),
        )}
        {busy && (
          <li className="flex items-center gap-2 text-sm text-ink-2">
            <Spinner className="h-4 w-4" /> {t.chat.thinking}
          </li>
        )}
      </ol>
      <div ref={endRef} />

      {/* the composer sits above the tab bar */}
      <form
        className="fixed inset-x-0 bottom-[calc(3.75rem+env(safe-area-inset-bottom))] z-10 border-t border-line bg-page/95 backdrop-blur"
        onSubmit={(e) => {
          e.preventDefault();
          void send(input);
        }}
      >
        <div className="mx-auto flex max-w-xl items-end gap-2 px-4 py-2">
          <textarea
            value={input}
            onChange={(e) => setInput(e.target.value)}
            onKeyDown={(e) => {
              if (e.key === "Enter" && !e.shiftKey && !e.nativeEvent.isComposing) {
                e.preventDefault();
                void send(input);
              }
            }}
            rows={1}
            maxLength={2000}
            placeholder={t.chat.placeholder}
            aria-label={t.chat.placeholder}
            disabled={documents.length === 0}
            className="max-h-32 min-h-11 flex-1 resize-none rounded-2xl border border-line bg-card px-3.5 py-2.5 text-base outline-none focus:border-brand"
          />
          <Button type="submit" busy={busy} disabled={!input.trim() || documents.length === 0} aria-label={t.chat.send}>
            ➤
          </Button>
        </div>
      </form>
      <p className="mb-16 mt-4 text-center text-xs text-ink-2">{t.chat.notStored}</p>
    </div>
  );
}

function FilterChip({ active, onClick, children }: { active: boolean; onClick: () => void; children: React.ReactNode }) {
  return (
    <button
      onClick={onClick}
      aria-pressed={active}
      className={cx(
        "max-w-[60%] shrink-0 truncate rounded-full border px-3 py-1 text-sm",
        active ? "border-brand bg-brand-soft text-brand" : "border-line text-ink-2",
      )}
    >
      {children}
    </button>
  );
}

/** The answer with its [n] markers turned into buttons that open the quoted page. */
function BuddyAnswer({ out }: { out: ChatOut }) {
  const t = useT();
  const [open, setOpen] = useState<number | null>(null);
  const byN = new Map(out.citations.map((c) => [c.n, c]));
  const parts = out.answer.split(/(\[\d+\])/g);
  return (
    <div className="max-w-[90%] rounded-2xl rounded-bl-md border border-line bg-card px-3.5 py-2.5 text-sm">
      <p className="whitespace-pre-line leading-relaxed">
        {parts.map((p, i) => {
          const m = /^\[(\d+)\]$/.exec(p);
          const c = m ? byN.get(Number(m[1])) : undefined;
          return c ? (
            <button
              key={i}
              onClick={() => setOpen(open === c.n ? null : c.n)}
              className="mx-0.5 inline-flex h-5 min-w-5 items-center justify-center rounded-md bg-brand-soft px-1 align-text-top text-[11px] font-semibold text-brand"
              aria-label={`${t.chat.sources} ${c.n}: ${c.document_title} ${t.common.page(c.page)}`}
            >
              {c.n}
            </button>
          ) : (
            <Fragment key={i}>{p}</Fragment>
          );
        })}
      </p>
      {open !== null && byN.get(open) && <Quote c={byN.get(open)!} />}
      {out.citations.length > 0 && (
        <div className="mt-2 flex flex-wrap gap-1.5 border-t border-line pt-2">
          {out.citations.map((c) => (
            <button
              key={c.n}
              onClick={() => setOpen(open === c.n ? null : c.n)}
              className={cx(
                "rounded-full px-2 py-0.5 text-xs",
                open === c.n ? "bg-brand text-brand-ink" : "bg-muted text-ink-2",
              )}
            >
              [{c.n}] {c.document_title} · {t.common.page(c.page)}
            </button>
          ))}
        </div>
      )}
      {out.mode === "offline" && out.in_notes && <p className="mt-2 text-xs text-ink-2">ℹ️ {t.chat.offline}</p>}
    </div>
  );
}

function Quote({ c }: { c: Citation }) {
  return (
    <blockquote className="mt-2 rounded-xl border-l-4 border-brand bg-muted px-3 py-2 text-xs">
      “{c.quote}”
      <div className="mt-1 text-ink-2">
        {c.document_title} · p. {c.page}
      </div>
    </blockquote>
  );
}
