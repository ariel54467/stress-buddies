"use client";

import { useRouter } from "next/navigation";
import { useState, useSyncExternalStore } from "react";
import { ErrorNote } from "@/components/ErrorNote";
import { FeedbackCard } from "@/components/FeedbackCard";
import { UploadCard } from "@/components/UploadCard";
import { Button, Card, PageTitle, cx } from "@/components/ui";
import { ApiError, api } from "@/lib/api";
import { setLangChoice, useLang, useT, type LangChoice } from "@/lib/i18n";
import { saveSession, useUser } from "@/lib/session";
import { getTheme, setTheme, type ThemeChoice } from "@/lib/theme";
import { useApi } from "@/lib/useApi";

export default function MePage() {
  const t = useT();
  const router = useRouter();
  const user = useUser();
  const uid = user.userId;
  const docs = useApi(`docs:${uid}`, () => api.documents(uid));
  const settings = useApi(`settings:${uid}`, () => api.settings(uid));
  const health = useApi("health", () => api.health());
  const [confirmDelete, setConfirmDelete] = useState<number | null>(null);
  const [busy, setBusy] = useState<string | null>(null);
  const [error, setError] = useState<unknown>(null);
  const [note, setNote] = useState("");
  const [confirmAccount, setConfirmAccount] = useState(false);

  async function run(key: string, fn: () => Promise<void>) {
    setBusy(key);
    setError(null);
    setNote("");
    try {
      await fn();
    } catch (err) {
      setError(err);
    } finally {
      setBusy(null);
    }
  }

  const courses = [...new Set((docs.data?.items ?? []).map((d) => d.course))];
  const s = settings.data;

  return (
    <div className="space-y-4">
      <PageTitle>{t.me.title}</PageTitle>
      <Card className="flex items-center justify-between gap-3">
        <div className="min-w-0">
          <div className="truncate font-semibold">{user.name}</div>
          <div className="truncate text-xs text-ink-2">{t.me.signedInAs(uid)}</div>
        </div>
        <Button
          variant="ghost"
          size="sm"
          onClick={async () => {
            await api.logout().catch(() => undefined); // revoke this device's token; sign out here anyway
            saveSession(null);
            router.replace("/welcome");
          }}
        >
          {t.me.signOut}
        </Button>
      </Card>

      <Card id="notes" className="scroll-mt-20">
        <h2 className="text-lg font-semibold">{t.me.notes}</h2>
        <p className="mb-3 text-xs text-ink-2">{t.me.notesLead}</p>
        <UploadCard userId={uid} courses={courses} onDone={() => docs.reload()} />
        {docs.error ? (
          <ErrorNote error={docs.error} onRetry={docs.reload} className="mt-3" />
        ) : (
          <ul className="mt-4 space-y-2">
            {docs.data?.items.length === 0 && <li className="text-sm text-ink-2">{t.me.noDocs}</li>}
            {docs.data?.items.map((d) => (
              <li key={d.id} className="rounded-xl border border-line p-3">
                <div className="flex items-start justify-between gap-2">
                  <div className="min-w-0">
                    <div className="truncate font-medium">{d.title}</div>
                    <div className="text-xs text-ink-2">
                      {d.course} · {t.me.docMeta(d.n_pages, d.n_questions)}
                    </div>
                    {d.pages_without_text.length > 0 && (
                      <div className="mt-1 text-xs text-warn-ink">⚠️ {t.me.noText(d.pages_without_text.join(", "))}</div>
                    )}
                  </div>
                  {confirmDelete !== d.id && (
                    <Button variant="ghost" size="sm" onClick={() => setConfirmDelete(d.id)} aria-label={`${t.common.delete} ${d.title}`}>
                      🗑
                    </Button>
                  )}
                </div>
                {confirmDelete === d.id && (
                  <div className="mt-2 rounded-lg bg-bad/5 p-2 text-sm">
                    <div className="font-medium">{t.me.deleteDoc}</div>
                    <div className="text-xs text-ink-2">{t.me.deleteDocBody}</div>
                    <div className="mt-2 flex gap-2">
                      <Button
                        variant="danger"
                        size="sm"
                        busy={busy === `del${d.id}`}
                        onClick={() =>
                          run(`del${d.id}`, async () => {
                            await api.deleteDocument(uid, d.id);
                            setConfirmDelete(null);
                            docs.reload();
                          })
                        }
                      >
                        {t.common.delete}
                      </Button>
                      <Button variant="ghost" size="sm" onClick={() => setConfirmDelete(null)}>
                        {t.common.cancel}
                      </Button>
                    </div>
                  </div>
                )}
              </li>
            ))}
          </ul>
        )}
      </Card>

      <Card>
        <h2 className="text-lg font-semibold">{t.me.exam}</h2>
        <p className="mb-3 text-xs text-ink-2">{t.me.examLead}</p>
        {s && (
          <form
            className="flex gap-2"
            onSubmit={(e) => {
              e.preventDefault();
              const v = new FormData(e.currentTarget).get("exam") as string;
              void run("exam", async () => {
                await api.saveSettings(v ? { user_id: uid, exam_date: v } : { user_id: uid, clear_exam_date: true });
                settings.reload();
                setNote(t.common.saved);
              });
            }}
          >
            <input
              key={s.exam_date ?? "none"}
              name="exam"
              type="date"
              defaultValue={s.exam_date ?? ""}
              className="flex-1 rounded-xl border border-line bg-page px-3 py-2 text-base outline-none focus:border-brand"
            />
            <Button type="submit" busy={busy === "exam"}>
              {t.common.save}
            </Button>
          </form>
        )}
      </Card>

      <Card>
        <div className="flex items-center justify-between gap-3">
          <h2 className="text-lg font-semibold">{t.me.mood}</h2>
          {s && (
            <Toggle
              on={s.mood_tracking}
              busy={busy === "mood"}
              labels={[t.me.moodOff, t.me.moodOn]}
              onChange={(on) =>
                run("mood", async () => {
                  const out = await api.saveSettings({ user_id: uid, mood_tracking: on });
                  settings.mutate(() => out);
                })
              }
            />
          )}
        </div>
        <p className="mt-1 text-xs text-ink-2">{t.me.moodLead}</p>
        <Button
          variant="danger"
          size="sm"
          className="mt-3"
          busy={busy === "delmood"}
          onClick={() =>
            run("delmood", async () => {
              const r = await api.deleteMood(uid);
              settings.reload();
              setNote(t.me.moodDeleted(r.checkins_deleted, r.signals_deleted));
            })
          }
        >
          {t.me.deleteMood}
        </Button>
      </Card>

      {(note || error !== null) && (
        <div aria-live="polite">
          {note && <p className="px-1 text-sm text-good-ink">{note}</p>}
          {error !== null && <ErrorNote error={error} />}
        </div>
      )}

      <Card className="space-y-4">
        <ThemePicker />
        <LanguagePicker />
      </Card>

      <FeedbackCard userId={uid} />

      {user.token && <PasswordCard />}

      {user.token && (
        <Card className="border-bad/30">
          <h2 className="font-semibold">{t.me.deleteAccount}</h2>
          <p className="mt-1 text-xs text-ink-2">{t.me.deleteAccountBody}</p>
          {confirmAccount ? (
            <div className="mt-3 flex gap-2">
              <Button
                variant="danger"
                size="sm"
                busy={busy === "account"}
                onClick={() =>
                  run("account", async () => {
                    await api.deleteAccount();
                    saveSession(null);
                    router.replace("/welcome");
                  })
                }
              >
                {t.me.deleteAccountYes}
              </Button>
              <Button variant="ghost" size="sm" onClick={() => setConfirmAccount(false)}>
                {t.common.cancel}
              </Button>
            </div>
          ) : (
            <Button variant="danger" size="sm" className="mt-3" onClick={() => setConfirmAccount(true)}>
              {t.me.deleteAccount}
            </Button>
          )}
        </Card>
      )}

      <Card>
        <h2 className="mb-2 text-sm font-semibold">{t.me.under}</h2>
        {health.data ? (
          <dl className="grid grid-cols-[auto_1fr] gap-x-3 gap-y-1 text-xs text-ink-2">
            {Object.entries(health.data.models).map(([k, v]) => (
              <div key={k} className="contents">
                <dt className="font-medium text-ink">{k}</dt>
                <dd className="break-words">{v}</dd>
              </div>
            ))}
            <dt className="font-medium text-ink">database</dt>
            <dd>{health.data.database}</dd>
          </dl>
        ) : health.error ? (
          <ErrorNote error={health.error} onRetry={health.reload} />
        ) : null}
      </Card>
    </div>
  );
}

function PasswordCard() {
  const t = useT();
  const [current, setCurrent] = useState("");
  const [next, setNext] = useState("");
  const [busy, setBusy] = useState(false);
  const [msg, setMsg] = useState<{ ok: boolean; text: string } | null>(null);
  const field = "w-full rounded-xl border border-line bg-page px-3 py-2 text-base outline-none focus:border-brand";
  return (
    <Card>
      <form
        className="space-y-2"
        onSubmit={async (e) => {
          e.preventDefault();
          setBusy(true);
          setMsg(null);
          try {
            await api.changePassword(current, next);
            setMsg({ ok: true, text: t.me.passwordChanged });
            setCurrent("");
            setNext("");
          } catch (err) {
            setMsg({ ok: false, text: err instanceof ApiError && err.status === 403 ? t.me.wrongPassword : String(err instanceof ApiError ? err.detail : err) });
          } finally {
            setBusy(false);
          }
        }}
      >
        <h2 className="font-semibold">{t.me.password}</h2>
        <input type="password" value={current} onChange={(e) => setCurrent(e.target.value)} placeholder={t.me.currentPassword}
          aria-label={t.me.currentPassword} autoComplete="current-password" required className={field} />
        <input type="password" value={next} onChange={(e) => setNext(e.target.value)} placeholder={t.me.newPassword}
          aria-label={t.me.newPassword} autoComplete="new-password" required minLength={8} maxLength={128} className={field} />
        <Button type="submit" size="sm" busy={busy}>
          {t.me.password}
        </Button>
        {msg && (
          <p role="status" className={cx("text-sm", msg.ok ? "text-good-ink" : "text-bad-ink")}>
            {msg.text}
          </p>
        )}
      </form>
    </Card>
  );
}

function Toggle({ on, busy, labels, onChange }: { on: boolean; busy: boolean; labels: [string, string]; onChange: (v: boolean) => void }) {
  return (
    <button
      role="switch"
      aria-checked={on}
      disabled={busy}
      onClick={() => onChange(!on)}
      className={cx(
        "relative h-8 w-16 shrink-0 rounded-full transition disabled:opacity-60",
        on ? "bg-brand" : "bg-muted",
      )}
    >
      <span className="sr-only">{on ? labels[1] : labels[0]}</span>
      <span
        className={cx("absolute top-1 h-6 w-6 rounded-full bg-card shadow transition-all", on ? "left-9" : "left-1")}
        aria-hidden
      />
    </button>
  );
}

function Segmented<T extends string>({ value, options, onChange, label }: { value: T; options: [T, string][]; onChange: (v: T) => void; label: string }) {
  return (
    <div>
      <div className="mb-1.5 text-sm font-semibold">{label}</div>
      <div className="flex rounded-xl bg-muted p-1" role="radiogroup" aria-label={label}>
        {options.map(([v, text]) => (
          <button
            key={v}
            role="radio"
            aria-checked={value === v}
            onClick={() => onChange(v)}
            className={cx(
              "flex-1 rounded-lg px-2 py-1.5 text-sm font-medium transition",
              value === v ? "bg-card text-ink shadow-sm" : "text-ink-2",
            )}
          >
            {text}
          </button>
        ))}
      </div>
    </div>
  );
}

const themeListeners = new Set<() => void>();
function useThemeChoice(): [ThemeChoice, (v: ThemeChoice) => void] {
  const value = useSyncExternalStore(
    (cb) => {
      themeListeners.add(cb);
      return () => themeListeners.delete(cb);
    },
    getTheme,
    () => "system" as ThemeChoice,
  );
  return [
    value,
    (v) => {
      setTheme(v);
      themeListeners.forEach((cb) => cb());
    },
  ];
}

function ThemePicker() {
  const t = useT();
  const [theme, set] = useThemeChoice();
  return (
    <Segmented
      label={t.me.theme}
      value={theme}
      onChange={set}
      options={[
        ["system", t.me.themes.system],
        ["light", `☀️ ${t.me.themes.light}`],
        ["dark", `🌙 ${t.me.themes.dark}`],
      ]}
    />
  );
}

function LanguagePicker() {
  const t = useT();
  const { choice } = useLang();
  return (
    <div>
      <Segmented<LangChoice>
        label={t.me.language}
        value={choice}
        onChange={setLangChoice}
        options={[
          ["auto", t.me.langs.auto],
          ["en", t.me.langs.en],
          ["zh", t.me.langs.zh],
          ["mixed", t.me.langs.mixed],
        ]}
      />
      <p className="mt-1.5 text-xs text-ink-2">{t.me.langHelp}</p>
    </div>
  );
}
