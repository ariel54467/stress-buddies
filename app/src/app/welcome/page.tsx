"use client";

import { useRouter } from "next/navigation";
import { useEffect, useState } from "react";
import { Button, Card } from "@/components/ui";
import { toUserId } from "@/lib/format";
import { useT } from "@/lib/i18n";
import { saveSession, useSession } from "@/lib/session";

export default function WelcomePage() {
  const t = useT();
  const router = useRouter();
  const { session, ready } = useSession();
  const [name, setName] = useState("");

  useEffect(() => {
    if (ready && session) router.replace("/");
  }, [ready, session, router]);

  function start(e: React.FormEvent) {
    e.preventDefault();
    const clean = name.trim();
    if (!clean) return;
    // a name in 中文 has no ASCII letters: give it a stable id from its characters
    const id = toUserId(clean) || `u-${Array.from(clean).map((c) => c.codePointAt(0)!.toString(36)).join("").slice(0, 40)}`;
    saveSession({ userId: id, name: clean });
    router.replace("/");
  }

  return (
    <main className="mx-auto flex min-h-dvh max-w-md flex-col justify-center px-5 py-10">
      <div className="mb-6 text-5xl" aria-hidden>
        🧠📚
      </div>
      <h1 className="text-3xl font-bold tracking-tight">{t.welcome.hi}</h1>
      <p className="mt-3 text-ink-2">{t.welcome.lead}</p>
      <ul className="mt-5 space-y-2 text-sm">
        {t.welcome.points.map((p) => (
          <li key={p}>{p}</li>
        ))}
      </ul>
      <Card className="mt-8">
        <form onSubmit={start} className="space-y-3">
          <label htmlFor="name" className="block text-sm font-medium">
            {t.welcome.nameLabel}
          </label>
          <input
            id="name"
            value={name}
            onChange={(e) => setName(e.target.value)}
            placeholder={t.welcome.namePh}
            autoComplete="nickname"
            maxLength={40}
            className="w-full rounded-xl border border-line bg-page px-3 py-3 text-base outline-none focus:border-brand"
          />
          <Button type="submit" size="lg" disabled={!name.trim()}>
            {t.welcome.go}
          </Button>
        </form>
      </Card>
      <p className="mt-4 text-center text-xs text-ink-2">{t.welcome.privacy}</p>
    </main>
  );
}
