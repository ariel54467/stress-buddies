"use client";

import { ButtonLink } from "@/components/ui";
import { useT } from "@/lib/i18n";

export default function NotFound() {
  const t = useT();
  return (
    <main className="mx-auto flex min-h-dvh max-w-md flex-col items-center justify-center gap-3 px-6 text-center">
      <div className="text-5xl" aria-hidden>
        🙈
      </div>
      <h1 className="text-2xl font-bold">{t.page.notFoundTitle}</h1>
      <p className="text-ink-2">{t.page.notFoundBody}</p>
      <ButtonLink href="/" className="mt-2">
        {t.page.home}
      </ButtonLink>
    </main>
  );
}
