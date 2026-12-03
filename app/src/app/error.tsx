"use client"; // error boundaries must be Client Components

import { useEffect } from "react";
import { Button, ButtonLink } from "@/components/ui";
import { useT } from "@/lib/i18n";

/** A screen crashed: say so in the buddy's voice and offer a way back. */
export default function Error({ error, retry }: { error: unknown; retry: () => void }) {
  const t = useT();
  useEffect(() => {
    console.warn("screen error", error);
  }, [error]);
  return (
    <main className="mx-auto flex min-h-dvh max-w-md flex-col items-center justify-center gap-3 px-6 text-center">
      <div className="text-5xl" aria-hidden>
        😵‍💫
      </div>
      <h1 className="text-2xl font-bold">{t.page.errorTitle}</h1>
      <p className="text-ink-2">{t.page.errorBody}</p>
      <div className="mt-2 flex gap-2">
        <Button onClick={() => retry()}>{t.common.retry}</Button>
        <ButtonLink href="/" variant="soft">
          {t.page.home}
        </ButtonLink>
      </div>
    </main>
  );
}
