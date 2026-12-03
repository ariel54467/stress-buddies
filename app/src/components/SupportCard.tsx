"use client";

import type { Support } from "@/lib/types";
import { Card } from "./ui";

/** Shown instead of study tips when the distress check fires: a kind message + who to call. */
export function SupportCard({ support, title }: { support: Support; title: string }) {
  return (
    <Card className="border-brand/40 bg-brand-soft/60">
      <h2 className="mb-2 flex items-center gap-2 font-semibold">
        <span aria-hidden>💜</span>
        {title}
      </h2>
      <p className="whitespace-pre-line text-sm">{support.message}</p>
      <ul className="mt-3 space-y-2">
        {support.contacts.map((c) => (
          <li key={c.name} className="rounded-xl bg-card p-3 text-sm">
            <div className="font-medium">{c.name}</div>
            <div className="text-ink-2">{c.detail}</div>
            <div className="mt-1 flex flex-wrap gap-3">
              {c.phone && (
                <a className="font-semibold text-brand underline" href={`tel:${c.phone.replace(/[^0-9+]/g, "")}`}>
                  📞 {c.phone}
                </a>
              )}
              {c.url && (
                <a className="text-brand underline" href={c.url} target="_blank" rel="noreferrer">
                  {new URL(c.url).hostname}
                </a>
              )}
            </div>
          </li>
        ))}
      </ul>
      <p className="mt-3 text-xs text-ink-2">{support.message_other_language}</p>
    </Card>
  );
}
