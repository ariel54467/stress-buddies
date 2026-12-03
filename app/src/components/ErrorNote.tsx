"use client";

import { ApiError } from "@/lib/api";
import { useT, type Dict } from "@/lib/i18n";
import { Button, cx } from "./ui";

/** An API error in the buddy's voice. */
export function errorText(err: unknown, t: Dict): string {
  if (err instanceof ApiError) {
    switch (err.status) {
      case 0:
        return t.errors.network;
      case 401:
        return t.errors.signedOut;
      case 403:
        return err.detail && !/not allowed|forbidden/i.test(err.detail) ? err.detail : t.errors.forbidden;
      case 404:
        return t.errors.notFound;
      case 409:
        return t.errors.taken;
      case 429:
        return t.errors.tooMany;
      case 413:
        return t.errors.tooBig;
      case 415:
        return t.errors.notPdf;
      case 422:
        return /pdf|text|page/i.test(err.detail) ? t.errors.badPdf(err.detail) : t.errors.invalid(err.detail);
      default:
        return t.errors.server(err.status);
    }
  }
  return t.errors.server(0);
}

export function ErrorNote({ error, onRetry, className }: { error: unknown; onRetry?: () => void; className?: string }) {
  const t = useT();
  return (
    <div
      role="alert"
      className={cx("flex items-start gap-3 rounded-2xl border border-bad/30 bg-bad/5 p-3 text-sm", className)}
    >
      <span aria-hidden className="text-lg leading-none">
        😵‍💫
      </span>
      <div className="flex-1">
        <p>{errorText(error, t)}</p>
        {onRetry && (
          <Button variant="ghost" size="sm" className="-ml-3 mt-1" onClick={onRetry}>
            {t.common.retry}
          </Button>
        )}
      </div>
    </div>
  );
}
