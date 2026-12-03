"use client";

import Link from "next/link";
import type { ComponentProps, ReactNode } from "react";

export function cx(...c: (string | false | null | undefined)[]) {
  return c.filter(Boolean).join(" ");
}

export function Card({ className, children, ...rest }: ComponentProps<"section">) {
  return (
    <section className={cx("rounded-2xl border border-line bg-card p-4 shadow-sm", className)} {...rest}>
      {children}
    </section>
  );
}

const BTN = {
  primary: "bg-brand text-brand-ink hover:opacity-90 disabled:opacity-50",
  soft: "bg-brand-soft text-brand hover:opacity-90 disabled:opacity-50",
  ghost: "text-ink-2 hover:bg-muted disabled:opacity-50",
  danger: "bg-bad/10 text-bad-ink hover:bg-bad/20 disabled:opacity-50",
} as const;

type BtnProps = ComponentProps<"button"> & { variant?: keyof typeof BTN; busy?: boolean; size?: "sm" | "md" | "lg" };

export function Button({ variant = "primary", busy, size = "md", className, children, disabled, ...rest }: BtnProps) {
  return (
    <button
      className={cx(
        "inline-flex items-center justify-center gap-2 rounded-xl font-semibold transition focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-brand",
        size === "sm" && "px-3 py-1.5 text-sm",
        size === "md" && "px-4 py-2.5 text-sm",
        size === "lg" && "w-full px-5 py-3.5 text-base",
        BTN[variant],
        className,
      )}
      disabled={disabled || busy}
      aria-busy={busy || undefined}
      {...rest}
    >
      {busy && <Spinner className="h-4 w-4" />}
      {children}
    </button>
  );
}

export function ButtonLink({
  href,
  variant = "primary",
  size = "md",
  className,
  children,
}: {
  href: string;
  variant?: keyof typeof BTN;
  size?: "sm" | "md" | "lg";
  className?: string;
  children: ReactNode;
}) {
  return (
    <Link
      href={href}
      className={cx(
        "inline-flex items-center justify-center gap-2 rounded-xl font-semibold transition focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-brand",
        size === "sm" && "px-3 py-1.5 text-sm",
        size === "md" && "px-4 py-2.5 text-sm",
        size === "lg" && "w-full px-5 py-3.5 text-base",
        BTN[variant],
        className,
      )}
    >
      {children}
    </Link>
  );
}

export function Spinner({ className = "h-5 w-5" }: { className?: string }) {
  return (
    <svg className={cx("animate-spin", className)} viewBox="0 0 24 24" fill="none" aria-hidden>
      <circle cx="12" cy="12" r="9" stroke="currentColor" strokeOpacity="0.25" strokeWidth="3" />
      <path d="M21 12a9 9 0 0 0-9-9" stroke="currentColor" strokeWidth="3" strokeLinecap="round" />
    </svg>
  );
}

export function Skeleton({ className }: { className?: string }) {
  return <div className={cx("animate-pulse rounded-xl bg-muted", className)} aria-hidden />;
}

/** a few grey bars while a card loads */
export function CardSkeleton({ lines = 3 }: { lines?: number }) {
  return (
    <Card aria-busy>
      <Skeleton className="mb-3 h-5 w-1/2" />
      {Array.from({ length: lines }, (_, i) => (
        <Skeleton key={i} className={cx("mb-2 h-4", i === lines - 1 ? "w-2/3" : "w-full")} />
      ))}
    </Card>
  );
}

export function Chip({ children, className }: { children: ReactNode; className?: string }) {
  return (
    <span className={cx("inline-flex items-center gap-1 rounded-full bg-muted px-2.5 py-0.5 text-xs text-ink-2", className)}>
      {children}
    </span>
  );
}

/** ratio against a full bar: the track is a lighter step of the same blue ramp */
export function Meter({ value, label, className }: { value: number; label: string; className?: string }) {
  const v = Math.max(0, Math.min(1, value));
  return (
    <div
      className={cx("h-2 w-full overflow-hidden rounded-full bg-data-track", className)}
      role="meter"
      aria-valuemin={0}
      aria-valuemax={100}
      aria-valuenow={Math.round(v * 100)}
      aria-label={label}
      title={`${label}: ${Math.round(v * 100)}%`}
    >
      <div className="h-full rounded-full bg-data" style={{ width: `${v * 100}%` }} />
    </div>
  );
}

export function StatTile({ label, value, sub, className }: { label: string; value: ReactNode; sub?: ReactNode; className?: string }) {
  return (
    <div className={cx("rounded-2xl border border-line bg-card p-3", className)}>
      <div className="text-xs text-ink-2">{label}</div>
      <div className="mt-1 text-2xl font-semibold">{value}</div>
      {sub && <div className="mt-0.5 text-xs text-ink-2">{sub}</div>}
    </div>
  );
}

export function EmptyState({ emoji, title, children }: { emoji: string; title: string; children?: ReactNode }) {
  return (
    <Card className="flex flex-col items-center gap-2 py-8 text-center">
      <div className="text-4xl" aria-hidden>
        {emoji}
      </div>
      <h2 className="text-lg font-semibold">{title}</h2>
      {children}
    </Card>
  );
}

export function PageTitle({ children, right }: { children: ReactNode; right?: ReactNode }) {
  return (
    <div className="mb-4 flex items-center justify-between gap-3">
      <h1 className="text-2xl font-bold tracking-tight">{children}</h1>
      {right}
    </div>
  );
}
