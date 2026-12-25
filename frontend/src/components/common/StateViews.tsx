export function ErrorBanner({ message, onRetry }: { message: string; onRetry?: () => void }) {
  return (
    <div className="flex items-start justify-between gap-4 rounded-xl border border-rose-400/30 bg-rose-950/42 px-4 py-3 text-sm text-rose-200">
      <div>
        <p className="font-medium text-rose-100">Unable to load data</p>
        <p className="mt-0.5 text-xs text-rose-300/90">{message}</p>
      </div>
      {onRetry && (
        <button
          type="button"
          onClick={onRetry}
          className="shrink-0 rounded-xl border border-rose-400/40 bg-[#0D191D] px-3 py-1.5 text-xs font-medium text-rose-100 transition-colors hover:border-rose-300/70"
        >
          Retry
        </button>
      )}
    </div>
  );
}

export function EmptyState({ title, description }: { title: string; description: string }) {
  return (
    <div className="rounded-xl border border-dashed border-[#2A4046] bg-[#0A1518]/85 px-6 py-10 text-center">
      <p className="text-sm font-semibold text-slate-200">{title}</p>
      <p className="mx-auto mt-1.5 max-w-md text-xs text-slate-400">{description}</p>
    </div>
  );
}

export function LoadingState({ label = "Loading live data..." }: { label?: string }) {
  return (
    <div className="flex items-center gap-3 rounded-xl border border-[#24383D] bg-[#0D191D]/88 px-5 py-6 text-sm text-slate-300">
      <span className="h-4 w-4 animate-spin rounded-full border-2 border-[#24383D] border-t-[#EFE3B8]" />
      <span className="text-xs font-medium text-slate-300">{label}</span>
    </div>
  );
}

export function SkeletonRows({ rows = 5 }: { rows?: number }) {
  return (
    <div className="space-y-2.5 rounded-xl border border-[#24383D] bg-[#0D191D]/85 p-4">
      {Array.from({ length: rows }).map((_, i) => (
        <div
          key={i}
          className="flex items-center justify-between gap-4 rounded-lg bg-[#081114]/90 px-3 py-3"
        >
          <div className="h-3 w-1/3 animate-pulse rounded bg-[#1A2D32]" />
          <div className="h-3 w-16 animate-pulse rounded bg-[#1A2D32]" />
          <div className="h-3 w-24 animate-pulse rounded bg-[#1A2D32]" />
          <div className="h-3 w-12 animate-pulse rounded bg-[#1A2D32]" />
        </div>
      ))}
    </div>
  );
}
