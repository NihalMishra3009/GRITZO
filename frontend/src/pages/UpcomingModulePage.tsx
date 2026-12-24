export function UpcomingModulePage({
  title,
  endpoint,
  description,
}: {
  title: string;
  endpoint: string;
  description: string;
}) {
  return (
    <div className="space-y-4">
      <h1 className="text-xl font-semibold tracking-tight text-slate-900">{title}</h1>
      <div className="rounded-xl border border-dashed border-slate-300 bg-white px-6 py-10">
        <span className="rounded-full bg-slate-100 px-2.5 py-0.5 text-[11px] font-medium text-slate-600">
          Scheduled for Phase 6D
        </span>
        <p className="mt-3 text-sm font-medium text-slate-800">{description}</p>
        <p className="mt-2 font-mono text-xs text-slate-500">Backend ready: {endpoint}</p>
      </div>
    </div>
  );
}
