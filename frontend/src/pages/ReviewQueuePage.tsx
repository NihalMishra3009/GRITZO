import { useCallback, useEffect, useMemo, useState } from "react";
import { apiClient } from "../api/client";
import { getCachedModelIntelligence } from "../api/uiCache";
import type {
  QueueListResponse,
  ReviewDecision,
  TicketDetailResponse,
} from "../api/types";
import { ActionBadge, EvidenceBadge, RiskBadge, StatusBadge } from "../components/common/Badges";
import { EmptyState, ErrorBanner, SkeletonRows } from "../components/common/StateViews";

const TEAMS = [
  "cards_fulfillment",
  "card_payments_atm",
  "fraud_disputes_security",
  "transfers_payments",
  "top_ups_deposits",
  "fx_currency",
  "account_kyc_access",
];

const CONTROL_CLS =
  "rounded-lg border border-[#2A4046] bg-[#081114] px-2.5 py-1.5 text-xs text-slate-200 placeholder-slate-500 focus:border-emerald-500/60 focus:outline-none";

export function ReviewQueuePage({ onUpdated }: { onUpdated?: () => void }) {
  const [queue, setQueue] = useState<QueueListResponse | null>(null);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<TicketDetailResponse | null>(null);
  const [intents, setIntents] = useState<string[]>([]);

  const [statusFilter, setStatusFilter] = useState("");
  const [teamFilter, setTeamFilter] = useState("");
  const [riskFilter, setRiskFilter] = useState("");
  const [actionFilter, setActionFilter] = useState("");
  const [sortBy, setSortBy] = useState("created_at");
  const [sortOrder, setSortOrder] = useState("desc");
  const [search, setSearch] = useState("");
  const [offset, setOffset] = useState(0);
  const limit = 20;

  const [decision, setDecision] = useState<ReviewDecision>("confirm");
  const [newIntent, setNewIntent] = useState("");
  const [newTeam, setNewTeam] = useState(TEAMS[0]);
  const [note, setNote] = useState("");

  const [loading, setLoading] = useState(true);
  const [detailLoading, setDetailLoading] = useState(false);
  const [saving, setSaving] = useState(false);
  const [error, setError] = useState<string | null>(null);
  const [feedback, setFeedback] = useState<string | null>(null);

  useEffect(() => {
    void getCachedModelIntelligence()
      .then((snap) => {
        const names = snap.per_intent_performance?.intents.map((i) => i.intent).sort() ?? [];
        setIntents(names);
        if (names.length > 0) setNewIntent(names[0]);
      })
      .catch(() => {
        // Non-fatal; user can still use other review actions if snapshot unavailable.
      });
  }, []);

  const loadQueue = useCallback(async () => {
    setLoading(true);
    setError(null);
    try {
      const res = await apiClient.listQueue({
        status: statusFilter || undefined,
        team: teamFilter || undefined,
        risk_tier: riskFilter || undefined,
        action: actionFilter || undefined,
        sort_by: sortBy,
        sort_order: sortOrder,
        limit,
        offset,
      });
      setQueue(res);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load review queue.");
    } finally {
      setLoading(false);
    }
  }, [statusFilter, teamFilter, riskFilter, actionFilter, sortBy, sortOrder, offset]);

  useEffect(() => {
    void loadQueue();
  }, [loadQueue]);

  const loadDetail = useCallback(async (ticketId: string) => {
    setSelectedId(ticketId);
    setDetailLoading(true);
    setFeedback(null);
    setError(null);
    try {
      const d = await apiClient.getQueueTicket(ticketId);
      setDetail(d);
      setNewIntent(d.ticket.final_intent ?? d.ticket.predicted_intent);
      setNewTeam(d.ticket.final_team ?? d.ticket.support_team);
    } catch (err) {
      setError(err instanceof Error ? err.message : "Failed to load ticket detail.");
    } finally {
      setDetailLoading(false);
    }
  }, []);

  const visibleItems = useMemo(() => {
    const rows = queue?.items ?? [];
    const term = search.trim().toLowerCase();
    if (!term) return rows;
    return rows.filter(
      (t) =>
        t.predicted_intent.toLowerCase().includes(term) ||
        t.support_team.toLowerCase().includes(term) ||
        t.ticket_id.toLowerCase().includes(term) ||
        t.text_sha256.toLowerCase().includes(term)
    );
  }, [queue, search]);

  async function handleReviewSubmit() {
    if (!selectedId) return;
    setSaving(true);
    setError(null);
    setFeedback(null);
    try {
      const res = await apiClient.submitReview(selectedId, {
        decision,
        new_intent: decision === "correct" ? newIntent : null,
        new_team: decision === "reassign" ? newTeam : null,
        reviewer_note: note.trim() || null,
      });
      setNote("");
      setFeedback(
        `Applied '${res.review.decision}' -> ticket status is now '${res.ticket.status}'. Human feedback does not trigger auto-retraining.`
      );
      await loadDetail(selectedId);
      await loadQueue();
      onUpdated?.();
    } catch (err) {
      setError(err instanceof Error ? err.message : "Review update failed.");
    } finally {
      setSaving(false);
    }
  }

  return (
    <div className="space-y-5">
      <div className="flex flex-wrap items-center justify-between gap-2">
        <div>
          <div className="flex items-center gap-2.5">
            <h1 className="text-xl font-semibold tracking-tight text-slate-50">Review Queue</h1>
            <EvidenceBadge source="live_operational" />
          </div>
          <p className="mt-1 text-xs text-slate-400">
            Human-in-the-loop confirmation, correction, reassignment, clarification, and resolution.
          </p>
        </div>
        <div className="flex items-center gap-2">
          {loading && queue && (
            <span className="font-mono text-[11px] text-slate-400">Syncing…</span>
          )}
          <button
            type="button"
            onClick={() => void loadQueue()}
            className="rounded-xl border border-[#2A4046] bg-gradient-to-b from-[#122227]/90 to-[#081114]/95 px-3.5 py-1.5 text-xs font-medium text-slate-200 transition-colors hover:border-[#EFE3B8]/50 hover:text-[#EFE3B8]"
          >
            Refresh
          </button>
        </div>
      </div>

      {/* Compact Filter Bar */}
      <div className="grid grid-cols-1 gap-2 rounded-xl border border-[#24383D] bg-[#0D191D]/80 p-3.5 sm:grid-cols-3 lg:grid-cols-6">
        <input
          type="text"
          value={search}
          onChange={(e) => setSearch(e.target.value)}
          placeholder="Search page (intent/id)..."
          className={CONTROL_CLS}
        />
        <select
          value={statusFilter}
          onChange={(e) => {
            setOffset(0);
            setStatusFilter(e.target.value);
          }}
          className={CONTROL_CLS}
        >
          <option value="">Pending (default)</option>
          <option value="all">All statuses</option>
          <option value="pending_clarification">pending_clarification</option>
          <option value="pending_human_review">pending_human_review</option>
          <option value="pending_oos_review">pending_oos_review</option>
          <option value="auto_handled">auto_handled</option>
          <option value="confirmed">confirmed</option>
          <option value="corrected">corrected</option>
          <option value="reassigned">reassigned</option>
          <option value="resolved">resolved</option>
        </select>
        <select
          value={teamFilter}
          onChange={(e) => {
            setOffset(0);
            setTeamFilter(e.target.value);
          }}
          className={CONTROL_CLS}
        >
          <option value="">All teams</option>
          {TEAMS.map((t) => (
            <option key={t} value={t}>
              {t}
            </option>
          ))}
        </select>
        <select
          value={riskFilter}
          onChange={(e) => {
            setOffset(0);
            setRiskFilter(e.target.value);
          }}
          className={CONTROL_CLS}
        >
          <option value="">All risk tiers</option>
          <option value="high">high</option>
          <option value="medium">medium</option>
          <option value="low">low</option>
        </select>
        <select
          value={actionFilter}
          onChange={(e) => {
            setOffset(0);
            setActionFilter(e.target.value);
          }}
          className={CONTROL_CLS}
        >
          <option value="">All actions</option>
          <option value="auto_handle">auto_handle</option>
          <option value="clarify_with_top_k">clarify_with_top_k</option>
          <option value="human_escalate">human_escalate</option>
          <option value="suspected_oos_review">suspected_oos_review</option>
        </select>
        <div className="flex gap-1.5">
          <select
            value={sortBy}
            onChange={(e) => setSortBy(e.target.value)}
            className={`w-full ${CONTROL_CLS}`}
          >
            <option value="created_at">Created</option>
            <option value="calibrated_confidence">Confidence</option>
            <option value="risk_tier">Risk</option>
          </select>
          <button
            type="button"
            onClick={() => setSortOrder((o) => (o === "desc" ? "asc" : "desc"))}
            className="rounded-lg border border-[#2A4046] bg-[#081114] px-2.5 py-1.5 font-mono text-xs text-slate-200 hover:border-slate-600"
            title="Toggle sort direction"
          >
            {sortOrder === "desc" ? "↓" : "↑"}
          </button>
        </div>
      </div>

      {error && <ErrorBanner message={error} onRetry={() => void loadQueue()} />}
      {feedback && (
        <div className="rounded-xl border border-emerald-500/30 bg-emerald-500/10 px-4 py-2.5 text-xs text-emerald-200">
          {feedback}
        </div>
      )}

      <div className="grid grid-cols-1 gap-5 lg:grid-cols-12">
        <div className="lg:col-span-7">
          {loading && !queue ? (
            <SkeletonRows rows={6} />
          ) : visibleItems.length === 0 ? (
            <EmptyState
              title="No tickets match current filters"
              description="Try switching Status to 'All statuses' or submit a message in Live Triage / Batch Processing."
            />
          ) : (
            <div className="perf-section overflow-hidden rounded-xl border border-[#24383D] bg-[#0D191D]/80">
              <div className="overflow-x-auto">
                <table className="w-full text-left text-xs">
                  <thead className="bg-[#122227] text-[11px] uppercase tracking-wider text-slate-400">
                    <tr>
                      <th className="px-3.5 py-2.5 font-medium">Intent</th>
                      <th className="px-3.5 py-2.5 font-medium">Risk</th>
                      <th className="px-3.5 py-2.5 font-medium">Action</th>
                      <th className="px-3.5 py-2.5 font-medium">Conf.</th>
                      <th className="px-3.5 py-2.5 font-medium">Status</th>
                    </tr>
                  </thead>
                  <tbody className="divide-y divide-[#1E3136]">
                    {visibleItems.map((t) => {
                      const active = t.ticket_id === selectedId;
                      return (
                        <tr
                          key={t.ticket_id}
                          onClick={() => void loadDetail(t.ticket_id)}
                          className={`cursor-pointer transition ${
                            active ? "bg-[#122227]" : "hover:bg-[#122227]/60"
                          }`}
                        >
                          <td className="px-3.5 py-2.5">
                            <p className="font-mono text-slate-100">
                              {t.final_intent ?? t.predicted_intent}
                            </p>
                            <p className="font-mono text-[10px] text-slate-400">
                              {t.final_team ?? t.support_team}
                            </p>
                          </td>
                          <td className="px-3.5 py-2.5">
                            <RiskBadge risk={t.risk_tier} />
                          </td>
                          <td className="px-3.5 py-2.5">
                            <ActionBadge action={t.routing_action} />
                          </td>
                          <td className="px-3.5 py-2.5 font-mono tabular-nums text-slate-200">
                            {(t.calibrated_confidence * 100).toFixed(1)}%
                          </td>
                          <td className="px-3.5 py-2.5">
                            <StatusBadge status={t.status} />
                          </td>
                        </tr>
                      );
                    })}
                  </tbody>
                </table>
              </div>
              <div className="flex items-center justify-between border-t border-[#24383D]/80 px-4 py-2.5 text-xs text-slate-400">
                <span className="font-mono text-[11px] tabular-nums">
                  Showing {offset + 1}–{Math.min(offset + limit, queue?.total ?? 0)} of{" "}
                  {queue?.total ?? 0}
                </span>
                <div className="flex gap-2">
                  <button
                    type="button"
                    disabled={offset === 0}
                    onClick={() => setOffset((v) => Math.max(0, v - limit))}
                    className="rounded-xl border border-[#2A4046] bg-gradient-to-b from-[#122227]/90 to-[#081114]/95 px-2.5 py-1 text-slate-200 transition-colors hover:border-[#EFE3B8]/50 disabled:opacity-40"
                  >
                    Prev
                  </button>
                  <button
                    type="button"
                    disabled={offset + limit >= (queue?.total ?? 0)}
                    onClick={() => setOffset((v) => v + limit)}
                    className="rounded-xl border border-[#2A4046] bg-gradient-to-b from-[#122227]/90 to-[#081114]/95 px-2.5 py-1 text-slate-200 transition-colors hover:border-[#EFE3B8]/50 disabled:opacity-40"
                  >
                    Next
                  </button>
                </div>
              </div>
            </div>
          )}
        </div>

        {/* Split-Pane Ticket Inspector */}
        <div className="lg:col-span-5">
          {detailLoading && !detail ? (
            <SkeletonRows rows={5} />
          ) : !detail ? (
            <EmptyState
              title="Select a ticket"
              description="Click any row to inspect uncertainty signals, Top-3 candidates, review history, and apply human decisions."
            />
          ) : (
            <div className="space-y-4 rounded-xl border border-[#24383D] bg-[#0D191D]/80 p-5">
              <div className="flex items-start justify-between gap-2">
                <div>
                  <p className="font-mono text-[10px] text-slate-500">{detail.ticket.ticket_id}</p>
                  <p className="mt-0.5 font-mono text-sm font-semibold text-slate-50">
                    {detail.ticket.final_intent ?? detail.ticket.predicted_intent}
                  </p>
                  <p className="mt-0.5 font-mono text-[11px] text-slate-400">
                    Team: {detail.ticket.final_team ?? detail.ticket.support_team}
                  </p>
                </div>
                <StatusBadge status={detail.ticket.status} />
              </div>

              {/* Privacy / Redaction Notice */}
              <div className="rounded-lg border border-[#24383D] bg-[#081114] p-3 text-xs">
                <div className="flex items-center justify-between gap-2">
                  <p className="font-medium text-slate-200">Customer Message</p>
                  <span
                    className={`rounded px-1.5 py-0.5 font-mono text-[10px] ${
                      detail.ticket.stored_text
                        ? "bg-amber-500/15 text-amber-300"
                        : "bg-emerald-500/15 text-emerald-300"
                    }`}
                  >
                    {detail.ticket.stored_text ? "Redacted Text" : "Privacy Redacted"}
                  </span>
                </div>
                {detail.ticket.stored_text ? (
                  <p className="mt-1.5 text-slate-300">{detail.ticket.stored_text}</p>
                ) : (
                  <p className="mt-1.5 font-mono text-[11px] tabular-nums text-slate-400">
                    Raw text unstored (INTENTFIT_STORE_RAW_TEXT=false) · SHA-256:{" "}
                    {detail.ticket.text_sha256.slice(0, 16)}… · {detail.ticket.text_char_count}{" "}
                    chars / {detail.ticket.text_word_count} words
                  </p>
                )}
              </div>

              <p className="text-xs text-slate-300">{detail.ticket.explanation}</p>

              <div className="grid grid-cols-2 gap-2 font-mono text-[11px] tabular-nums">
                <div className="rounded-lg border border-[#24383D] bg-[#122227]/70 p-2.5 text-slate-200">
                  <span className="text-slate-400">Conf: </span>
                  {(detail.ticket.calibrated_confidence * 100).toFixed(2)}%
                </div>
                <div className="rounded-lg border border-[#24383D] bg-[#122227]/70 p-2.5 text-slate-200">
                  <span className="text-slate-400">Margin: </span>
                  {(detail.ticket.top1_top2_margin * 100).toFixed(2)}%
                </div>
                <div className="rounded-lg border border-[#24383D] bg-[#122227]/70 p-2.5 text-slate-200">
                  <span className="text-slate-400">Entropy: </span>
                  {detail.ticket.normalized_entropy.toFixed(3)}
                </div>
                <div className="rounded-lg border border-[#24383D] bg-[#122227]/70 p-2.5 text-slate-200">
                  <span className="text-slate-400">Energy: </span>
                  {detail.ticket.energy.toFixed(3)}
                </div>
              </div>

              {detail.ticket.prediction_metadata?.top_k_candidates && (
                <div>
                  <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                    Top-3 Candidates
                  </p>
                  <div className="mt-1.5 space-y-1">
                    {detail.ticket.prediction_metadata.top_k_candidates.map((c) => (
                      <div
                        key={c.intent}
                        className="flex items-center justify-between rounded-lg border border-[#24383D]/80 bg-[#081114] px-3 py-1.5 text-[11px]"
                      >
                        <span className="font-mono text-slate-200">{c.intent}</span>
                        <span className="font-mono tabular-nums text-slate-400">
                          {(c.probability * 100).toFixed(1)}%
                        </span>
                      </div>
                    ))}
                  </div>
                </div>
              )}

              {detail.ticket.status !== "resolved" && (
                <div className="space-y-3 border-t border-[#24383D]/80 pt-4">
                  <p className="text-xs font-semibold text-slate-200">Submit Review Decision</p>
                  <select
                    value={decision}
                    onChange={(e) => setDecision(e.target.value as ReviewDecision)}
                    className={`w-full ${CONTROL_CLS}`}
                  >
                    <option value="confirm">Confirm predicted intent</option>
                    <option value="correct">Correct intent</option>
                    <option value="reassign">Reassign support team</option>
                    <option value="request_clarification">Request clarification</option>
                    <option value="resolve">Resolve ticket</option>
                  </select>

                  {decision === "correct" && (
                    <select
                      value={newIntent}
                      onChange={(e) => setNewIntent(e.target.value)}
                      className={`w-full font-mono ${CONTROL_CLS}`}
                    >
                      {intents.map((name) => (
                        <option key={name} value={name}>
                          {name}
                        </option>
                      ))}
                    </select>
                  )}

                  {decision === "reassign" && (
                    <select
                      value={newTeam}
                      onChange={(e) => setNewTeam(e.target.value)}
                      className={`w-full font-mono ${CONTROL_CLS}`}
                    >
                      {TEAMS.map((t) => (
                        <option key={t} value={t}>
                          {t}
                        </option>
                      ))}
                    </select>
                  )}

                  <textarea
                    rows={2}
                    maxLength={500}
                    value={note}
                    onChange={(e) => setNote(e.target.value)}
                    placeholder="Optional reviewer note (max 500 chars)..."
                    className={`w-full ${CONTROL_CLS}`}
                  />
                  <button
                    type="button"
                    disabled={saving}
                    onClick={() => void handleReviewSubmit()}
                    className="w-full rounded-xl border border-[#EFE3B8]/45 bg-gradient-to-r from-[#122227] via-[#1C2F33] to-[#2F2D21] px-3 py-2 text-xs font-semibold text-slate-50 shadow-[0_0_20px_rgba(239,227,184,0.16)] transition-colors hover:border-[#EFE3B8]/75 hover:to-[#3A3727] disabled:opacity-60"
                  >
                    {saving ? "Saving..." : "Apply Decision"}
                  </button>
                </div>
              )}

              <div className="border-t border-[#24383D]/80 pt-3">
                <p className="text-[11px] font-semibold uppercase tracking-wider text-slate-400">
                  Review History ({detail.reviews.length})
                </p>
                {detail.reviews.length === 0 ? (
                  <p className="mt-1.5 text-[11px] text-slate-500">No review actions yet.</p>
                ) : (
                  <div className="mt-2 space-y-1.5">
                    {detail.reviews.map((r) => (
                      <div
                        key={r.review_id}
                        className="rounded-lg border border-[#24383D] bg-[#081114] px-3 py-2 text-[11px]"
                      >
                        <div className="flex justify-between">
                          <span className="font-mono font-medium text-slate-200">{r.decision}</span>
                          <span className="font-mono text-[10px] tabular-nums text-slate-500">
                            {r.created_at.slice(0, 19).replace("T", " ")}Z
                          </span>
                        </div>
                        {(r.new_intent !== r.previous_intent || r.new_team !== r.previous_team) && (
                          <p className="mt-0.5 font-mono text-[10px] text-slate-400">
                            {r.previous_intent} → {r.new_intent} ({r.previous_team} → {r.new_team})
                          </p>
                        )}
                        {r.reviewer_note && (
                          <p className="mt-1 text-slate-300">{r.reviewer_note}</p>
                        )}
                      </div>
                    ))}
                  </div>
                )}
              </div>
            </div>
          )}
        </div>
      </div>
    </div>
  );
}
