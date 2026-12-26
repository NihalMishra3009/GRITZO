"""Thread-safe in-memory live customer queue for real-time Admin Ops sync.

Stores strictly non-raw, privacy-compliant ticket metadata (no raw customer
transcripts) and notifies SSE subscribers on enqueue/process updates.
"""

from __future__ import annotations

import asyncio
import contextlib
import threading
import uuid
from collections import deque
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from typing import Any, Literal

QueueStatus = Literal["pending", "processed"]
BridgeStatus = Literal["ok", "fallback_raw", "degraded_offline"]


@dataclass
class LiveQueueItem:
    """Privacy-safe metadata record for a customer support submission."""

    ticket_id: str
    created_at: str
    source_lang: str
    bridge_status: BridgeStatus
    predicted_intent: str
    confidence: float
    routing_lane: str
    routing_target: str
    reason_code: str
    status: QueueStatus = "pending"
    customer_summary: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LiveCustomerQueue:
    """Bounded FIFO/newest-first thread-safe queue with async SSE pub/sub."""

    def __init__(self, maxlen: int = 100) -> None:
        self._maxlen = max(1, maxlen)
        self._items: deque[LiveQueueItem] = deque(maxlen=self._maxlen)
        self._lock = threading.Lock()
        self._subscribers: list[
            tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]
        ] = []

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            items = [item.to_dict() for item in self._items]
            pending_count = sum(1 for item in self._items if item.status == "pending")
            return {
                "items": items,
                "pending_count": pending_count,
                "total_count": len(items),
            }

    def enqueue(
        self,
        *,
        ticket_id: str | None,
        source_lang: str,
        bridge_status: BridgeStatus,
        predicted_intent: str,
        confidence: float,
        routing_lane: str,
        routing_target: str,
        reason_code: str,
        customer_summary: str | None = None,
    ) -> LiveQueueItem:
        resolved_id = (ticket_id or "").strip() or f"LIVE-{uuid.uuid4().hex[:8].upper()}"
        item = LiveQueueItem(
            ticket_id=resolved_id,
            created_at=datetime.now(UTC).isoformat(),
            source_lang=source_lang,
            bridge_status=bridge_status,
            predicted_intent=predicted_intent,
            confidence=round(float(confidence), 4),
            routing_lane=routing_lane,
            routing_target=routing_target,
            reason_code=reason_code,
            status="pending",
            customer_summary=customer_summary,
        )
        with self._lock:
            self._items.appendleft(item)
            payload = self._locked_snapshot()
        self._broadcast(payload)
        return item

    def mark_processed(self, ticket_id: str) -> LiveQueueItem | None:
        with self._lock:
            updated: LiveQueueItem | None = None
            for item in self._items:
                if item.ticket_id == ticket_id:
                    item.status = "processed"
                    updated = item
                    break
            if updated is None:
                return None
            payload = self._locked_snapshot()
        self._broadcast(payload)
        return updated

    def subscribe(
        self, loop: asyncio.AbstractEventLoop
    ) -> asyncio.Queue[dict[str, Any]]:
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=16)
        with self._lock:
            self._subscribers.append((loop, queue))
        return queue

    def unsubscribe(self, queue: asyncio.Queue[dict[str, Any]]) -> None:
        with self._lock:
            self._subscribers = [
                (lp, q) for (lp, q) in self._subscribers if q is not queue
            ]

    def _locked_snapshot(self) -> dict[str, Any]:
        items = [item.to_dict() for item in self._items]
        pending_count = sum(1 for item in self._items if item.status == "pending")
        return {
            "items": items,
            "pending_count": pending_count,
            "total_count": len(items),
        }

    def _broadcast(self, payload: dict[str, Any]) -> None:
        with self._lock:
            subs = list(self._subscribers)
        for loop, queue in subs:
            if loop.is_closed():
                continue
            try:
                loop.call_soon_threadsafe(self._push_latest, queue, payload)
            except RuntimeError:
                continue

    @staticmethod
    def _push_latest(
        queue: asyncio.Queue[dict[str, Any]], payload: dict[str, Any]
    ) -> None:
        if queue.full():
            with contextlib.suppress(asyncio.QueueEmpty):
                queue.get_nowait()
        with contextlib.suppress(asyncio.QueueFull):
            queue.put_nowait(payload)
