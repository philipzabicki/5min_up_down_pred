"""T0026. Offline, independent purchases on explicitly timed development fixtures.

The caller supplies a continuous, validated book as of each cutoff. No archive
reader, label selection, actual submission or portfolio is implied by a fill.
"""
from collections import Counter
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from math import isfinite

from btc_sequence_leg_replay import replay


SECOND = timedelta(seconds=1)
DEV_END = datetime(2026, 7, 1, tzinfo=timezone.utc)


@dataclass(frozen=True)
class Book:
    condition_id: str
    as_of: datetime
    source_at: datetime
    received_at: datetime
    up: tuple[tuple[float, float], ...]
    down: tuple[tuple[float, float], ...]
    continuous: bool
    depth_known: bool = True

    def issue(self, condition_id, cutoff, sides):
        if self.condition_id != condition_id or self.as_of != cutoff:
            return "wrong_market_or_cutoff"
        if self.continuous is not True or type(self.depth_known) is not bool:
            return "gap_or_invalid_book"
        if not (_aware(self.source_at) and _aware(self.received_at)
                and self.source_at <= self.received_at <= cutoff):
            return "unknown_or_late_book"
        for side in sides:
            asks = getattr(self, side)
            if not asks:
                return "missing_ask"
            if len(dict(asks)) != len(asks) or any(
                not 0 < price < 1 or (self.depth_known and not (isfinite(size) and size > 0))
                for price, size in asks
            ):
                return "invalid_ladder"
        return None


def _aware(value):
    return isinstance(value, datetime) and value.utcoffset() is not None


@dataclass(frozen=True)
class Intent:
    condition_id: str
    decision_at: datetime
    ready_at: datetime | None
    p_up: float
    gross_usd: float
    limit: float
    kind: str
    side: str | None
    reason: str
    edge: float | None
    decision_book: Book | None


def _walk(book, side, limit, gross, kind, entry):
    asks = {p: s for p, s in getattr(book, side) if p <= limit}
    if not asks:
        return None
    if not book.depth_known:
        price = min(asks)
        asks = {price: gross / price}
    return replay._walk_asks(asks, None, None, gross, entry_time_utc=entry, allow_partial=kind == "FAK")


def decide(condition_id, start, p_up, ready_at, book, *, gross=5., limit=.51,
           margin=0., kind="FOK", entry_seconds=59):
    """Freeze intent one second before entry, requiring both quotes at that cutoff."""
    if not condition_id or not _aware(start) or not start < DEV_END:
        raise ValueError("Expected an identified development market with an aware start")
    if entry_seconds not in (59, 300, 600, 900, 1200) or kind not in ("FOK", "FAK"):
        raise ValueError("Unknown entry or order type")
    if not (0 < limit < 1 and isfinite(gross) and gross > 0 and isfinite(margin) and margin >= 0):
        raise ValueError("Invalid order terms")
    entry = start - timedelta(seconds=entry_seconds)
    cutoff = entry - SECOND

    def intent(reason, side=None, edge=None):
        return Intent(condition_id, cutoff, ready_at, p_up, gross, limit, kind, side, reason, edge, book)

    if not _aware(ready_at) or not ready_at <= cutoff or p_up is None or not 0 <= p_up <= 1:
        return intent("forecast_unavailable")
    issue = book.issue(condition_id, cutoff, ("up", "down")) if book else "missing_book"
    if issue:
        return intent(issue)
    if gross < 5:
        return intent("below_minimum")
    if replay._cached_fee_rule(entry.isoformat())["collection_mode"] == "maintenance_pause":
        return intent("maintenance")
    edges = {}
    for side, probability in (("up", p_up), ("down", 1 - p_up)):
        fill = _walk(book, side, limit, gross, kind, entry)
        if fill and fill["shares"]:
            edges[side] = probability - fill["cash_debit_usd"] / fill["shares"]
    if not edges or max(edges.values()) <= margin:
        return intent("no_eligible_edge")
    if len(edges) == 2 and edges["up"] == edges["down"]:
        return intent("tie")
    side = max(edges, key=edges.get)
    return intent("order", side, edges[side])


def execute(intent, book):
    """Evaluate only the submitted side. Preserve missing evidence as unknown."""
    entry = intent.decision_at + SECOND
    row = dict(intent=intent, requested_gross_usd=intent.gross_usd, order_submit_utc=None,
               fill_utc=None, execution_source=None, depth_known=None, execution_assumption=None,
               source_at=None, received_at=None, gross_usd=0., cash_debit_usd=0., shares=0.)

    def result(status, reason):
        if status in {"no_decision_data", "no_execution_data"}:
            row.update(gross_usd=None, cash_debit_usd=None, shares=None)
        return dict(row, status=status, reason=reason)

    if intent.side is None:
        skip = intent.reason in {"below_minimum", "maintenance", "no_eligible_edge", "tie"}
        return result("no_order" if skip else "no_decision_data", intent.reason)
    row["order_submit_utc"] = intent.decision_at
    issue = book.issue(intent.condition_id, entry, (intent.side,)) if book else "missing_book"
    if issue:
        return result("no_execution_data", issue)
    row.update(execution_source="ask_snapshot", depth_known=book.depth_known,
               execution_assumption="full_depth_vwap" if book.depth_known else "best_ask_proxy",
               source_at=book.source_at, received_at=book.received_at)
    fill = _walk(book, intent.side, intent.limit, intent.gross_usd, intent.kind, entry)
    if not fill:
        return result("unfilled", "outside_limit")
    if not fill["shares"]:
        return result("unfilled", "insufficient_fok_depth")
    row.update(fill, fill_utc=entry)
    return result(fill["fill_status"], "limited_depth" if fill["partial_fill"] else "within_limit")


def score(row, official_up):
    """Per-purchase diagnostic only. No credit to an account at execution."""
    if row["status"] in {"no_decision_data", "no_execution_data"}:
        return None
    if not row["shares"]:
        return 0.
    if official_up not in (0, 1):
        return None
    won = (row["intent"].side == "up") == bool(official_up)
    return row["shares"] * won - row["cash_debit_usd"]


def coverage(rows):
    counts = Counter(row["status"] for row in rows)
    return dict(opportunities=sum(counts.values()), decisions=sum(counts.values()) - counts["no_decision_data"],
                orders=sum(counts[k] for k in ("full", "partial", "unfilled", "no_execution_data")),
                observed=sum(counts[k] for k in ("full", "partial", "unfilled")),
                fills=counts["full"] + counts["partial"], by_status=dict(counts))
