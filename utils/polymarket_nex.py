"""Offline adapters for Gamma markets and NEX WebSocket messages (T0027).

Keep separate from the archived CTF runtime. No transport, signing or cash ledger.
"""
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
import json

from utils.polymarket import polymarket_fee_model_from_market


def _pair(value):
    pair = json.loads(value) if isinstance(value, str) else value
    if not isinstance(pair, list) or len(pair) != 2:
        raise ValueError("Expected two outcomes")
    return pair


def _number(value):
    try:
        result = Decimal(str(value))
    except InvalidOperation as exc:
        raise ValueError("Invalid decimal") from exc
    if not result.is_finite():
        raise ValueError("Non-finite decimal")
    return result


@dataclass(frozen=True)
class Market:
    condition_id: str
    version: str
    up: str
    down: str
    official_up: int | None

    @classmethod
    def from_gamma(cls, payload):
        version = payload.get("version")
        if version not in ("v1", "v2") or not payload.get("conditionId"):
            raise ValueError("Missing condition or unknown Gamma version")
        v2 = version == "v2"
        labels = [str(x).strip().lower() for x in _pair(payload.get("outcomes"))]
        ids = _pair(payload.get("positionIds" if v2 else "clobTokenIds"))
        if set(labels) != {"up", "down"} or any(
            not isinstance(i, str) or not i.isascii() or not i.isdecimal() for i in ids
        ) or int(ids[0]) == int(ids[1]):
            raise ValueError("Ambiguous UP/DOWN asset mapping")
        up = labels.index("up")
        status = payload.get("resolutionStatus" if v2 else "umaResolutionStatus")
        actual = None
        if status == "resolved" and payload.get("outcomePrices") is not None:
            payouts = [_number(p) for p in _pair(payload["outcomePrices"])]
            if sorted(payouts) == [0, 1]:
                actual = int(payouts[up])
        return cls(payload["conditionId"], version, ids[up], ids[1 - up], actual)

    @property
    def balance_type(self):
        return "CONDITIONAL-V2" if self.version == "v2" else "CONDITIONAL"

    def legacy_redeem_id(self):
        if self.version != "v1" or self.official_up is None:
            raise ValueError("CTF redemption requires a resolved V1 market")
        return self.condition_id


def buy_constraints(gamma, book, *, gross_usdc, limit):
    """Check collateral and worst-price gross shares independently, without resizing."""
    market = Market.from_gamma(gamma)
    if book.get("market") != market.condition_id or book.get("asset_id") not in (market.up, market.down):
        raise ValueError("Book does not belong to this market")
    if not isinstance(gamma.get("feesEnabled"), bool):
        raise ValueError("Unknown fee status")
    fee = polymarket_fee_model_from_market(gamma)
    minimum_usdc = _number(gamma.get("orderMinSize"))
    minimum_shares = _number(book.get("min_order_size"))
    amount, price = _number(gross_usdc), _number(limit)
    if not 0 < price < 1 or min(amount, minimum_usdc, minimum_shares) <= 0:
        raise ValueError("Invalid BUY terms")
    return dict(meets_usdc=amount >= minimum_usdc, meets_shares=amount >= minimum_shares * price,
                fee_model=fee)


def _cursor(item):
    epoch, seq = item.get("epoch"), item.get("seq")
    if epoch in ("", None) and seq in (None, 0):
        return None
    if not isinstance(epoch, str) or not epoch or type(seq) is not int or seq < 0:
        raise ValueError("Invalid NEX sequence")
    return epoch, seq


def _level(item):
    price, size = _number(item["price"]), _number(item["size"])
    if not 0 < price < 1 or size < 0:
        raise ValueError("Invalid level")
    return price, size


class NexBooks:
    """One subscription to both outcomes. A missing book requires a fresh snapshot."""

    def __init__(self, market, verify_hash=None):
        self.market = market
        self.verify_hash = verify_hash
        self.reconnect()

    def reconnect(self):
        self._books = {}

    @property
    def needs_snapshot(self):
        return {self.market.up, self.market.down} - self._books.keys()

    def apply(self, event, *, received_at):
        if event.get("market") != self.market.condition_id:
            raise ValueError("Wrong condition")
        snapshot = event["event_type"] == "book"
        if not snapshot and event["event_type"] != "price_change":
            return
        changed = {}
        for item in [event] if snapshot else event["price_changes"]:
            asset = item.get("asset_id")
            if asset not in (self.market.up, self.market.down):
                self.reconnect()
                raise ValueError("Unexpected asset")
            state = self._books.get(asset)
            if not snapshot and state is None:
                continue
            try:
                cursor = _cursor(item)
                previous = state["cursor"] if state else None
                if snapshot:
                    if previous and cursor and cursor[0] == previous[0] and cursor[1] < previous[1]:
                        continue
                    state = {}
                    for side in ("bids", "asks"):
                        levels = dict(_level(level) for level in item[side])
                        if len(levels) != len(item[side]) or 0 in levels.values():
                            raise ValueError("Repeated price or zero snapshot size")
                        state[side] = levels
                else:
                    if previous:
                        if not cursor or cursor[0] != previous[0] or cursor[1] > previous[1] + 1:
                            raise ValueError("Sequence gap or new publisher")
                        if cursor[1] <= previous[1]:
                            continue
                    price, size = _level(item)
                    levels = state[{"BUY": "bids", "SELL": "asks"}[item["side"]]]
                    if size:
                        levels[price] = size
                    else:
                        levels.pop(price, None)
                state.update(cursor=cursor, source_timestamp=event.get("timestamp"), received_at=received_at)
                self._books[asset] = state
                changed[asset] = item
            except (KeyError, ValueError, TypeError):
                self._books.pop(asset, None)
                changed.pop(asset, None)

        # A hash refers to the book after all changes for that asset in this frame.
        for asset, item in changed.items():
            state = self._books[asset]
            digest = item.get("hash")
            if digest and (not self.verify_hash or not self.verify_hash(asset, state, digest)):
                del self._books[asset]
                continue
            bids, asks = state["bids"], state["asks"]
            if bids and asks and max(bids) >= min(asks):
                del self._books[asset]
                continue
            try:
                for field, best in (("best_bid", max(bids, default=0)), ("best_ask", min(asks, default=1))):
                    if field in item and _number(item[field]) != best:
                        raise ValueError("Inconsistent best price")
            except ValueError:
                del self._books[asset]

    def quote(self):
        """Return copies only when both sides agree on the same book position."""
        if self.needs_snapshot:
            return None
        up, down = (self._books[k] for k in (self.market.up, self.market.down))
        if up["cursor"] != down["cursor"]:
            return None
        for a, b in ((up, down), (down, up)):
            if not a["asks"] or a["asks"] != {1 - p: size for p, size in b["bids"].items()}:
                return None
        return {side: dict(book, asks=dict(book["asks"]), bids=dict(book["bids"]))
                for side, book in (("up", up), ("down", down))}


def order_finished(event):
    """Order completion is independent of on-chain trade confirmation."""
    return event["type"] == "CANCELLATION" or (
        event["type"] == "PLACEMENT" and event["status"] == "MATCHED"
    )


class NexTrades:
    """Reconcile settlement groups and per-maker fills, including events before HTTP."""

    def __init__(self):
        self.groups = {}
        self.fills = {}

    def apply(self, event, *, received_at):
        trade = event["id"]
        status = event["status"].removeprefix("TRADE_STATUS_")
        rank = {"MATCHED": 0, "FAILED": 1, "CONFIRMED": 2}
        if not trade or status not in rank:
            raise ValueError("Invalid NEX trade")
        old = self.groups.get(trade, {})
        stamp = event.get("last_update") or event.get("timestamp")
        updated = _number(stamp) if stamp is not None else None
        if updated is not None and updated >= 10**12:
            updated /= 1000
        if old:
            if rank[status] < rank[old["status"]]:
                return
            if (status == old["status"] and old["updated"] is not None
                    and (updated is None or updated < old["updated"])):
                return
        taker = event.get("taker_order_id") or old.get("taker_order_id")
        if not taker or (old and old["taker_order_id"] != taker):
            raise ValueError("Missing or conflicting taker ID")
        legs = {}
        for maker in event.get("maker_orders") or ():
            order = maker["order_id"]
            qty = _number(maker["matched_amount"])
            price = _number(maker["price"])
            key = (trade, order)
            leg = dict(taker_order_id=taker, asset_id=maker["asset_id"], price=price, quantity=qty)
            if not order or not 0 < price < 1 or qty <= 0 or self.fills.get(key, leg) != leg or key in legs:
                raise ValueError("Invalid or conflicting maker fill")
            legs[key] = leg
        if legs and old and old["maker_ids"] and old["maker_ids"] != frozenset(legs):
            raise ValueError("Conflicting maker breakdown")
        self.fills.update(legs)
        self.groups[trade] = dict(
            status=status, is_terminal=status == "CONFIRMED", updated=updated,
            maker_ids=frozenset(legs) or old.get("maker_ids", frozenset()),
            taker_order_id=taker, transaction_hash=event.get("transaction_hash") or old.get("transaction_hash"),
            matched_at=event.get("match_time_micro") or event.get("match_time") or old.get("matched_at"),
            confirmed_at=stamp if status == "CONFIRMED" else None,
            first_received_at=old.get("first_received_at", received_at), received_at=received_at,
        )

    def for_order(self, order_id):
        """Join by order ID after POST. A missing breakdown is never an inferred fill."""
        return {key: dict(leg, **self.groups[key[0]]) for key, leg in self.fills.items()
                if order_id in (key[1], leg["taker_order_id"])}
