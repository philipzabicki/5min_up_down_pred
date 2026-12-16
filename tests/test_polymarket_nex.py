from decimal import Decimal
from importlib.util import find_spec
import unittest

from utils.polymarket import polymarket_taker_fee_usdc_from_shares
from utils.polymarket_nex import Market, NexBooks, NexTrades, buy_constraints, order_finished


CID = "0x" + "ab" * 32
GAMMA = dict(id="42", conditionId=CID, version="v2", outcomes='["Down","Up"]',
             clobTokenIds='["201","202"]', positionIds=["101", "102"],
             resolutionStatus="active", umaResolutionStatus="resolved", outcomePrices='["0","1"]',
             feesEnabled=True, feeSchedule=dict(rate=.05, exponent=1, takerOnly=True, rebateRate=0),
             orderMinSize=5)
STAMP = "1797422400000"


def snapshot(asset="102", **kwargs):
    return dict(dict(event_type="book", market=CID, asset_id=asset, timestamp=STAMP, hash="",
                     bids=[dict(price="0.49", size="2.005001")],
                     asks=[dict(price="0.51", size="2.005001")]), **kwargs)


def change(seq, asset="102", **kwargs):
    return dict(dict(asset_id=asset, epoch="a", seq=seq, hash="", size="4.000001",
                     side="BUY" if asset == "102" else "SELL",
                     price=".49" if asset == "102" else ".51"), **kwargs)


def frame(*changes):
    return dict(market=CID, event_type="price_change", timestamp=STAMP, price_changes=list(changes))


def trade(status, **kwargs):
    makers = [dict(order_id=maker, owner="other", matched_amount=size, price=".50",
                   asset_id="102", side="SELL") for maker, size in (("x", "2.005001"), ("y", "1"))]
    return dict(dict(id="group", market=CID, taker_order_id="t", event_type="trade",
                     asset_id="102", trader_side="TAKER", side="BUY", size="3.005001",
                     owner="me", status=status, price=".50", maker_orders=makers,
                     match_time="1797422400", last_update="1797422401", timestamp=STAMP), **kwargs)


@unittest.skipUnless(find_spec("polymarket"), "Optional isolated polymarket-client SDK comparison")
class SdkTests(unittest.TestCase):
    def test_wire_fixtures_match_unified_sdk(self):
        from polymarket.models.gamma.market import Market as SdkMarket
        from polymarket.models.clob.market_events import MarketBookPayload, MarketPriceChangePayload
        from polymarket.models.clob.user_events import UserTradePayload

        for version in ("v1", "v2"):
            payload = dict(GAMMA, version=version)
            market = Market.from_gamma(payload)
            sdk = SdkMarket.model_validate(payload)
            for outcome in (sdk.outcomes.yes, sdk.outcomes.no):
                asset = outcome.position_id if version == "v2" else outcome.token_id
                self.assertEqual(getattr(market, outcome.label.lower()), asset)
            self.assertEqual(sdk.trading.minimum_order_size, 5)
            self.assertEqual(sdk.trading.fee_schedule.rate, Decimal(".05"))
        book = MarketBookPayload.model_validate(snapshot())
        self.assertIsNone(book.hash)
        self.assertEqual(book.bids[0].size, Decimal("2.005001"))
        delta = MarketPriceChangePayload.model_validate(frame(change(42), change(42, "101")))
        self.assertEqual([x.sequence.value for x in delta.price_changes], [42, 42])
        for status in ("MATCHED", "FAILED", "CONFIRMED"):
            group = UserTradePayload.model_validate(trade(status))
            self.assertEqual(sum(o.matched_amount for o in group.maker_orders), group.size)


class GammaTests(unittest.TestCase):
    def test_explicit_version_and_matching_resolution_field(self):
        v2 = Market.from_gamma(GAMMA)
        self.assertEqual((v2.up, v2.down, v2.official_up, v2.balance_type),
                         ("102", "101", None, "CONDITIONAL-V2"))
        self.assertEqual(Market.from_gamma(dict(GAMMA, clobTokenIds=None)), v2)
        self.assertEqual(Market.from_gamma(dict(GAMMA, winning_outcome="up")), v2)
        final = Market.from_gamma(dict(GAMMA, resolutionStatus="resolved", outcomePrices=[1, 0]))
        self.assertEqual(final.official_up, 0)
        with self.assertRaises(ValueError):
            final.legacy_redeem_id()
        v1 = Market.from_gamma(dict(GAMMA, version="v1"))
        self.assertEqual((v1.up, v1.down, v1.official_up, v1.legacy_redeem_id()), ("202", "201", 1, CID))
        for prices in ([1, 1], [.5, .5], [.01, .99]):
            self.assertIsNone(Market.from_gamma(dict(GAMMA, version="v1", outcomePrices=prices)).official_up)

    def test_ambiguous_mappings_are_rejected(self):
        for bad in (dict(version=None), dict(version="v3"), dict(outcomes=["Up", "Up"]),
                    dict(positionIds=None), dict(positionIds=["1", "x"]), dict(positionIds=["1", "01"])):
            with self.assertRaises(ValueError):
                Market.from_gamma(dict(GAMMA, **bad))

    def test_buy_terms_separate_gross_and_shares_and_read_current_fee_schedule(self):
        book = snapshot(min_order_size="9")
        terms = buy_constraints(GAMMA, book, gross_usdc=5, limit=.51)
        self.assertTrue(terms["meets_usdc"] and terms["meets_shares"])
        self.assertEqual(polymarket_taker_fee_usdc_from_shares(10, .50, terms["fee_model"])["fee_usdc"], .125)
        self.assertFalse(buy_constraints(GAMMA, book, gross_usdc=4.99, limit=.51)["meets_usdc"])
        self.assertFalse(buy_constraints(GAMMA, book, gross_usdc=5, limit=.56)["meets_shares"])
        with self.assertRaises(ValueError):
            buy_constraints(GAMMA, snapshot("202", min_order_size=1), gross_usdc=5, limit=.51)
        with self.assertRaises(ValueError):
            buy_constraints(dict(GAMMA, feeSchedule=None), book, gross_usdc=5, limit=.51)


class BookTests(unittest.TestCase):
    def setUp(self):
        self.feed = NexBooks(Market.from_gamma(GAMMA))
        self.send(snapshot())
        self.send(snapshot("101"))

    def send(self, event):
        self.feed.apply(event, received_at="2026-12-16T12:00:00.010Z")

    def test_mirrors_share_sequence_without_dropping_the_second_update(self):
        self.assertIsNone(self.feed.quote()["up"]["cursor"])
        self.send(frame(change(42)))
        self.assertIsNone(self.feed.quote())
        self.send(frame(change(42, "101")))
        self.send(frame(change(42, size="0")))
        self.send(snapshot(epoch="a", seq=41))
        q = self.feed.quote()
        self.assertEqual(q["up"]["bids"][Decimal(".49")], Decimal("4.000001"))
        self.assertEqual(q["up"]["cursor"], ("a", 42))
        self.assertEqual(q["down"]["asks"][Decimal(".51")], Decimal("4.000001"))
        self.assertEqual(q["down"]["source_timestamp"], STAMP)
        self.assertNotEqual(q["down"]["received_at"], STAMP)
        self.send(frame(change(43, size="0"), change(43, "101", size="0")))
        self.assertIsNone(self.feed.quote())

    def test_gap_resync_epoch_and_reconnect(self):
        self.send(frame(change(1), change(1, "101")))
        self.send(frame(change(3), change(2, "101")))
        self.assertIsNone(self.feed.quote())
        self.send(frame(change(2)))
        self.assertEqual(self.feed.needs_snapshot, {"102"})
        self.send(snapshot(epoch="a", seq=2, bids=[dict(price=".49", size="4.000001")]))
        self.assertIsNotNone(self.feed.quote())
        self.send(frame(change(3, epoch="b"), change(None, "101", epoch=None)))
        self.assertEqual(self.feed.needs_snapshot, {"101", "102"})
        self.send(snapshot(epoch="b", seq=0))
        self.send(snapshot("101", epoch="b", seq=0))
        self.assertIsNotNone(self.feed.quote())
        self.feed.reconnect()
        self.send(frame(change(1)))
        self.assertIsNone(self.feed.quote())

    def test_crossed_bad_size_or_unverified_hash_blocks_use(self):
        for event in (snapshot(hash="unknown"), snapshot(bids=[dict(price=".55", size="1")]),
                      snapshot(asks=[dict(price=".50", size="NaN")])):
            self.send(event)
            self.assertIn("102", self.feed.needs_snapshot)
            self.assertIsNone(self.feed.quote())

    def test_mirrored_size_mismatch_and_conflicting_bbo_block_decision(self):
        self.send(frame(change(1), change(1, "101", size="5")))
        self.assertIsNone(self.feed.quote())
        self.send(frame(change(2, best_bid=".48"), change(2, "101")))
        self.assertIn("102", self.feed.needs_snapshot)
        self.assertIsNone(self.feed.quote())

    def test_hash_verification_uses_last_state_in_frame(self):
        seen = []

        def verify(asset, state, digest):
            seen.append((asset, state["cursor"], digest))
            return False

        self.feed.verify_hash = verify
        self.send(frame(change(9, hash="h"), change(10, hash="h")))
        self.assertEqual(seen, [("102", ("a", 10), "h")])
        self.assertIsNone(self.feed.quote())


class SettlementTests(unittest.TestCase):
    def test_order_completion_is_separate_from_trade_finality(self):
        self.assertTrue(order_finished(dict(type="CANCELLATION", status="CANCELED")))
        self.assertTrue(order_finished(dict(type="CANCELLATION", status="MATCHED")))
        self.assertTrue(order_finished(dict(type="PLACEMENT", status="MATCHED")))
        self.assertFalse(order_finished(dict(type="PLACEMENT", status="LIVE")))
        stream = NexTrades()
        stream.apply(trade("MATCHED"), received_at=1)
        self.assertFalse(stream.groups["group"]["is_terminal"])

    def test_failed_confirmed_matched_and_new_hash_before_http_link(self):
        stream = NexTrades()
        stream.apply(trade("FAILED"), received_at=1)
        self.assertFalse(stream.groups["group"]["is_terminal"])
        stream.apply(trade("MATCHED"), received_at=2)
        self.assertEqual(stream.groups["group"]["status"], "FAILED")
        stream.apply(trade("CONFIRMED", transaction_hash="first"), received_at=3)
        stream.apply(trade("MATCHED"), received_at=4)
        stream.apply(trade("FAILED", last_update="1797422403"), received_at=5)
        self.assertTrue(stream.groups["group"]["is_terminal"])
        stream.apply(trade("CONFIRMED", transaction_hash="second"), received_at=6)
        stream.apply(trade("CONFIRMED", transaction_hash="first", last_update="1797422400"), received_at=7)
        fills = stream.for_order("t")
        self.assertEqual(stream.groups["group"]["first_received_at"], 1)
        self.assertEqual(stream.groups["group"]["received_at"], 6)
        self.assertEqual(len(fills), 2)
        self.assertEqual(len(stream.for_order("x")), 1)
        self.assertEqual(sum(f["quantity"] for f in fills.values()), Decimal("3.005001"))
        self.assertEqual({f["transaction_hash"] for f in fills.values()}, {"second"})
        self.assertEqual(stream.for_order("unrelated"), {})

    def test_missing_legs_are_unknown_and_conflicting_updates_are_atomic(self):
        stream = NexTrades()
        stream.apply(trade("MATCHED", maker_orders=[]), received_at=1)
        self.assertFalse(stream.for_order("t"))
        stream.apply(trade("MATCHED"), received_at=2)
        bad = trade("CONFIRMED")
        bad["maker_orders"][1]["matched_amount"] = "9"
        with self.assertRaises(ValueError):
            stream.apply(bad, received_at=3)
        with self.assertRaises(ValueError):
            stream.apply(trade("CONFIRMED", maker_orders=bad["maker_orders"][:1]), received_at=3)
        self.assertEqual(stream.groups["group"]["status"], "MATCHED")
        stream.apply(trade("CONFIRMED", maker_orders=[]), received_at=4)
        self.assertEqual(len(stream.for_order("t")), 2)
        stream.apply(trade("MATCHED", id="next"), received_at=5)
        self.assertEqual(len(stream.for_order("t")), 4)
