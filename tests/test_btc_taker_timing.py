import unittest
from dataclasses import FrozenInstanceError, replace
from datetime import datetime, timedelta, timezone

from scripts.research.btc.sequences.taker_timing import Book, SECOND, coverage, decide, execute, score
from utils.btc_resolution_portfolio import ResolutionPortfolio


class TimingTests(unittest.TestCase):
    def setUp(self):
        self.start = datetime(2026, 6, 1, 10, tzinfo=timezone.utc)
        self.t = self.start - 60 * SECOND
        self.before = Book("m", self.t, self.t - 5 * SECOND, self.t, ((.50, 20.),), ((.51, 20.),), True)
        self.after = replace(self.before, as_of=self.t + SECOND)

    def order(self, **kwargs):
        return decide("m", self.start, .522, self.t, self.before, **kwargs)

    def test_future_changes_never_reselect_or_cancel_intent(self):
        frozen = self.order()
        self.assertEqual((frozen.side, frozen.gross_usd, frozen.limit), ("up", 5., .51))
        with self.assertRaises(FrozenInstanceError):
            frozen.side = "down"
        for later, status in (
            (self.after, "full"),
            (replace(self.after, up=((.51, 20.),), down=((.50, 20.),)), "full"),
            (replace(self.after, up=((.52, 20.),)), "unfilled"),
            (replace(self.after, up=((.50, 1.),)), "unfilled"),
            (replace(self.after, continuous=False), "no_execution_data"),
            (replace(self.after, received_at=self.t + 2 * SECOND), "no_execution_data"),
            (replace(self.after, condition_id="other"), "no_execution_data"),
            (self.before, "no_execution_data"), (None, "no_execution_data"),
        ):
            row = execute(self.order(), later)
            self.assertEqual(row["status"], status)
            for y in (0, 1, None):
                pnl = score(row, y)
                if status == "no_execution_data":
                    self.assertIsNone(pnl)
                    self.assertIsNone(row["cash_debit_usd"])
                self.assertEqual(row["intent"], frozen)
                self.assertEqual(row["order_submit_utc"], self.t)

    def test_missing_data_differ_from_valid_skip(self):
        for book in (None, self.after, replace(self.before, down=()),
                     replace(self.before, source_at=self.t + SECOND),
                     replace(self.before, received_at=None),
                     replace(self.before, up=((.50, float("nan")),))):
            intent = decide("m", self.start, .522, self.t, book)
            self.assertEqual(execute(intent, self.after)["status"], "no_decision_data")
        for ready in (None, self.t + SECOND, self.t.replace(tzinfo=None)):
            self.assertEqual(decide("m", self.start, .522, ready, self.before).reason, "forecast_unavailable")
        for intent in (self.order(margin=.005), self.order(gross=4.99), self.order(limit=.49)):
            row = execute(intent, None)
            self.assertEqual(row["status"], "no_order")
            self.assertIsNone(row["order_submit_utc"])
            self.assertEqual(score(row, None), 0.)

    def test_empty_and_all_unfilled(self):
        self.assertEqual(coverage([])["fills"], 0)
        rows = [execute(self.order(), replace(self.after, up=((.52, 10.),))) for _ in range(2)]
        self.assertEqual(coverage(rows), dict(opportunities=2, decisions=2, orders=2, observed=2,
                                              fills=0, by_status={"unfilled": 2}))
        self.assertEqual(sum(score(r, 1) for r in rows), 0.)

    def test_partial_versus_full_only_and_proxy(self):
        thin = replace(self.after, up=((.50, 2.), (.52, 30.)))
        killed = execute(self.order(), thin)
        self.assertEqual((killed["gross_usd"], killed["cash_debit_usd"]), (0., 0.))
        partial = execute(self.order(kind="FAK"), thin)
        self.assertEqual((partial["status"], partial["shares"]), ("partial", 2.))
        self.assertAlmostEqual(partial["cash_debit_usd"], 1.035)
        proxy = execute(self.order(), replace(thin, depth_known=False))
        self.assertEqual(proxy["execution_assumption"], "best_ask_proxy")
        self.assertAlmostEqual(score(proxy, 1), 4.825)
        self.assertAlmostEqual(score(proxy, 0), -5.175)
        self.assertIsNone(score(proxy, None))

    def test_down_walks_only_its_own_ladder(self):
        intent = decide("m", self.start, .4, self.t, self.before)
        row = execute(intent, replace(self.after, down=((.51, 20.), (.50, 5.))))
        self.assertEqual(intent.side, "down")
        self.assertEqual(row["fill_utc"], self.t + SECOND)
        self.assertAlmostEqual(row["shares"], 5 + 2.5 / .51)
        self.assertAlmostEqual(score(row, 0), row["shares"] - row["cash_debit_usd"])

    def test_earlier_entry_needs_its_own_prior_snapshot(self):
        t = self.start - timedelta(seconds=301)
        self.assertEqual(decide("m", self.start, .6, t, self.before, entry_seconds=300).reason,
                         "wrong_market_or_cutoff")
        before = replace(self.before, as_of=t, source_at=t, received_at=t)
        intent = decide("m", self.start, .6, t, before, entry_seconds=300)
        self.assertEqual(execute(intent, replace(before, as_of=t + SECOND))["status"], "full")
        with self.assertRaises(ValueError):
            decide("m", self.start.replace(month=7), .6, t, before)

    def test_selective_miss_changes_later_eligibility_on_synthetic_accounts(self):
        def replay_fixture(omit_first, fraction, delay):
            account = ResolutionPortfolio(100.)
            for i, outcome in enumerate((1, 0, 1)):
                start = self.start + timedelta(minutes=5 * i)
                t = start - 60 * SECOND
                account.release_payouts_available_by(t)
                gross = .05 * account.cash_usd if fraction else 5.
                book = replace(self.before, condition_id=str(i), as_of=t, source_at=t, received_at=t)
                order = decide(str(i), start, .60, t, book, gross=gross)
                account.release_payouts_available_by(t + SECOND)
                row = execute(order, replace(book, as_of=t + SECOND))
                if row["status"] == "no_order" or (i == 0 and omit_first):
                    continue
                end = start + timedelta(minutes=5)
                known = end + 19 * SECOND
                self.assertTrue(account.buy(
                    position_id=str(i), side=order.side, gross_usd=row["gross_usd"],
                    cash_debit_usd=row["cash_debit_usd"], net_shares=row["shares"],
                    cash_fee_usd=row["fee_cash_usd"], share_fee=row["fee_shares"],
                    fee_equivalent_usd=row["fee_usd"], official_outcome_up=outcome,
                    market_end_utc=end, outcome_known_at_utc=known,
                    payout_available_at_utc=known + delay * SECOND, entry_time_utc=row["fill_utc"],
                ))
            account.release_payouts_available_by(self.start + timedelta(minutes=20))
            self.assertEqual(account.summary()["unsettled_positions"], 0)
            return account

        for delay in (1, 5, 15):
            base = replay_fixture(False, True, delay)
            missed = replay_fixture(True, True, delay)
            self.assertEqual(base.used_position_ids, {"0", "2"})
            self.assertEqual(missed.used_position_ids, {"1"})
            self.assertAlmostEqual(missed.cash_usd, 94.825)
            self.assertAlmostEqual(missed.max_drawdown_fraction, .05175)
            self.assertAlmostEqual(replay_fixture(False, False, delay).cash_usd, 104.475)
            self.assertAlmostEqual(replay_fixture(True, False, delay).cash_usd, 99.65)
