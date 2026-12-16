from datetime import datetime, timedelta, timezone
import unittest

from scripts.research.btc.market.twap60_protocol import eligible_for_daily_fit, final_verdict


class TwapDesignTests(unittest.TestCase):
    def test_strict_release_cutoff_and_decision_availability(self):
        t = datetime(2026, 6, 1, 23, 49, tzinfo=timezone.utc)
        minute = timedelta(minutes=1)
        cutoff = t + 10 * minute
        row = dict(decision=t, book_received=t, forecast_ready=t, market_end=t + 6 * minute,
                   resolved=t + 7 * minute, label_received=t + 8 * minute, fit_cutoff=cutoff)
        self.assertTrue(eligible_for_daily_fit(**row))
        for change in (dict(book_received=t + minute), dict(forecast_ready=t + minute),
                       dict(label_received=cutoff), dict(label_received=cutoff + minute),
                       dict(resolved=cutoff), dict(label_received=None),
                       dict(forecast_ready=t.replace(tzinfo=None))):
            self.assertFalse(eligible_for_daily_fit(**dict(row, **change)))

    def test_coverage_cannot_be_repaired_by_a_good_interval(self):
        kwargs = dict(attempted=62208, daily_pairs=[191] * 168 + [0] * 72, lower=-.002, upper=-.001)
        self.assertEqual(final_verdict(**kwargs), "improvement")
        for change in (dict(attempted=62207), dict(daily_pairs=[133] * 240),
                       dict(daily_pairs=[200] * 167 + [0] * 73)):
            self.assertEqual(final_verdict(**dict(kwargs, **change)), "insufficient_coverage")
        for change in (dict(daily_pairs=[200] * 239), dict(daily_pairs=[289] * 240),
                       dict(attempted=100), dict(upper=float("nan"))):
            with self.assertRaises(ValueError):
                final_verdict(**dict(kwargs, **change))

    def test_threshold_is_strict_and_secondary_scores_cannot_override_it(self):
        def verdict(lo, hi):
            return final_verdict(attempted=69120, daily_pairs=[200] * 240, lower=lo, upper=hi)

        self.assertEqual(verdict(-.001, -.000501), "improvement")
        self.assertEqual(verdict(-.001, -.000500), "inconclusive")
        self.assertEqual(verdict(-.001, -.000100), "inconclusive")
        self.assertEqual(verdict(-.001, .000100), "inconclusive")
        self.assertEqual(verdict(.0001, .001), "deterioration")
