"""E0054 design checks. No fitting, data access, sampling or execution."""
from datetime import datetime, timedelta
from math import isfinite

DAYS = 240
SLOTS_PER_DAY = 288
MIN_GAIN = 0.0005


def eligible_for_daily_fit(*, decision, book_received, forecast_ready, market_end,
                           resolved, label_received, fit_cutoff):
    """Apply to common, quality-checked earlier OOF pairs for BOTH calibrators."""
    times = (decision, book_received, forecast_ready, market_end, resolved, label_received, fit_cutoff)
    if any(not isinstance(t, datetime) or t.utcoffset() is None for t in times):
        return False
    return (max(book_received, forecast_ready) <= decision
            and market_end == decision + timedelta(minutes=6)
            and market_end <= resolved <= label_received < fit_cutoff)


def final_verdict(*, attempted, daily_pairs, lower, upper):
    """Single final look after label grace. Negative M1 minus M0 favors BTC."""
    if len(daily_pairs) != DAYS or any(type(n) is not int or not 0 <= n <= SLOTS_PER_DAY for n in daily_pairs):
        raise ValueError("Expected 240 complete UTC calendar counts, including zeros")
    if type(attempted) is not int or not sum(daily_pairs) <= attempted <= DAYS * SLOTS_PER_DAY:
        raise ValueError("Inconsistent attempt count")
    if (attempted < .90 * DAYS * SLOTS_PER_DAY or sum(daily_pairs) < 32000
            or sum(n >= 100 for n in daily_pairs) < 168):
        return "insufficient_coverage"
    if not (isfinite(lower) and isfinite(upper) and lower <= upper):
        raise ValueError("Invalid paired interval")
    if upper < -MIN_GAIN:
        return "improvement"
    if lower > 0:
        return "deterioration"
    return "inconclusive"
