import unittest
from datetime import datetime, timezone, timedelta
import pandas as pd

import challenge_trader as ct
import core.lux_fvg as lux
from core.config import MAX_TRADES_PER_DAY, MAX_DAILY_TRADES, FVG_EXPIRY_BARS


class TestPhase3Fixes(unittest.TestCase):
    """Regression test suite for Phase 3 Risk Engine & Filter Pipeline Wiring."""

    def test_session_filter_blocks_low_tiers_in_asian_session(self):
        """Item 3.1: Session gate allows only S-tier in Asian / off_hours."""
        # Check Asian session rule
        allowed_s, _ = ct.check_session_allows_trade("S")
        self.assertTrue(allowed_s)

        # In asian session, A or B tiers are strictly disallowed
        orig_get_session = ct.get_current_session
        try:
            ct.get_current_session = lambda: "asian"
            allowed_b, sess = ct.check_session_allows_trade("B")
            self.assertFalse(allowed_b)
            self.assertEqual(sess, "asian")

            allowed_a, _ = ct.check_session_allows_trade("A")
            self.assertFalse(allowed_a)

            allowed_s_asian, _ = ct.check_session_allows_trade("S")
            self.assertTrue(allowed_s_asian)
        finally:
            ct.get_current_session = orig_get_session

    def test_correlation_filter_blocks_same_direction(self):
        """Item 3.1: is_correlated_trade_open blocks same-group, same-direction positions."""
        state = {
            "open_trades": [
                {"symbol": "BTC/USDT", "direction": "LONG"},
            ]
        }
        # ETH is in the same major_crypto group as BTC
        # Long on ETH should be blocked
        self.assertTrue(ct.is_correlated_trade_open(state, "ETH/USDT", "LONG"))
        # Short on ETH should be allowed as a natural hedge
        self.assertFalse(ct.is_correlated_trade_open(state, "ETH/USDT", "SHORT"))

    def test_fvg_expiry_enforcement(self):
        """Item 3.2: is_fvg_expired correctly identifies fresh vs expired FVGs."""
        expiry_5m = FVG_EXPIRY_BARS.get("5m", 144)
        # Bar created at index 10, current bar at 10 + expiry_5m -> not expired yet
        self.assertFalse(lux.is_fvg_expired(10, 10 + expiry_5m, "5m"))
        # Bar created at index 10, current bar at 10 + expiry_5m + 1 -> expired!
        self.assertTrue(lux.is_fvg_expired(10, 10 + expiry_5m + 1, "5m"))

    def test_visited_signals_only_on_successful_trade(self):
        """Item 3.4: Signals should only be added to visited_signals if open_trade succeeds."""
        state = {
            "balance": 5000.0,
            "next_trade_id": 1,
            "open_trades": [],
            "visited_signals": [],
        }

        # Mock signal with bad score that returns None from open_trade
        orig_score = ct.score_setup
        try:
            ct.score_setup = lambda sig: 0  # Force score below minimum (risk=0)
            sig = {
                "symbol": "BTC/USDT",
                "chain": "intraday",
                "direction": "LONG",
                "entry_price": 80000.0,
                "sl_price": 79500.0,
                "tp_price": 81000.0,
                "regime": "bull",
                "signal_key": "test_sig_key_1",
            }
            res = ct.open_trade(state, sig)
            self.assertIsNone(res)
            # The signal must NOT be recorded as visited when open_trade returns None
            self.assertNotIn("test_sig_key_1", state["visited_signals"])
        finally:
            ct.score_setup = orig_score


if __name__ == "__main__":
    unittest.main()
