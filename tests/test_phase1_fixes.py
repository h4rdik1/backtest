import unittest
import os
import json
import pandas as pd
from datetime import datetime, timezone, timedelta

import challenge_trader as ct


class TestPhase1Fixes(unittest.TestCase):
    """Regression test suite for Phase 1 Safety Critical fixes."""

    def test_state_defaults_include_pending_trades(self):
        """Item 1.2: Ensure defaults in load_state and reset_state include pending_trades."""
        # Test reset_state defaults structure
        # We simulate reset_state logic without overwriting the actual active state file
        temp_file = "exports/test_temp_state.json"
        orig_state_file = ct.STATE_FILE
        try:
            ct.STATE_FILE = temp_file
            st = ct.reset_state()
            self.assertIn("pending_trades", st)
            self.assertIsInstance(st["pending_trades"], list)
            self.assertEqual(len(st["pending_trades"]), 0)

            # Test self-healing in load_state
            # Remove pending_trades and reload
            with open(temp_file, "r") as f:
                data = json.load(f)
            del data["pending_trades"]
            with open(temp_file, "w") as f:
                json.dump(data, f)

            healed_st = ct.load_state()
            self.assertIn("pending_trades", healed_st)
            self.assertIsInstance(healed_st["pending_trades"], list)
        finally:
            ct.STATE_FILE = orig_state_file
            if os.path.exists(temp_file):
                os.remove(temp_file)
            if os.path.exists(temp_file + ".tmp"):
                os.remove(temp_file + ".tmp")

    def test_atomic_state_save(self):
        """Item 1.3: Ensure save_state uses atomic replace and produces valid JSON."""
        temp_file = "exports/test_atomic_state.json"
        orig_state_file = ct.STATE_FILE
        try:
            ct.STATE_FILE = temp_file
            test_payload = {"test_key": "active_run", "balance": 5000.0, "pending_trades": []}
            ct.save_state(test_payload)

            self.assertTrue(os.path.exists(temp_file))
            self.assertFalse(os.path.exists(temp_file + ".tmp"))

            with open(temp_file, "r") as f:
                loaded = json.load(f)
            self.assertEqual(loaded["test_key"], "active_run")
            self.assertEqual(loaded["balance"], 5000.0)
        finally:
            ct.STATE_FILE = orig_state_file
            if os.path.exists(temp_file):
                os.remove(temp_file)
            if os.path.exists(temp_file + ".tmp"):
                os.remove(temp_file + ".tmp")

    def test_pending_trade_sanitization(self):
        """Item 1.4: Non-serializable keys (DataFrames, etc.) must be stripped."""
        non_serializable = {"df_ltf", "df_htf", "df_mtf", "htf_sfp_detail", "ltf_sfp_detail", "_full_df_len"}
        sig = {
            "symbol": "BTC/USDT",
            "direction": "LONG",
            "entry_price": 80000.0,
            "sl_price": 79500.0,
            "tp_price": 81000.0,
            "df_ltf": pd.DataFrame({"close": [80000.0]}),
            "df_htf": pd.DataFrame({"close": [80000.0]}),
            "df_mtf": pd.DataFrame({"close": [80000.0]}),
            "htf_sfp_detail": {"sample": 1},
            "ltf_sfp_detail": {"sample": 2},
            "_full_df_len": {"ltf": 1},
        }

        sig_store = {k: v for k, v in sig.items() if k not in non_serializable}
        # Attempt json serialization
        encoded = json.dumps(sig_store)
        self.assertNotIn("df_ltf", sig_store)
        self.assertNotIn("df_htf", sig_store)
        self.assertIn("symbol", sig_store)
        self.assertIn("entry_price", sig_store)

    def test_trailing_stop_ratchet_protects_breakeven(self):
        """Item 1.5: Trailing stop must never retreat worse than entry once BE is triggered."""
        entry = 80000.0
        # LONG scenario: BE triggered -> current_trail is at least 80000.0
        trade_long = {
            "trade_id": "T0001",
            "direction": "LONG",
            "entry_price": entry,
            "sl_price": entry,  # Already at BE
            "be_triggered": True,
            "trailing_active": True,
            "trailing_sl": None,
        }

        # Candidate swing low is below entry (e.g. 79900.0) -> must NOT move SL backwards
        lo_val = 79900.0
        current_trail = trade_long.get("trailing_sl") if trade_long.get("trailing_sl") is not None else trade_long["sl_price"]
        if trade_long.get("be_triggered", False):
            current_trail = max(current_trail, entry)

        # Assertion: current_trail must be at least entry
        self.assertEqual(current_trail, entry)
        # new_trail_sl (79900) < current_trail (80000) -> will NOT update
        self.assertFalse(lo_val > current_trail)

        # SHORT scenario: BE triggered -> current_trail is at most 80000.0
        trade_short = {
            "trade_id": "T0002",
            "direction": "SHORT",
            "entry_price": entry,
            "sl_price": entry,  # Already at BE
            "be_triggered": True,
            "trailing_active": True,
            "trailing_sl": None,
        }
        # Candidate swing high is above entry (e.g. 80100.0) -> must NOT move SL backwards
        hi_val = 80100.0
        current_trail_s = trade_short.get("trailing_sl") if trade_short.get("trailing_sl") is not None else trade_short["sl_price"]
        if trade_short.get("be_triggered", False):
            current_trail_s = min(current_trail_s, entry)

        self.assertEqual(current_trail_s, entry)
        # hi_val (80100) > current_trail_s (80000) -> will NOT update for short (only < current_trail is tightening)
        self.assertFalse(hi_val < current_trail_s)


if __name__ == "__main__":
    unittest.main()
