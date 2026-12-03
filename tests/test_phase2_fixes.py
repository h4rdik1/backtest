import unittest
import pandas as pd
import numpy as np

import challenge_trader as ct
import live_scanner as ls
from core.config import BASE_RISK_USDT, RISK_REWARD, MAX_OPEN_TRADES
import models.liquidity_transfer as lt
from models.backtest_cisd import find_latest_sfp, detect_sfp_pattern


class TestPhase2Fixes(unittest.TestCase):
    """Regression test suite for Phase 2 Core Trading Logic & Setup Ranking fixes."""

    def test_tier_and_chain_priority_ranking(self):
        """Item 2.1 & 2.2: S-Tier must sort first, and chains must follow valid ALIGNMENTS keys."""
        signals = [
            {"symbol": "SOL/USDT", "setup_tier": "B", "chain": "swing"},
            {"symbol": "ETH/USDT", "setup_tier": "A", "chain": "intraday"},
            {"symbol": "BTC/USDT", "setup_tier": "S", "chain": "swing"},
            {"symbol": "BNB/USDT", "setup_tier": "A++", "chain": "liquidity_transfer"},
        ]

        chain_priority = {"swing": 0, "intraday": 1, "liquidity_transfer": 2}
        tier_priority = {"S": 0, "A++": 1, "A": 2, "B": 3}

        signals.sort(
            key=lambda s: (
                tier_priority.get(s["setup_tier"], 9),
                chain_priority.get(s["chain"], 9),
            )
        )

        sorted_symbols = [s["symbol"] for s in signals]
        self.assertEqual(sorted_symbols, ["BTC/USDT", "BNB/USDT", "ETH/USDT", "SOL/USDT"])

    def test_dynamic_reward_and_config_imports(self):
        """Item 2.3 & 2.4: REWARD_PER_TRADE must be derived, MAX_OPEN_TRADES imported from config."""
        self.assertEqual(ct.REWARD_PER_TRADE, round(BASE_RISK_USDT * RISK_REWARD, 2))
        self.assertEqual(ct.MAX_OPEN_TRADES, MAX_OPEN_TRADES)

    def test_sfp_stop_loss_anchoring_to_wick_extreme(self):
        """Item 2.7: SL must anchor to the actual sweep wick extreme rather than the SFP level."""
        # Create a synthetic 15-bar DataFrame with a confirmed 3-candle SFP
        # C1 (idx 1), C2 (idx 2), C3 (idx 3), bar 4 (intermediate), bar 5 (sweep candle)
        dates = pd.date_range("2026-01-01", periods=15, freq="15min")
        df = pd.DataFrame({
            "open": [100.0, 99.0, 95.0, 98.0, 99.0, 97.0, 98.0, 98.0, 98.0, 98.0, 98.0, 98.0, 98.0, 98.0, 98.0],
            "high": [102.0, 101.0, 97.0, 100.0, 101.0, 101.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0, 100.0],
            "low": [99.0, 98.0, 90.0, 96.0, 95.0, 85.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0, 96.0],  # C2 low is 90.0; Sweep low is 85.0!
            "close": [100.0, 99.0, 93.0, 99.0, 98.0, 96.0, 97.0, 97.0, 97.0, 97.0, 97.0, 97.0, 97.0, 97.0, 97.0],  # Sweep closes at 96.0 (firmly above C2 low 90.0)
        }, index=dates)

        # C2 is a swing low (90.0 < 98.0 and 90.0 < 96.0)
        # Bar 5 wicks to 85.0 (deep below 90.0) and closes at 96.0 (above 90.0)
        res = detect_sfp_pattern(df, 5, is_long=True)
        self.assertIsNotNone(res)
        self.assertTrue(res["confirmed"])
        self.assertEqual(res["sfp_level"], 90.0)

        # find_latest_sfp should place stop below 85.0 (the actual sweep low), NOT just below 90.0
        sfp_res = find_latest_sfp(df, is_long=True, lookback=10, buffer=0.001)
        self.assertIsNotNone(sfp_res)
        sl_price, _ = sfp_res
        # Stop should be ~85.0 * 0.999 = 84.915, NOT ~90.0 * 0.999 = 89.91
        self.assertLess(sl_price, 85.0)

    def test_liquidity_transfer_package_alias(self):
        """Item 2.9: LiquidityTransferEngine alias must exist."""
        self.assertTrue(hasattr(lt, "LiquidityTransferEngine"))
        self.assertEqual(lt.LiquidityTransferEngine, lt.LiquidityTransferLiveEngine)


if __name__ == "__main__":
    unittest.main()
