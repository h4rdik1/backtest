"""Hand-checked fee and slippage arithmetic for the CISD backtest."""
import os
import sys
import unittest
from unittest import mock

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import models.backtest_cisd as cisd


# $50 risk with a $1 stop distance at $100 = 50 units
@mock.patch.multiple(cisd, FIXED_SL_USDT=50.0, FEE_RATE=0.001, SLIPPAGE_RATE=0.0003, PARTIAL_EXIT_PCT=0.5)
class TestCosts(unittest.TestCase):
    def close(self, gross, exit_price, market, **extra):
        trade = {"Entry $": 100.0, "risk_price": 1.0, "pnl": gross, **extra}
        # the simulator has already added the gross P&L to the account
        account = cisd.apply_costs(trade, 5000.0 + gross, exit_price, market)
        self.assertAlmostEqual(account, 5000.0 + trade["pnl"])
        self.assertAlmostEqual(trade["account"], account)
        self.assertAlmostEqual(trade["pnl"], trade["gross_pnl"] - trade["costs"])
        return trade

    def test_stop_loss_pays_fee_and_slippage_both_ways(self):
        t = self.close(-50.0, 99.0, True)
        self.assertAlmostEqual(t["costs"], 6.5 + 6.435)
        self.assertAlmostEqual(t["r_multiple"], -62.935 / 50)

    def test_target_limit_exit_has_no_slippage(self):
        t = self.close(100.0, 102.0, False)
        self.assertAlmostEqual(t["costs"], 6.5 + 5.1)

    def test_partial_then_breakeven(self):
        t = self.close(50.0, 100.0, True, partial_exit_done=True, partial_trigger=102.0)
        self.assertAlmostEqual(t["costs"], 6.5 + 2.55 + 3.25)

    def test_breakeven_is_a_small_loss(self):
        self.assertLess(self.close(0.0, 100.0, True)["pnl"], 0)


if __name__ == "__main__":
    unittest.main()
