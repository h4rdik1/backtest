"""
Lookahead guard: cutting off the future must not change any earlier trade.

Runs the CISD backtest on history up to several cutoffs and compares the entries
with those from a longer run. Needs cached candles in data/ohlcv/ (skips if absent).
"""
import contextlib
import io
import os
import sys
import unittest

import pandas as pd

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)

import models.backtest_cisd as cisd

DATA = os.path.join(ROOT, "data", "ohlcv", "BTC_USDT")
FIELDS = ("Entry Time", "direction", "Entry $", "Stop $", "Target $", "setup_tier", "regime", "reason")


def load(tf):
    df = pd.read_csv(os.path.join(DATA, f"{tf}.csv"))
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)
    return df.set_index("timestamp").sort_index()


@unittest.skipUnless(os.path.isdir(DATA), "no cached candle data")
class TestNoLookahead(unittest.TestCase):
    def entries(self, frames, cutoff):
        # keep only candles that had CLOSED by the cutoff
        ltf, bias, daily = (df[df.index + cisd.candle_duration(df) <= cutoff] for df in frames)
        with contextlib.redirect_stdout(io.StringIO()):
            trades = cisd.simulate_trades(ltf, bias, daily, symbol="BTC/USDT", use_pd_array=True,
                                          use_ltf_msb=True, df_daily=daily)["trades"]
        return [tuple(t[f] for f in FIELDS) for t in trades]

    def test_future_data_does_not_change_past_trades(self):
        frames = [load(tf) for tf in ("5m", "1h", "1d")]
        start = frames[0].index[0]
        full = self.entries(frames, start + pd.Timedelta(days=150))
        self.assertGreater(len(full), 5, "too few trades for a meaningful check")
        # cutoffs fall mid-hour and mid-day, where unfinished candles would leak
        for days in (45.31, 73.57, 101.77, 128.43):
            cutoff = start + pd.Timedelta(days=days)
            short = self.entries(frames, cutoff)
            self.assertEqual(short, full[:len(short)], f"past trades changed at cutoff {cutoff}")
            # nothing may be missing either (a trade still open at the cutoff is not reported)
            closed_by_cutoff = [e for e in full if pd.Timestamp(e[0], tz="UTC") < cutoff - pd.Timedelta(days=3)]
            self.assertGreaterEqual(len(short), len(closed_by_cutoff))


if __name__ == "__main__":
    unittest.main()
