"""CISD trades once (no costs), then: spot vs futures costs, and a pre-set volatility filter.
Volatility rule fixed in advance (not tuned on these trades): skip a trade when the average daily range of the
5 days before the entry day is below its own median over the previous 180 days."""
import sys, io, os, contextlib, pickle, pandas as pd, numpy as np
sys.path.insert(0, "E:/backtest"); os.chdir("E:/backtest")
import models.backtest_cisd as m
from core.config import FIXED_SL_USDT, PARTIAL_EXIT_PCT

def record(trade, account, exit_price, market_exit):              # replaces apply_costs: keep gross, note the exit
    trade["gross_pnl"], trade["exit_px"], trade["mkt"] = trade["pnl"], exit_price, market_exit
    trade["account"] = account
    return account
m.apply_costs = record

daily = pickle.load(open("D:/claude-work/bias/bars.pkl", "rb"))
rows = []
for s in sys.argv[1:]:
    with contextlib.redirect_stdout(io.StringIO()):
        b, l, d = (m.fetch_ohlcv_full(s, tf, 365) for tf in ("1h", "5m", "1d"))
        t = m.simulate_trades(l, b, d, symbol=s, use_pd_array=True, use_ltf_msb=True, df_daily=d)["trades"]
    dd = daily[s.split("/")[0]]["daily"]
    rng = (dd.high - dd.low) / dd.open
    vol5 = rng.shift(1).rolling(5).mean()                          # known at each day's open
    ref = vol5.shift(1).rolling(180).median()
    for x in t:
        day = pd.Timestamp(x["Entry Time"], tz="UTC").floor("1D")
        rows.append(dict(sym=s, time=x["Entry Time"], gross=x["gross_pnl"], E=x["Entry $"], risk=x["risk_price"],
                         partial=x["partial_exit_done"], pt=x["partial_trigger"], X=x["exit_px"], mkt=x["mkt"],
                         vol_ratio=vol5.get(day, np.nan) / ref.get(day, np.nan)))
    print(s, len(t), "trades,", l.index[0].date(), "to", l.index[-1].date(), flush=True)
pd.DataFrame(rows).to_csv("D:/claude-work/cisd/trades_" + "_".join(a.split("/")[0] for a in sys.argv[1:]) + ".csv", index=False)
