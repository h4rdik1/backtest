import sys, io, os, contextlib, pandas as pd
sys.path.insert(0, "E:/backtest"); os.chdir("E:/backtest")
import models.backtest_cisd as m
def record(t, account, exit_price, market_exit):
    t["gross_pnl"], t["exit_px"], t["mkt"] = t["pnl"], exit_price, market_exit
    t["account"] = account
    return account
m.apply_costs = record
cap, hold = m.MAX_STOP_DISTANCE, dict(m.MAX_TRADE_DURATION)
cases = {"old stop": ("legacy", cap, hold), "4H SFP": ("4h_sfp", cap, hold),
         "4H SFP, no width cap": ("4h_sfp", 1.0, hold),
         "4H SFP, no cap, no 8h limit": ("4h_sfp", 1.0, {"5m": 10**9, "15m": 10**9})}
s = sys.argv[1]
with contextlib.redirect_stdout(io.StringIO()):
    b, l, d = (m.fetch_ohlcv_full(s, tf, 365) for tf in ("1h", "5m", "1d"))
rows = []
for name, (mode, c, h) in cases.items():
    m.SL_MODE, m.MAX_STOP_DISTANCE, m.MAX_TRADE_DURATION = mode, c, h
    with contextlib.redirect_stdout(io.StringIO()):
        t = m.simulate_trades(l, b, d, symbol=s, use_pd_array=True, use_ltf_msb=True, df_daily=d)["trades"]
    for x in t:
        rows.append(dict(case=name, sym=s, time=x["Entry Time"], dir=x["direction"], sl_type=x["sl_type"], result=x["result"],
                         gross=x["gross_pnl"], E=x["Entry $"], risk=x["risk_price"], partial=x["partial_exit_done"],
                         pt=x["partial_trigger"], X=x["exit_px"], mkt=x["mkt"], bars=x["duration_bars"]))
    print(s, name, len(t), flush=True)
pd.DataFrame(rows).to_csv(f"D:/claude-work/sl4h/trades_{s.split('/')[0]}.csv", index=False)
