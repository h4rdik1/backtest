"""Independent check against the saved 4h.csv: each stop must sit 0.1% beyond a 4H wick closed before entry."""
import glob, pandas as pd, numpy as np
for f in sorted(glob.glob("D:/claude-work/sl4h/trades_*.csv")):
    t = pd.read_csv(f); t = t[t.case != "old stop"]
    c = t.sym.iloc[0].replace("/", "_")
    h = pd.read_csv(f"E:/backtest/data/ohlcv/{c}/4h.csv", parse_dates=["timestamp"])
    h["timestamp"] = pd.to_datetime(h.timestamp, utc=True)
    ok = floor = bad = 0; age = []; examples = []
    for r in t.itertuples():
        decided = pd.Timestamp(r.time, tz="UTC") + pd.Timedelta(minutes=5)
        past = h[h.timestamp + pd.Timedelta(hours=4) <= decided].tail(100)
        stop = r.E - r.dir * r.risk
        level = past.low * 0.999 if r.dir == 1 else past.high * 1.001
        m = past[np.isclose(level, stop, rtol=2e-6, atol=0)]
        floor_pct = 0.003 if c.startswith("BTC") else 0.005
        if len(m):
            ok += 1; a = (decided - (m.timestamp.iloc[-1] + pd.Timedelta(hours=4))).total_seconds() / 3600; age.append(a)
            if len(examples) < 2 and r.case == "4H SFP": examples.append((r.time, "LONG" if r.dir == 1 else "SHORT", r.E, round(stop, 4), str(m.timestamp.iloc[-1])))
        elif np.isclose(r.risk / r.E, floor_pct, rtol=1e-3): floor += 1
        else: bad += 1
    print(c, "matched 4H wick:", ok, "| minimum-width floor:", floor, "| unexplained:", bad, "| median hours since that candle closed:", round(np.median(age), 1))
    for e in examples: print("   ", e)
