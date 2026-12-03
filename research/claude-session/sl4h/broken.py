import glob, pandas as pd, numpy as np
tot = {}
for f in sorted(glob.glob("D:/claude-work/sl4h/trades_*.csv")):
    t = pd.read_csv(f); t = t[t.case != "old stop"]; c = t.sym.iloc[0].replace("/", "_")
    def load(tf):
        x = pd.read_csv(f"E:/backtest/data/ohlcv/{c}/{tf}.csv"); x["timestamp"] = pd.to_datetime(x.timestamp, utc=True); return x.set_index("timestamp").sort_index()
    h, l = load("4h"), load("5m")
    for r in t.itertuples():
        et = pd.Timestamp(r.time, tz="UTC"); stop = r.E - r.dir * r.risk
        past = h[h.index + pd.Timedelta(hours=4) <= et + pd.Timedelta(minutes=5)].tail(100)
        m = past[np.isclose(past.low * 0.999 if r.dir == 1 else past.high * 1.001, stop, rtol=2e-6, atol=0)]
        if not len(m): continue
        after = l.loc[m.index[-1] + pd.Timedelta(hours=4): et]
        broke = (after.low.min() <= stop) if r.dir == 1 else (after.high.max() >= stop)
        tot.setdefault(r.case, []).append((bool(broke), r.gross / 50))
for k, v in tot.items():
    a = np.array([g for b, g in v if b]); b_ = np.array([g for b, g in v if not b])
    print(f"{k}: {len(a)}/{len(v)} used an SFP price had already broken | gross R broken {a.mean():+.2f}, intact {b_.mean():+.2f}")
