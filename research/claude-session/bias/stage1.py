"""Stage 1 (friend's repo): daily/1h/4h bars and breakout signals per coin, saved to a pickle."""
import sys, time, pickle, numpy as np, pandas as pd
from models.ggshot_v2 import data
from models.ggshot_v2.detector import scan, apply_params, DetectorParams
from models.ggshot_v2 import indicators as ind
COINS = "BTC ETH SOL BNB XRP DOGE ADA AVAX LINK DOT LTC NEAR UNI AAVE FIL".split()
out = {}
t0 = time.time()
for c in COINS:
    sym = c + "USDT"
    m1 = data.load_1m(sym)
    b1h, b30, b4h = data.resample(m1, "1h"), data.resample(m1, "30m"), data.resample(m1, "4h")
    del m1
    g = b1h.groupby(b1h.index.floor("1D"))
    d = g.agg(open=("open", "first"), high=("high", "max"), low=("low", "min"), close=("close", "last"), volume=("volume", "sum"))
    d = d[g.size() == 24]
    sigs = []
    for tf, b in (("1h", b1h), ("30m", b30)):
        s = apply_params(scan(b, b4h), DetectorParams())          # friend's default settings, not tuned on 2025+
        sigs.append(pd.DataFrame({"decision_time": s.decision_time.values, "side": s.side.values.astype(int), "tf": tf}))
    sigs = pd.concat(sigs).sort_values("decision_time").reset_index(drop=True)
    tr4 = pd.Series(np.sign((ind.ema(b4h.close, 20) - ind.ema(b4h.close, 50)).values), index=b4h.index + pd.Timedelta(hours=4))
    out[c] = dict(daily=d, h1=b1h, sigs=sigs, trend4h_known_at=tr4)
    print(f"{c}: {len(d)} days, {len(sigs)} signals, {time.time()-t0:.0f}s", flush=True)
pickle.dump(out, open(sys.argv[1], "wb"))
