"""Stage 2 (user's repo): score each daily-bias rule against that day's move. Everything known at 00:00 UTC."""
import sys, pickle, numpy as np, pandas as pd
from models.backtest_cisd import get_hourly_bias
bars = pickle.load(open(sys.argv[1], "rb"))
D = pd.Timedelta(days=1)
rows = []
for c, b in bars.items():
    d = b["daily"]; t = d.index                                   # t = day open = decision time
    ret = (d.close / d.open - 1).values
    def asof(series, known_at):                                   # last value known at or before each day open
        s = pd.Series(np.asarray(series, float), index=known_at)
        return s.reindex(t, method="ffill").fillna(0).values
    sg = b["sigs"]
    side = sg.side.values
    cs = np.concatenate([[0], np.cumsum(side)])
    tv = t.tz_convert("UTC").tz_localize(None).values.astype("datetime64[ns]")
    tsn = pd.to_datetime(sg.decision_time.values).values.astype("datetime64[ns]")   # stored as naive UTC
    hi = np.searchsorted(tsn, tv, side="right"); lo = np.searchsorted(tsn, tv - np.timedelta64(1, "D"), side="right")
    net24 = cs[hi] - cs[lo]
    last = np.where(hi > 0, side[np.clip(hi - 1, 0, None)], 0)
    ema = lambda x, n: x.ewm(span=n, adjust=False).mean()
    feats = {
        "your bias rule on 1D": asof(get_hourly_bias(d)["bias"], t + D),
        "your bias rule on 1H": asof(get_hourly_bias(b["h1"])["bias"], b["h1"].index + pd.Timedelta(hours=1)),
        "friend: net signals last 24h": np.sign(net24),
        "friend: latest signal": last,
        "friend: 4h trend (EMA20>EMA50)": asof(b["trend4h_known_at"].values, b["trend4h_known_at"].index),
        "daily trend (EMA20>EMA50)": asof(np.sign(ema(d.close, 20) - ema(d.close, 50)), t + D),
        "yesterday's direction": asof(np.sign(d.close - d.open), t + D),
        "always long": np.ones(len(d)),
    }
    f = pd.DataFrame(feats); f["coin"] = c; f["date"] = t; f["ret"] = ret
    rows.append(f.iloc[60:])                                      # skip warm-up
df = pd.concat(rows, ignore_index=True)
df["period"] = np.where(df.date < pd.Timestamp("2025-01-01", tz="UTC"), "2021-24", "2025+")
df["ret_dm"] = df.ret - df.groupby(["coin", "period"]).ret.transform("mean")   # remove the period's drift
out = []
for name in [k for k in df.columns if k not in ("coin", "date", "ret", "period", "ret_dm")]:
    for per, g in df.groupby("period"):
        x = g[g[name] != 0]
        dr = x[name] * x.ret; dx = x[name] * x.ret_dm
        daily = dx.groupby(x.date).mean()                         # one number per day: coins move together
        out.append(dict(rule=name, period=per, used=len(x) / len(g), hit=(dr > 0).mean(),
                        bps=1e4 * dr.mean(), excess_bps=1e4 * daily.mean(),
                        t=daily.mean() / daily.std() * np.sqrt(len(daily)),
                        long_share=(x[name] > 0).mean()))
r = pd.DataFrame(out)
pd.set_option("display.width", 200)
print(r.pivot(index="rule", columns="period", values=["used", "hit", "bps", "excess_bps", "t", "long_share"]).round(3).to_string())
df.to_pickle(sys.argv[2])
