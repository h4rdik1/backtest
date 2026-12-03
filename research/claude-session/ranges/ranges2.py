"""4H range marker v2, from the user's corrected August drawing (2 Dec 2026).
Swing = 3-candle fractal, known one candle after it forms.
A candle CLOSING beyond an edge breaks the range; a wick beyond that closes back inside = SFP, range holds.
Break UP at candle b:  new low = latest swing low confirmed before b (the pullback the break came from),
                       new high = FIRST swing high at or after b (until it forms the range is 'forming').
Break DOWN is the mirror: new high = latest swing high before b, new low = first swing low at or after b."""
import numpy as np, pandas as pd
from ranges import load

def mark2(df, seed=None, buf=0.0005):
    h, l, c = df.high.values, df.low.values, df.close.values
    n = len(df)
    sh = np.zeros(n, bool); sl = np.zeros(n, bool)
    sh[1:-1] = (h[1:-1] > h[:-2]) & (h[1:-1] > h[2:]); sl[1:-1] = (l[1:-1] < l[:-2]) & (l[1:-1] < l[2:])
    last_sh = last_sl = None
    rs, ev, cur = [], [], None
    ix = {t: k for k, t in enumerate(df.index)}
    if seed:                       # (high candle, low candle, first candle the range is active)
        hi_i, lo_i, i0 = [ix[pd.Timestamp(x, tz="UTC")] for x in seed]
        cur = dict(hi=h[hi_i], lo=l[lo_i], hi_i=hi_i, lo_i=lo_i, start=i0, formed=i0, side=None, why="seed")
    for i in range(1, n):
        if seed and i < i0: continue
        j = i - 1
        if sh[j]: last_sh = j
        if sl[j]: last_sl = j
        if cur is None:
            if last_sh is not None and last_sl is not None:
                cur = dict(hi=h[last_sh], lo=l[last_sl], hi_i=last_sh, lo_i=last_sl, start=i, formed=i, side=None, why="start")
            continue
        new = None
        if cur["hi"] is None and sh[j] and j >= cur["b"]:                 # first swing high after an up-break
            cur["hi"], cur["hi_i"], cur["formed"] = h[j], j, i; ev.append((i, "high formed", h[j]))
        if cur["lo"] is None and sl[j] and j >= cur["b"]:                 # first swing low after a down-break
            cur["lo"], cur["lo_i"], cur["formed"] = l[j], j, i; ev.append((i, "low formed", l[j]))
        if cur["hi"] is not None and c[i] > cur["hi"] * (1 + buf):
            new = dict(hi=None, lo=l[last_sl], hi_i=None, lo_i=last_sl, side="up", why="broke high")
        elif cur["lo"] is not None and c[i] < cur["lo"] * (1 - buf):
            new = dict(hi=h[last_sh], lo=None, hi_i=last_sh, lo_i=None, side="down", why="broke low")
        elif cur["hi"] is not None and h[i] > cur["hi"]: ev.append((i, "SFP of high", cur["hi"]))
        elif cur["lo"] is not None and l[i] < cur["lo"]: ev.append((i, "SFP of low", cur["lo"]))
        elif cur["lo"] is not None and cur["side"] == "up" and c[i] < cur["lo"]: pass
        if new:
            cur["end"] = i; rs.append(cur)
            cur = dict(new, b=i, start=i + 1, formed=None); ev.append((i, new["why"], c[i]))
    cur["end"] = n - 1; rs.append(cur)
    for k, r in enumerate(rs, 1): r["num"] = k
    return rs, ev

if __name__ == "__main__":
    df = load(); rs, ev = mark2(df); t = df.index
    f = lambda i: "-" if i is None else f"{t[i]:%d %b %H:%M}"
    print("total ranges", len(rs))
    for r in rs:
        if pd.Timestamp("2026-07-30", tz="UTC") <= t[r["end"]] and t[r["start"] if r["start"] < len(t) else -1] < pd.Timestamp("2026-08-14", tz="UTC"):
            print(f"#{r['num']:2d} {r['why']:10s} high {r['hi'] if r['hi'] is None else round(r['hi'])} ({f(r['hi_i'])})  low {r['lo'] if r['lo'] is None else round(r['lo'])} ({f(r['lo_i'])})  active {f(r['start'])} -> {f(r['end'])}")
    print("--- Nov")
    for r in rs:
        if t[r["end"]] >= pd.Timestamp("2026-11-18", tz="UTC"):
            print(f"#{r['num']:2d} {r['why']:10s} high {r['hi'] if r['hi'] is None else round(r['hi'])} ({f(r['hi_i'])})  low {r['lo'] if r['lo'] is None else round(r['lo'])} ({f(r['lo_i'])})  active {f(r['start'])} -> {f(r['end'])}")
