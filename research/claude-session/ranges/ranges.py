"""4H range marker, from the user's rules (30 Nov 2026):
- Swing = 3-candle fractal (high above both neighbours / low below both).
- Break = candle CLOSES beyond a range edge. Wick beyond + close back inside = SFP, range holds.
- On a break up: other edge (low) = latest swing low at or before the break candle (where the move started);
  the high = new extreme, extended by any new high until H-L-H confirms it (a swing low, then a swing high
  that does not exceed it). Mirror for a break down (L-H-L).
- Before confirmation, closes beyond the extreme only extend it; closes beyond the origin edge break the range.
Everything except the origin swing (which needs the next candle to be a fractal) is known at candle close."""
import json, pandas as pd, numpy as np

def load(path="btc4h.json"):
    d = json.load(open(path))
    df = pd.DataFrame([r[:5] for r in d], columns=["t", "open", "high", "low", "close"]).astype(float)
    df["t"] = pd.to_datetime(df.t, unit="ms", utc=True)
    return df.set_index("t")

def mark(df):
    h, l, c = df.high.values, df.low.values, df.close.values
    n = len(df)
    swing_hi = np.zeros(n, bool); swing_lo = np.zeros(n, bool)
    swing_hi[1:-1] = (h[1:-1] > h[:-2]) & (h[1:-1] > h[2:])
    swing_lo[1:-1] = (l[1:-1] < l[:-2]) & (l[1:-1] < l[2:])
    ranges, events = [], []
    # start: first swing high and swing low
    i0 = max(np.argmax(swing_hi), np.argmax(swing_lo)) + 1
    cur = dict(hi=h[np.argmax(swing_hi)], lo=l[np.argmax(swing_lo)], hi_i=int(np.argmax(swing_hi)), lo_i=int(np.argmax(swing_lo)),
               side=None, confirmed=True, start=i0, why="start")
    stage = 0  # confirmation progress for the extreme: 0 = need opposite swing, 1 = need same-side swing
    for i in range(i0, n):
        j = i - 1                                       # swing at j is confirmed at close of i
        if not cur["confirmed"]:
            if cur["side"] == "up":
                if h[i] > cur["hi"]: cur["hi"], cur["hi_i"], stage = h[i], i, 0
                elif stage == 0 and swing_lo[j] and j > cur["hi_i"]: stage = 1
                elif stage == 1 and swing_hi[j] and j > cur["hi_i"] and h[j] <= cur["hi"]:
                    cur["confirmed"] = True; events.append((i, "confirmed", cur["hi"]))
            else:
                if l[i] < cur["lo"]: cur["lo"], cur["lo_i"], stage = l[i], i, 0
                elif stage == 0 and swing_hi[j] and j > cur["lo_i"]: stage = 1
                elif stage == 1 and swing_lo[j] and j > cur["lo_i"] and l[j] >= cur["lo"]:
                    cur["confirmed"] = True; events.append((i, "confirmed", cur["lo"]))
        up_edge_firm = cur["confirmed"] or cur["side"] == "down"
        dn_edge_firm = cur["confirmed"] or cur["side"] == "up"
        new = None
        if up_edge_firm and c[i] > cur["hi"]:
            k = max([k for k in range(0, i + 1) if k + 1 < n and swing_lo[k]], default=cur["lo_i"])
            new = dict(hi=h[i], lo=l[k], hi_i=i, lo_i=k, side="up", confirmed=False, start=i + 1, why="broke high")
        elif dn_edge_firm and c[i] < cur["lo"]:
            k = max([k for k in range(0, i + 1) if k + 1 < n and swing_hi[k]], default=cur["hi_i"])
            new = dict(hi=h[k], lo=l[i], hi_i=k, lo_i=i, side="down", confirmed=False, start=i + 1, why="broke low")
        elif up_edge_firm and h[i] > cur["hi"]:
            events.append((i, "SFP of high", cur["hi"]))
        elif dn_edge_firm and l[i] < cur["lo"]:
            events.append((i, "SFP of low", cur["lo"]))
        if new:
            cur["end"] = i; ranges.append(cur); cur = new; stage = 0
            events.append((i, cur["why"], c[i]))
    cur["end"] = n - 1; ranges.append(cur)
    return ranges, events

if __name__ == "__main__":
    df = load(); rs, ev = mark(df)
    t = df.index
    print("ranges since 15 Nov:")
    for r in rs:
        if t[r["end"]] >= pd.Timestamp("2026-11-15", tz="UTC"):
            print(f"  {r['why']:10s} high {r['hi']:9.1f} ({t[r['hi_i']]:%d %b %H:%M})  low {r['lo']:9.1f} ({t[r['lo_i']]:%d %b %H:%M})"
                  f"  active {t[min(r['start'], len(t)-1)]:%d %b %H:%M} -> {t[r['end']]:%d %b %H:%M}  extreme confirmed: {r['confirmed']}")
    print("events since 19 Nov:")
    for i, e, p in ev:
        if t[i] >= pd.Timestamp("2026-11-19", tz="UTC"): print(f"  {t[i]:%d %b %H:%M} {e} {p:.1f}")
    print("total ranges:", len(rs))
