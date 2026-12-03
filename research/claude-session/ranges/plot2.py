import sys, pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ranges import load
from ranges2 import mark2
def draw(df, rs, ev, a, b, title, out):
    t = df.index; d = df[(t >= pd.Timestamp(a, tz="UTC")) & (t < pd.Timestamp(b, tz="UTC"))]; pos = {ts: i for i, ts in enumerate(d.index)}
    fig, ax = plt.subplots(figsize=(16, 7)); x = np.arange(len(d)); up = d.close >= d.open
    ax.vlines(x, d.low, d.high, color=np.where(up, "#26a69a", "#ef5350"), lw=0.8)
    ax.bar(x, (d.close - d.open).abs().clip(lower=d.close * 1e-4), bottom=np.minimum(d.open, d.close), color=np.where(up, "#26a69a", "#ef5350"), width=0.7)
    cols = ["#000000", "#c62828", "#2e7d32", "#f9a825", "#1565c0", "#6a1b9a", "#00838f", "#ef6c00"]
    for r in rs:
        s_t, e_t = t[min(r["start"], len(t) - 1)], t[r["end"]]
        if e_t < d.index[0] or s_t > d.index[-1]: continue
        col = cols[(r["num"] - 1) % len(cols)]
        xs = pos.get(max(s_t, d.index[0]), 0); xe = pos.get(min(e_t, d.index[-1]), len(d) - 1)
        xf = pos.get(t[r["formed"]], xs) if r.get("formed") is not None and t[r["formed"]] in pos else xs
        if r["lo"] is not None: ax.hlines(r["lo"], xs if r["lo_i"] is not None and r["side"] != "down" else max(xs, xf), xe, color=col, lw=2.2)
        if r["hi"] is not None: ax.hlines(r["hi"], xs if r["side"] != "up" else max(xs, xf), xe, color=col, lw=2.2)
        ytxt = r["hi"] if r["hi"] is not None else r["lo"]
        ax.text(xs, ytxt, f" #{r['num']}", color=col, fontsize=10, fontweight="bold", va="bottom")
        for i, edge in ((r["hi_i"], r["hi"]), (r["lo_i"], r["lo"])):
            if i is not None and t[i] in pos: ax.plot(pos[t[i]], edge, "o", color=col, ms=5)
    for i, e, p in ev:
        if t[i] in pos and e.startswith("SFP"): ax.plot(pos[t[i]], p, "x", color="black", ms=7, mew=1.5)
    ticks = list(range(0, len(d), 6)); ax.set_xticks(ticks); ax.set_xticklabels([f"{d.index[i]:%d %b %H}h" for i in ticks], fontsize=7)
    ax.set_title(title, fontsize=10); ax.grid(alpha=0.2); fig.tight_layout(); fig.savefig(out, dpi=100); plt.close(fig)
if __name__ == "__main__":
    df = load()
    rs, ev = mark2(df, seed=("2026-08-02 04:00", "2026-08-01 16:00", "2026-08-02 08:00"))
    draw(df, rs, ev, "2026-08-01", "2026-08-13", "BTC 4H 1-13 Aug, new rule, starting from your black range. Each colour = one range; dots = the swing candles; x = SFP of an edge", "aug1_new_rule.png")
    rs0, ev0 = mark2(df)
    draw(df, rs0, ev0, "2026-07-25", "2026-08-13", "BTC 4H, same rule run from March with no seed: the range that is active in early August", "aug1_unseeded.png")
