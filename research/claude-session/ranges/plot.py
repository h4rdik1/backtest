import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg"); import matplotlib.pyplot as plt
from ranges import load, mark
df = load(); rs, ev = mark(df); t = df.index
for k, r in enumerate(rs, 1): r["num"] = k
def panel(ax, a, b, title):
    d = df[(t >= a) & (t < b)]; x = np.arange(len(d)); pos = {ts: i for i, ts in enumerate(d.index)}
    up = d.close >= d.open
    ax.vlines(x, d.low, d.high, color=np.where(up, "#26a69a", "#ef5350"), lw=0.8)
    ax.bar(x, (d.close - d.open).abs().clip(lower=d.close * 1e-4), bottom=np.minimum(d.open, d.close), color=np.where(up, "#26a69a", "#ef5350"), width=0.7)
    for r in rs:
        s, e = t[min(r["start"], len(t) - 1)], t[r["end"]]
        if e < d.index[0] or s > d.index[-1]: continue
        xs = pos.get(max(s, d.index[0]), 0); xe = pos.get(min(e, d.index[-1]), len(d) - 1)
        col = "#1e88e5" if r["side"] == "up" else "#8e24aa"
        ax.hlines([r["hi"], r["lo"]], xs, xe, color=col, lw=1.6, ls="-" if r["confirmed"] else "--")
        ax.hlines((r["hi"] + r["lo"]) / 2, xs, xe, color=col, lw=0.6, ls=":")
        ax.text(xs, r["hi"], f" #{r['num']} {r['why']}", color=col, fontsize=7, va="bottom")
        for i, nm in ((r["hi_i"], "H"), (r["lo_i"], "L")):
            if t[i] in pos: ax.plot(pos[t[i]], r["hi"] if nm == "H" else r["lo"], "o", color=col, ms=4)
    for i, e, p in ev:
        if t[i] in pos and e.startswith("SFP"): ax.plot(pos[t[i]], p, "x", color="black", ms=6)
    ticks = list(range(0, len(d), 12)); ax.set_xticks(ticks); ax.set_xticklabels([f"{d.index[i]:%d %b}" for i in ticks], fontsize=7)
    ax.set_title(title, fontsize=9); ax.grid(alpha=0.2)
fig, ax = plt.subplots(figsize=(16, 7))
panel(ax, pd.Timestamp("2026-11-10", tz="UTC"), pd.Timestamp("2026-12-01", tz="UTC"),
      "BTC 4H, 10-30 Nov: ranges the code drew (solid = extreme confirmed, dashed = still forming, dotted = 50%, x = SFP of an edge)")
fig.tight_layout(); fig.savefig("nov_compare.png", dpi=110)
fig, axes = plt.subplots(4, 1, figsize=(16, 20))
for ax, (a, b) in zip(axes, [("2026-08-01", "2026-08-25"), ("2026-08-25", "2026-09-18"), ("2026-09-18", "2026-10-12"), ("2026-10-12", "2026-11-05")]):
    panel(ax, pd.Timestamp(a, tz="UTC"), pd.Timestamp(b, tz="UTC"), f"BTC 4H {a} to {b}")
fig.tight_layout(); fig.savefig("aug_nov_ranges.png", dpi=100)
print("saved")
