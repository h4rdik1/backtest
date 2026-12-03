"""What is predictable at the day open? Direction vs size of move vs trend-day vs range-day."""
import pickle, sys, numpy as np, pandas as pd
bars = pickle.load(open("bars.pkl", "rb"))
rows = []
for c, b in bars.items():
    d = b["daily"].copy()
    d["range"] = (d.high - d.low) / d.open                        # today's full range
    d["ret"] = d.close / d.open - 1
    d["trendiness"] = d.ret.abs() / d["range"]                      # 1 = closed at an extreme (trend day), 0 = closed where it opened
    prev = d.shift(1)                                               # only yesterday and earlier are known at today's open
    d["range_5d_prev"] = d["range"].shift(1).rolling(5).mean()
    d["range_20d_prev"] = d["range"].shift(1).rolling(20).mean()
    d["trend_prev"] = prev.trendiness
    d["ret_prev"] = prev.ret
    d["coin"] = c
    rows.append(d.iloc[30:])
df = pd.concat(rows)
df["period"] = np.where(df.index < pd.Timestamp("2025-01-01", tz="UTC"), "2021-24", "2025+")
def corr(a, b, g): return g[[a, b]].corr(method="spearman").iloc[0, 1]
print("Rank correlation between what is known at the open and what happens that day (0 = useless, 1 = perfect)\n")
for per, g in df.groupby("period"):
    print(per)
    print("  direction: yesterday's return  -> today's return     %+.3f" % corr("ret_prev", "ret", g))
    print("  size:      last 5 days' range  -> today's range      %+.3f" % corr("range_5d_prev", "range", g))
    print("  size:      last 20 days' range -> today's range      %+.3f" % corr("range_20d_prev", "range", g))
    print("  type:      yesterday trend-day -> today trend-day    %+.3f" % corr("trend_prev", "trendiness", g))
    q = pd.qcut(g.range_5d_prev / g.groupby("coin").range_5d_prev.transform("median"), 5, labels=["calmest", "2", "3", "4", "wildest"])
    print("  today's range by last-5-day quintile (%):", (g.groupby(q, observed=True)["range"].mean() * 100).round(1).to_dict())
