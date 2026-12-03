import glob, pandas as pd, numpy as np
R = 50.0
t = pd.concat(pd.read_csv(f) for f in glob.glob("D:/claude-work/cisd/trades_*.csv")).reset_index(drop=True)
q = R / t.risk
def costs(fee_mkt, slip, fee_lim):
    entry = q * t.E * (fee_mkt + slip)
    part = np.where(t.partial, q * 0.5 * t.pt * fee_lim, 0)
    rem = np.where(t.partial, 0.5, 1.0)
    ex = q * rem * t.X * np.where(t.mkt, fee_mkt + slip, fee_lim)
    return entry + part + ex
t["spot"] = t.gross - costs(0.001, 0.0003, 0.001)                 # what the backtest uses now
t["fut"] = t.gross - costs(0.0005, 0.0002, 0.0002)                # Binance futures: taker 0.05%, maker 0.02%, 2 bps slippage
t["stop_pct"] = 100 * t.risk / t.E
def row(name, x):
    out = {"case": name, "trades": len(x)}
    for k in ("gross", "spot", "fut"):
        w, l = x[k][x[k] > 0].sum(), -x[k][x[k] < 0].sum()
        out[k + " $"] = round(x[k].sum()); out[k + " PF"] = round(w / l, 2) if l else np.nan
    out["fut cost R/trade"] = round(((x.gross - x.fut) / R).mean(), 2)
    return out
calm = t.vol_ratio < 1
print("rows missing vol data:", t.vol_ratio.isna().sum())
tab = [row("all trades", t), row("skip calm days (rule)", t[~calm]), row("only calm days", t[calm])]
for s, g in t.groupby("sym"): tab.append(row(f"  {s} all", g)); tab.append(row(f"  {s} skip calm", g[g.vol_ratio >= 1]))
pd.set_option("display.width", 220); print(pd.DataFrame(tab).to_string(index=False))
print("\nmedian stop size %:", round(t.stop_pct.median(), 3), "| by stop-size quintile (futures):")
t["stop_q"] = pd.qcut(t.stop_pct, 5)
print(t.groupby("stop_q", observed=True).agg(trades=("fut", "size"), gross_R=("gross", lambda v: round(v.mean() / R, 2)),
      fut_cost_R=("fut", lambda v: round(((t.loc[v.index, "gross"] - v) / R).mean(), 2)), fut_R=("fut", lambda v: round(v.mean() / R, 2))).to_string())
print("\ncalm vs not, by stop size median %:", t.groupby(calm).stop_pct.median().round(3).to_dict())
