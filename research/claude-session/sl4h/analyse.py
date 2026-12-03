import glob, pandas as pd, numpy as np
R = 50.0
t = pd.concat([pd.read_csv(f) for f in glob.glob("D:/claude-work/sl4h/trades_*.csv")], ignore_index=True)
q = R / t.risk
def net(taker, slip, maker):
    c = q*t.E*(taker+slip) + np.where(t.partial, q*0.5*t.pt*maker, 0) + q*np.where(t.partial, 0.5, 1.0)*t.X*np.where(t.mkt, taker+slip, maker)
    return t.gross - c
t["spot"], t["fut"] = net(0.001, 0.0003, 0.001), net(0.0005, 0.0002, 0.0002)
t["stop_pct"] = 100*t.risk/t.E
pf = lambda v: round(v[v > 0].sum() / -v[v < 0].sum(), 2)
order = ["old stop", "4H SFP", "4H SFP, no width cap", "4H SFP, no cap, no 8h limit"]
rows = []
for c in order:
    x = t[t.case == c]
    rows.append(dict(case=c, n=len(x), win=f"{(x.result=='WIN').mean():.0%}", loss=int((x.result=='LOSS').sum()), be=int((x.result=='BE').sum()),
        timed=int((x.result=='TIME_INVALID').sum()), stop_med=round(x.stop_pct.median(), 2), gross=round(x.gross.sum()), grossPF=pf(x.gross),
        fut=round(x.fut.sum()), futPF=pf(x.fut), spot=round(x.spot.sum()), cost_R=round(((x.gross-x.fut)/R).mean(), 2),
        avg_R=round(x.fut.mean()/R, 2), se=round(x.fut.std()/R/np.sqrt(len(x)), 2), hold_h=round(x.bars.median()*5/60, 1)))
pd.set_option("display.width", 250); print(pd.DataFrame(rows).to_string(index=False))
print((t.groupby(["case", "sym"]).agg(n=("fut", "size"), gross=("gross", "sum"), fut=("fut", "sum")).round()).to_string())
