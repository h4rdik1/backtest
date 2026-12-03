import pandas as pd, matplotlib
matplotlib.use("Agg")
from plot import panel          # re-uses the same drawing code
import matplotlib.pyplot as plt
from plot import rs
wins = [("2026-08-01","2026-08-13"),("2026-08-13","2026-08-25"),("2026-08-25","2026-09-06"),("2026-09-06","2026-09-18"),
        ("2026-09-18","2026-09-30"),("2026-09-30","2026-10-12"),("2026-10-12","2026-10-24"),("2026-10-24","2026-11-05")]
for k,(a,b) in enumerate(wins,1):
    fig, ax = plt.subplots(figsize=(16,7))
    panel(ax, pd.Timestamp(a,tz="UTC"), pd.Timestamp(b,tz="UTC"), f"BTC 4H {a} to {b}  (part {k} of {len(wins)})")
    fig.tight_layout(); fig.savefig(f"part_{k:02d}_{a}_to_{b}.png", dpi=100); plt.close(fig)
print("done")
