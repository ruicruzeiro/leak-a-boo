"""Variation of the night inflow of Area A between consecutive 15-minute windows from
04:00 to 05:00 in the L-Town 2018 SCADA data. Used to justify sigma_step_global
(Section III-E). Not part of the pipeline.

    python scripts/scada_step_variation.py data/2018_SCADA_Flows.csv [inlet columns]
"""
import sys

import numpy as np
import pandas as pd

path = sys.argv[1] if len(sys.argv) > 1 else "data/2018_SCADA_Flows.csv"
cols = sys.argv[2:] or ["p227", "p235"]          # inlet flows of Area A (check in the file)

f = pd.read_csv(path, sep=";", decimal=",", index_col=0, parse_dates=True)
missing = [c for c in cols if c not in f.columns]
if missing:
    sys.exit(f"Columns {missing} not found. Available: {list(f.columns)}")

q = f[cols].sum(axis=1).between_time("04:00", "04:59")
w = q.groupby([q.index.date, q.index.floor("15min").time]).mean().unstack().dropna()  # nights x 4
d = w.diff(axis=1).iloc[:, 1:].div(w.mean(axis=1), axis=0)   # relative change between windows
d = d - d.median()                                             # remove the mean trend of the pattern
change = float(np.median(1.4826 * d.abs().median()))          # robust std, the 2018 leaks barely affect it

print(f"{len(w)} nights")
print(f"relative change between consecutive windows: {100 * change:.2f}%")
print(f"sigma_step_global ~ {change / np.sqrt(2):.4f} "
      "(upper bound: also includes the per-node variation and the meter noise)")
