"""Combine truth runs: ate.py out.csv control.csv treatment.csv ..."""
import sys

import numpy as np
import pandas as pd

from xp_gym.io import to_csv

out, control, *treatments = sys.argv[1:]
c = pd.read_csv(control).sort_values("env").reward.values
rows = []
for f in treatments:
    t = pd.read_csv(f).sort_values("env")
    d = t.reward.values - c
    rows.append(dict(B=t.threshold.iloc[0], ate=d.mean(), pct=100 * d.mean() / c.mean(),
                     se=d.std(ddof=1) / np.sqrt(len(d))))
df = pd.DataFrame(rows)
print(df.to_string(index=False))
to_csv(df, out)
