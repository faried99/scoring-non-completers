"""Power of H1 and H2, computed with shuffled condition labels only.

python daya_uji.py ThisOne.csv out.csv
In a share of the experiments, a random part of the students in the shuffled "treatment" group who did not
leave early is changed into early leavers (one or two problems, not finished), which raises early leaving
by the stated number of percentage points.
"""
import sys

import numpy as np
import pandas as pd
from scipy import stats

import uji_ulang_selent as u

rng = np.random.default_rng(7)
base = u.eligible(u.load(sys.argv[1]))
base["t"] = 0
groups = [g.index.to_numpy() for _, g in base.groupby("exp")]
R, rows = 1000, []


def qstat(d, col):
    q = 0.0
    for _, g in d.groupby("exp"):
        b, se = u.mean_diff(g[col].to_numpy(float), g.t.to_numpy(float)[None])
        q += (b[0] / se[0]) ** 2
    return q


def simulate(share, points):
    d = base.copy()
    t, seen, done = np.zeros(len(d), int), d.seen.to_numpy().copy(), d.done.to_numpy().copy()
    hit = rng.permutation(len(groups)) < round(share * len(groups))
    for ix, h in zip(groups, hit):
        tr = rng.choice(ix, len(ix) // 2, replace=False)
        t[tr] = 1
        if h:
            stay = tr[~((done[tr] == 0) & (seen[tr] < 3))]
            leave = stay[rng.random(len(stay)) < points / 100 * len(tr) / len(stay)]
            seen[leave], done[leave] = rng.integers(1, 3, len(leave)), 0
    d["t"], d["seen"], d["done"] = t, seen, done
    d = u.score(d)
    return qstat(d, "h1"), qstat(d, "h2")


null = np.array([simulate(0, 0) for _ in range(R)])
crit = np.quantile(null, .95, axis=0)
print("critical values", crit, "chi2", stats.chi2.ppf(.95, len(groups)))
for share in (1 / 3, 2 / 3, 1):
    for points in (2, 3, 4, 5, 6.6):
        s = np.array([simulate(share, points) for _ in range(R)])
        rows.append((round(share * len(groups)), points, *(s > crit).mean(0)))
        print(rows[-1], flush=True)
pd.DataFrame(rows, columns=["experiments_affected", "extra_early_leaving_pp", "power_H1", "power_H2"]).to_csv(sys.argv[2], index=False)
