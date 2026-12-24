"""Exploratory, written after the planned results were seen: average effects over experiments.

python eksploratif_rata_rata.py ThisOne.csv out.csv
"""
import sys

import numpy as np
import pandas as pd

import uji_ulang_selent as u

full = u.score(u.load(sys.argv[1]))
main = u.score(u.eligible(u.load(sys.argv[1])))
COLS = {"H1 value: naive minus mastery within 10 (SD)": "h1", "early leaving (share)": "h2",
        "naive minus article text (SD)": "h4", "naive score (SD)": u.NAIVE, "article text, 0 (SD)": u.TEXT0,
        "mastery within 10 (SD)": u.MAIN, "completion (SD)": "completion"}


def averages(d, col, T):
    """Inverse-variance and equal-weight means over experiments for each row of T."""
    est, se = [], []
    for ix, t in zip(groups, T):
        b, s = u.mean_diff(d[col].to_numpy(float)[ix], t)
        est.append(b), se.append(s)
    est, w = np.array(est), 1 / np.array(se) ** 2
    return (w * est).sum(0) / w.sum(0), est.mean(0), est[:, 0]


rng, rows, B = np.random.default_rng(u.SEED), [], 10000
groups = [np.flatnonzero(main.exp == e) for e in main.exp.unique()]
labels = [main.t.to_numpy(float)[ix] for ix in groups]
shuffled = [np.vstack([t, np.stack([rng.permutation(t) for _ in range(B)])]) for t in labels]
for name, col in COLS.items():
    iv, eq, first = averages(main, col, shuffled)
    p = [(1 + (abs(v[1:]) >= abs(v[0])).sum()) / (B + 1) for v in (iv, eq)]
    rows.append((name, iv[0], p[0], eq[0], p[1], int((first > 0).sum()), len(first)))
r = pd.DataFrame(rows, columns=["measure", "weighted_mean", "p_weighted", "equal_mean", "p_equal", "positive", "experiments"])
r.to_csv(sys.argv[2], index=False)
print(r.round(4).to_string())
left = full[~full.exp.isin(main.exp.unique())]
for e, q in left.groupby("exp"):
    print(e, len(q), [(c, *(round(float(v[0]), 3) for v in u.mean_diff(q[c].to_numpy(float), q.t.to_numpy(float)[None])))
                      for c in ("h1", u.NAIVE, u.MAIN, "completion")],
          "median problems, finishers C/E", q[q.done == 1].groupby("t").seen.median().tolist(),
          "minimum C/E", q.groupby("t").seen.min().tolist())
