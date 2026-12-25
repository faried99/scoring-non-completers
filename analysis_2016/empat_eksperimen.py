"""Eksperimen 2016 tanpa siswa yang berhenti dini: jumlah soal terkecil dan selisih jumlah soal siswa yang selesai.

Pakai: python empat_eksperimen.py ThisOne.csv out.csv
"""
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
import uji_ulang_selent as u

s = u.score(u.load(sys.argv[1]))
rows = []
for e, q in s.groupby("exp"):
    a, b, f = q[q.t == 1], q[q.t == 0], q[q.done == 1]
    rows.append({"exp": e, "early_leavers": ((q.done == 0) & (q.seen < 3)).sum(), "min_problems": q.seen.min(),
                 "early_stopping_E_minus_C": a.h2.mean() - b.h2.mean(),
                 "finishers_problems_E": f[f.t == 1].seen.mean(), "finishers_problems_C": f[f.t == 0].seen.mean(),
                 "naive_minus_mastery10": (a.naive.mean() - b.naive.mean()) - (a.mastery_10.mean() - b.mastery_10.mean())})
R = pd.DataFrame(rows)
R.to_csv(sys.argv[2], index=False)
print(R.round(2).to_string(index=False))
