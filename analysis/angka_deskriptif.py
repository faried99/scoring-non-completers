"""Angka deskriptif untuk Metode dan Hasil: sampel, audit skor, Cohen's d, dan keluar dini.

Pakai: python angka_deskriptif.py <folder data OSF 59shv> <folder hasil>
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2])
KEY = ["experiment_id", "student_id"]
d = pd.read_csv(src / "processed_experiment_data.csv")
raw = zipfile.ZipFile(src / "experiment_dataset_2021-09-23.zip")
rows = []


def add(name, value):
    rows.append((name, value))


def alogs(exp):
    z = zipfile.ZipFile(io.BytesIO(raw.read(f"{exp}.zip")))
    f = next(n for n in z.namelist() if n.endswith("alogs.csv"))
    return pd.read_csv(z.open(f), low_memory=False)[KEY + ["condition_problem_count"]]


s_all = d.drop_duplicates(KEY)
prior = s_all.student_prior_average_correctness
d["pz"] = (d.student_prior_average_correctness - prior.mean()) / prior.std()
add("semua: baris siswa-eksperimen unik", len(s_all))
add("semua: siswa unik", s_all.student_id.nunique())
add("semua: eksperimen", s_all.experiment_id.nunique())
add("semua: perbandingan", d.independent_measure_pair.nunique())
p = d[d.dependent_measure == "problems to mastery"]
p = p.merge(pd.concat([alogs(e) for e in p.experiment_id.unique()]), on=KEY)
p = p.rename(columns={"condition_problem_count": "x", "assignment_completed": "done", "normalized_student_learning": "y"})
s = p.drop_duplicates(KEY)
add("PTM: eksperimen", s.experiment_id.nunique())
add("PTM: siswa-eksperimen", len(s))
add("PTM: perbandingan yang memuatnya", p.independent_measure_pair.nunique())
add("PTM: tidak selesai", int((s.done == 0).sum()))
add("PTM: tidak selesai, persen", 100 * (s.done == 0).mean())
add("PTM: berhenti sebelum soal ke-3", int(((s.done == 0) & (s.x < 3)).sum()))
r = pd.Series({e: np.corrcoef(-np.log(g.x), g.y)[0, 1] for e, g in s.groupby("experiment_id")})
add("PTM: korelasi skor CSV dengan -ln(x), minimum", r.min())
best = s[s.done == 1].groupby("experiment_id").y.max()
q = s[(s.done == 0) & (s.x < 3)]
add("PTM: berhenti sebelum soal ke-3 dan skornya di atas siswa tuntas terbaik", int((q.y > q.experiment_id.map(best) + 1e-9).sum()))
ao = p[p.independent_measure_pair.str.startswith("Answer Only vs")]
pool = ao.sort_values("condition", kind="stable").drop_duplicates(KEY).copy()
add("gabungan: siswa", len(pool))
add("gabungan: eksperimen", pool.experiment_id.nunique())
add("gabungan: kontrol", int((pool.condition == 0).sum()))
add("gabungan: bantuan", int((pool.condition == 1).sum()))
add("gabungan: tanpa kemampuan awal", int(pool.pz.isna().sum()))
for c in (0, 1):
    add(f"gabungan: persen selesai, kondisi {c}", 100 * pool.done[pool.condition == c].mean())
pool["early"] = 100.0 * ((pool.done == 0) & (pool.x < 3))
for c in (0, 1):
    add(f"keluar dini persen, kondisi {c}", pool.early[pool.condition == c].mean())
w = pool[pool.pz.notna()].copy()
for c in (0, 1):
    add(f"keluar dini persen (punya kemampuan awal), kondisi {c}", w.early[w.condition == c].mean())
w["ter"] = pd.qcut(w.pz, 3, labels=["rendah", "tengah", "tinggi"])
for (t, c), g in w.groupby(["ter", "condition"], observed=True):
    add(f"keluar dini persen, {t}, kondisi {c} (n={len(g)})", g.early.mean())


def cohen(a, b):
    sp = np.sqrt(((len(a) - 1) * a.var() + (len(b) - 1) * b.var()) / (len(a) + len(b) - 2))
    return (a.mean() - b.mean()) / sp


d = d.merge(s[KEY + ["x"]], on=KEY, how="left")
z = d.normalized_student_learning.copy()
m = d.x.notna()
t5 = pd.Series(np.where(d.assignment_completed == 1, np.sqrt(3 / d.x.clip(lower=3)), 0.0), d.index)
u = d[m].assign(v=t5[m]).drop_duplicates(KEY).groupby("experiment_id").v.agg(["mean", "std"])
z[m] = (t5[m] - d.experiment_id[m].map(u["mean"])) / d.experiment_id[m].map(u["std"])
for k in ["Video Scaffolding", "Example", "Video Example", "Scaffolding", "Hint", "Explanation"]:
    g = d.independent_measure_pair == "Answer Only vs. " + k
    for lab, y in [("CSV", d.normalized_student_learning), ("Tabel 5", z)]:
        add(f"Cohen d {k}, {lab} (n={g.sum()})", cohen(y[g & (d.condition == 1)], y[g & (d.condition == 0)]))
res = pd.DataFrame(rows, columns=["angka", "nilai"])
res.to_csv(out / "angka_deskriptif.csv", index=False)
print(res.round(4).to_string())
