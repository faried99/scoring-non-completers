"""Galat efek gabungan model sensor dari 5.000 ulangan bootstrap.

Pakai: python cox_gabungan_5000.py <folder data OSF 59shv> <folder hasil>
"""
import io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

src, out = Path(sys.argv[1]), Path(sys.argv[2])
KEY = ["experiment_id", "student_id"]
Z = zipfile.ZipFile(src / "59shv-osfstorage-archive.zip")
raw = zipfile.ZipFile(io.BytesIO(Z.read(next(n for n in Z.namelist() if n.endswith("experiment_dataset_2021-09-23.zip")))))
D = pd.read_csv(src / "processed_experiment_data.csv").rename(columns={"assignment_completed": "done", "normalized_student_learning": "rel"})
prior = D.drop_duplicates(KEY).student_prior_average_correctness
D["pz"] = (D.student_prior_average_correctness - prior.mean()) / prior.std()

def member(e, s):
    z = zipfile.ZipFile(io.BytesIO(raw.read(f"{e}.zip")))
    return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(s))), low_memory=False)

E = D[D.dependent_measure.isin(["problems to mastery", "posttest"])].experiment_id.unique()
A = pd.concat([member(e, "alogs.csv").drop_duplicates(KEY)[KEY + ["condition_problem_count", "posttest_problem_count"]]
               .merge(member(e, "priors.csv").drop_duplicates("student_id")[["student_id", "class_id"]], on="student_id") for e in E])
D = D.merge(A, on=KEY).rename(columns={"condition_problem_count": "x"})
D["cls"] = D.class_id.astype("category").cat.codes
D["sis"] = D.student_id.astype("category").cat.codes


import warnings; warnings.filterwarnings("ignore")
from statsmodels.duration.hazard_regression import PHReg
from scipy.stats import norm
from multiprocessing import Pool

d = D[D.dependent_measure == "problems to mastery"].copy(); s = d.drop_duplicates(KEY)[KEY + ["x", "done", "rel"]].copy()

# 1. Tuntas menurut log: tiga jawaban pertama yang benar berturut-turut pada soal utama
L = pd.concat([member(e, "plogs.csv") for e in s.experiment_id.unique()])
L = L[L.scaffold_id.isna()].sort_values(KEY + ["assistments_reference_problem_log_id"])
def deret(b):
    best = c = 0
    for v in b: c = c + 1 if v else 0; best = max(best, c)
    return best
L["b"] = L.correct.astype(str) == "True"
s = s.merge(L.groupby(KEY).b.apply(deret).rename("deret").reset_index(), on=KEY, how="left")
s["tiga"] = (s.deret >= 3).astype(int); s["log"] = ((s.done == 1) | (s.tiga == 1)).astype(int)
T = s.groupby("experiment_id").apply(lambda g: pd.Series({"selesai": (g.done == 1).sum(), "selesai_tiga": ((g.done == 1) & (g.tiga == 1)).sum(),
                                     "tidak_selesai": (g.done == 0).sum(), "tidak_selesai_tiga": ((g.done == 0) & (g.tiga == 1)).sum()})).reset_index()
T.loc[len(T)] = ["semua", *T.iloc[:, 1:].sum()]

for nm, f in (("done", s.done == 1), ("log", s.log == 1)):
    v = (f & (s.x <= 10)).astype(float); g = v.groupby(s.experiment_id)
    s["m10_" + nm] = 100. * v; s["selisih_" + nm] = s.rel - (v - g.transform("mean")) / g.transform("std"); s["selesai_" + nm] = 100. * f
d = d.merge(s.drop(columns=["x", "done", "rel"]), on=KEY)
ao = d[d.independent_measure_pair.str.startswith("Answer Only vs")]
P6 = ["Answer Only vs. Video Scaffolding", "Answer Only vs. Example", "Answer Only vs. Video Example", "Answer Only vs. Scaffolding", "Answer Only vs. Hint", "Text vs. Video"]
pairs = {"Pooled": ao.sort_values("condition", kind="stable").drop_duplicates(KEY)} | {k: d[d.independent_measure_pair == k] for k in P6}
rows, cox = [], []
def fit(w, y, inter):
    c = ["condition", "pz", "i"] if inter else ["condition"]
    return PHReg(w.x.values, w[c].values, status=w[y].values, strata=w.experiment_id.values, ties="efron").fit().params[-1 if inter else 0]
def satu(a):
    w, g, benih = a; rng = np.random.default_rng(benih); grp = list(w.groupby(g).indices.values())
    return [fit(w.iloc[np.concatenate([grp[i] for i in rng.integers(0, len(grp), len(grp))])], "done", False) for _ in range(500)]
def ragam(a):
    """Ragam bootstrap (1.000 ulangan) bila satuan yang diambil ulang adalah g."""
    w, y, g, benih = a; rng = np.random.default_rng(benih); grp = list(w.groupby(g).indices.values()); B = []
    for _ in range(1000):
        u = w.iloc[np.concatenate([grp[i] for i in rng.integers(0, len(grp), len(grp))])]
        B.append((fit(u, y, False), fit(u[u.pz.notna()], y, True)))
    return np.var(B, axis=0, ddof=1)
for k, q in pairs.items():
    fe = " + C(experiment_id)" if q.experiment_id.nunique() > 1 else ""
    for u in ("m10", "selisih", "selesai"):
        for nm in ("done", "log"):
            m = smf.ols(f"{u}_{nm} ~ condition{fe}", q).fit(cov_type="cluster", cov_kwds={"groups": q.cls}); rows.append((k, u, nm, m.params["condition"], *m.conf_int().loc["condition"], m.pvalues["condition"]))
tugas = []
for k, q in pairs.items():
    q = q.assign(i=q.condition * q.pz, ks=q.groupby(["cls", "sis"]).ngroup()).reset_index(drop=True)[["x", "done", "log", "condition", "pz", "i", "experiment_id", "cls", "sis", "ks"]]
    tugas += [(k, y, g, q) for y, g in (("done", "cls"), ("done", "sis"), ("done", "ks"), ("log", "cls"))]

q = tugas[0][3]; b0 = fit(q, "done", False)
with Pool() as P: H = P.map(satu, [(q, g, [2027, j, i]) for j, g in enumerate(("cls", "sis", "ks")) for i in range(10)], chunksize=1)
v = [np.var(np.concatenate(H[10 * j:10 * j + 10]), ddof=1) for j in range(3)]
hasil = [(nm, b0, x ** .5, b0 - 1.96 * x ** .5, b0 + 1.96 * x ** .5, 2 * norm.sf(b0 / x ** .5)) for nm, x in (("kelas", v[0]), ("siswa", v[1]), ("kelas dan siswa", v[0] + v[1] - v[2]))]
pd.DataFrame(hasil, columns="galat log_hr se bawah atas p".split()).to_csv(out / "cox_gabungan_5000.csv", index=False)
