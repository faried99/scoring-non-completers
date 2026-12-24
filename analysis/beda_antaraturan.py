"""Uji langsung beda efek antara skor rilis dan aturan lain, serta pemeriksaan ketahanan.

Pakai: python beda_antaraturan.py <folder data OSF 59shv> <folder hasil>
Folder data berisi processed_experiment_data.csv dan 59shv-osfstorage-archive.zip.
"""
import io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.sparse import coo_matrix
from scipy.sparse.csgraph import connected_components
from statsmodels.stats.multitest import multipletests

src, out = Path(sys.argv[1]), Path(sys.argv[2])
KEY = ["experiment_id", "student_id"]
Z = zipfile.ZipFile(src / "59shv-osfstorage-archive.zip")
raw = zipfile.ZipFile(io.BytesIO(Z.read(next(n for n in Z.namelist() if n.endswith("experiment_dataset_2021-09-23.zip")))))
D = pd.read_csv(src / "processed_experiment_data.csv")
prior = D.drop_duplicates(KEY).student_prior_average_correctness
D["pz"] = (D.student_prior_average_correctness - prior.mean()) / prior.std()
d = D[D.dependent_measure == "problems to mastery"].copy()

def member(e, s):
    z = zipfile.ZipFile(io.BytesIO(raw.read(f"{e}.zip")))
    return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(s))), low_memory=False)

logs = pd.concat([member(e, "alogs.csv")[KEY + ["condition_problem_count"]].merge(member(e, "priors.csv")[["student_id", "class_id"]], on="student_id")
                  for e in d.experiment_id.unique()])
d = d.merge(logs, on=KEY).rename(columns={"condition_problem_count": "x", "assignment_completed": "done"})
d["cls"] = d.class_id.astype("category").cat.codes

s = d.drop_duplicates(KEY)[KEY + ["x", "done"]].copy()
fin, lx = s.done == 1, -np.log(s.x)
p90 = s.experiment_id.map(s[fin].groupby("experiment_id").x.quantile(.9))
R = {"Released score": lx,
     "Article text, 0": pd.Series(np.where(fin, np.sqrt(3 / s.x), 0), s.index),
     "Worst rank": pd.Series(np.where(fin, -s.x, -1e6), s.index).groupby(s.experiment_id).rank(),
     "90th percentile": pd.Series(np.where(fin, lx, np.minimum(lx, -np.log(p90))), s.index),
     "Mastery within 5": (fin & (s.x <= 5)).astype(float),
     "Mastery within 10": (fin & (s.x <= 10)).astype(float),
     "Completion alone": fin.astype(float)}
for k, v in R.items():
    g = v.groupby(s.experiment_id)
    s[k] = (v - g.transform("mean")) / g.transform("std")
d = d.merge(s[KEY + list(R)], on=KEY)
d["early"], d["comp"] = 100. * ((d.done == 0) & (d.x < 3)), 100. * d.done
ao = d[d.independent_measure_pair.str.startswith("Answer Only vs")]
P6 = ["Answer Only vs. Video Scaffolding", "Answer Only vs. Example", "Answer Only vs. Video Example", "Answer Only vs. Scaffolding", "Answer Only vs. Hint", "Text vs. Video"]
pairs = {"Pooled": ao.sort_values("condition", kind="stable").drop_duplicates(KEY)} | {k: d[d.independent_measure_pair == k] for k in P6}

def fit(q, y, cl="cls"):
    q = q.assign(y=y)
    fe = " + C(experiment_id)" if q.experiment_id.nunique() > 1 else ""
    a = smf.ols("y ~ condition" + fe, q).fit(cov_type="cluster", cov_kwds={"groups": q[cl]})
    w = q[q.pz.notna()]
    b = smf.ols("y ~ condition*pz" + fe + (" + C(experiment_id):pz" if fe else ""), w).fit(cov_type="cluster", cov_kwds={"groups": w[cl]})
    f = lambda m, t: (m.params[t], *m.conf_int().loc[t], m.pvalues[t])
    return f(a, "condition") + f(b, "condition:pz")

KOL = "efek bawah atas p int int_bawah int_atas p_int".split()
# Selisih skor per catatan: koefisiennya sama dengan selisih efek kedua aturan.
b = pd.DataFrame([(k, r, *fit(q, q["Released score"] - q[r])) for k, q in pairs.items() for r in list(R)[1:]], columns=["perbandingan", "aturan"] + KOL)
m = b.perbandingan != "Pooled"
for p, q in (("p", "q"), ("p_int", "q_int")):
    b.loc[m, q] = b[m].groupby("aturan")[p].transform(lambda v: multipletests(v, method="fdr_bh")[1])
b.to_csv(out / "beda_antaraturan.csv", index=False)

pool, rows = pairs["Pooled"], []
for e in pool.experiment_id.unique():
    v = pool[pool.experiment_id != e]
    rows += [("tanpa " + e, r, *fit(v, v[r])) for r in ("Released score", "Mastery within 10")]
a, c = pool.cls.astype("category").cat.codes.values, pool.student_id.astype("category").cat.codes.values
n = a.max() + 1
lab = connected_components(coo_matrix((np.ones(len(a)), (a, c + n)), shape=(n + c.max() + 1,) * 2), directed=False)[1]
v = pool.assign(gugus=lab[a])
rows += [("gugus kelas+siswa", r, *fit(v, v[r], "gugus")) for r in ("Released score", "Mastery within 10")]
rows += [("persen, disesuaikan per eksperimen", y, *fit(pool, pool[y])) for y in ("early", "comp")]
pd.DataFrame(rows, columns=["analisis", "ukuran"] + KOL).to_csv(out / "pemeriksaan_ketahanan.csv", index=False)
pd.DataFrame([(k, len(q), q.student_id.nunique(), q.cls.nunique()) for k, q in ({"Semua problems to mastery": d.drop_duplicates(KEY)} | pairs).items()],
             columns=["sampel", "catatan", "siswa_unik", "kelas"]).to_csv(out / "catatan_dan_siswa.csv", index=False)
