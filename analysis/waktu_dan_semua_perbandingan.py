"""Berhenti menurut waktu kerja, dan sembilan aturan untuk semua 15 perbandingan 'problems to mastery'.

Pakai: python waktu_dan_semua_perbandingan.py <folder data OSF 59shv> <folder hasil>
"""
import io, sys, warnings, zipfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import norm
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.stats.multitest import multipletests
warnings.filterwarnings("ignore")

src, out = Path(sys.argv[1]), Path(sys.argv[2])
KEY = ["experiment_id", "student_id"]
Z = zipfile.ZipFile(src / "59shv-osfstorage-archive.zip")
raw = zipfile.ZipFile(io.BytesIO(Z.read(next(n for n in Z.namelist() if n.endswith("experiment_dataset_2021-09-23.zip")))))
D = pd.read_csv(src / "processed_experiment_data.csv").rename(columns={"assignment_completed": "done"})
prior = D.drop_duplicates(KEY).student_prior_average_correctness
D["pz"] = (D.student_prior_average_correctness - prior.mean()) / prior.std()
d = D[D.dependent_measure == "problems to mastery"].copy()

def member(e, s):
    z = zipfile.ZipFile(io.BytesIO(raw.read(f"{e}.zip")))
    return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(s))), low_memory=False)

E = d.experiment_id.unique()
A = pd.concat([member(e, "alogs.csv").drop_duplicates(KEY)[KEY + ["condition_problem_count"]]
               .merge(member(e, "priors.csv").drop_duplicates("student_id")[["student_id", "class_id"]], on="student_id") for e in E])
d = d.merge(A, on=KEY).rename(columns={"condition_problem_count": "x"})
d["cls"] = d.class_id.astype("category").cat.codes

# Waktu kerja: jumlah jeda antartindakan, tiap jeda dipotong pada batas tertentu
S = pd.concat([member(e, "slogs.csv")[KEY + ["action", "timestamp"]] for e in E])
S["t"] = pd.to_datetime(S.timestamp, utc=True, format="mixed"); S = S.sort_values(KEY + ["t"], kind="stable")
S["gap"] = S.groupby(KEY).t.diff().dt.total_seconds().fillna(0) / 60
S.loc[S.action.eq("assignment_resumed"), "gap"] = 0
CAP = [2, 5, 10, 30]
T = pd.concat([S.gap.clip(upper=c).groupby([S.experiment_id, S.student_id]).sum().rename(f"w{c}") for c in CAP], axis=1).reset_index()
d = d.merge(T, on=KEY, how="left"); print("tanpa waktu:", d.w5.isna().sum())

s = d.drop_duplicates(KEY)[KEY + ["x", "done"]].copy(); fin, lx = s.done == 1, -np.log(s.x)
p90 = s.experiment_id.map(s[fin].groupby("experiment_id").x.quantile(.9))
R = {"Released score": lx, "Article text, 0": pd.Series(np.where(fin, np.sqrt(3 / s.x), 0), s.index),
     "Worst rank": pd.Series(np.where(fin, -s.x, -1e6), s.index).groupby(s.experiment_id).rank(),
     "90th percentile": pd.Series(np.where(fin, lx, np.minimum(lx, -np.log(p90))), s.index),
     "Mastery within 5": (fin & (s.x <= 5)).astype(float), "Mastery within 10": (fin & (s.x <= 10)).astype(float),
     "Completion alone": fin.astype(float), "Finishers only": lx.where(fin)}
for k, v in R.items():
    g = v.groupby(s.experiment_id); s[k] = (v - g.transform("mean")) / g.transform("std")
d = d.merge(s.drop(columns=["x", "done"]), on=KEY)

def ols(q, y, inter=False):
    w = q.assign(y=np.asarray(y, float)); w = w[w.y.notna() & (w.pz.notna() | (not inter))]; m = w.experiment_id.nunique() > 1
    f = "y ~ condition" + ("*pz" if inter else "") + (" + C(experiment_id)" if m else "") + (" + C(experiment_id):pz" if m and inter else "")
    r = smf.ols(f, w).fit(cov_type="cluster", cov_kwds={"groups": w.cls}); k = "condition:pz" if inter else "condition"
    return [r.params[k], *r.conf_int().loc[k], r.pvalues[k]]

fit = lambda w, t, ev: PHReg(w[t], w[["condition"]], status=w[ev], strata=w.experiment_id, ties="efron").fit()
def boot(a):
    w, t, ev, B, seed = a; rng = np.random.default_rng(seed); g = w.groupby("cls").indices; ks = list(g)
    return [fit(w.iloc[np.concatenate([g[k] for k in rng.choice(ks, len(ks))])], t, ev).params[0] for _ in range(B)]
def cox(q, t, ev, B):
    w = q[[t, ev, "condition", "experiment_id", "cls"]].reset_index(drop=True); b = fit(w, t, ev).params[0]
    n = PROC; se = np.std(sum(pool.map(boot, [(w, t, ev, B // n, i) for i in range(n)]), []), ddof=1)
    return [b, b - 1.96 * se, b + 1.96 * se, 2 * norm.sf(abs(b / se))]
PROC = 4; pool = Pool(PROC)

# 1. Semua 15 perbandingan
P15 = sorted(d.independent_measure_pair.unique()); rows = []
for k in P15:
    q = d[d.independent_measure_pair == k]
    for r in R: rows.append((k, r, len(q), q.experiment_id.nunique(), *ols(q, q[r]), *ols(q, q[r], True)))
    dd = q["Released score"] - q["Mastery within 10"]
    rows.append((k, "Released minus mastery within 10", len(q), q.experiment_id.nunique(), *ols(q, dd), *ols(q, dd, True)))
    rows.append((k, "Early stopping, points", len(q), q.experiment_id.nunique(), *ols(q, 100. * ((q.done == 0) & (q.x < 3))), *ols(q, 100. * ((q.done == 0) & (q.x < 3)), True)))
    rows.append((k, "Censoring", len(q), q.experiment_id.nunique(), *cox(q, "x", "done", 2000), *[np.nan] * 4))
H = pd.DataFrame(rows, columns="perbandingan aturan n eksperimen efek bawah atas p int int_bawah int_atas p_int".split())
bh = lambda v: multipletests(v, method="fdr_bh")[1]
H["q15"] = H.groupby("aturan").p.transform(bh); H.loc[H.aturan != "Censoring", "qint15"] = H[H.aturan != "Censoring"].groupby("aturan").p_int.transform(bh)
H.to_csv(out / "semua_perbandingan.csv", index=False)

# 2. Berhenti menurut waktu kerja
ao = d[d.independent_measure_pair.str.startswith("Answer Only vs")]
P6 = ["Answer Only vs. Video Scaffolding", "Answer Only vs. Example", "Answer Only vs. Video Example", "Answer Only vs. Scaffolding", "Answer Only vs. Hint", "Text vs. Video"]
Q = {"Pooled": ao.sort_values("condition", kind="stable").drop_duplicates(KEY)} | {k: d[d.independent_measure_pair == k] for k in P6}
rows = []
for k, q in Q.items():
    q = q.reset_index(drop=True); q["stop"] = 1 - q.done
    add = lambda c, m, v, y=None: rows.append((k, c, m, *([y[q.condition == j].median() for j in (0, 1)] if y is not None else [np.nan] * 2), *v))
    for c in CAP:
        w = q[f"w{c}"]; q["wt"] = w.clip(lower=1 / 60)
        add(c, "total menit (log)", ols(q, np.log(q.wt)), w)
        add(c, "menit per soal (log)", ols(q, np.log(q.wt / q.x)), w / q.x)
        for m in (2, 5, 10): add(c, f"berhenti sebelum {m} menit, poin", ols(q, 100. * (q.stop.eq(1) & (w < m))), 100. * (q.stop.eq(1) & (w < m)))
        for m in (10, 20, 30): add(c, f"tuntas dalam {m} menit, poin", ols(q, 100. * (q.done.eq(1) & (w <= m))))
        add(c, "bahaya berhenti per menit", cox(q, "wt", "stop", 2000)); add(c, "bahaya tuntas per menit", cox(q, "wt", "done", 2000))
    add(0, "bahaya berhenti per soal", cox(q, "x", "stop", 2000))
W = pd.DataFrame(rows, columns="perbandingan batas_jeda ukuran median0 median1 efek bawah atas p".split())
W.to_csv(out / "berhenti_menurut_waktu.csv", index=False)
q = Q["Pooled"]; e = q[(q.done == 0) & (q.x < 3)]
print("menit berhenti dini, per kondisi", e.groupby("condition").w5.describe().round(2).to_string())
