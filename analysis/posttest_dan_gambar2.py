"""Siswa yang berulang pada eksperimen posttest, dan interval per kelas untuk Gambar 2.

Pakai: python posttest_dan_gambar2.py <folder data OSF 59shv> <folder hasil>
"""
import io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, str(Path(__file__).resolve().parent))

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


def pasang(q, y, g):
    q = q[q[y].notna()]; fe = " + C(experiment_id)" if q.experiment_id.nunique() > 1 else ""
    m = smf.ols(f"{y} ~ condition{fe}", q).fit(cov_type="cluster", cov_kwds={"groups": q.cls if g == "kelas" else q[["cls", "sis"]].to_numpy()})
    return m.params["condition"], *m.conf_int().loc["condition"], m.pvalues["condition"]

# 1. Posttest: galat menurut kelas, lalu menurut kelas dan siswa
t = D[D.dependent_measure == "posttest"].copy()
t["ada"] = 100. * t.posttest_problem_count.notna(); t["hadir"] = t.rel.where(t.ada > 0)
rows = []
for k, q in t.groupby("independent_measure_pair"):
    r = q.student_id.value_counts()
    for y in ("ada", "rel", "hadir"):
        for g in ("kelas", "kelas dan siswa"): rows.append((k, len(q), len(r), (r > 1).sum(), y, g, *pasang(q, y, g)))
P = pd.DataFrame(rows, columns="perbandingan catatan siswa siswa_berulang ukuran galat efek bawah atas p".split())
P["q"] = P.groupby(["ukuran", "galat"]).p.transform(lambda v: multipletests(v, method="fdr_bh")[1])
P.to_csv(out / "posttest_siswa_berulang.csv", index=False)

# 2. Persentase berhenti dini, interval logit dengan galat per kelas
d = D[D.dependent_measure == "problems to mastery"]
v = d[d.independent_measure_pair.str.startswith("Answer Only vs")].sort_values("condition", kind="stable").drop_duplicates(KEY).copy()
v["dini"] = ((v.done == 0) & (v.x < 3)).astype(int)
L = pd.concat([member(e, "plogs.csv") for e in v.experiment_id.unique()])
L = L[L.scaffold_id.isna() & L.problem_condition.str.contains("Control|Treatment")].sort_values("assistments_reference_problem_log_id")
f = L.drop_duplicates(KEY)[KEY + ["problem_id"]]
JENIS = {"correct_response": "benar", "wrong_response": "salah", "answer_requested": "bantuan",
         "hint_requested": "bantuan", "scaffolding_requested": "bantuan"}
S = pd.concat([member(e, "slogs.csv") for e in v.experiment_id.unique()]).sort_values("assistments_reference_action_log_id")
f = S[S.action.isin(JENIS)].merge(f, on=KEY + ["problem_id"]).drop_duplicates(KEY)
f["awal"] = f.action.map(JENIS)
v = v.merge(f[KEY + ["awal"]], on=KEY, how="left")
v["sepertiga"] = pd.qcut(v.student_prior_average_correctness, 3, labels=["rendah", "tengah", "tinggi"]).astype(object)
rows = []
for kol in ("awal", "sepertiga"):
    for (g, c), q in v[v[kol].notna()].groupby([kol, "condition"]):
        m = smf.logit("dini ~ 1", q).fit(disp=0, cov_type="cluster", cov_kwds={"groups": q.cls}); lo, hi = m.conf_int().loc["Intercept"]
        rows.append((kol, g, c, len(q), 100 * q.dini.mean(), 100 / (1 + np.exp(-lo)), 100 / (1 + np.exp(-hi))))
pd.DataFrame(rows, columns="panel kelompok kondisi n persen bawah atas".split()).to_csv(out / "gambar2_interval_kelas.csv", index=False)
