"""Galat baku bootstrap per kelas untuk model Cox, keseimbangan kelompok, dan tingkat selesai.

Pakai: python galat_kelas_dan_keseimbangan.py <folder data OSF 59shv> <folder hasil>
Perlu: processed_experiment_data.csv dan experiment_dataset_2021-09-23.zip.
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
from statsmodels.duration.hazard_regression import PHReg

src, out = Path(sys.argv[1]), Path(sys.argv[2])
KEY = ["experiment_id", "student_id"]
d = pd.read_csv(src / "processed_experiment_data.csv")
prior = d.drop_duplicates(KEY).student_prior_average_correctness
d["pz"] = (d.student_prior_average_correctness - prior.mean()) / prior.std()
d = d[d.dependent_measure == "problems to mastery"].copy()
raw = zipfile.ZipFile(src / "experiment_dataset_2021-09-23.zip")


def member(exp, suffix):
    z = zipfile.ZipFile(io.BytesIO(raw.read(f"{exp}.zip")))
    return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(suffix))), low_memory=False)


logs = pd.concat([
    member(e, "alogs.csv")[KEY + ["condition_problem_count"]].merge(
        member(e, "priors.csv")[["student_id", "class_id"]], on="student_id")
    for e in d.experiment_id.unique()])
d = d.merge(logs, on=KEY).rename(columns={"condition_problem_count": "x", "assignment_completed": "done"})
d["cls"] = d.class_id.astype("category").cat.codes

s = d.drop_duplicates(KEY)[KEY + ["x", "done"]].copy()
g = s.groupby("experiment_id")
done = s.done == 1
lx = -np.log(s.x)
p90 = s.experiment_id.map(s[done].groupby("experiment_id").x.quantile(0.9))
rules = {
    "1 CSV: abaikan status selesai": lx,
    "2 Teks paper: nol bila tidak selesai": pd.Series(np.where(done, np.sqrt(3 / s.x), 0), s.index),
    "3 Peringkat terburuk bila tidak selesai": pd.Series(np.where(done, -s.x, -1e6), s.index).groupby(s.experiment_id).rank(),
    "4 Setara persentil 90 siswa selesai": pd.Series(np.where(done, lx, np.minimum(lx, -np.log(p90))), s.index),
    "5 Tuntas dalam 5 soal": (done & (s.x <= 5)).astype(float),
    "6 Tuntas dalam 10 soal": (done & (s.x <= 10)).astype(float),
    "7 Selesai atau tidak": done.astype(float),
    "8 Hanya siswa yang selesai": lx.where(done),
}
for name, v in rules.items():
    m, sd = v.groupby(s.experiment_id).transform("mean"), v.groupby(s.experiment_id).transform("std")
    s[name] = (v - m) / sd
d = d.merge(s[KEY + list(rules)], on=KEY)

pairs = {k: d[d.independent_measure_pair == k] for k in [
    "Answer Only vs. Video Scaffolding", "Answer Only vs. Example", "Answer Only vs. Video Example",
    "Answer Only vs. Scaffolding", "Answer Only vs. Hint", "Text vs. Video"]}
ao = d[d.independent_measure_pair.str.startswith("Answer Only vs")]
pairs = {"Semua bantuan vs hanya jawaban": ao.sort_values("condition", kind="stable").drop_duplicates(KEY)} | pairs


from scipy import stats

rng = np.random.default_rng(2026)
rows, bal = [], []
for k, v in pairs.items():
    v = v.assign(i=v.condition * v.pz)
    fit = lambda w, c: PHReg(w.x.values, w[c].values, status=w.done.values, strata=w.experiment_id.values, ties="efron").fit()
    a, b = fit(v, ["condition"]), fit(v[v.pz.notna()], ["condition", "pz", "i"])
    grp = {c: g.index.to_numpy() for c, g in v.groupby("cls")}
    ids, B = v.cls.unique(), []
    for _ in range(1000):
        w = v.loc[np.concatenate([grp[c] for c in rng.choice(ids, len(ids))])]
        B.append((fit(w, ["condition"]).params[0], fit(w[w.pz.notna()], ["condition", "pz", "i"]).params[2]))
    se = np.std(B, axis=0, ddof=1)
    rows.append((k, len(ids), a.params[0], a.bse[0], se[0], 2 * stats.norm.sf(abs(a.params[0] / se[0])),
                 b.params[2], b.bse[2], se[1], 2 * stats.norm.sf(abs(b.params[2] / se[1]))))
    w = v[v.pz.notna()]
    fe = " + C(experiment_id)" if v.experiment_id.nunique() > 1 else ""
    m = smf.ols("pz ~ condition" + fe, w).fit(cov_type="cluster", cov_kwds={"groups": w.cls})
    lo, hi = m.conf_int().loc["condition"]
    c, t = v[v.condition == 0], v[v.condition == 1]
    dini = lambda u: 100 * ((u.done == 0) & (u.x < 3)).mean()
    bal.append((k, len(v), v.experiment_id.nunique(), len(c), len(t), m.params["condition"], lo, hi, m.pvalues["condition"],
                100 * c.done.mean(), 100 * t.done.mean(), dini(c), dini(t)))
r = pd.DataFrame(rows, columns="perbandingan kelas log_hr se_model se_kelas p_kelas int se_int_model se_int_kelas p_int_kelas".split())
for p, q in [("p_kelas", "q_kelas"), ("p_int_kelas", "q_int_kelas")]:
    r.loc[1:, q] = multipletests(r[p][1:], method="fdr_bh")[1]
r.to_csv(out / "cox_galat_kelas.csv", index=False)
pd.DataFrame(bal, columns="perbandingan n eksperimen n_kontrol n_bantuan beda_awal bawah atas p selesai_kontrol selesai_bantuan dini_kontrol dini_bantuan".split()
             ).to_csv(out / "keseimbangan_dan_penyelesaian.csv", index=False)
