"""Respons pertama per jenis, bobot sensor dengan penyelesaian tugas sebelumnya, efek video per tahap, batas skor teks.

Pakai: python jawaban_pertama_dan_bobot.py <folder data OSF 59shv> <folder hasil>
Perlu: processed_experiment_data.csv dan experiment_dataset_2021-09-23.zip.
"""
import io
import sys
import warnings
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

warnings.filterwarnings("ignore")
src, out = Path(sys.argv[1]), Path(sys.argv[2])
KEY = ["experiment_id", "student_id"]
PAIRS = ["Answer Only vs. Video Scaffolding", "Answer Only vs. Example", "Answer Only vs. Video Example",
         "Answer Only vs. Scaffolding", "Answer Only vs. Hint", "Text vs. Video"]
raw = zipfile.ZipFile(src / "experiment_dataset_2021-09-23.zip")


def member(exp, suffix):
    z = zipfile.ZipFile(io.BytesIO(raw.read(f"{exp}.zip")))
    return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(suffix))), low_memory=False)


d = pd.read_csv(src / "processed_experiment_data.csv")
prior = d.drop_duplicates(KEY).student_prior_average_correctness
d["pz"] = (d.student_prior_average_correctness - prior.mean()) / prior.std()
d = d[d.dependent_measure == "problems to mastery"].copy()
n_sb, n_ps = d.student_prior_started_skill_builder_count.fillna(0), d.student_prior_started_problem_set_count.fillna(0)
share = (d.student_prior_skill_builder_percent_completed.fillna(0) * n_sb
         + d.student_prior_problem_set_percent_completed.fillna(0) * n_ps) / (n_sb + n_ps).replace(0, np.nan)
d["tekun"] = (share - share.mean()) / share.std()
al, pl = [], []
for e in d.experiment_id.unique():
    a = member(e, "alogs.csv")[KEY + ["condition_problem_count"]]
    al.append(a.merge(member(e, "priors.csv")[["student_id", "class_id"]], on="student_id"))
    p = member(e, "plogs.csv")
    pl.append(p[p.problem_condition.str.contains("Control|Treatment", na=False) & p.scaffold_id.isna()])
d = d.merge(pd.concat(al), on=KEY).rename(columns={"condition_problem_count": "x", "assignment_completed": "done"})
d["cls"] = d.class_id.astype("category").cat.codes
pl = pd.concat(pl)
ao = d[d.independent_measure_pair.str.startswith("Answer Only vs")]
pool = ao.sort_values("condition", kind="stable").drop_duplicates(KEY).reset_index(drop=True)


def ols(q, y, rhs="condition", term="condition"):
    m = smf.ols(f"{y} ~ {rhs} + C(experiment_id)", q).fit(cov_type="cluster", cov_kwds={"groups": q.cls})
    return m.params[term], *m.conf_int().loc[term], m.pvalues[term]


# 1. Respons pertama: benar, salah, minta bantuan, atau tidak ada
first = pl.sort_values("assistments_reference_problem_log_id").drop_duplicates(KEY)[KEY + ["problem_id"]]
s = pd.concat([member(e, "slogs.csv") for e in pool.experiment_id.unique()])
s = s.sort_values("assistments_reference_action_log_id").merge(first, on=KEY + ["problem_id"])
JENIS = {"correct_response": "benar", "wrong_response": "salah", "answer_requested": "minta bantuan",
         "hint_requested": "minta bantuan", "scaffolding_requested": "minta bantuan"}
s = s[s.action.isin(JENIS)].drop_duplicates(KEY)
v = pool.merge(s[KEY + ["action"]], on=KEY, how="left")
v["jenis"] = v.action.map(JENIS).fillna("tidak ada")
v["dini"] = 100.0 * ((v.done == 0) & (v.x < 3))
rows = []
for j in ("benar", "salah", "minta bantuan", "tidak ada"):
    v["bagian"] = 100.0 * (v.jenis == j)
    q = v[v.jenis == j]
    for nama, w, y in (("persen siswa", v, "bagian"), ("berhenti dini", q, "dini")):
        g = w.groupby("condition")[y].mean()
        rows.append((j, nama, len(w), g[0], g[1], *ols(w, y)))
w = v[v.jenis.isin(["benar", "salah"])].assign(b=lambda u: (u.jenis == "salah").astype(int))
rows.append(("beda salah - benar", "berhenti dini", len(w), np.nan, np.nan, *ols(w, "dini", "condition*b", "condition:b")))
R = pd.DataFrame(rows, columns="jenis ukuran n kontrol bantuan beda bawah atas p".split())
R.to_csv(out / "respons_pertama_per_jenis.csv", index=False)
print(R.round(3).to_string())

# 2 dan 3. Bobot sensor dengan penyelesaian sebelumnya; efek ketuntasan per tahap
pl = pl.sort_values("start_time").drop_duplicates(KEY + ["problem_id"])
pl["t"] = pl.groupby(KEY).cumcount() + 1
pl["wrong"] = 1.0 - pl.correct.map({True: 1.0, False: 0.0}).fillna(0.0)
pl["cumwrong"] = pl.groupby(KEY).wrong.cumsum() / pl.t
pl[["wrong", "cumwrong"]] = pl.groupby(KEY)[["wrong", "cumwrong"]].shift(1)


def person_period(q):
    r = q.loc[q.index.repeat(q.x)].copy()
    r["t"] = r.groupby(level=0).cumcount() + 1
    r["master"] = ((r.t == r.x) & (r.done == 1)).astype(int)
    r["quit"] = ((r.t == r.x) & (r.done == 0)).astype(int)
    r = r.merge(pl[KEY + ["t", "wrong", "cumwrong"]], on=KEY + ["t"], how="left")
    r["strat"] = r.experiment_id + "_" + r.t.clip(upper=12).astype(str)
    return r


def drop_flat(r, y):
    m = r.groupby("strat")[y].transform("mean")
    return r[(m > 0) & (m < 1)]


def glm(f, r, w=None):
    r = r.reset_index(drop=True)
    if w is not None:
        return smf.gee(f, "cls", r, family=sm.families.Binomial(), weights=np.asarray(w),
                       cov_struct=sm.cov_struct.Independence()).fit()
    return smf.glm(f, r, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": r.cls})


def odds(m, term):
    return np.exp(m.params[term]), *np.exp(m.conf_int().loc[term]), m.pvalues[term]


rows = []
for name, q in ({"Semua bantuan vs hanya jawaban": pool} | {k: d[d.independent_measure_pair == k] for k in PAIRS}).items():
    r = person_period(q.reset_index(drop=True))
    h = drop_flat(drop_flat(r[r.master == 0], "quit").dropna(subset=["wrong"]), "quit").copy()
    h["p0"], h["pm"] = h.pz.fillna(0), h.pz.isna().astype(int)
    h["t0"], h["tm"] = h.tekun.fillna(0), h.tekun.isna().astype(int)
    num = glm("quit ~ condition + C(strat)", h).fittedvalues
    kosong = " + tm" if h.tm.any() and not (h.tm == h.pm).all() else ""
    for label, extra in (("bobot semula", ""), ("ditambah penyelesaian sebelumnya", " + condition*t0" + kosong)):
        den = glm("quit ~ condition*(wrong + cumwrong + p0) + pm + C(strat)" + extra, h)
        assert den.converged
        h["ratio"] = (1 - num.to_numpy()) / (1 - den.fittedvalues.to_numpy())
        rr = r.merge(h[KEY + ["condition", "t", "ratio"]], on=KEY + ["condition", "t"], how="left")
        rr["ratio"] = rr.ratio.fillna(1.0)
        rr["w"] = rr.groupby(KEY).ratio.cumprod() / rr.ratio
        rr["w"] = rr.w.clip(*rr.w.quantile([.01, .99]))
        rr = drop_flat(rr, "master")
        rows.append((name, label, *odds(glm("master ~ condition + C(strat)", rr, rr.w), "condition")))
    rows.append((name, "berhenti per SD penyelesaian sebelumnya", *odds(den, "t0")))
    rm = drop_flat(r, "master").copy()
    rm["dekat"], rm["lanjut"] = rm.condition * (rm.t <= 5), rm.condition * (rm.t > 5)
    m = glm("master ~ dekat + lanjut + C(strat)", rm)
    rows += [(name, "tuntas, soal 3-5", *odds(m, "dekat")), (name, "tuntas, soal 6 ke atas", *odds(m, "lanjut"))]
R = pd.DataFrame(rows, columns=["perbandingan", "uji", "OR", "ik_bawah", "ik_atas", "p"])
R.to_csv(out / "bobot_penyelesaian_dan_tahap.csv", index=False)
print(R.round(3).to_string())

# 4. Skor menurut teks, dengan dan tanpa batas 1
u = d.drop_duplicates(KEY)
print("selesai dengan kurang dari tiga soal:", ((u.done == 1) & (u.x < 3)).sum(), "dari", (u.done == 1).sum())
rows = []
for label, x in (("tanpa batas", u.x), ("dibatasi 1", u.x.clip(lower=3))):
    y = pd.Series(np.where(u.done == 1, np.sqrt(3 / x), 0.0), u.index)
    g = y.groupby(u.experiment_id)
    z = u[KEY].assign(y=(y - g.transform("mean")) / g.transform("std"))
    for name, q in ({"Semua bantuan vs hanya jawaban": pool} | {k: d[d.independent_measure_pair == k] for k in PAIRS}).items():
        rows.append((name, label, *ols(q.merge(z, on=KEY), "y")))
R = pd.DataFrame(rows, columns=["perbandingan", "skor", "efek", "bawah", "atas", "p"])
R.to_csv(out / "batas_skor_teks.csv", index=False)
print(R.round(4).to_string())

# 5. Audit 26 perbandingan menurut jenis ukuran, galat HC2 seperti pada uji_ketahanan.py
semua = pd.read_csv(src / "processed_experiment_data.csv")
ptm = semua.dependent_measure == "problems to mastery"
teks = u[KEY].assign(teks=z.y.to_numpy())
semua = semua.merge(teks, on=KEY, how="left")
semua["teks"] = semua.teks.where(ptm.to_numpy(), semua.normalized_student_learning)
rows = []
for name, g in semua.groupby("independent_measure_pair"):
    fe = " + C(experiment_id)" if g.experiment_id.nunique() > 1 else ""
    p = [smf.ols(f"{y} ~ condition{fe}", g).fit(cov_type="HC2").pvalues["condition"] for y in ("normalized_student_learning", "teks")]
    rows.append((name, "; ".join(sorted(g.dependent_measure.unique())), *p))
R = pd.DataFrame(rows, columns=["perbandingan", "ukuran", "p_rilis", "p_teks"])
for k in ("rilis", "teks"):
    R["q_" + k] = multipletests(R["p_" + k], method="fdr_bh")[1]
R.sort_values("p_rilis").to_csv(out / "audit_menurut_ukuran.csv", index=False)
print(R.sort_values("p_rilis").round(4).to_string())
