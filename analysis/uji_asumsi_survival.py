"""Uji asumsi analisis survival (siswa yang berhenti = tersensor) pada eksperimen problems to mastery.

Pakai: python uji_asumsi_survival.py <folder data OSF 59shv> <folder hasil>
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

warnings.filterwarnings("ignore", category=FutureWarning)
src, out = Path(sys.argv[1]), Path(sys.argv[2])
KEY = ["experiment_id", "student_id"]
PAIRS = ["Answer Only vs. Video Scaffolding", "Answer Only vs. Example", "Answer Only vs. Video Example",
         "Answer Only vs. Scaffolding", "Answer Only vs. Hint", "Text vs. Video"]
d = pd.read_csv(src / "processed_experiment_data.csv")
prior = d.drop_duplicates(KEY).student_prior_average_correctness
d["pz"] = (d.student_prior_average_correctness - prior.mean()) / prior.std()
d = d[(d.dependent_measure == "problems to mastery")].copy()
keep = d.independent_measure_pair.isin(PAIRS) | d.independent_measure_pair.str.startswith("Answer Only vs")
d = d[keep]
raw = zipfile.ZipFile(src / "experiment_dataset_2021-09-23.zip")


def member(exp, suffix):
    z = zipfile.ZipFile(io.BytesIO(raw.read(f"{exp}.zip")))
    return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(suffix))), low_memory=False)


al, pl = [], []
for e in d.experiment_id.unique():
    a = member(e, "alogs.csv")[KEY + ["condition_problem_count"]]
    al.append(a.merge(member(e, "priors.csv")[["student_id", "class_id"]], on="student_id"))
    p = member(e, "plogs.csv")
    p = p[p.problem_condition.str.contains("Control|Treatment", na=False) & p.scaffold_id.isna()]
    p = p.sort_values("start_time").drop_duplicates(["student_id", "problem_id"])
    p["t"] = p.groupby("student_id").cumcount() + 1
    pl.append(p[KEY + ["t", "correct"]])
d = d.merge(pd.concat(al), on=KEY).rename(columns={"condition_problem_count": "x", "assignment_completed": "done"})
d["cls"] = d.class_id.astype("category").cat.codes
pl = pd.concat(pl)
n_log = pl.groupby(KEY).t.max().rename("n_log").reset_index()
chk = d.drop_duplicates(KEY).merge(n_log, on=KEY, how="left")
print("Jumlah soal di log per soal = condition_problem_count:", round((chk.n_log == chk.x).mean(), 4), "dari", len(chk))
print("Soal saat tuntas, persentil:", chk[chk.done == 1].x.quantile([0, .01, .05, .5, .9, .99, 1]).tolist())

# Riwayat memakai soal sebelumnya, karena soal terakhir siswa yang berhenti sering belum dijawab
last = pl.merge(chk[KEY + ["x", "done"]], left_on=KEY + ["t"], right_on=KEY + ["x"])
print("Soal terakhir belum dijawab: berhenti %.3f, tuntas %.3f" % tuple(last.correct.isna().groupby(last.done).mean()[[0, 1]]))
pl = pl.sort_values(KEY + ["t"])
pl["wrong"] = 1.0 - pl.correct.map({True: 1.0, False: 0.0}).fillna(0.0)
pl["cumwrong"] = pl.groupby(KEY).wrong.cumsum() / pl.t
pl[["wrong", "cumwrong"]] = pl.groupby(KEY)[["wrong", "cumwrong"]].shift(1)
end = pl.merge(chk.loc[chk.done == 1, KEY + ["x"]], left_on=KEY + ["t"], right_on=KEY + ["x"])
print("Siswa tuntas yang soal sebelum terakhirnya benar: %.4f" % (1 - end.wrong.mean()))


def person_period(q):
    r = q.loc[q.index.repeat(q.x)].copy()
    r["t"] = r.groupby(level=0).cumcount() + 1
    r["master"] = ((r.t == r.x) & (r.done == 1)).astype(int)
    r["quit"] = ((r.t == r.x) & (r.done == 0)).astype(int)
    r = r.merge(pl[KEY + ["t", "wrong", "cumwrong"]], on=KEY + ["t"], how="left")
    r["tb"] = r.t.clip(upper=12)
    r["strat"] = r.experiment_id + "_" + r.tb.astype(str)
    return r


def glm(f, r, w=None):
    r = r.reset_index(drop=True)
    if w is not None:
        return smf.gee(f, "cls", r, family=sm.families.Binomial(), weights=np.asarray(w),
                       cov_struct=sm.cov_struct.Independence()).fit()
    return smf.glm(f, r, family=sm.families.Binomial()).fit(cov_type="cluster", cov_kwds={"groups": r.cls})


def drop_flat(r, y):
    """Buang strata yang semua barisnya 0 atau semua 1 (tidak memberi informasi)."""
    m = r.groupby("strat")[y].transform("mean")
    return r[(m > 0) & (m < 1)]


def show(name, m, term):
    lo, hi = m.conf_int().loc[term]
    print(f"  {name}: OR {np.exp(m.params[term]):.2f} ({np.exp(lo):.2f} sampai {np.exp(hi):.2f}), p={m.pvalues[term]:.4f}")
    return np.exp(m.params[term]), np.exp(lo), np.exp(hi), m.pvalues[term]


ao = d[d.independent_measure_pair.str.startswith("Answer Only vs")]
sets = {"Semua bantuan vs hanya jawaban": ao.sort_values("condition", kind="stable").drop_duplicates(KEY)}
sets |= {k: d[d.independent_measure_pair == k] for k in PAIRS}
rows = []
for name, q in sets.items():
    print("\n==", name, len(q))
    r = person_period(q.reset_index(drop=True))
    rm = drop_flat(r[r.t >= r.groupby("experiment_id").t.transform("min")], "master").copy()
    rq = drop_flat(r[r.master == 0], "quit").copy()
    h = rq.dropna(subset=["wrong"]).copy()
    # 1. Efek pada tiap kejadian
    m1 = show("tuntas", glm("master ~ condition + C(strat)", rm), "condition")
    m2 = show("berhenti", glm("quit ~ condition + C(strat)", rq), "condition")
    # 2. Hazard proporsional: apakah efek pada ketuntasan berubah menurut nomor soal
    rm["lt"] = np.log(rm.t) - np.log(5)
    m3 = show("tuntas x log(nomor soal)", glm("master ~ condition + condition:lt + C(strat)", rm), "condition:lt")
    # 3. Apakah jawaban pada soal sebelumnya meramalkan berhenti
    h = drop_flat(h, "quit").copy()
    print("  berhenti per soal: sebelumnya salah %.3f, benar %.3f" % tuple(h.groupby("wrong").quit.mean()[[1, 0]]))
    m4 = show("berhenti | soal sebelumnya salah", glm("quit ~ wrong + condition + C(strat)", h), "wrong")
    # 4. Bobot sensor terbalik (IPCW) dari riwayat jawaban dan kemampuan awal
    h["p0"] = h.pz.fillna(0)
    h["pm"] = h.pz.isna().astype(int)
    den = glm("quit ~ condition*(wrong + cumwrong + p0) + pm + C(strat)", h).fittedvalues
    num = glm("quit ~ condition + C(strat)", h).fittedvalues
    h["ratio"] = (1 - num.to_numpy()) / (1 - den.to_numpy())
    rr = r.merge(h[KEY + ["condition", "t", "ratio"]], on=KEY + ["condition", "t"], how="left")
    rr["ratio"] = rr.ratio.fillna(1.0)
    rr["w"] = rr.groupby(KEY).ratio.cumprod() / rr.ratio
    lo, hi = rr.w.quantile([.01, .99])
    rr["w"] = rr.w.clip(lo, hi)
    rr = drop_flat(rr, "master")
    print("  bobot: rata-rata %.2f, min %.2f, maks %.2f" % (rr.w.mean(), rr.w.min(), rr.w.max()))
    m6 = show("tuntas, IPCW", glm("master ~ condition + C(strat)", rr, rr.w), "condition")
    rows += [(name, k, *v) for k, v in [("tuntas", m1), ("berhenti", m2), ("tuntas x log soal", m3),
                                       ("berhenti bila soal sebelumnya salah", m4), ("tuntas IPCW", m6)]]
pd.DataFrame(rows, columns=["perbandingan", "uji", "OR", "ik_bawah", "ik_atas", "p"]).to_csv(
    out / "uji_asumsi_survival.csv", index=False)


# 5. Titik balik: peluang tuntas siswa yang berhenti = delta x peluang siswa yang bertahan (1 = tersensor, 0 = tidak tuntas)
K, DELTAS = 10, [0, .1, .2, .3, .4, .5, .6, .7, .8, .9, 1.0]


def tipping(x, done, cond, ex, w):
    """Selisih peluang tuntas dalam K soal, rata-rata tertimbang antareksperimen; w = jumlah salinan siswa."""
    est, tot = np.zeros(len(DELTAS)), 0.0
    for e in np.unique(ex):
        prob, size = [], []
        for c in (0, 1):
            s = (ex == e) & (cond == c)
            xs, ds, ws = x[s], done[s], w[s]
            at = np.array([ws[xs >= t].sum() for t in range(1, K + 1)])
            ev = np.array([ws[(xs == t) & (ds == 1)].sum() for t in range(1, K + 1)])
            hz = np.divide(ev, at, out=np.zeros(K), where=at > 0)
            res = []
            for dl in DELTAS:
                surv = np.append(np.cumprod((1 - dl * hz)[::-1])[::-1], 1.0)
                later = 1 - surv[np.minimum(xs, K)]
                res.append(np.average(np.where(ds == 1, xs <= K, np.where(xs < K, later, 0.0)), weights=ws))
            prob.append(res)
            size.append(ws.sum())
        v = size[0] * size[1] / (size[0] + size[1])
        est, tot = est + v * (np.array(prob[1]) - np.array(prob[0])), tot + v
    return 100 * est / tot


rng = np.random.default_rng(2026)
tip = []
print("\nTitik balik, selisih tuntas dalam 10 soal (poin persentase, IK bootstrap per kelas)")
for name, q in sets.items():
    x, dn, c, ex = q.x.to_numpy().astype(int), q.done.to_numpy(), q.condition.to_numpy(), q.experiment_id.to_numpy()
    _, cl = np.unique(q.cls.to_numpy(), return_inverse=True)
    est = tipping(x, dn, c, ex, np.ones(len(q)))
    bs = []
    while len(bs) < 1000:
        w = np.bincount(rng.integers(0, cl.max() + 1, cl.max() + 1), minlength=cl.max() + 1)[cl].astype(float)
        if all(w[(ex == e) & (c == k)].sum() > 0 for e in np.unique(ex) for k in (0, 1)):
            bs.append(tipping(x, dn, c, ex, w))
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    print(name, "kelas:", cl.max() + 1)
    print("  " + "; ".join(f"{dl:g}: {a:.1f} ({b:.1f}, {u:.1f})" for dl, a, b, u in zip(DELTAS, est, lo, hi)))
    tip += [(name, dl, a, b, u) for dl, a, b, u in zip(DELTAS, est, lo, hi)]
pd.DataFrame(tip, columns=["perbandingan", "delta", "efek_pp", "ik_bawah", "ik_atas"]).to_csv(
    out / "titik_balik_survival.csv", index=False)
