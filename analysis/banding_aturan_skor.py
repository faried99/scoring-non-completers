"""Bandingkan aturan skor untuk siswa yang tidak selesai (eksperimen problems to mastery).

Pakai: python banding_aturan_skor.py <folder data OSF 59shv> <folder hasil>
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

rows = []
for pair, q in pairs.items():
    fe = " + C(experiment_id)" if q.experiment_id.nunique() > 1 else ""
    for name in rules:
        w = q[q[name].notna()].rename(columns={name: "y"})
        kw = lambda f: dict(cov_type="cluster", cov_kwds={"groups": f.cls})
        a = smf.ols("y ~ condition" + fe, w).fit(**kw(w))
        wi = w[w.pz.notna()]
        b = smf.ols("y ~ condition*pz" + fe + (" + C(experiment_id):pz" if fe else ""), wi).fit(**kw(wi))
        rows.append((pair, name, len(w), a.params["condition"], a.bse["condition"], a.pvalues["condition"],
                     b.params["condition:pz"], b.bse["condition:pz"], b.pvalues["condition:pz"]))
    # Model hazard: tidak selesai = tersensor pada soal terakhir (asumsi: berhenti tidak terkait belajar).
    # Galat baku berbasis model, tidak dikelompokkan per kelas.
    a = PHReg(q.x, q[["condition"]], status=q.done, strata=q.experiment_id, ties="efron").fit()
    wi = q[q.pz.notna()].assign(i=lambda f: f.condition * f.pz)
    b = PHReg(wi.x, wi[["condition", "pz", "i"]], status=wi.done, strata=wi.experiment_id, ties="efron").fit()
    rows.append((pair, "9 Tersensor (log rasio hazard)", len(q), a.params[0], a.bse[0], a.pvalues[0],
                 b.params[2], b.bse[2], b.pvalues[2]))
res = pd.DataFrame(rows, columns=["perbandingan", "aturan", "n", "efek", "se", "p", "interaksi", "se_int", "p_int"])
# Koreksi Benjamini-Hochberg antar-enam perbandingan, terpisah untuk tiap aturan (gabungan tidak ikut)
six = res.perbandingan != "Semua bantuan vs hanya jawaban"
for p, q in [("p", "q"), ("p_int", "q_int")]:
    res.loc[six, q] = res[six].groupby("aturan")[p].transform(lambda v: multipletests(v, method="fdr_bh")[1])
res.to_csv(out / "banding_aturan_skor.csv", index=False)
print(res.round(3).to_string())


def lee(q, col="8 Hanya siswa yang selesai"):
    lo = hi = tot = 0
    for _, e in q.groupby("experiment_id"):
        t, c = e[e.condition == 1], e[e.condition == 0]
        yt, yc = np.sort(t[col].dropna()), np.sort(c[col].dropna())
        st, sc = len(yt) / len(t), len(yc) / len(c)
        if st >= sc:
            k = int(round(len(yt) * (1 - sc / st)))
            l, h = yt[:len(yt) - k].mean() - yc.mean(), yt[k:].mean() - yc.mean()
        else:
            k = int(round(len(yc) * (1 - st / sc)))
            l, h = yt.mean() - yc[k:].mean(), yt.mean() - yc[:len(yc) - k].mean()
        lo, hi, tot = lo + l * len(e), hi + h * len(e), tot + len(e)
    return lo / tot, hi / tot


rng = np.random.default_rng(2026)
print("\nLee bounds siswa yang selesai (SD), dengan IK bootstrap 95% untuk tiap batas")
for pair, q in pairs.items():
    est = lee(q)
    strata = [e.index.to_numpy() for _, e in q.groupby(["experiment_id", "condition"])]
    bs = np.array([lee(q.loc[np.concatenate([rng.choice(ix, len(ix)) for ix in strata])]) for _ in range(500)])
    print(pair, np.round(est, 3), "IK:", round(np.percentile(bs[:, 0], 2.5), 3), round(np.percentile(bs[:, 1], 97.5), 3))

# Hasil utama: tuntas dalam 10 soal, dalam poin persentase, dan kepekaan terhadap batas jumlah soal
main = []
for pair, q in pairs.items():
    fe = " + C(experiment_id)" if q.experiment_id.nunique() > 1 else ""
    for k in [4, 5, 6, 8, 10, 12, 15, 20]:
        w = q.assign(y=100.0 * ((q.done == 1) & (q.x <= k)))
        wi = w[w.pz.notna()]
        a = smf.ols("y ~ condition" + fe, w).fit(cov_type="cluster", cov_kwds={"groups": w.cls})
        b = smf.ols("y ~ condition*pz" + fe + (" + C(experiment_id):pz" if fe else ""), wi).fit(
            cov_type="cluster", cov_kwds={"groups": wi.cls})
        lo, hi = a.conf_int().loc["condition"]
        ilo, ihi = b.conf_int().loc["condition:pz"]
        main.append((pair, k, len(w), q.experiment_id.nunique(), w.y[w.condition == 0].mean(), a.params["condition"], lo, hi,
                     a.pvalues["condition"], b.params["condition:pz"], ilo, ihi, b.pvalues["condition:pz"]))
main = pd.DataFrame(main, columns=["perbandingan", "batas_soal", "n", "eksperimen", "persen_kontrol", "efek_pp", "ik_bawah", "ik_atas", "p",
                                   "interaksi_pp", "int_bawah", "int_atas", "p_int"])
main.to_csv(out / "hasil_utama_tuntas_k_soal.csv", index=False)
print("\nTuntas dalam 10 soal (poin persentase)")
print(main[main.batas_soal == 10].round(3).to_string())
print("\nKepekaan batas, p < 0,05 (belum dikoreksi):")
print(main[(main.p < .05) | (main.p_int < .05)].round(3).to_string())
