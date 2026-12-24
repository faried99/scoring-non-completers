"""Kepekaan pembagian efek terhadap batas berhenti dini, beda efek antareksperimen, dan apa yang diukur tuntas dalam 10 soal.
Semua analisis eksploratif.

Pakai: python kepekaan_batas_dan_eksperimen.py <folder data OSF 59shv> <folder hasil>
"""
import io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy import stats

src, out = Path(sys.argv[1]), Path(sys.argv[2])
KEY = ["experiment_id", "student_id"]
Z = zipfile.ZipFile(src / "59shv-osfstorage-archive.zip")
raw = zipfile.ZipFile(io.BytesIO(Z.read(next(n for n in Z.namelist() if n.endswith("experiment_dataset_2021-09-23.zip")))))

def member(e, s):
    z = zipfile.ZipFile(io.BytesIO(raw.read(f"{e}.zip")))
    return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(s))), low_memory=False)

D = pd.read_csv(src / "processed_experiment_data.csv").rename(columns={"normalized_student_learning": "rel", "assignment_completed": "done", "student_prior_average_correctness": "K"})
D = D[D.dependent_measure == "problems to mastery"]
A = pd.concat([member(e, "alogs.csv").drop_duplicates(KEY)[KEY + ["condition_problem_count"]]
               .merge(member(e, "priors.csv").drop_duplicates("student_id")[["student_id", "class_id"]], on="student_id") for e in D.experiment_id.unique()])
D = D.merge(A, on=KEY).rename(columns={"condition_problem_count": "x"})
D["cls"] = D.class_id.astype("category").cat.codes
D["m10"] = ((D.done == 1) & (D.x <= 10)).astype(float)
semua = D.drop_duplicates(KEY).copy()
for r in ("rel", "m10"): semua["z_" + r] = semua.groupby("experiment_id")[r].transform(lambda s: (s - s.mean()) / s.std())
D = D.merge(semua[KEY + ["z_rel", "z_m10"]], on=KEY)
pool = D[D.independent_measure_pair.str.startswith("Answer Only vs")].sort_values("condition", kind="stable").drop_duplicates(KEY).reset_index(drop=True)

# 1. Pembagian efek skor rilis: siapa yang berhenti dan kapan, lawan skor di dalam kelompok
e, T, y = pool.experiment_id.astype("category").cat.codes.values, pool.condition.values.astype(int), pool.rel.values
c = pool.cls.astype("category").cat.codes.values; nk = c.max() + 1; B = 2000

def uraian(g, G, w):
    i = (e * 2 + T) * G + g; m = e.max() + 1
    n = np.bincount(i, w, m * 2 * G).reshape(m, 2, G); s = np.bincount(i, w * y, m * 2 * G).reshape(m, 2, G)
    N = n.sum(2); ok = (N > 0).all(1); n, s, N = n[ok], s[ok], N[ok]
    p = n / N[:, :, None]
    with np.errstate(all="ignore"): mu = s / n
    mu = np.where(n > 0, mu, mu[:, ::-1]); mu = np.where(np.isnan(mu), 0, mu)
    v = N[:, 0] * N[:, 1] / N.sum(1); v = v / v.sum()
    susun = v @ ((p[:, 1] - p[:, 0]) * mu.mean(1)).sum(1); skor = v @ (p.mean(1) * (mu[:, 1] - mu[:, 0]))
    return np.r_[susun + skor.sum(), susun, skor[-1]]

rows = []
for batas in (0, 2, 3, 4, 5):
    g, G = (np.where(pool.done == 1, 1, 0), 2) if batas == 0 else (np.where(pool.done == 1, 2, np.where(pool.x < batas, 0, 1)), 3)
    rng = np.random.default_rng(7); a = uraian(g, G, np.ones(len(y)))
    b = np.array([uraian(g, G, np.bincount(rng.integers(0, nk, nk), minlength=nk)[c].astype(float)) for _ in range(B)])
    for nama, k in (("berhenti", 1), ("selesai", 2)):
        rows.append((batas, nama, a[k], *np.percentile(b[:, k], [2.5, 97.5]), 100 * a[k] / a[0], *np.percentile(100 * b[:, k] / b[:, 0], [2.5, 97.5])))
R = pd.DataFrame(rows, columns=["batas_soal", "bagian", "efek", "bawah", "atas", "persen", "persen_bawah", "persen_atas"])
R.to_csv(out / "kepekaan_batas_dini.csv", index=False); print(R.round(3).to_string())

# 2. Beda efek antareksperimen: Q Cochran, rata-rata efek acak REML dengan galat Hartung-Knapp
def reml(b, v):
    t2 = 0.0
    for _ in range(500):
        w = 1 / (v + t2); m = (w * b).sum() / w.sum()
        baru = max(0, (w**2 * ((b - m)**2 - v)).sum() / (w**2).sum() + 1 / w.sum())
        if abs(baru - t2) < 1e-10: break
        t2 = baru
    w = 1 / (v + t2); m = (w * b).sum() / w.sum(); k = len(b)
    return t2, m, 1 / w.sum()**.5, (max(1, (w * (b - m)**2).sum() / (k - 1)) / w.sum())**.5

rows, satu = [], []
for r in ("z_rel", "z_m10"):
    est = []
    for x_, q in pool.groupby("experiment_id"):
        m = smf.ols(f"{r} ~ condition", q).fit(cov_type="cluster", cov_kwds={"groups": q.cls}); h = smf.ols(f"{r} ~ condition", q).fit(cov_type="HC2")
        est.append((m.params["condition"], m.bse["condition"]**2, h.bse["condition"]**2)); satu.append((r, x_, len(q), q.cls.nunique(), est[-1][0], m.bse["condition"], h.bse["condition"]))
    est = np.array(est); b = est[:, 0]; k = len(b)
    m = smf.ols(f"{r} ~ condition + C(experiment_id)", pool).fit(cov_type="cluster", cov_kwds={"groups": pool.cls})
    for galat, v in (("kelas", est[:, 1]), ("HC2", est[:, 2])):
        w = 1 / v; Q = (w * (b - (w * b).sum() / w.sum())**2).sum(); t2, mu, se, hk = reml(b, v); t = stats.t.ppf(.975, k - 1)
        rows.append((r, galat, m.params["condition"], *m.conf_int().loc["condition"], Q, stats.chi2.sf(Q, k - 1), t2**.5, mu, mu - 1.96 * se, mu + 1.96 * se, mu - t * hk, mu + t * hk, b.min(), b.max()))
H = pd.DataFrame(rows, columns="skor galat gabungan bawah atas Q p_beda tau acak acak_bawah acak_atas hk_bawah hk_atas terkecil terbesar".split())
H.to_csv(out / "beda_antareksperimen.csv", index=False); print(H.round(4).to_string())
S = pd.DataFrame(satu, columns="skor eksperimen n kelas efek se_kelas se_hc2".split()); S.to_csv(out / "efek_per_eksperimen.csv", index=False); print(S.round(3).to_string())

# 3. Tuntas dalam 10 soal terhadap kemampuan awal dan kebiasaan menyelesaikan tugas sebelumnya
q = semua.copy()
a_, b_ = q.student_prior_started_skill_builder_count.fillna(0), q.student_prior_started_problem_set_count.fillna(0)
P = (q.student_prior_skill_builder_percent_completed.fillna(0) * a_ + q.student_prior_problem_set_percent_completed.fillna(0) * b_) / (a_ + b_).replace(0, np.nan)
q["mampu"], q["tekun"] = (q.K - q.K.mean()) / q.K.std(), (P - P.mean()) / P.std(); q["y"] = 100 * q.m10; u = q.dropna(subset=["mampu", "tekun"])
m = smf.ols("y ~ mampu + tekun + C(experiment_id)", u).fit(cov_type="cluster", cov_kwds={"groups": u.cls}); ci = m.conf_int()
rows = [(k, len(u), m.params[k], *ci.loc[k], m.pvalues[k]) for k in ("mampu", "tekun")]
n = q[q.m10 == 0]; rows += [("tidak tuntas dalam 10", len(n), np.nan, np.nan, np.nan, np.nan), ("berhenti sebelum soal ke-10", ((n.done == 0) & (n.x < 10)).sum(), np.nan, np.nan, np.nan, np.nan)]
V = pd.DataFrame(rows, columns=["ukuran", "n", "poin_per_sd", "bawah", "atas", "p"]); V.to_csv(out / "tuntas_dan_ketekunan.csv", index=False); print(V.round(4).to_string())
print("korelasi", u.mampu.corr(u.tekun), "kelas", q.cls.nunique(), pool.cls.nunique())
