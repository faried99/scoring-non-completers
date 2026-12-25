"""Uraian efek menurut saat berhenti, jawaban pertama, dan eksperimen dengan ukuran posttest. Semua analisis eksploratif.

Pakai: python dekomposisi_dan_posttest.py <folder data OSF 59shv> <folder hasil>
"""
import io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

src, out = Path(sys.argv[1]), Path(sys.argv[2])
KEY = ["experiment_id", "student_id"]
Z = zipfile.ZipFile(src / "59shv-osfstorage-archive.zip")
raw = zipfile.ZipFile(io.BytesIO(Z.read(next(n for n in Z.namelist() if n.endswith("experiment_dataset_2021-09-23.zip")))))
D = pd.read_csv(src / "processed_experiment_data.csv").rename(columns={"normalized_student_learning": "rel", "assignment_completed": "done"})

def member(e, s):
    z = zipfile.ZipFile(io.BytesIO(raw.read(f"{e}.zip")))
    return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(s))), low_memory=False)

E = D[D.dependent_measure.isin(["problems to mastery", "posttest"])].experiment_id.unique()
A = pd.concat([member(e, "alogs.csv").drop_duplicates(KEY)[KEY + ["condition_problem_count", "posttest_problem_count"]]
               .merge(member(e, "priors.csv").drop_duplicates("student_id")[["student_id", "class_id"]], on="student_id") for e in E])
D = D.merge(A, on=KEY).rename(columns={"condition_problem_count": "x"})
D["cls"] = D.class_id.astype("category").cat.codes
B, rng = 1000, np.random.default_rng(7)

def ols(q, y, rhs="condition"):
    q = q.assign(y=np.asarray(y, float)); q = q[q.y.notna()]
    fe = " + C(experiment_id)" if q.experiment_id.nunique() > 1 else ""
    m = smf.ols(f"y ~ {rhs}{fe}", q).fit(cov_type="cluster", cov_kwds={"groups": q.cls})
    t = rhs.replace("*", ":") if "*" in rhs else "condition"
    return m.params[t], *m.conf_int().loc[t], m.pvalues[t]

def uraian(e, T, y, g, G, w=None):
    """Efek = perubahan susunan kelompok + perubahan skor dalam tiap kelompok, bobot eksperimen sama dengan OLS."""
    w = np.ones(len(y)) if w is None else w
    i = (e * 2 + T) * G + g; m = e.max() + 1
    n = np.bincount(i, w, m * 2 * G).reshape(m, 2, G); s = np.bincount(i, w * y, m * 2 * G).reshape(m, 2, G)
    N = n.sum(2); ok = (N > 0).all(1); n, s, N = n[ok], s[ok], N[ok]
    p = n / N[:, :, None]
    with np.errstate(all="ignore"): mu = s / n
    mu = np.where(n > 0, mu, mu[:, ::-1]); mu = np.where(np.isnan(mu), 0, mu)
    v = N[:, 0] * N[:, 1] / N.sum(1); v = v / v.sum()
    rata = mu.mean(1); acuan = (p.mean(1) * rata).sum(1, keepdims=True)
    susun = (p[:, 1] - p[:, 0]) * (rata - acuan)
    skor = p.mean(1) * (mu[:, 1] - mu[:, 0])
    return np.r_[v @ (susun.sum(1) + skor.sum(1)), v @ susun.sum(1), v @ skor.sum(1), v @ susun, v @ skor]

def dengan_ci(q, y, g, G):
    e, T = q.experiment_id.astype("category").cat.codes.values, q.condition.values
    c = q.cls.astype("category").cat.codes.values; C = c.max() + 1
    a = uraian(e, T, y, g, G)
    b = np.array([uraian(e, T, y, g, G, np.bincount(rng.integers(0, C, C), minlength=C)[c].astype(float)) for _ in range(B)])
    return a, np.percentile(b, 2.5, 0), np.percentile(b, 97.5, 0)

# 1. Problems to mastery: berhenti sebelum soal ke-3, berhenti kemudian, selesai
P6 = ["Answer Only vs. Video Scaffolding", "Answer Only vs. Example", "Answer Only vs. Video Example", "Answer Only vs. Scaffolding", "Answer Only vs. Hint", "Text vs. Video"]
d = D[D.dependent_measure == "problems to mastery"].copy()
d["g"] = np.where(d.done == 1, 2, np.where(d.x < 3, 0, 1))
s = d.drop_duplicates(KEY); a0 = pd.Series(np.where(s.done == 1, np.sqrt(3 / s.x), 0), s.index); h = a0.groupby(s.experiment_id)
d = d.merge(s[KEY].assign(art=(a0 - h.transform("mean")) / h.transform("std")), on=KEY)
ao = d[d.independent_measure_pair.str.startswith("Answer Only vs")]
pool = ao.sort_values("condition", kind="stable").drop_duplicates(KEY).reset_index(drop=True)
nama = ["efek", "susunan", "skor", "susunan_dini", "susunan_kemudian", "susunan_selesai", "skor_dini", "skor_kemudian", "skor_selesai"]
rows = []
for k, q in ({"Pooled": pool} | {k: d[d.independent_measure_pair == k] for k in P6}).items():
    for r, y in (("Released score", q.rel.values), ("Article text, 0", q.art.values)):
        a, lo, hi = dengan_ci(q, y, q.g.values, 3)
        assert abs(a[0] - ols(q, y)[0]) < 1e-8
        rows += [(k, r, n, *t) for n, *t in zip(nama, a, lo, hi)]
pd.DataFrame(rows, columns=["perbandingan", "aturan", "bagian", "nilai", "bawah", "atas"]).to_csv(out / "dekomposisi_efek.csv", index=False)
print(pd.DataFrame(rows).round(3).head(18).to_string())
sg = d.drop_duplicates(KEY).groupby("g").rel.agg(["size", "mean"]); print(sg)

# 2. Jawaban pertama pada soal pertama; jawaban_pertama_dan_bobot.py memisahkan jawaban salah dari permintaan bantuan
L = pd.concat([member(e, "plogs.csv") for e in pool.experiment_id.unique()])
# Soal pembuka (problem_condition Unknown) bukan bagian eksperimen
L = L[L.scaffold_id.isna() & L.problem_condition.str.contains("Control|Treatment")].sort_values("assistments_reference_problem_log_id")
f = L.drop_duplicates(KEY)[KEY + ["correct", "problem_condition"]]
f["awal"] = f.correct.map(lambda v: "tidak menjawab" if pd.isna(v) else ("benar" if str(v) == "True" else "salah atau minta bantuan"))
v = pool.merge(f, on=KEY, how="left"); print(v.awal.isna().sum(), "tanpa log"); print(pd.crosstab(v.condition, v.problem_condition))
v["satu"], v["dini"] = 100. * ((v.done == 0) & (v.x < 2)), 100. * (v.g == 0)
v["salah"], v["kosong"] = 100. * (v.awal != "benar"), 100. * (v.awal == "tidak menjawab")
rows = [("semua", y, len(v), v[y][v.condition == 0].mean(), v[y][v.condition == 1].mean(), *ols(v, v[y])) for y in ("salah", "kosong", "satu", "dini")]
for t, u in v.groupby("awal"):
    if t != "tidak menjawab":
        rows += [(t, y, len(u), u[y][u.condition == 0].mean(), u[y][u.condition == 1].mean(), *ols(u, u[y])) for y in ("satu", "dini")]
w = v[v.awal != "tidak menjawab"].assign(bukan=lambda x: (x.awal != "benar").astype(int))
rows += [("beda salah - benar", y, len(w), np.nan, np.nan, *ols(w, w[y], "condition*bukan")) for y in ("satu", "dini")]
F = pd.DataFrame(rows, columns=["kelompok", "ukuran", "n", "kontrol", "bantuan", "beda", "bawah", "atas", "p"]); F.to_csv(out / "jawaban_pertama.csv", index=False); print(F.round(3).to_string())

# 3. Eksperimen dengan ukuran posttest: siswa yang tidak sampai ke posttest diberi skor terendah
t = D[D.dependent_measure == "posttest"].copy(); t["ada"] = t.posttest_problem_count.notna()
u = t.drop_duplicates(KEY)
print(len(u), u.experiment_id.nunique(), "tidak sampai posttest", (~u.ada).sum(), 100 * (~u.ada).mean(), "tidak selesai", 100 * (1 - u.done.mean()))
print("skor terendah pada semua yang tidak sampai:", all(abs(q.rel[~q.ada] - q.rel.min()).max() < 1e-9 for _, q in u.groupby("experiment_id")))
rows = []
for k, q in t.groupby("independent_measure_pair"):
    q = q.reset_index(drop=True); a, lo, hi = dengan_ci(q, q.rel.values, q.ada.values.astype(int), 2)
    r1, r2, r3 = ols(q, q.rel), ols(q, q.rel.where(q.ada)), ols(q, 100. * q.ada)
    assert abs(a[0] - r1[0]) < 1e-8
    rows.append((k, q.experiment_id.nunique(), len(q), 100 * q.ada[q.condition == 0].mean(), 100 * q.ada[q.condition == 1].mean(), *r3, *r1, *r2, a[1], lo[1], hi[1], a[2], lo[2], hi[2]))
K = "perbandingan eksperimen n ada_kontrol ada_bantuan".split() + [f"{m}{z}" for m in ("ada", "rilis", "hadir") for z in ("", "_bawah", "_atas", "_p")] + [f"{m}{z}" for m in ("susunan", "skor") for z in ("", "_bawah", "_atas")]
R = pd.DataFrame(rows, columns=K)
for m in ("ada", "rilis", "hadir"): R[m + "_q"] = multipletests(R[m + "_p"], method="fdr_bh")[1]
R.to_csv(out / "eksperimen_posttest.csv", index=False)
print(R[["perbandingan", "n", "ada", "ada_q", "rilis", "rilis_p", "rilis_q", "hadir", "hadir_q", "susunan", "susunan_bawah", "susunan_atas", "skor", "skor_bawah", "skor_atas"]].round(3).to_string())
