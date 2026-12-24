"""Pembagian efek skor rilis menurut kemampuan awal, soal yang tidak terhitung pada eksperimen adaptif, dan peta eksperimen ke perbandingan.
Semua analisis eksploratif.

Pakai: python uraian_kemampuan_awal.py <folder data OSF 59shv> <folder hasil>
"""
import io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulasi_aturan_skor as S
from simulasi_kepekaan import SALAH

src, out = Path(sys.argv[1]), Path(sys.argv[2])
KEY = ["experiment_id", "student_id"]
Z = zipfile.ZipFile(src / "59shv-osfstorage-archive.zip")
raw = zipfile.ZipFile(io.BytesIO(Z.read(next(n for n in Z.namelist() if n.endswith("experiment_dataset_2021-09-23.zip")))))
D = pd.read_csv(src / "processed_experiment_data.csv").rename(columns={"normalized_student_learning": "rel", "assignment_completed": "done"})
awal = D.drop_duplicates(KEY).student_prior_average_correctness
D["pz"] = (D.student_prior_average_correctness - awal.mean()) / awal.std()
D = D[D.dependent_measure == "problems to mastery"]

def member(e, s):
    z = zipfile.ZipFile(io.BytesIO(raw.read(f"{e}.zip")))
    return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(s))), low_memory=False)

A = pd.concat([member(e, "alogs.csv").drop_duplicates(KEY)[KEY + ["condition_problem_count"]]
               .merge(member(e, "priors.csv").drop_duplicates("student_id")[["student_id", "class_id"]], on="student_id") for e in D.experiment_id.unique()])
D = D.merge(A, on=KEY).rename(columns={"condition_problem_count": "x"})
D["cls"] = D.class_id.astype("category").cat.codes
D["g"] = np.where(D.done == 1, 2, np.where(D.x < 3, 0, 1))
pool = D[D.independent_measure_pair.str.startswith("Answer Only vs")].sort_values("condition", kind="stable").drop_duplicates(KEY)

def uraian(e, T, y, g, w, G=3):
    """Bagian susunan, bagian skor, bagian skor siswa selesai, tambahan berhenti dini, dan jarak skor siswa berhenti dini dari siswa lain."""
    m = e.max() + 1; i = (e * 2 + T) * G + g
    n = np.bincount(i, w, m * 2 * G).reshape(m, 2, G); s = np.bincount(i, w * y, m * 2 * G).reshape(m, 2, G)
    N = n.sum(2); ok = (N > 0).all(1); n, s, N = n[ok], s[ok], N[ok]; p = n / N[:, :, None]
    with np.errstate(all="ignore"): mu = s / n
    mu = np.where(n > 0, mu, mu[:, ::-1]); mu = np.where(np.isnan(mu), 0, mu)
    v = N[:, 0] * N[:, 1] / N.sum(1); v = v / v.sum()
    susun = v @ ((p[:, 1] - p[:, 0]) * mu.mean(1)).sum(1); skor = v @ (p.mean(1) * (mu[:, 1] - mu[:, 0]))
    d = g == 0; jarak = np.average(y[d], weights=w[d]) - np.average(y[~d], weights=w[~d]) if w[d].sum() else np.nan
    return np.r_[susun + skor.sum(), susun, skor.sum(), skor[2], 100 * (v @ (p[:, 1, 0] - p[:, 0, 0])), jarak]

BAGIAN = ["efek", "susunan", "skor", "skor_selesai", "tambahan_dini", "jarak_dini"]
def per_sepertiga(e, T, y, g, t, w):
    a = np.array([uraian(e[t == k], T[t == k], y[t == k], g[t == k], w[t == k]) for k in range(3)])
    return np.vstack([a, a[0] - a[2]])

# 1. Data: interval dari 2.000 sampel bootstrap kelas
q = pool[pool.pz.notna()].reset_index(drop=True)
e, T, y, g = q.experiment_id.astype("category").cat.codes.values, q.condition.values.astype(int), q.rel.values, q.g.values
t = pd.qcut(q.student_prior_average_correctness, 3, labels=False).values
c = q.cls.astype("category").cat.codes.values; nk = c.max() + 1; rng = np.random.default_rng(7)
a = per_sepertiga(e, T, y, g, t, np.ones(len(q)))
b = np.array([per_sepertiga(e, T, y, g, t, np.bincount(rng.integers(0, nk, nk), minlength=nk)[c].astype(float)) for _ in range(2000)])
lo, hi = np.nanpercentile(b, [2.5, 97.5], 0)
NM = ["rendah", "tengah", "tinggi", "rendah - tinggi"]
n = [int((t == k).sum()) for k in range(3)] + [len(q)]
rows = [("data", NM[i], n[i], BAGIAN[j], a[i, j], lo[i, j], hi[i, j]) for i in range(4) for j in range(6)]
for k in range(3):
    u = q[t == k]; m = smf.ols("rel ~ condition + C(experiment_id)", u).fit()
    assert abs(m.params["condition"] - a[k, 0]) < 1e-8

# 2. Simulasi dengan pembagian yang sama, 200.000 siswa per kondisi
for nama, salah in (("simulasi, hanya berhenti", None), ("simulasi, hanya setelah salah", SALAH)):
    N = 200_000; r2 = np.random.default_rng(99); TT = np.repeat([0, 1], N); K = r2.standard_normal(2 * N)
    x, d = S.simulate(2 * N, r2, S.P, TT, K, 0.0, 1, salah); lx = -np.log(x); ys = (lx - lx.mean()) / lx.std()
    s = per_sepertiga(np.zeros(2 * N, int), TT, ys, np.where(d, 2, np.where(x < 3, 0, 1)), pd.qcut(K, 3, labels=False), np.ones(2 * N))
    rows += [(nama, NM[i], np.nan, BAGIAN[j], s[i, j], np.nan, np.nan) for i in range(4) for j in range(6)]
H = pd.DataFrame(rows, columns="sumber sepertiga n bagian nilai bawah atas".split()); H.to_csv(out / "uraian_kemampuan_awal.csv", index=False)
print(H.pivot_table(index=["sumber", "sepertiga"], columns="bagian", values="nilai", sort=False)[BAGIAN].round(3).to_string())
print(H[H.sumber == "data"].round(3).to_string())

# 3. Interaksi model (2) dibagi: rata-rata kelompok saja, lalu sisanya di dalam kelompok
q["antar"] = q.groupby(["experiment_id", "g"]).rel.transform("mean"); q["dalam"] = q.rel - q.antar; rows = []
for k in ("rel", "antar", "dalam"):
    m = smf.ols(f"{k} ~ condition*pz + C(experiment_id) + C(experiment_id):pz", q).fit(cov_type="cluster", cov_kwds={"groups": q.cls})
    rows.append((k, m.params["condition:pz"], *m.conf_int().loc["condition:pz"], m.pvalues["condition:pz"]))
I = pd.DataFrame(rows, columns="bagian interaksi bawah atas p".split()); I.to_csv(out / "uraian_interaksi.csv", index=False); print(I.round(3).to_string())

# 4. Adaptif lawan nonadaptif: soal di luar kondisi (problem_condition Nonexperimental atau Unknown) tidak masuk hitungan soal
L = pd.concat([member(e, "plogs.csv")[KEY + ["scaffold_id", "problem_condition"]] for e in D.experiment_id.unique()]); L = L[L.scaffold_id.isna()]
L["luar"] = ~L.problem_condition.fillna("").str.contains("Control|Treatment")
D = D.merge(L.groupby(KEY).luar.agg(["size", "sum"]).rename(columns={"size": "semua_soal", "sum": "luar"}).reset_index(), on=KEY)
D.groupby(["independent_measure_pair", "experiment_id", "condition"]).agg(n=("x", "size"), luar_rerata=("luar", "mean"), median_dihitung=("x", "median")).to_csv(out / "soal_di_luar_hitungan.csv")
v = D[D.independent_measure_pair == "Non-Adaptive vs. Adaptive"].copy(); fin = v.done == 1; rows = []
def efek(y, baku=True):
    k = y.groupby(v.experiment_id); w = v.assign(z=(y - k.transform("mean")) / k.transform("std") if baku else y); w = w[w.z.notna()]
    m = smf.ols("z ~ condition + C(experiment_id)", w).fit(cov_type="cluster", cov_kwds={"groups": w.cls})
    return m.params["condition"], *m.conf_int().loc["condition"], m.pvalues["condition"]
rows.append(("soal di luar hitungan, rerata", *(v.luar[v.condition == k].mean() for k in (0, 1)), *efek(v.luar.astype(float), False)))
dua = 100. * (fin & (v.x == 2)); rows.append(("tuntas dengan 2 soal terhitung, poin", *(dua[v.condition == k].mean() for k in (0, 1)), *efek(dua, False)))
for nm, x_ in (("soal terhitung", v.x), ("semua soal", v.semua_soal)):
    lx = -np.log(x_)
    for r, y_ in (("skor rilis", lx), ("teks artikel, 0", pd.Series(np.where(fin, np.sqrt(3 / x_), 0), v.index)), ("tuntas dalam 10", (fin & (x_ <= 10)).astype(float)), ("hanya selesai", lx.where(fin))):
        rows.append((f"{r}, {nm}", np.nan, np.nan, *efek(y_)))
V = pd.DataFrame(rows, columns="ukuran nonadaptif adaptif beda bawah atas p".split()); V.to_csv(out / "adaptif_hitungan_soal.csv", index=False); print(V.round(3).to_string())

# 5. Eksperimen mana masuk ke perbandingan mana, jumlah siswa per kondisi, dan bobotnya dalam model gabungan
P6 = {"Answer Only vs. Video Scaffolding": "video_scaffolding", "Answer Only vs. Example": "example", "Answer Only vs. Video Example": "video_example",
      "Answer Only vs. Scaffolding": "scaffolding", "Answer Only vs. Hint": "hint", "Text vs. Video": "video_text"}
R = {}
for nm, z in ({"gabungan": pool} | {v_: D[D.independent_measure_pair == k] for k, v_ in P6.items()}).items():
    for x_, u in z.groupby("experiment_id"): R.setdefault(x_, {})[nm] = f"{(u.condition == 0).sum()} / {(u.condition == 1).sum()}"
M = pd.DataFrame(R).T.sort_index(); f = lambda s: np.array([int(z) for z in s.split(" / ")])
bb = M.gabungan.dropna().map(lambda s: f(s).prod() / f(s).sum()); M["bobot_persen"] = 100 * bb / bb.sum(); M["persen_bantuan"] = M.gabungan.dropna().map(lambda s: 100 * f(s)[1] / f(s).sum())
M.rename_axis("eksperimen").to_csv(out / "peta_eksperimen.csv"); print(M.round(1).to_string())
