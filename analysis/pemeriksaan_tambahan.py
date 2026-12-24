"""Pemeriksaan tambahan: siswa yang berulang, bagian susunan, batas Lee, dan taksiran rumus (3) dengan sifat tak tercatat.

Pakai: python pemeriksaan_tambahan.py <folder data OSF 59shv> <folder hasil>
"""
import io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests
sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulasi_aturan_skor as S
from simulasi_kepekaan import SALAH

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

# 1. Galat baku menurut kelas, menurut kelas dan siswa, serta efek acak siswa
d = D[D.dependent_measure == "problems to mastery"].copy()
s = d.drop_duplicates(KEY)[KEY + ["x", "done"]].copy(); fin, lx = s.done == 1, -np.log(s.x)
p90 = s.experiment_id.map(s[fin].groupby("experiment_id").x.quantile(.9))
R = {"Released score": lx,
     "Article text, 0": pd.Series(np.where(fin, np.sqrt(3 / s.x), 0), s.index),
     "Worst rank": pd.Series(np.where(fin, -s.x, -1e6), s.index).groupby(s.experiment_id).rank(),
     "90th percentile": pd.Series(np.where(fin, lx, np.minimum(lx, -np.log(p90))), s.index),
     "Mastery within 5": (fin & (s.x <= 5)).astype(float),
     "Mastery within 10": (fin & (s.x <= 10)).astype(float),
     "Completion alone": fin.astype(float), "Finishers only": lx.where(fin)}
for k, v in R.items():
    g = v.groupby(s.experiment_id); s[k] = (v - g.transform("mean")) / g.transform("std")
d = d.merge(s[KEY + list(R)], on=KEY)
d["Early stopping, points"] = 100. * ((d.done == 0) & (d.x < 3))
d["Released minus mastery within 10"] = d["Released score"] - d["Mastery within 10"]
ao = d[d.independent_measure_pair.str.startswith("Answer Only vs")]
P6 = ["Answer Only vs. Video Scaffolding", "Answer Only vs. Example", "Answer Only vs. Video Example", "Answer Only vs. Scaffolding", "Answer Only vs. Hint", "Text vs. Video"]
pairs = {"Pooled": ao.sort_values("condition", kind="stable").drop_duplicates(KEY)} | {k: d[d.independent_measure_pair == k] for k in P6}

def fit(q, y, cara, inter=False):
    q = q.assign(y=q[y]); q = q[q.y.notna()]
    if inter: q = q[q.pz.notna()]
    fe = " + C(experiment_id)" if q.experiment_id.nunique() > 1 else ""
    rhs = ("condition*pz" + fe + (" + C(experiment_id):pz" if fe else "")) if inter else "condition" + fe
    t = "condition:pz" if inter else "condition"
    if cara == "efek acak siswa": m = smf.mixedlm("y ~ " + rhs, q, groups=q.sis).fit(reml=True)
    else: m = smf.ols("y ~ " + rhs, q).fit(cov_type="cluster", cov_kwds={"groups": q.cls if cara == "kelas" else q[["cls", "sis"]].to_numpy()})
    return m.params[t], *m.conf_int().loc[t], m.pvalues[t]

rows = []
for k, q in pairs.items():
    for y in [*R, "Released minus mastery within 10", "Early stopping, points"]:
        for cara in ("kelas", "kelas dan siswa") + (("efek acak siswa",) if k == "Pooled" else ()):
            rows.append((k, y, cara, *fit(q, y, cara), *fit(q, y, cara, True)))
G = pd.DataFrame(rows, columns="perbandingan ukuran galat efek bawah atas p int int_bawah int_atas p_int".split())
m = G.perbandingan != "Pooled"
for p, q in (("p", "q"), ("p_int", "q_int")):
    G.loc[m, q] = G[m].groupby(["ukuran", "galat"])[p].transform(lambda v: multipletests(v, method="fdr_bh")[1])
G.to_csv(out / "galat_siswa_berulang.csv", index=False)

# 2. Ukuran kelas dan ICC (ANOVA satu arah pada sisa efek eksperimen dan kondisi)
rows = []
for k, q in pairs.items():
    n = q.groupby("cls").size(); r = q.student_id.value_counts()
    icc = {}
    for y in ("Released score", "Mastery within 10"):
        fe = " + C(experiment_id)" if q.experiment_id.nunique() > 1 else ""
        u = smf.ols("y ~ condition" + fe, q.assign(y=q[y])).fit().resid
        g = u.groupby(q.cls); N, J = len(u), len(n)
        msb = (n * (g.mean() - u.mean()) ** 2).sum() / (J - 1); msw = ((u - g.transform("mean")) ** 2).sum() / (N - J)
        n0 = (N - (n ** 2).sum() / N) / (J - 1); icc[y] = (msb - msw) / (msb + (n0 - 1) * msw)
    rows.append((k, len(q), len(n), n.median(), n.max(), len(r), (r > 1).sum(), r.max(), *icc.values(), int((q.done == 1).sum()), int((q.done != 1).sum())))
pd.DataFrame(rows, columns="perbandingan catatan kelas median_kelas maks_kelas siswa siswa_berulang maks_catatan icc_rilis icc_tuntas10 peristiwa tersensor".split()
             ).to_csv(out / "ukuran_kelas.csv", index=False)

# 3. IK untuk bagian efek skor rilis yang berasal dari susunan kelompok (angka 61%)
q = pairs["Pooled"].reset_index(drop=True); e = q.experiment_id.astype("category").cat.codes.values; T = q.condition.values
g = np.where(q.done == 1, 2, np.where(q.x < 3, 0, 1)); y = q.rel.values; c = q.cls.astype("category").cat.codes.values; C = c.max() + 1
def bagian(w):
    i = (e * 2 + T) * 3 + g; n = np.bincount(i, w, 48).reshape(8, 2, 3); t = np.bincount(i, w * y, 48).reshape(8, 2, 3)
    N = n.sum(2); ok = (N > 0).all(1); n, t, N = n[ok], t[ok], N[ok]
    p = n / N[:, :, None]
    with np.errstate(all="ignore"): mu = t / n
    mu = np.where(n > 0, mu, mu[:, ::-1]); mu = np.where(np.isnan(mu), 0, mu)
    v = N[:, 0] * N[:, 1] / N.sum(1); v = v / v.sum()
    a = v @ ((p[:, 1] - p[:, 0]) * mu.mean(1)).sum(1); b = v @ (p.mean(1) * (mu[:, 1] - mu[:, 0])).sum(1)
    return a, a + b
rng = np.random.default_rng(7); a, tot = bagian(np.ones(len(y)))
B = np.array([bagian(np.bincount(rng.integers(0, C, C), minlength=C)[c].astype(float)) for _ in range(2000)])
print("bagian susunan", a, tot, 100 * a / tot, "IK", 100 * np.percentile(B[:, 0] / B[:, 1], [2.5, 97.5]), "efek min", B[:, 1].min())

# 4. Batas Lee untuk siswa yang sampai ke posttest; IK bootstrap per kelas untuk tiap batas
t = D[D.dependent_measure == "posttest"].copy(); t["ada"] = t.posttest_problem_count.notna()
def lee(q):
    lo = hi = tot = 0
    for _, h in q.groupby("experiment_id"):
        a, b = h[h.condition == 1], h[h.condition == 0]
        if not a.ada.any() or not b.ada.any(): continue
        ya, yb = np.sort(a.rel[a.ada]), np.sort(b.rel[b.ada]); pa, pb = len(ya) / len(a), len(yb) / len(b)
        if pa >= pb: k = min(int(round(len(ya) * (1 - pb / pa))), len(ya) - 1); l, u = ya[:len(ya) - k].mean() - yb.mean(), ya[k:].mean() - yb.mean()
        else: k = min(int(round(len(yb) * (1 - pa / pb))), len(yb) - 1); l, u = ya.mean() - yb[k:].mean(), ya.mean() - yb[:len(yb) - k].mean()
        lo += l * len(h); hi += u * len(h); tot += len(h)
    return lo / tot, hi / tot
rows = []
for k, q in t.groupby("independent_measure_pair"):
    grp = [v for v in q.reset_index(drop=True).groupby("cls").indices.values()]; q = q.reset_index(drop=True)
    b = np.array([lee(q.iloc[np.concatenate([grp[i] for i in rng.integers(0, len(grp), len(grp))])]) for _ in range(500)])
    rows.append((k, len(q), *lee(q), np.nanpercentile(b[:, 0], 2.5), np.nanpercentile(b[:, 1], 97.5)))
pd.DataFrame(rows, columns="perbandingan n lee_bawah lee_atas ik_bawah ik_atas".split()).to_csv(out / "lee_posttest.csv", index=False)

# 5. Rumus (3) bila ada sifat siswa yang tidak tercatat (u kali kekuatan kemampuan awal), atau bila tambahan berhenti hanya setelah jawaban salah
rows, N = [], 400_000
for u, salah in ((0, None), (1, None), (2, None), (0, SALAH)):
    X, F = [], []
    for T1 in (0, 1):
        xs, ds = [], []
        for k in range(4):
            r = np.random.default_rng([11, k]); K = r.standard_normal(N // 4) + u * r.standard_normal(N // 4)
            a, b = S.simulate(N // 4, r, S.P, np.full(N // 4, T1), K, 0.0, 1.0, salah); xs.append(a); ds.append(b)
        X.append(np.concatenate(xs)); F.append(np.concatenate(ds))
    x, f = np.concatenate(X), np.concatenate(F); dini = ~f & (x < 3); naik = dini[N:].mean() - dini[:N].mean()
    for nm, y in (("Released score", -np.log(x)), ("Article text, 0", np.where(f, np.sqrt(3 / x), 0)), ("Mastery within 10", (f & (x <= 10)).astype(float))):
        y = (y - y.mean()) / y.std(); b = y[N:].mean() - y[:N].mean(); h = naik * (y[dini].mean() - y[~dini].mean())
        rows.append((u, int(salah is not None), nm, 100 * naik, b, h, 100 * (h / b - 1)))
pd.DataFrame(rows, columns="sifat_tak_tercatat hanya_setelah_salah aturan tambahan_dini efek taksiran selisih_persen".split()).to_csv(out / "rumus_sifat_tak_tercatat.csv", index=False)
