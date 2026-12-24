"""Pemeriksaan tambahan: semua selisih antaraturan, skala standardisasi, risiko bersaing, 389 siswa, heterogenitas, kemampuan awal kosong.

Pakai: python selisih_cox_heterogenitas.py <folder data OSF 59shv> <folder hasil>
"""
import io, sys, warnings, zipfile
from multiprocessing import Pool
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from scipy.stats import chi2, norm, t as tdist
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

# Nomor soal saat tiga jawaban benar berurutan pertama kali tercapai menurut log
L = pd.concat([member(e, "plogs.csv") for e in E])
L = L[L.scaffold_id.isna()].sort_values(KEY + ["assistments_reference_problem_log_id"])
def saat(b):
    c = 0
    for i, v in enumerate(b, 1):
        c = c + 1 if v else 0
        if c == 3: return i
    return np.nan
L["b"] = L.correct.astype(str) == "True"
d = d.merge(L.groupby(KEY).b.apply(saat).rename("t3").reset_index(), on=KEY, how="left")

s = d.drop_duplicates(KEY)[KEY + ["x", "done", "condition"]].copy(); fin, lx = s.done == 1, -np.log(s.x)
p90 = s.experiment_id.map(s[fin].groupby("experiment_id").x.quantile(.9))
R = {"Released score": lx,
     "Article text, 0": pd.Series(np.where(fin, np.sqrt(3 / s.x), 0), s.index),
     "Worst rank": pd.Series(np.where(fin, -s.x, -1e6), s.index).groupby(s.experiment_id).rank(),
     "90th percentile": pd.Series(np.where(fin, lx, np.minimum(lx, -np.log(p90))), s.index),
     "Mastery within 5": (fin & (s.x <= 5)).astype(float),
     "Mastery within 10": (fin & (s.x <= 10)).astype(float),
     "Completion alone": fin.astype(float)}
for k, v in R.items():
    g = v.groupby(s.experiment_id); s[k] = (v - g.transform("mean")) / g.transform("std"); s["m_" + k] = v
d = d.merge(s.drop(columns=["x", "done", "condition"]), on=KEY)
ao = d[d.independent_measure_pair.str.startswith("Answer Only vs")]
P6 = ["Answer Only vs. Video Scaffolding", "Answer Only vs. Example", "Answer Only vs. Video Example", "Answer Only vs. Scaffolding", "Answer Only vs. Hint", "Text vs. Video"]
pairs = {"Pooled": ao.sort_values("condition", kind="stable").drop_duplicates(KEY)} | {k: d[d.independent_measure_pair == k] for k in P6}
pairs = {k: q.reset_index(drop=True) for k, q in pairs.items()}
fe = lambda q: " + C(experiment_id)" if q.experiment_id.nunique() > 1 else ""

def ols(q, y, inter=False):
    q = q.assign(y=y)
    if inter: q = q[q.pz.notna()]
    r = "condition*pz" + fe(q) + (" + C(experiment_id):pz" if fe(q) else "") if inter else "condition" + fe(q)
    m = smf.ols("y ~ " + r, q).fit(cov_type="cluster", cov_kwds={"groups": q.cls}); t = "condition:pz" if inter else "condition"
    return (m.params[t], *m.conf_int().loc[t], m.pvalues[t])

def skala(q, r, cara):
    """Skor aturan r dibagi simpangan baku menurut cara; pusatnya tidak berpengaruh karena ada efek eksperimen."""
    v = q["m_" + r]; e = q.experiment_id
    if cara == "SD semua siswa": return q[r]
    c = v.where(q.condition == 0).groupby(e).std()
    if cara == "SD pembanding": return v / e.map(c)
    b = v.where(q.condition == 1).groupby(e).std()
    n0, n1 = (q.condition == 0).groupby(e).sum(), (q.condition == 1).groupby(e).sum()
    return v / e.map((((n0 - 1) * c ** 2 + (n1 - 1) * b ** 2) / (n0 + n1 - 2)) ** .5)

# 1. Semua 42 selisih, dengan tiga cara standardisasi dan koreksi lintas aturan
rows = []
for cara in ("SD semua siswa", "SD pembanding", "SD dalam kondisi"):
    for k, q in pairs.items():
        for r in list(R)[1:]:
            rows.append((cara, k, r, *ols(q, skala(q, "Released score", cara) - skala(q, r, cara)),
                         *(ols(q, skala(q, "Released score", cara) - skala(q, r, cara), True) if cara == "SD semua siswa" else [np.nan] * 4)))
B = pd.DataFrame(rows, columns="skala perbandingan aturan selisih bawah atas p int int_bawah int_atas p_int".split())
six = B.perbandingan != "Pooled"
B.loc[six, "q6"] = B[six].groupby(["skala", "aturan"]).p.transform(lambda v: multipletests(v, method="fdr_bh")[1])
for nm, met in (("q42", "fdr_bh"), ("qby42", "fdr_by"), ("holm42", "holm")):
    B[nm] = B.groupby("skala").p.transform(lambda v: multipletests(v, method=met)[1])
m1 = B.skala == "SD semua siswa"; B.loc[m1, "qint42"] = multipletests(B[m1].p_int, method="fdr_bh")[1]
B.to_csv(out / "selisih_semua_aturan.csv", index=False)

# 1b. Uji Wald dua persamaan (SUR, kovarians silang per kelas) lawan regresi selisih; dan bootstrap kelas yang ikut menghitung ulang SD
q = pairs["Pooled"]; X = np.c_[q.condition, pd.get_dummies(q.experiment_id).astype(float)]; XX = np.linalg.inv(X.T @ X)
def sur(a, b):
    ba, bb = XX @ X.T @ a, XX @ X.T @ b; ua, ub = a - X @ ba, b - X @ bb
    ga = pd.DataFrame(X * ua[:, None]).groupby(q.cls.values).sum().values; gb = pd.DataFrame(X * ub[:, None]).groupby(q.cls.values).sum().values
    G, n, k = len(ga), len(q), X.shape[1]; c = G / (G - 1) * (n - 1) / (n - k)
    S = lambda u, v: (XX @ (u.T @ v) @ XX)[0, 0] * c
    return ba[0] - bb[0], (S(ga, ga) + S(gb, gb) - 2 * S(ga, gb)) ** .5
print("SUR  ", sur(q["Released score"].values, q["Mastery within 10"].values))
m = smf.ols("y ~ condition + C(experiment_id)", q.assign(y=q["Released score"] - q["Mastery within 10"])).fit(cov_type="cluster", cov_kwds={"groups": q.cls})
print("Regresi selisih", m.params["condition"], m.bse["condition"])
def efek(w, r, cara):
    y = skala(w, r, cara) if cara != "SD semua siswa" else w["m_" + r] / w.groupby("experiment_id")["m_" + r].transform("std")
    k = np.isfinite(np.asarray(y, float)); w = w[k]  # eksperimen kecil yang SD-nya nol atau kosong pada satu ulangan dilewati
    y, T, e = np.asarray(y, float)[k], w.condition.values.astype(float), w.experiment_id.astype("category").cat.codes.values
    c = lambda v: v - (np.bincount(e, v) / np.bincount(e))[e]
    return (c(T) @ c(y)) / (c(T) @ c(T))
def boot(a):
    k, benih = a; q = pairs[k]; rng = np.random.default_rng([2027, benih]); grp = list(q.groupby("cls").indices.values()); H = []
    for _ in range(500):
        w = q.iloc[np.concatenate([grp[i] for i in rng.integers(0, len(grp), len(grp))])]
        H.append([efek(w, "Released score", c) - efek(w, "Mastery within 10", c) for c in ("SD semua siswa", "SD pembanding", "SD dalam kondisi")])
    return H

# 2. Cox: bantuan pada laju tuntas (tersensor), pada laju berhenti, dan Fine-Gray (berhenti sebagai kejadian bersaing)
FAR = 10_000
def data_cox(q, jenis):
    x, f, t3 = q.x.values.astype(float), q.done.values == 1, q.t3.values; tiga = ~f & ~np.isnan(t3)
    if jenis == "tuntas, 389 tersensor": return x, f
    if jenis == "tuntas, 389 tuntas di soal terakhir": return x, f | tiga
    if jenis == "tuntas, 389 tuntas saat tiga benar": return np.where(tiga, np.minimum(t3, x), x), f | tiga
    if jenis == "tuntas, tanpa 389": return np.where(tiga, np.nan, x), f
    if jenis == "berhenti": return x, ~f
    if jenis == "Fine-Gray": return np.where(f, x, FAR), f
    if jenis == "Fine-Gray, 389 tuntas saat tiga benar": return np.where(f, x, np.where(tiga, np.minimum(t3, x), FAR)), f | tiga
JENIS = ["tuntas, 389 tersensor", "tuntas, 389 tuntas di soal terakhir", "tuntas, 389 tuntas saat tiga benar", "tuntas, tanpa 389", "berhenti", "Fine-Gray", "Fine-Gray, 389 tuntas saat tiga benar"]
def cox(w, j):
    x, f = data_cox(w, j); k = ~np.isnan(x)
    return PHReg(x[k], w.condition.values[k, None].astype(float), status=f[k], strata=w.experiment_id.values[k], ties="efron").fit()
def boot_cox(a):
    k, benih = a; q = pairs[k][["x", "done", "t3", "condition", "experiment_id", "cls"]]; rng = np.random.default_rng([2028, benih]); grp = list(q.groupby("cls").indices.values()); H = []
    for _ in range(500):
        w = q.iloc[np.concatenate([grp[i] for i in rng.integers(0, len(grp), len(grp))])]; H.append([cox(w, j).params[0] for j in JENIS])
    return H
def ph(q, j):
    """Grambsch-Therneau untuk satu peubah: residu Schoenfeld lawan waktu (peringkat dan log)."""
    x, f = data_cox(q, j); T = q.condition.values.astype(float); b = cox(q, j).params[0]; r, t, v = [], [], []
    for e in q.experiment_id.unique():
        i = q.experiment_id.values == e; xe, fe_, Te = x[i], f[i], T[i]
        for u in np.unique(xe[fe_]):
            ris = xe >= u; wt = np.exp(b * Te[ris]); p = (wt * Te[ris]).sum() / wt.sum(); k = Te[(xe == u) & fe_]
            r += list(k - p); t += [u] * len(k); v += [p * (1 - p)] * len(k)
    r, t, v = map(np.asarray, (r, t, v)); h = []
    for g in (pd.Series(t).rank().values, np.log(t)):
        gc = g - (g * v).sum() / v.sum(); h.append(chi2.sf((gc @ r) ** 2 / (gc ** 2 * v).sum(), 1))
    return h

if __name__ == "__main__":
    ks = list(pairs)
    with Pool() as P:
        H = P.map(boot, [(k, i) for k in ks for i in range(4)], chunksize=1); HC = P.map(boot_cox, [(k, i) for k in ks for i in range(4)], chunksize=1)
    rows = []
    for a, k in enumerate(ks):
        v = np.concatenate(H[4 * a:4 * a + 4]); q = pairs[k]
        for c, cara in enumerate(("SD semua siswa", "SD pembanding", "SD dalam kondisi")):
            rows.append((k, cara, efek(q, "Released score", cara) - efek(q, "Mastery within 10", cara), *np.percentile(v[:, c], [2.5, 97.5])))
    pd.DataFrame(rows, columns="perbandingan skala selisih bawah atas".split()).to_csv(out / "selisih_bootstrap_sd.csv", index=False)
    rows = []
    for a, k in enumerate(ks):
        v = np.concatenate(HC[4 * a:4 * a + 4])
        for c, j in enumerate(JENIS):
            b, se = cox(pairs[k], j).params[0], v[:, c].std(ddof=1); rows.append((k, j, b, se, b - 1.96 * se, b + 1.96 * se, 2 * norm.sf(abs(b / se)), *ph(pairs[k], j)))
    RB = pd.DataFrame(rows, columns="perbandingan model log_hr se bawah atas p ph_peringkat ph_log".split()); m = RB.perbandingan != "Pooled"
    RB.loc[m, "q"] = RB[m].groupby("model").p.transform(lambda v: multipletests(v, method="fdr_bh")[1]); RB.to_csv(out / "risiko_bersaing.csv", index=False)
    # 389 siswa: jumlah menurut kondisi
    q = pairs["Pooled"]; n = (q.done == 0) & q.t3.notna(); print("389 dalam gabungan:", n.groupby(q.condition).agg(["sum", "mean"]), "selisih x - t3", (q.x - q.t3)[n].describe())
    a = d.drop_duplicates(KEY); u = (a.done == 0) & a.t3.notna(); print("389 semua", u.sum(), (a.x - a.t3)[u].describe(), "t3<=10", (a.t3[u] <= 10).sum(), "x<=10", (a.x[u] <= 10).sum())
    # 3. Heterogenitas antareksperimen: Q, I2, tau2 (REML), rata-rata Hartung-Knapp
    from scipy.optimize import minimize_scalar
    rows = []
    for nm, y in (("Released score", q["Released score"]), ("Mastery within 10", q["Mastery within 10"]), ("Released minus mastery within 10", q["Released score"] - q["Mastery within 10"]), ("Early stopping, points", 100. * ((q.done == 0) & (q.x < 3)))):
        b, v = [], []
        for e, i in q.groupby("experiment_id").groups.items():
            w = q.loc[i].assign(y=y.loc[i]); m = smf.ols("y ~ condition", w).fit(cov_type="cluster", cov_kwds={"groups": w.cls}); b.append(m.params["condition"]); v.append(m.bse["condition"] ** 2)
        b, v = np.array(b), np.array(v); k = len(b); w = 1 / v; Q = (w * (b - (w @ b) / w.sum()) ** 2).sum()
        def nll(t): w = 1 / (v + t); mu = (w @ b) / w.sum(); return .5 * (np.log(v + t).sum() + np.log(w.sum()) + (w * (b - mu) ** 2).sum())
        t2 = minimize_scalar(nll, bounds=(0, 50 * b.var() + 1e-9), method="bounded", options={"xatol": 1e-10}).x
        if nll(0) <= nll(t2): t2 = 0.
        dl = max(0, (Q - (k - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
        w = 1 / (v + t2); mu = (w @ b) / w.sum(); se = ((w * (b - mu) ** 2).sum() / (k - 1) / w.sum()) ** .5; c = tdist.ppf(.975, k - 1); pi = tdist.ppf(.975, k - 2) * (t2 + se ** 2) ** .5
        rows.append((nm, k, Q, chi2.sf(Q, k - 1), max(0, 100 * (Q - k + 1) / Q), t2, dl, t2 ** .5, mu, mu - c * se, mu + c * se, mu - pi, mu + pi))
    pd.DataFrame(rows, columns="ukuran eksperimen Q p I2 tau2_reml tau2_dl tau rerata bawah atas prediksi_bawah prediksi_atas".split()).to_csv(out / "heterogenitas.csv", index=False)
    # 4. Kemampuan awal kosong: seimbang atau tidak, dan interaksi bila diisi
    k0 = q.pz.isna(); m = smf.ols("y ~ condition + C(experiment_id)", q.assign(y=100. * k0)).fit(cov_type="cluster", cov_kwds={"groups": q.cls})
    print("kosong per kondisi", k0.groupby(q.condition).agg(["sum", "mean"]), m.params["condition"], m.pvalues["condition"], "selesai", q.done.groupby(k0).mean())
    rows = []; rng = np.random.default_rng(5)
    for r in ("Released score", "Mastery within 10", "selisih"):
        y = q[r] if r != "selisih" else q["Released score"] - q["Mastery within 10"]
        rows.append((r, "tanpa 143", *ols(q, y, True)))
        mu = q.groupby("experiment_id").pz.transform("mean"); rows.append((r, "diisi rata-rata eksperimen", *ols(q.assign(pz=q.pz.fillna(mu)), y, True)))
        # Imputasi ganda: regresi pada kondisi, jumlah soal, selesai, dan interaksinya dengan kondisi; 50 set
        o = ~k0; X = np.c_[pd.get_dummies(q.experiment_id).astype(float), q.condition, np.log(q.x), q.done, q.condition * np.log(q.x), q.condition * q.done, q.done * np.log(q.x), q.condition * q.done * np.log(q.x)].astype(float)
        XX = np.linalg.inv(X[o].T @ X[o]); bh = XX @ X[o].T @ q.pz[o]; rs = q.pz[o] - X[o] @ bh; df = o.sum() - X.shape[1]; est = []
        for _ in range(50):
            s2 = (rs @ rs) / rng.chisquare(df); bb = rng.multivariate_normal(bh, s2 * XX); pz = q.pz.copy(); pz[k0] = X[k0] @ bb + rng.normal(0, s2 ** .5, k0.sum())
            h = ols(q.assign(pz=pz), y, True); est.append((h[0], ((h[2] - h[1]) / 3.92) ** 2))
        est = np.array(est); b = est[:, 0].mean(); se = (est[:, 1].mean() + (1 + 1 / 50) * est[:, 0].var(ddof=1)) ** .5; rows.append((r, "imputasi ganda", b, b - 1.96 * se, b + 1.96 * se, 2 * norm.sf(abs(b / se))))
        rows.append((r, "efek rata-rata, semua siswa", *ols(q, y))); rows.append((r, "efek rata-rata, tanpa 143", *ols(q[~k0], y[~k0])))
    pd.DataFrame(rows, columns="ukuran cara efek bawah atas p".split()).to_csv(out / "kemampuan_awal_kosong.csv", index=False)
