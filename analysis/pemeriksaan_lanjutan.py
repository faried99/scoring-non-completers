"""Pemeriksaan lanjutan: asal konstanta skor rilis, koreksi Benjamini-Yekutieli, model logistik, arah selisih yang mencapai posttest,
jeda yang dipotong pada waktu aktif, audit dengan galat kelas, dan soal di luar hitungan pada eksperimen adaptif.

Pakai: python pemeriksaan_lanjutan.py <folder data OSF 59shv> <folder hasil>
Perlu semua_perbandingan.csv, banding_aturan_skor.csv, dan beda_antaraturan.csv di folder hasil.
"""
import io, sys, zipfile
from pathlib import Path
import numpy as np, pandas as pd, statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

src, out = Path(sys.argv[1]), Path(sys.argv[2])
KEY = ["experiment_id", "student_id"]
Z = zipfile.ZipFile(src / "59shv-osfstorage-archive.zip")
raw = zipfile.ZipFile(io.BytesIO(Z.read(next(n for n in Z.namelist() if n.endswith("experiment_dataset_2021-09-23.zip")))))
D = pd.read_csv(src / "processed_experiment_data.csv").rename(columns={"assignment_completed": "done", "normalized_student_learning": "rel"})
awal = D.drop_duplicates(KEY).student_prior_average_correctness
D["pz"] = (D.student_prior_average_correctness - awal.mean()) / awal.std()

def member(e, s):
    z = zipfile.ZipFile(io.BytesIO(raw.read(f"{e}.zip")))
    return pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith(s))), low_memory=False)

A = pd.concat([member(e, "alogs.csv").drop_duplicates(KEY)[KEY + ["condition_problem_count", "posttest_problem_count", "assigned_condition"]]
               .merge(member(e, "priors.csv").drop_duplicates("student_id")[["student_id", "class_id"]], on="student_id", how="left") for e in D.experiment_id.unique()])
D = D.merge(A, on=KEY, how="left").rename(columns={"condition_problem_count": "x"})
print("catatan tanpa kelas:", D.class_id.isna().sum())
D["cls"] = D.class_id.astype("category").cat.codes
d = D[D.dependent_measure == "problems to mastery"].copy()
P6 = ["Answer Only vs. Video Scaffolding", "Answer Only vs. Example", "Answer Only vs. Video Example", "Answer Only vs. Scaffolding", "Answer Only vs. Hint", "Text vs. Video"]
ao = d[d.independent_measure_pair.str.startswith("Answer Only vs")]
Q = {"Pooled": ao.sort_values("condition", kind="stable").drop_duplicates(KEY)} | {k: d[d.independent_measure_pair == k] for k in P6}

# 1. Konstanta m dan s: rata-rata per siswa, simpangan baku di dalam kondisi, dan prediksi siswa tak selesai dari siswa selesai saja
rows = []
for e, g in d.groupby("experiment_id"):
    u, h = g.drop_duplicates("student_id"), g.drop_duplicates(["student_id", "condition"])
    y = -np.log(u.x); b, a = np.polyfit(y, u.rel, 1); f = u.done == 1; b1, a1 = np.polyfit(y[f], u.rel[f], 1)
    v = (-np.log(h.x)).groupby(h.condition); yh = -np.log(h.x)
    rows.append((e, len(u), g.independent_measure_pair.nunique(), len(h) - len(u), -a / b - y.mean(), -a / b - yh.mean(), 1 / b - ((v.size() * v.var()).sum() / len(h)) ** .5,
                 (u.rel[~f] - a1 - b1 * y[~f]).abs().max()))
K = pd.DataFrame(rows, columns="eksperimen siswa perbandingan siswa_dua_kondisi m_dikurangi_rerata_siswa m_dikurangi_rerata_baris s_dikurangi_sd_dalam galat_maks_tak_selesai".split())
K.to_csv(out / "konstanta_skor.csv", index=False); print(K.round(6).to_string())

# 2. Benjamini-Yekutieli, berlaku untuk ketergantungan apa pun antaruji
by = lambda p: multipletests(p, method="fdr_by")[1]
S15 = pd.read_csv(out / "semua_perbandingan.csv"); BA = pd.read_csv(out / "banding_aturan_skor.csv"); BD = pd.read_csv(out / "beda_antaraturan.csv")
BA = BA[BA.perbandingan != "Semua bantuan vs hanya jawaban"].copy(); BD = BD[BD.perbandingan != "Pooled"].copy()
BA["qby"], BA["qby_int"] = BA.groupby("aturan").p.transform(by), BA.groupby("aturan").p_int.transform(by)
BD["qby"], BD["qby_int"] = BD.groupby("aturan").p.transform(by), BD.groupby("aturan").p_int.transform(by)
S15["qby"], S15["qby_int"] = S15.groupby("aturan").p.transform(by), S15.groupby("aturan").p_int.transform(lambda p: by(p) if p.notna().all() else np.nan)
rows = []
for nm, t, q, qi in (("enam perbandingan", BA, "q", "q_int"), ("selisih antaraturan", BD, "q", "q_int"), ("15 perbandingan", S15, "q15", "qint15")):
    for r, g in t.groupby("aturan"):
        rows.append((nm, r, len(g), (g[q] < .05).sum(), (g.qby < .05).sum(), (g[qi] < .05).sum(), (g.qby_int < .05).sum(), "; ".join(f"{k} {v:.3f}" for k, v in zip(g.perbandingan, g.qby))))
Y = pd.DataFrame(rows, columns="kelompok aturan uji efek_bh efek_by interaksi_bh interaksi_by qby".split()); Y.to_csv(out / "benjamini_yekutieli.csv", index=False)
print(Y.to_string())

# 3. Tiga hasil ya-atau-tidak: model logistik (efek marginal rata-rata) dan prediksi model linear di luar 0 sampai 1
rows = []
for k, q in Q.items():
    for nm, y in (("tuntas 5", (q.done == 1) & (q.x <= 5)), ("tuntas 10", (q.done == 1) & (q.x <= 10)), ("selesai", q.done == 1)):
        for inter in (False, True):
            w = q.assign(y=y.astype(float)); w = w[w.pz.notna()] if inter else w; satu = w.experiment_id.nunique() == 1
            f = "y ~ condition" + ("*pz" if inter else "") + ("" if satu else " + C(experiment_id)" + (" + C(experiment_id):pz" if inter else ""))
            ck = dict(cov_type="cluster", cov_kwds={"groups": w.cls}); lin = smf.ols(f, w).fit(**ck); log = smf.logit(f, w).fit(disp=0, **ck)
            mu = lin.fittedvalues; t = "condition:pz" if inter else "condition"
            # Efek marginal rata-rata dengan metode delta; interaksi dilaporkan sebagai uji pada skala logit
            X1, X0 = (pd.DataFrame(log.model.exog, columns=log.model.exog_names).copy() for _ in range(2))
            for X, v in ((X1, 1.), (X0, 0.)):
                X["condition"] = v
                if inter: X["condition:pz"] = v * w.pz.to_numpy()
            L = lambda X: 1 / (1 + np.exp(-(X.to_numpy() @ log.params.to_numpy()))); p1, p0 = L(X1), L(X0)
            gr = (X1.to_numpy() * (p1 * (1 - p1))[:, None] - X0.to_numpy() * (p0 * (1 - p0))[:, None]).mean(0); se = (gr @ log.cov_params().to_numpy() @ gr) ** .5; ame = (p1 - p0).mean()
            rows.append((k, nm, "interaksi" if inter else "rata-rata", len(w), 100 * lin.params[t], 100 * lin.conf_int().loc[t, 0], 100 * lin.conf_int().loc[t, 1], lin.pvalues[t],
                         100 * ame, 100 * (ame - 1.96 * se), 100 * (ame + 1.96 * se), log.params[t], log.pvalues[t], 100 * ((mu < 0) | (mu > 1)).mean(), mu.min(), mu.max()))
G = pd.DataFrame(rows, columns="perbandingan ukuran model n linear bawah atas p_linear ame ame_bawah ame_atas logit p_logit persen_di_luar prediksi_min prediksi_maks".split())
m = G.perbandingan != "Pooled"; G.loc[m, "q_logit"] = G[m].groupby(["ukuran", "model"]).p_logit.transform(lambda p: multipletests(p, method="fdr_bh")[1])
G.to_csv(out / "logistik_dan_batas.csv", index=False); print(G.round(3).to_string())

# 4. Posttest: selisih persentase yang mencapai posttest di tiap eksperimen, untuk asumsi satu arah batas Lee
t = D[D.dependent_measure == "posttest"].assign(ada=lambda v: 100. * v.posttest_problem_count.notna()); rows = []
for (k, e), g in t.groupby(["independent_measure_pair", "experiment_id"]):
    a, b = g.ada[g.condition == 1], g.ada[g.condition == 0]; rows.append((k, e, len(g), b.mean(), a.mean(), a.mean() - b.mean()))
V = pd.DataFrame(rows, columns="perbandingan eksperimen n acuan perlakuan beda".split()); V.to_csv(out / "arah_mencapai_posttest.csv", index=False)
print(V.groupby("perbandingan").beda.agg(["size", lambda v: (v > 0).sum(), lambda v: (v < 0).sum(), "min", "max"]).round(1).to_string())

# 5. Jeda antartindakan yang dipotong pada 5 menit, per kondisi
E = d.experiment_id.unique(); S = pd.concat([member(e, "slogs.csv")[KEY + ["action", "timestamp"]] for e in E])
S["t"] = pd.to_datetime(S.timestamp, utc=True, format="mixed"); S = S.sort_values(KEY + ["t"], kind="stable")
S["gap"] = S.groupby(KEY).t.diff().dt.total_seconds() / 60; S = S[S.gap.notna() & S.action.ne("assignment_resumed")]
rows = []
for k, q in Q.items():
    w = S.merge(q[KEY + ["condition"]], on=KEY)
    for c in (0, 1):
        g = w[w.condition == c]; n = (q.condition == c).sum(); pot = g.gap > 5
        rows.append((k, c, len(g), 100 * pot.mean(), pot.sum() / n, 100 * g[pot].drop_duplicates(KEY).shape[0] / n, 100 * 5 * pot.sum() / g.gap.clip(upper=5).sum()))
J = pd.DataFrame(rows, columns="perbandingan kondisi jeda persen_jeda_dipotong dipotong_per_siswa persen_siswa persen_waktu_dari_jeda_terpotong".split())
J.to_csv(out / "jeda_terpotong.csv", index=False); print(J.round(2).to_string())

# 6. Audit 26 perbandingan dengan galat menurut kelas
d1 = D.dependent_measure == "problems to mastery"
s = D[d1].drop_duplicates(KEY); a = pd.Series(np.where(s.done == 1, np.sqrt(3 / s.x.clip(lower=3)), 0), s.index).groupby(s.experiment_id).agg(["mean", "std"])
D["teks"] = np.where(d1, (np.where(D.done == 1, np.sqrt(3 / D.x.clip(lower=3)), 0) - D.experiment_id.map(a["mean"])) / D.experiment_id.map(a["std"]), D.rel); rows = []
for k, g in D.groupby("independent_measure_pair"):
    fe = "" if g.experiment_id.nunique() == 1 else " + C(experiment_id)"
    for y in ("rel", "teks"):
        for cara in ("HC2", "kelas"):
            kw = lambda z: dict(cov_type="HC2") if cara == "HC2" else dict(cov_type="cluster", cov_kwds={"groups": z.cls})
            i = g[g.pz.notna()]; m1 = smf.ols(f"{y} ~ condition{fe}", g).fit(**kw(g)); m2 = smf.ols(f"{y} ~ condition*pz{fe}", i).fit(**kw(i))
            rows.append((k, y, cara, len(g), m1.params["condition"], m1.pvalues["condition"], m2.params["condition:pz"], m2.pvalues["condition:pz"]))
U = pd.DataFrame(rows, columns="perbandingan skor galat n efek p interaksi p_int".split())
for p, q in (("p", "q"), ("p_int", "q_int")): U[q] = U.groupby(["skor", "galat"])[p].transform(lambda v: multipletests(v, method="fdr_bh")[1])
U.to_csv(out / "audit_galat_kelas.csv", index=False)
print(U.groupby(["skor", "galat"])[["q", "q_int"]].agg(lambda v: (v < .05).sum()))
w = U[U.skor == "rel"].pivot(index="perbandingan", columns="galat", values="q"); print(w[(w < .05).any(axis=1)].round(3).to_string())

# 7. Soal yang tidak dihitung pada eksperimen adaptif: label kondisi soal dan pengulangannya antarsiswa
L = pd.concat([member(e, "plogs.csv") for e in d[d.independent_measure_pair == "Non-Adaptive vs. Adaptive"].experiment_id.unique()]); L = L[L.scaffold_id.isna()]
L = L.merge(d[d.independent_measure_pair == "Non-Adaptive vs. Adaptive"][KEY + ["condition"]], on=KEY)
B = L.groupby(["experiment_id", "condition", "problem_condition"]).agg(catatan=("problem_id", "size"), soal_berbeda=("problem_id", "nunique"), siswa=("student_id", "nunique"), persen_benar=("correct", lambda v: 100 * (v.astype(str) == "True").mean())).reset_index()
B.to_csv(out / "soal_adaptif_menurut_label.csv", index=False); print(B.round(1).to_string())
