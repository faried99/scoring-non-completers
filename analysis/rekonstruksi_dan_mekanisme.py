"""Galat rekonstruksi skor rilis, hubungan berhenti dini dengan selisih antaraturan per eksperimen (eksploratif),
dan simulasi bantuan yang mengurangi berhenti.

Pakai: python rekonstruksi_dan_mekanisme.py <folder data OSF 59shv> <ThisOne.csv> <folder hasil> [ulangan, 0 = tanpa simulasi]
"""
import io
import sys
import zipfile
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

HERE = Path(__file__).resolve().parent
sys.path[:0] = [str(HERE), str(HERE.parent / "analysis_2016")]
import simulasi_aturan_skor as S
import uji_ulang_selent as U

KEY = ["experiment_id", "student_id"]


def baca(src):
    raw = zipfile.ZipFile(src / "experiment_dataset_2021-09-23.zip")
    d = pd.read_csv(src / "processed_experiment_data.csv").rename(
        columns={"assignment_completed": "done", "normalized_student_learning": "rel", "condition": "t"})
    d = d[d.dependent_measure == "problems to mastery"]
    al = []
    for e in d.experiment_id.unique():
        z = zipfile.ZipFile(io.BytesIO(raw.read(f"{e}.zip")))
        al.append(pd.read_csv(z.open(next(n for n in z.namelist() if n.endswith("alogs.csv"))), low_memory=False)
                  .drop_duplicates(KEY)[KEY + ["condition_problem_count"]])
    return d.merge(pd.concat(al), on=KEY).rename(columns={"condition_problem_count": "x"})


def rekonstruksi(d):
    """Skor rilis = (-ln x - m) / s. Konstanta m dan s dicocokkan per eksperimen, lalu dibandingkan dengan rata-rata
    dan simpangan baku gabungan di dalam kondisi (varians kondisi dibobot jumlah siswa)."""
    rows = []
    for e, g in d.groupby("experiment_id"):
        q = g.drop_duplicates("student_id")
        r = {"experiment_id": e, "n": len(q), "n_perbandingan": g.independent_measure_pair.nunique()}
        for nama, y in (("log", -np.log(q.x)), ("teks", np.where(q.done == 1, np.sqrt(3 / q.x), 0))):
            b, a = np.polyfit(y, q.rel, 1)
            res = q.rel - a - b * y
            r |= {f"{nama}_galat_maks": res.abs().max(), f"{nama}_jkg": (res ** 2).sum(), f"{nama}_r": np.corrcoef(y, q.rel)[0, 1]}
            if nama == "log":
                y, v = -np.log(g.x), (-np.log(g.x)).groupby(g.t)
                r |= {"selisih_m": -a / b - y.mean(), "selisih_s": 1 / b - ((v.size() * v.var()).sum() / len(g)) ** .5}
        rows.append(r)
    return pd.DataFrame(rows)


def selisih(q, naif, tuntas):
    z = lambda v: (v - v.mean()) / v.std()
    y = z(naif) - z(tuntas)
    a, b = q.t == 1, q.t == 0
    v = y[a].var() / a.sum() + y[b].var() / b.sum()
    dini = (q.done == 0) & (q.x < 3)
    return y[a].mean() - y[b].mean(), v, dini[a].mean() - dini[b].mean()


def garis(t, rng, ulang=5000):
    """Kemiringan berbobot kebalikan varians, dengan bootstrap baris (blok eksperimen)."""
    def fit(q):
        X = np.c_[np.ones(len(q)), q.dini]
        W = 1 / q.v.to_numpy()
        return np.linalg.lstsq(X * W[:, None] ** .5, q.beda * W ** .5, rcond=None)[0]
    grup = [q for _, q in t.groupby("exp")]
    bs = np.array([fit(pd.concat([grup[i] for i in rng.integers(len(grup), size=len(grup))])) for _ in range(ulang)])
    a, b = fit(t)
    lo, hi = np.percentile(bs, [2.5, 97.5], axis=0)
    return {"n_baris": len(t), "n_eksperimen": len(grup), "potong": a, "potong_bawah": lo[0], "potong_atas": hi[0],
            "miring_per_poin": b / 100, "miring_bawah": lo[1] / 100, "miring_atas": hi[1] / 100,
            "r": np.corrcoef(t.dini, t.beda)[0, 1], "rho": spearmanr(t.dini, t.beda)[0]}


if __name__ == "__main__":
    src, f16, out = Path(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    R = int(sys.argv[4]) if len(sys.argv) > 4 else 1000
    d = baca(src)
    rek = rekonstruksi(d)
    rek.to_csv(out / "rekonstruksi_skor.csv", index=False)
    print(rek.to_string())
    for k in ("log", "teks"):
        print(k, "galat maksimum", rek[f"{k}_galat_maks"].max(), "RMSE", (rek[f"{k}_jkg"].sum() / rek.n.sum()) ** .5)

    rows = []
    for (e, k), q in d.groupby(["experiment_id", "independent_measure_pair"]):
        rows.append(("2021", e, k, len(q), *selisih(q, q.rel, ((q.done == 1) & (q.x <= 10)).astype(float))))
    g = U.load(f16).rename(columns={"seen": "x"})
    for e, q in g.groupby("exp"):
        if ((q.done == 0) & (q.x < 3)).any():
            rows.append(("2016", e, "E vs C", len(q), *selisih(q, -np.log(q.x.clip(lower=1)), ((q.done == 1) & (q.x <= 10)).astype(float))))
    M = pd.DataFrame(rows, columns="data exp perbandingan n beda v dini".split())
    M["kunci"] = M.beda.abs().round(9)  # dua perbandingan dapat memuat siswa dan kondisi yang sama
    M = M.drop_duplicates(["data", "exp", "kunci"]).drop(columns="kunci")
    M.to_csv(out / "mekanisme_per_eksperimen.csv", index=False)
    print(M.round(3).to_string())
    rng = np.random.default_rng(2026)
    m21 = M[(M.data == "2021") & ~M.perbandingan.str.contains("Adaptive")]
    enam = m21.perbandingan.str.startswith("Answer Only") | (m21.perbandingan == "Text vs. Video")
    G = pd.DataFrame([{"sampel": n, **garis(t, rng)} for n, t in
                      (("2021 tanpa adaptif", m21), ("2021 jenis bantuan", m21[enam]), ("2016", M[M.data == "2016"]))])
    G.to_csv(out / "mekanisme_garis.csv", index=False)
    print(G.round(3).to_string())

    if not R:
        raise SystemExit
    S.SCEN = {"E hanya berhenti lebih sedikit": (0, -1)}
    with Pool() as pool:
        A = np.array([a for _, _, a in pool.map(S.one, [(s, 0) for s in range(R)], chunksize=10)])
    pct = lambda j, c, s: 100 * np.mean((A[:, j, c + 1] < .05) & (np.sign(A[:, j, c]) == s))
    sim = pd.DataFrame([("E hanya berhenti lebih sedikit", r, R, A[:, j, 0].mean(), pct(j, 0, 1), pct(j, 0, -1), pct(j, 2, 1), pct(j, 2, -1))
                        for j, r in enumerate(S.RULES)],
                       columns="skenario aturan ulangan efek_rerata pct_sig_positif pct_sig_negatif pct_int_positif pct_int_negatif".split())
    r2 = np.random.default_rng(99)
    N = 1_000_000
    for arm in (0, 1):
        x, dn = S.simulate(N, r2, S.P, np.full(N, arm), r2.standard_normal(N), 0, -1)
        sim[f"tuntas10_{arm}"], sim[f"keluar_dini_{arm}"] = 100 * np.mean(dn & (x <= 10)), 100 * np.mean(~dn & (x < 3))
    sim.to_csv(out / "simulasi_berhenti_berkurang.csv", index=False)
    print(sim.round(3).to_string())
