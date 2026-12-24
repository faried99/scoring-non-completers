"""Simulasi dengan kelas: apakah kesimpulan simulasi utama bertahan bila siswa berkelompok, model dan besar efek diubah.

Pakai: python simulasi_kelas.py <folder hasil> [ulangan]
Tidak membaca data ASSISTments. Ukuran kelas: lognormal dengan median 7 per eksperimen.
SD efek kelas dipilih supaya ICC mendekati data (skor rilis 0,08; tuntas dalam 10 soal 0,19), dan SD efek bantuan
antarkelas supaya rasio galat kelas terhadap galat HC untuk skor rilis mendekati data (1,14).
"""
import sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulasi_aturan_skor as S

SD_BENAR, SD_BERHENTI, SD_BANTUAN = 0.8, 0.2, 0.6
DASAR = dict(tau=0.0, stop=1.0, kelas=True, bantuan=False, deret=3, latihan=None, kali=1.0)
SK = {}
for v in (False, True):
    for nama, (tau, stop) in S.SCEN.items():
        SK[f"{nama} | kelas" + (" + efek bantuan antarkelas" if v else "")] = DASAR | dict(tau=tau, stop=stop, bantuan=v)
SK |= {"hanya berhenti | tuntas = 2 benar berurutan": DASAR | dict(deret=2), "hanya berhenti | tuntas = 5 benar berurutan": DASAR | dict(deret=5),
       "hanya berhenti | peluang benar naik dengan latihan": DASAR | dict(latihan=0.4), "hanya berhenti | tuntas = 4 benar, tidak perlu berurutan": DASAR | dict(deret=-4),
       "hanya berhenti | setengah efek berhenti": DASAR | dict(kali=0.5), "hanya berhenti | seperempat efek berhenti": DASAR | dict(kali=0.25),
       "hanya belajar | efek 0,1": DASAR | dict(tau=0.1, stop=0), "hanya belajar | efek 0,4": DASAR | dict(tau=0.4, stop=0),
       "belajar dan berhenti | efek 0,1": DASAR | dict(tau=0.1), "belajar dan berhenti | efek 0,4": DASAR | dict(tau=0.4)}


def siswa(n, rng, T, K, c, J, f, geser):
    """Seperti S.simulate, dengan efek acak kelas c dan aturan tuntas yang bisa diubah (deret < 0: jumlah benar, tidak perlu berurutan)."""
    a, b, g, s0, s1, sw, sk, spike, d1, d2, dk = S.P
    if f["latihan"] is not None: g = f["latihan"]; a -= g * np.log(3)
    A = rng.normal(0, SD_BENAR, J)[c] if f["kelas"] else 0.0; B = rng.normal(0, SD_BERHENTI, J)[c] if f["kelas"] else 0.0
    G = rng.normal(0, SD_BANTUAN, J)[c] if f["bantuan"] else 0.0
    skor = np.zeros(n, int); x = np.zeros(n, int); done = np.zeros(n, bool); act = np.ones(n, bool); m = abs(f["deret"])
    for t in range(1, S.MAXP + 1):
        benar = rng.random(n) < 1 / (1 + np.exp(-(a + geser + A + b * K + g * np.log(t) + f["tau"] * T)))
        skor = np.where(benar, skor + 1, 0 if f["deret"] > 0 else skor); x[act] = t
        done |= act & (skor >= m); act &= ~done; dini = t < 3
        h = (s0 if dini else s1) + B + sw * ~benar + sk * K + T * (G + f["stop"] * f["kali"] * (d1 + dk * K if dini else d2)) + (spike if t == 10 else 0)
        act &= ~(rng.random(n) < 1 / (1 + np.exp(-h)))
        if not act.any(): break
    return x, done


def bagi_kelas(n, rng):
    u = np.maximum(1, np.rint(np.exp(rng.normal(np.log(7), 0.64, n)))).astype(int)
    return rng.permutation(np.repeat(np.arange(n), u)[:n])


def one(args):
    from scipy.stats import rankdata, norm
    from statsmodels.duration.hazard_regression import PHReg
    si, seed = args; f = list(SK.values())[si]; rng = np.random.default_rng([2029, si, seed])
    kol = {k: [] for k in "eTKxdc"}; Y = {r: [] for r in S.RULES[:8]}; dasar = 0; m = abs(f["deret"])
    for e, (n0, n1) in enumerate(S.SIZES):
        n = n0 + n1; T = np.r_[np.zeros(n0), np.ones(n1)]; K = rng.standard_normal(n); c = np.unique(bagi_kelas(n, rng), return_inverse=True)[1]; J = c.max() + 1
        x, d = siswa(n, rng, T, K, c, J, f, rng.normal(0, 0.3)); lx = -np.log(x)
        for k, v in zip("eTKxdc", (np.full(n, e), T, K, x, d, c + dasar)): kol[k].append(v)
        dasar += J
        ys = [lx, np.where(d, np.sqrt(m / x), 0), rankdata(np.where(d, -x, -1e6)), np.where(d, lx, np.minimum(lx, -np.log(np.quantile(x[d], .9)))),
              d & (x <= 5), d & (x <= 10), d, np.where(d, lx, np.nan)]
        for r, y in zip(S.RULES, ys):
            y = np.asarray(y, float); Y[r].append((y - np.nanmean(y)) / np.nanstd(y, ddof=1))
    e, T, K, x, d, c = (np.concatenate(kol[k]) for k in "eTKxdc"); out = []
    pusat = lambda v, i: v - (np.bincount(i, v, 8) / np.bincount(i, minlength=8))[i]
    dini = (~d & (x < 3)).astype(float); D = pusat(T, e) @ dini / (pusat(T, e) @ pusat(T, e))
    for r in S.RULES[:8] + ["Selisih"]:
        y = np.concatenate(Y[r]) if r != "Selisih" else np.concatenate(Y["Released score"]) - np.concatenate(Y["Mastery within 10"])
        ok = ~np.isnan(y); y, i, g = y[ok], e[ok], c[ok]; t = pusat(T[ok], i); s = t @ t; b = t @ y / s; u = pusat(y, i) - b * t; N, k = len(y), 9
        hc = (((t * u) ** 2).sum()) ** .5 / s * (N / (N - k)) ** .5; G = len(np.unique(g))
        cr = ((np.bincount(g, t * u) ** 2).sum()) ** .5 / s * (G / (G - 1) * (N - 1) / (N - k)) ** .5
        z = dini[ok]; rumus = D * (y[z == 1].mean() - y[z == 0].mean()) if r not in ("Finishers only",) and z.any() else np.nan
        out.append([b, hc, cr, rumus])
    a = PHReg(x, T[:, None], status=d, strata=e, ties="efron"); h = a.fit()
    out.append([h.params[0], h.bse[0], np.nan, np.nan])  # model Cox: hanya galat berbasis model
    return si, np.array(out), 100 * D


if __name__ == "__main__":
    import pandas as pd
    from multiprocessing import Pool
    out, R = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    with Pool() as pool: res = pool.map(one, [(i, s) for i in range(len(SK)) for s in range(R)], chunksize=10)
    nama = S.RULES[:8] + ["Released minus mastery within 10", "Censoring"]; rows = []
    for i, sk in enumerate(SK):
        A = np.array([a for j, a, _ in res if j == i]); D = np.mean([v for j, _, v in res if j == i])
        for j, r in enumerate(nama):
            b, hc, cr, rm = A[:, j].T; mu = b.mean(); sig = lambda se, s: 100 * np.mean((np.abs(b / se) > 1.959964) & (np.sign(b) == s))
            rows.append((sk, r, R, D, mu, b.std(ddof=1), hc.mean(), cr.mean(), sig(hc, 1), sig(hc, -1), *((sig(cr, 1), sig(cr, -1)) if r != "Censoring" else (np.nan, np.nan)),
                         100 * np.mean(np.abs(b - mu) < 1.959964 * hc), 100 * np.mean(np.abs(b - mu) < 1.959964 * cr) if r != "Censoring" else np.nan, np.mean(rm - b), np.mean((rm - b) ** 2) ** .5, np.mean(rm) / mu * 100 - 100))
    pd.DataFrame(rows, columns="skenario aturan ulangan tambahan_dini efek_rerata sd_empiris se_hc se_kelas positif_hc negatif_hc positif_kelas negatif_kelas cakupan_hc cakupan_kelas bias_rumus rmse_rumus rumus_persen".split()
                 ).to_csv(out / "simulasi_kelas.csv", index=False)
