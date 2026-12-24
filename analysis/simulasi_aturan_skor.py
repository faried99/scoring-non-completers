"""Simulasi skor siswa yang tidak selesai: siswa sintetis, efek belajar diketahui.

Pakai: python simulasi_aturan_skor.py <folder hasil> [ulangan]
Tidak membaca data ASSISTments; parameter di P dicocokkan dengan persentase per kondisi di naskah.
"""
import sys, numpy as np
MAXP = 60

def simulate(n, rng, p, T, K, tau=0.0, stop=0.0, salah=None, awal=False):
    """Tiga jawaban benar berurutan = tuntas. tau: efek bantuan pada peluang benar (logit).
    stop: 1 = bantuan menaikkan peluang berhenti (besarnya dari p), 0 = tidak.
    salah: bila diisi, tambahan berhenti dini hanya terjadi setelah jawaban salah, sebesar salah kali d1.
    awal: ikut mengembalikan apakah jawaban pertama benar."""
    a, b, g, s0, s1, sw, sk, spike, d1, d2, dk = p
    run = np.zeros(n, int); x = np.zeros(n, int); done = np.zeros(n, bool); act = np.ones(n, bool)
    u = rng.random((MAXP, n)); v = rng.random((MAXP, n))
    for t in range(1, MAXP + 1):
        c = u[t-1] < 1 / (1 + np.exp(-(a + b*K + g*np.log(t) + tau*T)))
        run = np.where(c, run + 1, 0); x[act] = t
        done |= act & (run >= 3); act &= ~done
        early = t < 3
        h = (s0 if early else s1) + sw*(~c) + sk*K + stop*T*(d2 if not early else d1 + dk*K if salah is None else salah*d1*(~c)) + (spike if t == 10 else 0)
        act &= ~(v[t-1] < 1 / (1 + np.exp(-h)))
        if not act.any(): break
    if awal: return x, done, u[0] < 1 / (1 + np.exp(-(a + b*K + tau*T)))
    return x, done

P = [0.35, 0.413, -0.004, -3.015, -3.316, 0.182, -0.299, 3.079, 0.508, -0.017, -0.019]
SIZES = [(103,269),(337,709),(64,124),(100,171),(45,111),(119,209),(125,434),(189,543)]  # hanya jawaban, bantuan
TAU = 0.2
SCEN = {"A tanpa efek": (0, 0), "B hanya berhenti lebih awal": (0, 1),
        "C hanya belajar": (TAU, 0), "D belajar dan berhenti": (TAU, 1)}
RULES = ["Released score", "Article text, 0", "Worst rank", "90th percentile", "Mastery within 5",
         "Mastery within 10", "Completion alone", "Finishers only", "Censoring"]


def one(args):
    import pandas as pd
    from scipy.stats import rankdata, norm
    from statsmodels.duration.hazard_regression import PHReg
    seed, si = args
    rng = np.random.default_rng([2026, si, seed]); tau, stop = list(SCEN.values())[si]
    cols = {k: [] for k in ("e", "T", "K", "x", "d")}; Y = {r: [] for r in RULES[:8]}
    for e, (n0, n1) in enumerate(SIZES):
        T = np.r_[np.zeros(n0), np.ones(n1)]; K = rng.standard_normal(n0 + n1)
        p = list(P); p[0] += rng.normal(0, 0.3)
        x, d = simulate(n0 + n1, rng, p, T, K, tau, stop); lx = -np.log(x)
        for k, v in zip(cols, (np.full(n0 + n1, e), T, K, x, d)): cols[k].append(v)
        ys = [lx, np.where(d, np.sqrt(3 / x), 0), rankdata(np.where(d, -x, -1e6)),
              np.where(d, lx, np.minimum(lx, -np.log(np.quantile(x[d], .9)))),
              d & (x <= 5), d & (x <= 10), d, np.where(d, lx, np.nan)]
        for r, y in zip(RULES, ys):
            y = np.asarray(y, float); Y[r].append((y - np.nanmean(y)) / np.nanstd(y, ddof=1))
    e, T, K, x, d = (np.concatenate(cols[k]) for k in cols)
    out = []
    for r in RULES[:8]:
        y = np.concatenate(Y[r]); ok = ~np.isnan(y)
        E = (e[ok, None] == np.arange(8)).astype(float); k, t = K[ok, None], T[ok, None]
        res = []
        for X, j in ((np.hstack([t, E]), 0), (np.hstack([t * k, t, E, E * k]), 0)):
            XX = np.linalg.inv(X.T @ X); b = XX @ X.T @ y[ok]; u = y[ok] - X @ b
            V = XX @ ((X * u[:, None] ** 2).T @ X) @ XX * len(u) / (len(u) - X.shape[1])
            res += [b[j], 2 * norm.sf(abs(b[j] / V[j, j] ** .5))]
        out.append(res)
    a = PHReg(x, T[:, None], status=d, strata=e, ties="efron").fit()
    b = PHReg(x, np.c_[T * K, T, K], status=d, strata=e, ties="efron").fit()
    out.append([a.params[0], a.pvalues[0], b.params[0], b.pvalues[0]])
    return si, seed, np.array(out)


if __name__ == "__main__":
    import pandas as pd
    from multiprocessing import Pool
    from pathlib import Path
    out, R = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    with Pool() as pool:
        res = pool.map(one, [(s, i) for i in range(4) for s in range(R)], chunksize=10)
    rows = []
    for i, sc in enumerate(SCEN):
        A = np.array([a for si, _, a in res if si == i])
        for j, r in enumerate(RULES):
            sg = lambda c, s: 100 * np.mean((A[:, j, c + 1] < .05) & (np.sign(A[:, j, c]) == s))
            rows.append((sc, r, R, A[:, j, 0].mean(), sg(0, 1), sg(0, -1), A[:, j, 2].mean(), sg(2, 1), sg(2, -1)))
    pd.DataFrame(rows, columns=["skenario", "aturan", "ulangan", "efek_rerata", "pct_sig_positif", "pct_sig_negatif",
                                "interaksi_rerata", "pct_int_positif", "pct_int_negatif"]).to_csv(out / "simulasi_aturan_skor.csv", index=False)
    # Nilai sebenarnya per skenario, satu juta siswa per kondisi
    rng = np.random.default_rng(99); tr = []; N = 1_000_000
    for sc, (tau, stop) in SCEN.items():
        for arm in (0, 1):
            x, d = simulate(N, rng, P, np.full(N, arm), rng.standard_normal(N), tau, stop)
            tr.append((sc, arm, 100 * np.mean(d & (x <= 10)), 100 * d.mean(), 100 * np.mean(~d & (x < 3))))
    pd.DataFrame(tr, columns=["skenario", "bantuan", "tuntas10", "selesai", "keluar_dini"]).to_csv(out / "simulasi_nilai_sebenarnya.csv", index=False)
