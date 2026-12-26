"""Dua ubahan simulasi utama saat bantuan hanya mengubah berhenti: (1) tambahan berhenti dini lebih besar pada siswa berkemampuan awal rendah,
sebesar kemiringan di data; (2) siswa dengan bantuan lebih jarang berhenti di soal ke-10, sebesar persentase di data.

Pakai: python simulasi_kemiringan.py <folder hasil> [ulangan]
Tidak membaca data ASSISTments. Sasaran: tambahan 6,0 poin, kemiringan -5,2 poin per SD, dan 5,3% berhenti di soal ke-10 dengan bantuan.
"""
import sys
from pathlib import Path

import numpy as np
from scipy.optimize import brentq, fsolve

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulasi_aturan_skor as S


def simulasi(n, rng, p, T, K, tau, stop, d1, dk, turun10):
    """S.simulate dengan efek berhenti dini d1 + dk * K dan logit berhenti di soal ke-10 yang berkurang turun10 pada siswa dengan bantuan."""
    a, b, g, s0, s1, sw, sk, spike, _, d2, _ = p
    run, x = np.zeros(n, int), np.zeros(n, int); done, act = np.zeros(n, bool), np.ones(n, bool)
    u, v = rng.random((S.MAXP, n)), rng.random((S.MAXP, n))
    for t in range(1, S.MAXP + 1):
        c = u[t-1] < 1 / (1 + np.exp(-(a + b * K + g * np.log(t) + tau * T)))
        run = np.where(c, run + 1, 0); x[act] = t
        done |= act & (run >= 3); act &= ~done
        h = (s0 if t < 3 else s1) + sw * ~c + sk * K + stop * T * (d1 + dk * K if t < 3 else d2) + ((spike - turun10 * T) if t == 10 else 0)
        act &= ~(v[t-1] < 1 / (1 + np.exp(-h)))
        if not act.any(): break
    return x, done


def ukur(d1, dk, turun10, N=400_000):
    """Tambahan berhenti dini dan kemiringannya (poin), serta persen berhenti di soal ke-10 dengan bantuan; acak yang sama untuk tiap nilai."""
    h = []
    for arm in (0, 1):
        r = np.random.default_rng(5); K = r.standard_normal(N); x, d = simulasi(N, r, S.P, np.full(N, arm), K, 0, 1, d1, dk, turun10)
        e = 100. * (~d & (x < 3)); h.append((e.mean(), np.polyfit(K, e, 1)[0], 100 * np.mean(~d & (x == 10)), 100 * np.mean(d & (x <= 10)), 100 * d.mean()))
    return h


D1, DK = S.P[8], S.P[10]
SK = {}


def siapkan():
    f = lambda q: (lambda h: (h[1][0] - h[0][0] - 6.0, h[1][1] - h[0][1] + 5.2))(ukur(q[0], q[1], 0))
    d1, dk = fsolve(f, (0.4, -0.4), epsfcn=1e-3, xtol=1e-3)
    t10 = brentq(lambda z: ukur(D1, DK, z)[1][2] - 5.3, 0, 3, xtol=1e-3)
    return {"utama": (D1, DK, 0.0), "kemiringan seperti di data": (d1, dk, 0.0), "berhenti di soal 10 seperti di data": (D1, DK, t10)}


def one(args):
    si, seed, par = args
    S.simulate = lambda n, rng, p, T, K, tau, stop: simulasi(n, rng, p, T, K, tau, stop, *par)
    return si, S.one((50_000 + seed, 1))[2]


if __name__ == "__main__":
    import pandas as pd
    from multiprocessing import Pool
    out, R = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    SK = siapkan()
    for k, v in SK.items(): print(k, np.round(v, 3), np.round(ukur(*v), 2).tolist(), flush=True)
    with Pool() as pool:
        res = pool.map(one, [(i, s, v) for i, v in enumerate(SK.values()) for s in range(R)], chunksize=10)
    rows = []
    for i, (sk, v) in enumerate(SK.items()):
        A = np.array([a for j, a in res if j == i]); h = ukur(*v)
        for j, r in enumerate(S.RULES):
            sg = lambda c, s: 100 * np.mean((A[:, j, c + 1] < .05) & (np.sign(A[:, j, c]) == s))
            rows.append((sk, *v, r, R, A[:, j, 0].mean(), sg(0, 1), sg(0, -1), A[:, j, 2].mean(), *np.percentile(A[:, j, 2], [2.5, 97.5]), sg(2, 1), sg(2, -1), h[1][0] - h[0][0], h[1][1] - h[0][1], h[0][2], h[1][2]))
    pd.DataFrame(rows, columns=["skenario", "d1", "dk", "turun10", "aturan", "ulangan", "efek_rerata", "pct_sig_positif", "pct_sig_negatif", "interaksi_rerata", "int_p2_5", "int_p97_5", "pct_int_positif",
        "pct_int_negatif", "tambahan_dini", "kemiringan_dini", "berhenti10_kontrol", "berhenti10_bantuan"]).to_csv(out / "simulasi_kemiringan.csv", index=False)
