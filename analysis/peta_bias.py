"""Peta efek palsu: bantuan hanya menambah siswa yang berhenti sebelum soal ke-3, tidak ada efek belajar.

Pakai: python peta_bias.py <folder hasil>
Tidak membaca data ASSISTments. Tiap sel: 400.000 siswa sintetis per kondisi, bilangan acak yang sama di kedua kondisi.
"""
import sys
from pathlib import Path
import numpy as np, pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulasi_aturan_skor as S

N, KALI = 400_000, 4

def arm(T, geser, tambah):
    p = list(S.P); p[3] += geser; p[4] += geser; p[8], p[9], p[10] = tambah, 0.0, 0.0
    xs, ds = [], []
    for k in range(KALI):
        rng = np.random.default_rng([11, k]); K = rng.standard_normal(N // KALI)
        x, d = S.simulate(N // KALI, rng, p, np.full(N // KALI, T), K, 0.0, 1.0); xs.append(x); ds.append(d)
    return np.concatenate(xs), np.concatenate(ds)

rows = []
for geser in (-2.0, -1.0, -0.35, 0.0, 0.35, 0.8):
    x0, d0 = arm(0, geser, 0.0)
    for tambah in (0.2, 0.4, 0.6, 0.8, 1.0, 1.3):
        x1, d1 = arm(1, geser, tambah)
        x, d = np.r_[x0, x1], np.r_[d0, d1]; dini = ~d & (x < 3)
        n = len(x0); naik = dini[n:].mean() - dini[:n].mean()
        for r, y in (("Released score", -np.log(x)), ("Article text, 0", np.where(d, np.sqrt(3 / x), 0)), ("Mastery within 10", (d & (x <= 10)).astype(float))):
            y = (y - y.mean()) / y.std(); b = y[n:].mean() - y[:n].mean()
            taksir = naik * (y[dini].mean() - y[~dini].mean())
            rows.append((r, geser, tambah, 100 * d0.mean(), 100 * dini[:n].mean(), 100 * naik, b, taksir, 2 * (1.96 / b) ** 2))
M = pd.DataFrame(rows, columns="aturan geser tambah selesai_kontrol dini_kontrol tambahan_dini bias taksiran n_per_kondisi".split())
M.to_csv(Path(sys.argv[1]) / "peta_bias.csv", index=False)
