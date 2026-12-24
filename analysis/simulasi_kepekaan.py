"""Uji kepekaan simulasi_aturan_skor.py: bantuan hanya mengubah peluang berhenti, tidak ada efek belajar.

Pakai: python simulasi_kepekaan.py <folder hasil> [ulangan]
Bagian 1: efek berhenti 25%, 50%, 75% dari simulasi utama.
Bagian 2: ada sifat siswa yang tidak tercatat, sekuat kemampuan awal (1) atau dua kalinya (2).
Bagian 3: tambahan berhenti dini hanya terjadi setelah jawaban salah, dengan jumlah tambahan yang sama.
Tidak membaca data ASSISTments.
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import simulasi_aturan_skor as S

SK = {"efek berhenti 25%": (.25, 0, 1), "efek berhenti 50%": (.5, 0, 1), "efek berhenti 75%": (.75, 0, 1),
      "tak tercatat 1x, tanpa efek": (1, 1, 0), "tak tercatat 1x, hanya berhenti": (1, 1, 1),
      "tak tercatat 2x, hanya berhenti": (1, 2, 1), "berhenti hanya setelah salah": (1, 0, 1)}
SALAH = 1.8  # tambahan berhenti dini untuk semua siswa sama dengan simulasi utama (6,0 poin)


def one(args):
    si, seed = args
    kali, u, stop = list(SK.values())[si]; salah = SALAH if si == 6 else None
    asli = S.simulate
    S.simulate = lambda n, rng, p, T, K, tau, st: simulate_with(asli, n, rng, p, T, K, kali, u, stop, salah)
    try:
        return si, S.one((10_000 * (si + 1) + seed, 0))[2]
    finally:
        S.simulate = asli


def simulate_with(asli, n, rng, p, T, K, kali, u, stop, salah=None, awal=False):
    q = list(p); q[8] *= kali; q[9] *= kali; q[10] *= kali
    return asli(n, rng, q, T, K + u * rng.standard_normal(n), 0.0, stop, salah, awal)


if __name__ == "__main__":
    import pandas as pd
    from multiprocessing import Pool
    out, R = Path(sys.argv[1]), int(sys.argv[2]) if len(sys.argv) > 2 else 1000
    with Pool() as pool:
        res = pool.map(one, [(i, s) for i in range(len(SK)) for s in range(R)], chunksize=10)
    rows, rng = [], np.random.default_rng(99)
    for i, (sk, (kali, u, stop)) in enumerate(SK.items()):
        A = np.array([a for j, a in res if j == i]); N = 1_000_000; pct = []
        for arm in (0, 1):
            x, d = simulate_with(S.simulate, N, rng, S.P, np.full(N, arm), rng.standard_normal(N), kali, u, stop, SALAH if i == 6 else None)
            pct += [100 * np.mean(~d & (x < 3)), 100 * d.mean()]
        for j, r in enumerate(S.RULES):
            sg = lambda c, s: 100 * np.mean((A[:, j, c + 1] < .05) & (np.sign(A[:, j, c]) == s))
            rows.append((sk, r, R, A[:, j, 0].mean(), sg(0, 1), sg(0, -1), A[:, j, 2].mean(), sg(2, 1), sg(2, -1), pct[0], pct[2], pct[1], pct[3]))
    pd.DataFrame(rows, columns=["skenario", "aturan", "ulangan", "efek_rerata", "pct_sig_positif", "pct_sig_negatif", "interaksi_rerata",
        "pct_int_positif", "pct_int_negatif", "dini_kontrol", "dini_bantuan", "selesai_kontrol", "selesai_bantuan"]).to_csv(out / "simulasi_kepekaan.csv", index=False)
    # Tambahan berhenti dini menurut jawaban pertama, untuk dibandingkan dengan data asli (9,0 dan 0,9 poin)
    aw = []
    for nama, salah in (("simulasi utama", None), ("berhenti hanya setelah salah", SALAH)):
        h = []
        for arm in (0, 1):
            x, d, c = simulate_with(S.simulate, N, rng, S.P, np.full(N, arm), rng.standard_normal(N), 1, 0, 1, salah, True)
            e = 100. * (~d & (x < 3)); h.append((e[~c].mean(), e[c].mean(), e.mean(), 100 * np.mean(d & (x <= 10))))
        aw.append((nama, *(np.array(h[1]) - np.array(h[0]))))
    pd.DataFrame(aw, columns=["skenario", "tambahan_awal_salah", "tambahan_awal_benar", "tambahan_semua", "beda_tuntas10"]).to_csv(out / "simulasi_jawaban_pertama.csv", index=False)
