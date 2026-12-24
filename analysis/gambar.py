"""Gambar 1 sampai 4, dibuat dari berkas hasil. Tidak memerlukan data siswa.

Pakai: python gambar.py <folder results> <folder keluaran>
"""
import sys
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

src, out = Path(sys.argv[1]), Path(sys.argv[2])
out.mkdir(parents=True, exist_ok=True)
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["Liberation Serif", "Times New Roman", "DejaVu Serif"],
    "font.size": 9, "axes.labelsize": 9, "axes.titlesize": 9, "legend.fontsize": 8, "legend.frameon": False,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.spines.top": False, "axes.spines.right": False,
    "savefig.dpi": 400, "savefig.bbox": "tight"})


def grid(a, axis):
    getattr(a, axis + "axis").grid(True, color="#e6e6e6", lw=.6)
    a.set_axisbelow(True)


def letter(a, s, dx):
    a.text(dx, 1.02, s, transform=a.transAxes, fontsize=10, fontweight="bold")


# Gambar 1: tiga aturan pada enam perbandingan
b = pd.read_csv(src / "banding_aturan_skor.csv")
comp = [("Answer Only vs. Video Scaffolding", "Video scaffolding"), ("Answer Only vs. Example", "Example"),
        ("Answer Only vs. Video Example", "Video example"), ("Answer Only vs. Scaffolding", "Scaffolding"),
        ("Answer Only vs. Hint", "Hint"), ("Text vs. Video", "Video vs text")]
rules = [("1 ", "Released score", "#C2410C", "o"), ("2 ", "Article text, 0 for non-completers", "#1E4E8C", "s"),
         ("6 ", "Mastery within 10 problems", "#4B4B4B", "^")]
fig, ax = plt.subplots(1, 2, figsize=(6.3, 3.5), sharey=True)
for a, (e, se, lab) in zip(ax, [("efek", "se", "Effect (SD)"),
                                ("interaksi", "se_int", "Change in effect per SD\nof prior knowledge (SD)")]):
    a.axvline(0, color="#999", lw=.8, ls="--", zorder=0)
    for j, (r, n, c, m) in enumerate(rules):
        for i, (k, _) in enumerate(comp):
            t = b[(b.perbandingan == k) & b.aturan.str.startswith(r)].iloc[0]
            a.errorbar(t[e], i + (j - 1) * .24, xerr=1.96 * t[se], fmt=m, color=c, ms=4, lw=1.1, label=n if i == 0 else None)
    a.set_xlabel(lab)
    grid(a, "x")
ax[0].set_yticks(range(6), [c[1] for c in comp])
ax[0].invert_yaxis()
letter(ax[0], "a", -.1)
letter(ax[1], "b", -.06)
fig.subplots_adjust(left=.2, right=.99, top=.92, bottom=.29, wspace=.08)
fig.legend(*ax[0].get_legend_handles_labels(), loc="lower center", ncol=3, bbox_to_anchor=(.55, 0))
fig.savefig(out / "fig1_scoring_rules.png")

# Gambar 2: berhenti dini menurut jawaban pertama dan kemampuan awal
G = pd.read_csv(src / "gambar2_interval_kelas.csv")
fig, ax = plt.subplots(1, 2, figsize=(6.3, 2.6), sharey=True)
fig.subplots_adjust(left=.09, right=.99, top=.92, bottom=.2, wspace=.08)
for c, n, col, m, ls in ((0, "Answer only", "#4B4B4B", "o", "-"), (1, "Any support", "#0F766E", "D", "--")):
    for a, (p, u) in zip(ax, (("awal", ("benar", "salah")), ("sepertiga", ("rendah", "tengah", "tinggi")))):
        g = G[(G.panel == p) & (G.kondisi == c)].set_index("kelompok").loc[list(u)]
        a.errorbar(np.arange(len(u)) + (c - .5) * .12, g.persen, yerr=[g.persen - g.bawah, g.atas - g.persen],
                   fmt=m, ls=ls, color=col, ms=4.5, lw=1.2, label=n)
ax[0].set_xticks([0, 1], ["Correct", "Wrong, or asked for help"])
ax[0].set_xlabel("First answer in the experiment")
ax[0].set_xlim(-.4, 1.4)
ax[1].set_xticks(range(3), ["Lowest", "Middle", "Highest"])
ax[1].set_xlabel("Third of prior knowledge")
ax[0].set_ylabel("Left before third problem (%)")
ax[0].set_ylim(0, 30)
ax[0].legend(loc="upper left")
for a in ax:
    grid(a, "y")
letter(ax[0], "a", -.1)
letter(ax[1], "b", -.04)
fig.savefig(out / "fig2_early_stopping.png")

# Gambar 3: hasil simulasi pada empat skenario
sim = pd.read_csv(src / "simulasi_aturan_skor.csv")
R = list(dict.fromkeys(sim.aturan))
y = np.arange(9)[::-1]
judul = ["No effect\n", "More stopping\nonly", "More learning\nonly", "More learning,\nmore stopping"]
fig, axs = plt.subplots(1, 4, figsize=(6.2, 3.6), sharey=True)
fig.subplots_adjust(left=.185, right=.985, top=.87, bottom=.24, wspace=.14)
for a, s, t, l in zip(axs, dict.fromkeys(sim.skenario), judul, "abcd"):
    w = sim[sim.skenario == s].set_index("aturan").loc[R]
    a.axvline(2.5, color="0.6", lw=.8, ls=":", zorder=0)
    a.hlines(y, 0, 100, color="0.92", lw=.6, zorder=0)
    a.plot(w.pct_sig_positif, y + .14, "o", ms=4.8, color="#1F4E8C", label="Positive effect")
    a.plot(w.pct_sig_negatif, y - .14, "s", ms=4.5, mfc="white", mec="#C2410C", mew=1.2, label="Negative effect")
    a.set_xlim(-8, 108)
    a.set_xticks([0, 25, 50, 75, 100], ["0", "", "50", "", "100"])
    a.set_ylim(-.6, 8.6)
    a.tick_params(labelsize=8)
    a.set_title(f"({l}) {t}", fontsize=9, loc="left")
axs[0].set_yticks(y, R)
fig.text(.585, .125, "Repetitions with a significant effect (%)", ha="center", fontsize=9)
fig.legend(*axs[0].get_legend_handles_labels(), loc="lower center", bbox_to_anchor=(.585, 0), ncols=2)
fig.savefig(out / "fig3_simulation.png")

# Gambar 4: efek yang dilaporkan bila bantuan hanya mengubah berhenti
M = pd.read_csv(src / "peta_bias.csv")
fig, a = plt.subplots(figsize=(4.6, 2.9))
fig.subplots_adjust(left=.14, right=.98, top=.97, bottom=.17)
for r, col, m in (("Released score", "#C2410C", "o"), ("Article text, 0", "#1E4E8C", "s"), ("Mastery within 10", "#4B4B4B", "^")):
    v = M[(M.aturan == r) & (M.tambahan_dini <= 16)]
    a.scatter(v.tambahan_dini, v.bias, s=14, marker=m, color=col, label=r, zorder=3)
a.axhline(0, color="#999", lw=.8, ls="--")
a.set_xlabel("Extra students leaving before the third problem with support (points)")
a.set_ylabel("Effect without any learning (SD)")
a.set_xlim(0, 17)
grid(a, "y")
a.legend(loc="upper left")
fig.savefig(out / "fig4_effect_map.png")
