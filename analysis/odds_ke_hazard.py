"""Log rasio odds berhenti (Tabel 8) dibandingkan dengan log rasio hazard (Tabel B4), dalam dua langkah.

Pakai: python odds_ke_hazard.py <folder data OSF 59shv> <folder hasil>
Memakai persiapan data dari uji_asumsi_survival.py.
"""
import sys
from pathlib import Path

import pandas as pd

kode = (Path(__file__).parent / "uji_asumsi_survival.py").read_text()
exec(kode[:kode.index("rows = []\nfor name, q in sets.items():")])
F, T = "quit ~ condition + C(strat)", "condition"
rows = []
for name, q in sets.items():
    r = person_period(q.reset_index(drop=True))
    a, b = drop_flat(r[r.master == 0], "quit"), drop_flat(r, "quit").reset_index(drop=True)
    cll = smf.glm(F, b, family=sm.families.Binomial(sm.families.links.CLogLog())).fit()
    rows.append((name, glm(F, a).params[T], glm(F, b).params[T], cll.params[T]))
R = pd.DataFrame(rows, columns=["perbandingan", "log_odds_tabel8", "log_odds_siswa_tuntas_ikut_berisiko", "log_hazard"])
R.to_csv(out / "odds_ke_hazard.csv", index=False)
print(R.round(3).to_string())
