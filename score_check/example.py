"""Write example.csv (simulated students, no real data) and test three scoring rules."""
import sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
from score_check import check_rule, simulate_students

rng = np.random.default_rng(5)
parts = []
for t in (0, 1):
    x, d = simulate_students(1500, 0.6 * t, rng)
    parts.append(pd.DataFrame({"condition": t, "problems": x, "finished": d.astype(int), "score": -np.log(x), "mastery10": (d & (x <= 10)).astype(int)}))
pd.concat(parts).to_csv("example.csv", index=False)

RULES = {"minus log of problems seen": lambda x, d: -np.log(x),
         "zero for non-completers": lambda x, d: np.where(d, np.sqrt(3 / x), 0),
         "finishers only": lambda x, d: np.where(d, -np.log(x), np.nan)}
for name, rule in RULES.items():
    print(name, check_rule(rule, n=1500, runs=500))
