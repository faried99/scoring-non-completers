"""Uji ketahanan efek bantuan belajar terhadap cara menskor siswa yang tidak selesai.

Pakai: python uji_ketahanan.py <folder berisi file dari https://osf.io/59shv/>
Perlu: processed_experiment_data.csv dan experiment_dataset_2021-09-23.zip.
Data tidak disertakan karena syaratnya melarang distribusi ulang.
"""
import io
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.multitest import multipletests

src = Path(sys.argv[1])
d = pd.read_csv(src / "processed_experiment_data.csv")
raw = zipfile.ZipFile(src / "experiment_dataset_2021-09-23.zip")
KEY = ["experiment_id", "student_id"]
PTM = "problems to mastery"


def member(exp, suffix):
    z = zipfile.ZipFile(io.BytesIO(raw.read(f"{exp}.zip")))
    name = next(n for n in z.namelist() if n.endswith(suffix))
    return pd.read_csv(z.open(name), low_memory=False)


parts = []
for exp in d.loc[d.dependent_measure == PTM, "experiment_id"].unique():
    logs = member(exp, "alogs.csv")[KEY + ["condition_problem_count"]]
    parts.append(logs.merge(member(exp, "priors.csv")[["student_id", "class_id"]], on="student_id"))
d = d.merge(pd.concat(parts), on=KEY, how="left")

ptm = d.dependent_measure == PTM
d["done"] = d.assignment_completed
d["y_file"] = d.normalized_student_learning
# Tabel 5 paper: 0 bila tidak selesai, selain itu sqrt(3/x)
d["raw_paper"] = np.where(d.done == 1, np.sqrt(3 / d.condition_problem_count.clip(lower=3)), 0)
students = d.drop_duplicates(KEY)
stat = students[students.dependent_measure == PTM].groupby("experiment_id").raw_paper.agg(["mean", "std"])
z = (d.raw_paper - d.experiment_id.map(stat["mean"])) / d.experiment_id.map(stat["std"])
d["y_paper"] = np.where(ptm, z, d.y_file)
prior = students.student_prior_average_correctness
d["pz"] = (d.student_prior_average_correctness - prior.mean()) / prior.std()
d["quit12"] = ((d.done == 0) & (d.condition_problem_count <= 2)).astype(float)

print("Korelasi skor CSV dengan -ln(jumlah soal), per eksperimen:")
s = students[students.dependent_measure == PTM]
print(s.groupby("experiment_id")[["condition_problem_count", "y_file"]]
      .apply(lambda g: (-np.log(g.condition_problem_count)).corr(g.y_file)).describe()[["count", "min", "max"]])

rows = []
for pair, g in d.groupby("independent_measure_pair"):
    fe = "" if g.experiment_id.nunique() == 1 else " + C(experiment_id)"
    row = {"pair": pair, "n": len(g)}
    for y in ["y_file", "y_paper"]:
        a = smf.ols(f"{y} ~ condition{fe}", g).fit(cov_type="HC2")
        b = smf.ols(f"{y} ~ condition*pz{fe}", g[g.pz.notna()]).fit(cov_type="HC2")
        row |= {f"ate_{y}": a.params["condition"], f"ate_p_{y}": a.pvalues["condition"],
                f"int_{y}": b.params["condition:pz"], f"int_p_{y}": b.pvalues["condition:pz"]}
    rows.append(row)
res = pd.DataFrame(rows)
for c in [c for c in res if "_p_" in c]:
    res[c.replace("_p_", "_q_")] = multipletests(res[c], method="fdr_bh")[1]
print(res.round(3).to_string())
for c in [c for c in res if "_q_" in c]:
    print(c, "< 0,05:", int((res[c] < 0.05).sum()))

t = d[ptm & d.independent_measure_pair.str.startswith("Answer Only vs") & d.pz.notna()]
pool = t.sort_values("condition", kind="stable").drop_duplicates(KEY)
print("\nSemua bantuan vs hanya jawaban, n =", len(pool))
for y, g in [("y_file", pool), ("y_paper", pool), ("done", pool), ("quit12", pool),
             ("y_file", pool[pool.done == 1])]:
    m = smf.ols(f"{y} ~ condition*pz + C(experiment_id) + C(experiment_id):pz", g).fit(
        cov_type="cluster", cov_kwds={"groups": g.class_id.astype("category").cat.codes})
    print(y, len(g), m.params[["condition", "condition:pz"]].round(3).to_dict(),
          m.bse[["condition", "condition:pz"]].round(3).to_dict(),
          m.pvalues[["condition", "condition:pz"]].round(4).to_dict())
