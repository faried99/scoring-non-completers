"""Planned reanalysis of the 2016 ASSISTments experiments (Selent, Patikorn, Heffernan). The plan was not registered.

Blind run, condition labels shuffled:  python uji_ulang_selent.py ThisOne.csv out_blind
Final run, real labels:                python uji_ulang_selent.py ThisOne.csv out --unblind
"""
import argparse
import hashlib
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from statsmodels.duration.hazard_regression import PHReg
from statsmodels.stats.multitest import multipletests

SHA256 = "e3d54c00cce330a1b1b771e9d98a6acbfc38162fb85f14e213a3f1a1785209c2"
SEED = 20261224
MAIN, NAIVE, TEXT0 = "mastery_10", "naive", "text_zero"


def load(path):
    if hashlib.sha256(Path(path).read_bytes()).hexdigest() != SHA256:
        raise SystemExit("The input file differs from the version used in the paper.")
    r = pd.read_csv(path, encoding="latin-1", low_memory=False)
    return pd.DataFrame({
        "exp": r["problem_set"], "cls": r["Class ID"], "t": (r["InferredCondition"] == "E").astype(int),
        "seen": r["ProblemCount"], "done": r["complete"], "prior": r["Prior Percent Correct"],
        "saw_difference": r["ExperiencedCondition"].astype(bool)})


def eligible(d):
    """Experiments whose file contains at least one student who left before the third problem."""
    early = (d.done == 0) & (d.seen < 3)
    return d[early.groupby(d.exp).transform("any")].reset_index(drop=True)


def score(d):
    """Add the scoring rules, standardized within experiment, and the outcomes for H1 to H4."""
    d = d.copy()
    done, x = d.done == 1, d.seen.clip(lower=1)
    lx = -np.log(x)
    p90 = d.exp.map(x[done].groupby(d.exp[done]).quantile(0.9))
    raw = pd.DataFrame({
        NAIVE: lx,
        TEXT0: np.where(done, np.sqrt(3 / x.clip(lower=3)), 0.0),
        "worst_rank": pd.Series(np.where(done, -x, -1e6), d.index).groupby(d.exp).rank(),
        "p90": np.where(done, lx, np.minimum(lx, -np.log(p90))),
        "mastery_5": (done & (x <= 5)).astype(float),
        MAIN: (done & (x <= 10)).astype(float),
        "completion": done.astype(float),
        "finishers": lx.where(done)}, index=d.index)
    g = raw.groupby(d.exp)
    z = (raw - g.transform("mean")) / g.transform("std")
    d[list(z)] = z
    d["pz"] = d.groupby("exp").prior.transform(lambda v: (v - v.mean()) / v.std())
    d["h1"] = z[NAIVE] - z[MAIN]
    d["h2"] = (~done & (d.seen < 3)).astype(float)
    d["h4"] = z[NAIVE] - z[TEXT0]
    return d


def t2(est, se):
    """Squared t statistic; 0 when the outcome does not vary in either group."""
    return np.divide(est, se, out=np.zeros_like(est), where=se > 0) ** 2


def mean_diff(y, T):
    """Difference in means and HC2 standard error for each row of the 0/1 matrix T."""
    n, n1 = len(y), T.sum(1)
    n0, s1, q1 = n - n1, T @ y, T @ (y * y)
    s0, q0 = y.sum() - s1, (y * y).sum() - q1
    v1 = (q1 - s1 ** 2 / n1) / (n1 - 1)
    v0 = (q0 - s0 ** 2 / n0) / (n0 - 1)
    return s1 / n1 - s0 / n0, np.sqrt(v1 / n1 + v0 / n0)


def slope_diff(y, p, T):
    """Difference between the two groups' slopes on p, with an HC0 standard error."""
    est, var = 0.0, 0.0
    for W, sign in ((T, 1), (1 - T, -1)):
        n = W.sum(1, keepdims=True)
        pc = (p - (W @ p)[:, None] / n) * W
        yc = (y - (W @ y)[:, None] / n) * W
        sxx = (pc ** 2).sum(1, keepdims=True)
        b = (pc * yc).sum(1, keepdims=True) / sxx
        est = est + sign * b[:, 0]
        var = var + ((pc * (yc - b * pc)) ** 2).sum(1) / sxx[:, 0] ** 2
    return est, np.sqrt(var)


def heterogeneity_test(d, col, rng, B, inter=False, by_class=False):
    """Q = sum of squared t statistics over experiments; p value from shuffling condition within experiment
    (or within class inside the experiment)."""
    obs, null, rows = 0.0, np.zeros(B), []
    for e, q in d.groupby("exp"):
        q = q[q[col].notna() & (q.pz.notna() if inter else True)]
        q = q.sort_values("cls", kind="stable")
        block = q.cls.astype("category").cat.codes.to_numpy() if by_class else 0
        y, t, p = q[col].to_numpy(float), q.t.to_numpy(float), q.pz.to_numpy(float)
        f = (lambda T: slope_diff(y, p, T)) if inter else (lambda T: mean_diff(y, T))
        b, se = f(t[None])
        obs += t2(b, se)[0]
        for i in range(0, B, 250):
            T = t[np.argsort(block + rng.random((min(250, B - i), len(t))), axis=1)]
            bb, ss = f(T)
            null[i:i + len(T)] += t2(bb, ss)
        rows.append((e, len(q), b[0], se[0]))
    k = len(rows)
    r = pd.DataFrame(rows, columns=["exp", "n", "est", "se"])
    v = r[r.se > 0]
    m, w = len(v), 1 / v.se ** 2
    q_iv = (w * (v.est - (w * v.est).sum() / w.sum()) ** 2).sum()
    tau2 = max(0.0, (q_iv - (m - 1)) / (w.sum() - (w ** 2).sum() / w.sum()))
    wr = 1 / (v.se ** 2 + tau2)
    mu, se = (wr * v.est).sum() / wr.sum(), wr.sum() ** -0.5
    return dict(Q=obs, k=k, p=(1 + (null >= obs).sum()) / (B + 1), mean=mu, lo=mu - 1.96 * se, hi=mu + 1.96 * se,
                tau=tau2 ** 0.5), r


def all_rules(d):
    """Effect of condition E in each experiment under all nine rules, with Benjamini-Hochberg q values within rule."""
    rows = []
    for e, q in d.groupby("exp"):
        for rule in [NAIVE, TEXT0, "worst_rank", "p90", "mastery_5", MAIN, "completion", "finishers"]:
            y = q[q[rule].notna()]
            b, se = mean_diff(y[rule].to_numpy(float), y.t.to_numpy(float)[None])
            rows.append((e, rule, len(y), b[0], se[0]))
        m = PHReg(q.seen.clip(lower=1).to_numpy(float), q[["t"]].to_numpy(float), status=q.done.to_numpy(), ties="efron").fit()
        rows.append((e, "censored_log_hr", len(q), m.params[0], m.bse[0]))
    r = pd.DataFrame(rows, columns=["exp", "rule", "n", "est", "se"])
    r["p"] = 2 * stats.norm.sf(abs(r.est / r.se))
    r["q"] = r.groupby("rule").p.transform(lambda v: multipletests(v, method="fdr_bh")[1])
    return r


def tests(d, rng, B, by_class=False):
    out, per = [], []
    for name, col, inter in [("H1 naive minus main rule", "h1", False), ("H2 early leaving", "h2", False),
                             ("H3 interaction, naive minus main rule", "h1", True), ("H4 naive minus article text", "h4", False)]:
        s, r = heterogeneity_test(d, col, rng, B, inter, by_class)
        out.append({"test": name, **s})
        per.append(r.assign(test=name))
    out = pd.DataFrame(out)
    out.loc[1:, "p_holm"] = multipletests(out.p[1:], method="holm")[1]
    return out, pd.concat(per)


def main():
    a = argparse.ArgumentParser()
    a.add_argument("data")
    a.add_argument("out", type=Path)
    a.add_argument("--unblind", action="store_true")
    a.add_argument("--shuffles", type=int, default=10000)
    a = a.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(SEED)
    full = load(a.data)
    if not a.unblind:
        full["t"] = full.groupby("exp").t.transform(lambda v: rng.permutation(v.to_numpy()))
        print("BLIND RUN: condition labels are shuffled; the numbers mean nothing.")
    d = eligible(full)
    main_t, per = tests(score(d), rng, a.shuffles)
    main_t.to_csv(a.out / "tests.csv", index=False)
    per.to_csv(a.out / "tests_by_experiment.csv", index=False)
    rules = all_rules(score(d))
    rules.to_csv(a.out / "nine_rules.csv", index=False)
    print(len(d), "records,", d.exp.nunique(), "experiments\n", main_t.round(4).to_string())
    print(rules.assign(pos=(rules.q < .05) & (rules.est > 0), neg=(rules.q < .05) & (rules.est < 0))
          .groupby("rule")[["pos", "neg"]].sum())
    sens = {"all 22 experiments": full, "without zero-problem records": d[d.seen > 0],
            "only students who met the difference": d[d.saw_difference]}
    s = pd.concat([tests(score(v), rng, a.shuffles)[0].assign(sample=k) for k, v in sens.items()]
                  + [tests(score(d), rng, a.shuffles, by_class=True)[0].assign(sample="shuffled within class")])
    s.to_csv(a.out / "sensitivity.csv", index=False)
    print(s.round(4).to_string())


if __name__ == "__main__":
    main()
