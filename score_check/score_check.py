"""Check how an experiment scores participants who did not finish.

Two checks:
  check_data        splits an observed effect into a part from who stops and a part from scores
  check_rule        runs a scoring function on simulated students for whom support changes only stopping

Command line:
  python score_check.py data.csv --condition condition --score score --finished finished
      [--experiment experiment] [--cluster class] [--problems problems] [--compare score2]
condition is 0 or 1, finished is 0 or 1, score has no missing values.
With --problems (number of problems seen), participants who stopped before the third problem form their own group.
Use it when the score depends on the number of problems: finished or not finished alone can hide most of the part from stopping.
With --compare (a second score for the same participants), the difference between the two effects is estimated directly.
"""
import argparse
import numpy as np
import pandas as pd


def split_effect(experiment, condition, score, group, weight=None):
    """Exact split of the experiment-adjusted effect. group: integer codes 0..G-1.

    Returns (effect, part from who is in each group, part from scores inside the groups).
    """
    e = pd.factorize(np.asarray(experiment))[0]
    t, y, g = np.asarray(condition, int), np.asarray(score, float), np.asarray(group, int)
    w = np.ones(len(y)) if weight is None else np.asarray(weight, float)
    G, m = g.max() + 1, e.max() + 1
    cell = (e * 2 + t) * G + g
    n = np.bincount(cell, w, m * 2 * G).reshape(m, 2, G)
    s = np.bincount(cell, w * y, m * 2 * G).reshape(m, 2, G)
    N = n.sum(2)
    keep = (N > 0).all(1)
    if not keep.any():
        raise ValueError("no experiment has participants in both conditions")
    n, s, N = n[keep], s[keep], N[keep]
    share = n / N[:, :, None]
    mean = np.divide(s, n, out=np.full_like(s, np.nan), where=n > 0)
    mean = np.where(n > 0, mean, mean[:, ::-1])   # group empty in one condition: use the other
    mean = np.nan_to_num(mean)                    # group empty in both: share is 0
    v = N[:, 0] * N[:, 1] / N.sum(1)
    v = v / v.sum()
    who = ((share[:, 1] - share[:, 0]) * mean.mean(1)).sum(1)
    within = (share.mean(1) * (mean[:, 1] - mean[:, 0])).sum(1)
    return float(v @ (who + within)), float(v @ who), float(v @ within)


def check_data(data, condition, score, finished, experiment=None, cluster=None, problems=None, early=3, boot=1000, seed=1, compare=None):
    """Return a dict with completion by condition and the split of the effect, in SD units.

    compare: column with a second score; adds its effect and the difference (score minus compare).
    """
    d = data.reset_index(drop=True)
    if d[[condition, score, finished] + ([compare] if compare else [])].isna().any().any():
        raise ValueError("condition, finished and the scores must not have missing values")
    for c in (condition, finished):
        if not set(d[c].unique()) <= {0, 1}:
            raise ValueError(f"{c} must be 0 or 1")
    if d[condition].nunique() < 2:
        raise ValueError("both conditions are needed")
    e = d[experiment] if experiment else pd.Series(0, d.index)

    def standardize(column):
        g = d[column].groupby(e)
        z = (d[column] - g.transform("mean")) / g.transform("std")
        if z.isna().any():
            raise ValueError("an experiment has a constant score")
        return z

    y = standardize(score)
    t, f = d[condition].astype(int), d[finished].astype(int)
    stage = np.where(f == 1, 2, np.where(d[problems] < early, 0, 1)) if problems else f.to_numpy()
    c = pd.factorize(d[cluster])[0] if cluster else np.arange(len(d))
    rng, C = np.random.default_rng(seed), c.max() + 1
    y2 = standardize(compare) if compare else None

    def estimates(w=None):
        r = split_effect(e, t, y, stage, w)
        if compare:
            other = split_effect(e, t, y2, stage, w)[0]
            r += (other, r[0] - other)
        return r

    est = estimates()
    b = np.array([estimates(np.bincount(rng.integers(0, C, C), minlength=C)[c]) for _ in range(boot)])
    lo, hi = np.percentile(b, [2.5, 97.5], axis=0)
    out = {"finished_0": f[t == 0].mean(), "finished_1": f[t == 1].mean(),
           "mean_score_finished": y[f == 1].mean(), "mean_score_not_finished": y[f == 0].mean(),
           "stopped_above_best_finisher": float((y[f == 0] > y[f == 1].groupby(e[f == 1]).max().reindex(e[f == 0]).values).mean()) if (f == 0).any() else 0.0}
    if problems:
        out["early_0"], out["early_1"] = (stage[t == 0] == 0).mean(), (stage[t == 1] == 0).mean()
    out["stopped_scores_vary"] = bool((y[f == 0].groupby(e[f == 0]).nunique() > 1).any())
    for i, k in enumerate(("effect", "from_who_stops", "from_scores", "effect_compare", "difference")[:len(est)]):
        out[k], out[k + "_low"], out[k + "_high"] = est[i], lo[i], hi[i]
    return out


def simulate_students(n, support_stops, rng, max_problems=60):
    """Mastery is three correct answers in a row. Support never changes the chance of a correct answer."""
    k = rng.standard_normal(n)
    run, x = np.zeros(n, int), np.zeros(n, int)
    done, active = np.zeros(n, bool), np.ones(n, bool)
    for t in range(1, max_problems + 1):
        right = rng.random(n) < 1 / (1 + np.exp(-(0.35 + 0.41 * k)))
        run = np.where(right, run + 1, 0)
        x[active] = t
        done |= active & (run >= 3)
        active &= ~done
        h = (-3.0 if t < 3 else -3.3) + 0.18 * ~right - 0.3 * k + (support_stops if t < 3 else 0)
        active &= ~(rng.random(n) < 1 / (1 + np.exp(-h)))
    return x, done


def check_rule(rule, n=500, support_stops=0.5, runs=1000, seed=1):
    """rule(problems, finished) -> scores (nan = excluded). Percent of runs with a significant effect.

    n: students per condition. support_stops: added log odds of leaving at problems 1 and 2.
    """
    rng, z = np.random.default_rng(seed), []
    for _ in range(runs):
        a = np.asarray(rule(*simulate_students(n, 0.0, rng)), float)
        b = np.asarray(rule(*simulate_students(n, support_stops, rng)), float)
        a, b = a[~np.isnan(a)], b[~np.isnan(b)]
        z.append((b.mean() - a.mean()) / np.sqrt(a.var(ddof=1) / len(a) + b.var(ddof=1) / len(b)))
    z = np.array(z)
    return {"false_benefit_percent": 100 * np.mean(z > 1.96), "significant_harm_percent": 100 * np.mean(z < -1.96)}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("csv")
    for a in ("condition", "score", "finished"):
        p.add_argument("--" + a, default=a)
    p.add_argument("--experiment")
    p.add_argument("--cluster")
    p.add_argument("--problems")
    p.add_argument("--compare")
    a = p.parse_args()
    r = check_data(pd.read_csv(a.csv), a.condition, a.score, a.finished, a.experiment, a.cluster, a.problems, compare=a.compare)
    ci = lambda k: f"{r[k]:.3f} (95% CI {r[k + '_low']:.3f} to {r[k + '_high']:.3f})"
    print(f"Finished: {100 * r['finished_0']:.1f}% in condition 0, {100 * r['finished_1']:.1f}% in condition 1")
    if a.problems:
        print(f"Left before problem 3: {100 * r['early_0']:.1f}% in condition 0, {100 * r['early_1']:.1f}% in condition 1")
    print(f"Mean score (SD units): finished {r['mean_score_finished']:.2f}, not finished {r['mean_score_not_finished']:.2f}")
    print("Effect:", ci("effect"))
    print("  from who stops, and when:" if a.problems else "  from who finishes:", ci("from_who_stops"))
    print("  from scores inside the groups:", ci("from_scores"))
    if a.compare:
        print(f"Effect under {a.compare}:", ci("effect_compare"))
        print("Difference between the two effects:", ci("difference"))
    if r["stopped_scores_vary"] and not a.problems:
        print("WARNING: scores differ among participants who did not finish, so this split can hide a part from when they stopped. Use --problems.")
    if r["mean_score_not_finished"] > r["mean_score_finished"]:
        print("WARNING: participants who did not finish score higher on average than those who did.")
    if r["stopped_above_best_finisher"] > 0:
        print(f"WARNING: {100 * r['stopped_above_best_finisher']:.1f}% of participants who did not finish score above the best finisher.")
    if r["from_who_stops_low"] > 0 or r["from_who_stops_high"] < 0:
        print("WARNING: the effect includes a clear part that comes only from a difference in who stops.")


if __name__ == "__main__":
    main()
