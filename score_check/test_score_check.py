import numpy as np
import pandas as pd
import pytest
from score_check import check_data, check_rule, simulate_students, split_effect


def fake(n=4000, stops=1.0, seed=3):
    rng = np.random.default_rng(seed)
    parts = []
    for t in (0, 1):
        x, d = simulate_students(n, stops * t, rng)
        parts.append(pd.DataFrame({"condition": t, "x": x, "finished": d.astype(int)}))
    return pd.concat(parts, ignore_index=True)


def test_split_adds_up_to_adjusted_effect():
    rng = np.random.default_rng(0)
    n = 900
    e, t, g = rng.integers(0, 3, n), rng.integers(0, 2, n), rng.integers(0, 3, n)
    y = rng.normal(size=n) + g + e
    X = np.column_stack([t, *(e == k for k in range(3))]).astype(float)
    ols = np.linalg.lstsq(X, y, rcond=None)[0][0]
    total, who, within = split_effect(e, t, y, g)
    assert total == pytest.approx(ols)
    assert who + within == pytest.approx(total)


def test_group_missing_in_one_condition():
    total, who, within = split_effect([0] * 4, [0, 0, 1, 1], [1., 1., 1., 5.], [0, 0, 0, 1])
    assert (total, who, within) == pytest.approx((2.0, 2.0, 0.0))


def test_count_score_gives_effect_from_stopping_only():
    d = fake()
    d["score"] = -np.log(d.x)
    r = check_data(d, "condition", "score", "finished", boot=200)
    assert r["effect_low"] > 0
    assert r["stopped_above_best_finisher"] > 0
    three = check_data(d, "condition", "score", "finished", problems="x", boot=200)
    assert three["effect"] == pytest.approx(r["effect"])
    assert three["from_who_stops"] > 0.9 * three["effect"]


def test_zero_score_goes_the_other_way():
    d = fake()
    d["score"] = np.where(d.finished == 1, np.sqrt(3 / d.x), 0)
    assert check_data(d, "condition", "score", "finished", boot=200)["from_who_stops_high"] < 0


def test_difference_between_two_scores():
    d = fake()
    d["count"], d["m10"] = -np.log(d.x), ((d.finished == 1) & (d.x <= 10)).astype(int)
    a = check_data(d, "condition", "count", "finished", boot=200, compare="m10")
    b = check_data(d, "condition", "m10", "finished", boot=200)
    assert a["effect_compare"] == pytest.approx(b["effect"])
    assert a["difference"] == pytest.approx(a["effect"] - b["effect"])
    assert a["difference_low"] > 0
    same = check_data(d, "condition", "count", "finished", boot=50, compare="count")
    assert same["difference_low"] == same["difference_high"] == 0


def test_rules_on_simulated_students():
    count = check_rule(lambda x, d: -np.log(x), n=1500, runs=200)
    finishers = check_rule(lambda x, d: np.where(d, -np.log(x), np.nan), n=1500, runs=200)
    assert count["false_benefit_percent"] > 50
    assert finishers["false_benefit_percent"] < 10


def test_bad_input_is_refused():
    d = pd.DataFrame({"condition": [0, 1, 1], "score": [1., None, 2.], "finished": [1, 0, 1]})
    with pytest.raises(ValueError):
        check_data(d, "condition", "score", "finished")


def test_varying_scores_of_stoppers_are_reported():
    d = fake()
    d["count"], d["m10"] = -np.log(d.x), ((d.finished == 1) & (d.x <= 10)).astype(int)
    assert check_data(d, "condition", "count", "finished", boot=20)["stopped_scores_vary"]
    assert not check_data(d, "condition", "m10", "finished", boot=20)["stopped_scores_vary"]
