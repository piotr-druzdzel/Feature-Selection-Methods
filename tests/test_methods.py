from __future__ import annotations

import numpy as np
import pandas as pd
import pytest
from sklearn.feature_selection import chi2

from featsel.methods import chi_squared, gaussian_mutual_information, mrmr, relieff


@pytest.fixture
def categories() -> tuple[pd.DataFrame, pd.Series[int]]:
    rng = np.random.default_rng(0)
    outcome = pd.Series(rng.integers(0, 2, 300))
    grade = pd.Series(rng.choice(["low", "mid", "high"], 300)).where(outcome == 1, "low")
    return pd.DataFrame({"grade": grade, "side": rng.choice(["l", "r"], 300)}), outcome


def test_chi_squared_of_a_known_table() -> None:
    # 2 x 2 table [[30, 10], [10, 30]]: every expected count is 20, so 4 * 10² / 20 = 20.
    feature = pd.DataFrame({"x": ["a"] * 40 + ["b"] * 40})
    outcome = pd.Series([0] * 30 + [1] * 10 + [0] * 10 + [1] * 30)

    row = chi_squared(feature, outcome).loc["x"]

    assert row["statistic"] == pytest.approx(20)
    assert row["dof"] == 1
    assert row["p_value"] == pytest.approx(7.744e-06, rel=1e-3)


def test_chi_squared_equals_scikit_learn_on_one_hot_columns(
    categories: tuple[pd.DataFrame, pd.Series[int]],
) -> None:
    features, outcome = categories
    table = chi_squared(features, outcome)

    for name in ("grade", "side"):
        one_hot = pd.get_dummies(features[name], dtype=float)
        assert chi2(one_hot, outcome)[0].sum() == pytest.approx(table["statistic"][name])


def test_chi_squared_ignores_how_categories_are_numbered(
    categories: tuple[pd.DataFrame, pd.Series[int]],
) -> None:
    features, outcome = categories
    one_way = features["grade"].map({"low": 0, "mid": 1, "high": 2}).to_frame()
    other_way = features["grade"].map({"low": 2, "mid": 0, "high": 1}).to_frame()

    pd.testing.assert_frame_equal(chi_squared(one_way, outcome), chi_squared(other_way, outcome))
    # The same function of scikit-learn on the numbers themselves gives two different answers.
    assert chi2(one_way, outcome)[0][0] != pytest.approx(chi2(other_way, outcome)[0][0], rel=0.1)


def test_chi_squared_bins_numeric_features() -> None:
    rng = np.random.default_rng(1)
    x = rng.standard_normal(1000)
    outcome = pd.Series((np.abs(x) > 1).astype(int))

    row = chi_squared(pd.DataFrame({"x": x}), outcome, bins=4).loc["x"]

    assert row["dof"] == 3
    assert row["p_value"] < 1e-10


def test_mrmr_passes_over_a_copy() -> None:
    relevance = np.array([1.0, 0.9, 0.5, 0.1])
    redundancy = np.zeros((4, 4))
    redundancy[0, 1] = redundancy[1, 0] = 2.0  # the second feature repeats the first

    assert mrmr(relevance, redundancy, 3) == [0, 2, 3]
    assert mrmr(relevance, np.zeros((4, 4)), 3) == [0, 1, 2]


@pytest.mark.parametrize("k", [0, 5])
def test_mrmr_rejects_an_impossible_k(k: int) -> None:
    with pytest.raises(ValueError, match="between 1 and 4"):
        mrmr(np.ones(4), np.zeros((4, 4)), k)


def test_gaussian_mutual_information_matches_the_formula() -> None:
    rng = np.random.default_rng(2)
    a = rng.standard_normal(200_000)
    b = 0.8 * a + 0.6 * rng.standard_normal(200_000)
    information = gaussian_mutual_information(pd.DataFrame({"a": a, "b": b}))

    assert information[0, 1] == pytest.approx(-0.5 * np.log(1 - 0.8**2), rel=0.02)
    assert np.allclose(information, information.T)
    assert np.isfinite(information).all()


def test_relieff_sees_an_interaction_that_no_single_feature_shows() -> None:
    rng = np.random.default_rng(3)
    features = pd.DataFrame(rng.uniform(-1, 1, (600, 5)), columns=list("abcde"))
    outcome = (features["a"] * features["b"] > 0).astype(int)

    scores = relieff(features, outcome.to_numpy())

    assert min(scores[0], scores[1]) > 2 * max(scores[2:])


def test_relieff_by_hand() -> None:
    # One feature, scaled to 0, 0.1, 0.9, 1. Each row: nearest miss minus nearest hit.
    features = pd.DataFrame({"x": [0.0, 1.0, 9.0, 10.0]})
    hits = 0.1
    misses = (0.9 + 0.8 + 0.8 + 0.9) / 4

    assert relieff(features, [0, 0, 1, 1], neighbours=1) == pytest.approx([misses - hits])


def test_relieff_needs_enough_neighbours() -> None:
    with pytest.raises(ValueError, match="more rows"):
        relieff(pd.DataFrame({"x": [0.0, 1.0, 2.0, 3.0]}), [0, 0, 1, 1], neighbours=2)
