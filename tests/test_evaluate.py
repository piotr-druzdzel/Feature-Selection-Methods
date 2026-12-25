from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from featsel.evaluate import (
    by_attribute,
    corrected_interval,
    leaky_and_honest_accuracy,
    selection_matrix,
    stability,
    top_k,
)


def test_top_k_orders_by_score_and_never_picks_a_dropped_feature() -> None:
    scores = pd.Series({"a": 0.1, "b": 0.0, "c": 3.0, "d": -1.0})

    assert top_k(scores, 2) == ["c", "a"]
    assert top_k(scores, 4) == ["c", "a", "d"]


def test_by_attribute_combines_the_columns_of_one_attribute() -> None:
    scores, origin = [1.0, 2.0, 3.0], ["size", "side", "side"]

    assert by_attribute(scores, origin).to_dict() == {"size": 1.0, "side": 5.0}
    assert by_attribute(scores, origin, how="max").to_dict() == {"size": 1.0, "side": 3.0}
    assert list(by_attribute(scores, origin).index) == ["size", "side"]


def test_selection_matrix() -> None:
    matrix = selection_matrix([{"a"}, {"a", "c"}], ["a", "b", "c"])

    assert matrix.to_numpy().tolist() == [[True, False, False], [True, False, True]]


def test_stability_is_one_when_nothing_changes_and_about_zero_at_random() -> None:
    names = [f"f{i}" for i in range(10)]
    rng = np.random.default_rng(0)
    same = selection_matrix([names[:3]] * 5, names)
    random = selection_matrix([list(rng.permutation(names)[:3]) for _ in range(2000)], names)

    assert stability(same) == pytest.approx(1)
    assert stability(random) == pytest.approx(0, abs=0.01)


def test_stability_by_hand() -> None:
    # Two runs, two features, one pick each, never the same: s² = 2 * 0.25, share 0.5.
    assert stability(selection_matrix([{"a"}, {"b"}], ["a", "b"])) == pytest.approx(-1)


@pytest.mark.parametrize("picks", [[{"a", "b"}, {"a", "b"}], [set(), set()], [{"a"}]])
def test_stability_is_undefined_for_trivial_selections(picks: list[set[str]]) -> None:
    with pytest.raises(ValueError, match=r"undefined|at least two"):
        stability(selection_matrix(picks, ["a", "b"]))


def test_selecting_before_cross_validation_finds_a_signal_in_pure_noise() -> None:
    pairs = [leaky_and_honest_accuracy(seed, candidates=1000) for seed in range(5)]
    leaky, honest = np.mean(pairs, axis=0)

    assert leaky > 0.7
    assert abs(honest - 0.5) < 0.1


def test_without_a_choice_there_is_nothing_to_leak() -> None:
    leaky, honest = leaky_and_honest_accuracy(0, candidates=20, keep=20)

    assert leaky == pytest.approx(honest)


def test_corrected_interval_by_hand() -> None:
    # Mean 2, variance 1, n = 3: error sqrt(1/3 + 1/4), t(0.975, 2 degrees of freedom) = 4.3027.
    low, high = corrected_interval([1.0, 2.0, 3.0], test_to_train=0.25)

    assert (low + high) / 2 == pytest.approx(2)
    assert (high - low) / 2 == pytest.approx(4.3027 * (1 / 3 + 1 / 4) ** 0.5, rel=1e-4)


def test_corrected_interval_needs_a_spread() -> None:
    with pytest.raises(ValueError, match="at least two"):
        corrected_interval([0.1], test_to_train=0.25)
