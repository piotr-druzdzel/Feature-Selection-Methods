from __future__ import annotations

import numpy as np
import pandas as pd

from featsel.synthetic import COPIES, COPY_CORRELATION, SIGNALS, make_known_truth, signals_found


def test_the_same_seed_gives_the_same_data() -> None:
    first, second = make_known_truth(3, rows=50), make_known_truth(3, rows=50)

    pd.testing.assert_frame_equal(first[0], second[0])
    pd.testing.assert_series_equal(first[1], second[1])


def test_the_noise_columns_come_on_top_of_signals_and_copies() -> None:
    features, outcome = make_known_truth(0, rows=30, numeric_noise=7)

    assert list(features.columns[:8]) == [*SIGNALS, *COPIES]
    assert features.shape == (30, 8 + 1 + 3 + 7)
    assert set(outcome) <= {0, 1}


def test_each_signal_works_the_way_the_docstring_says() -> None:
    features, outcome = make_known_truth(1, rows=100_000, numeric_noise=0)
    ones, zeros = features[outcome == 1], features[outcome == 0]
    gap = {name: ones[name].mean() - zeros[name].mean() for name in [*SIGNALS, "noise_yes_no_1"]}

    assert gap["strong"] > gap["medium"] > 0.2
    assert gap["yes_no"] > 0.05
    # No difference in means for the U-shape and the XOR pair ...
    for name in ("u_shape", "xor_a", "xor_b", "noise_yes_no_1"):
        assert abs(gap[name]) < 0.02
    # ... but the U-shape shows in the square, and the pair in the product.
    assert outcome[features["u_shape"].abs() > 1.5].mean() > outcome.mean() + 0.1
    assert outcome[features["xor_a"] * features["xor_b"] > 0].mean() > outcome.mean() + 0.1


def test_copies_correlate_with_their_originals() -> None:
    features, _ = make_known_truth(2, rows=100_000, numeric_noise=0)

    for copy, original in COPIES.items():
        assert np.isclose(features[copy].corr(features[original]), COPY_CORRELATION, atol=0.005)


def test_a_copy_counts_as_its_original_but_only_once() -> None:
    assert signals_found(["strong", "strong_copy"]) == 1
    assert signals_found(["strong_copy", "yes_no", "noise_1", "noise_category"]) == 2
    assert signals_found(SIGNALS) == 6
    assert signals_found([]) == 0
