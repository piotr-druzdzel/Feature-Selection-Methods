"""Synthetic data whose informative features are known, so that a selection can be marked.

Six features drive the outcome, each in a way that some selection methods find hard:

* ``strong`` and ``medium``: the higher the value, the likelier a 1;
* ``yes_no``: the same, with only two values;
* ``u_shape``: high *and* low values make a 1 likelier, so the two classes have equal means;
* ``xor_a`` and ``xor_b``: only the sign of their product matters; each alone says nothing.

``strong_copy`` and ``medium_copy`` are the first two with a little measurement noise: relevant,
but redundant. Everything else is noise.
"""

from __future__ import annotations

from collections.abc import Collection

import numpy as np
import pandas as pd

SIGNALS = ["strong", "medium", "yes_no", "u_shape", "xor_a", "xor_b"]
COPIES = {"strong_copy": "strong", "medium_copy": "medium"}
COPY_CORRELATION = 0.95
NOISE_CATEGORY = "noise_category"
NOISE_YES_NO = [f"noise_yes_no_{i}" for i in range(1, 4)]
CATEGORIES = 100


def make_known_truth(
    seed: int, rows: int = 2000, numeric_noise: int = 10
) -> tuple[pd.DataFrame, pd.Series[int]]:
    """One random draw of the data: the features and a 0/1 outcome.

    The noise is one feature with 100 arbitrary categories (like a postcode or a shop number),
    three yes/no features and ``numeric_noise`` numeric ones.
    """
    rng = np.random.default_rng(seed)

    def coin(size: int) -> np.ndarray:
        return rng.integers(0, 2, size).astype(float)

    columns: dict[str, np.ndarray] = {
        name: coin(rows) if name == "yes_no" else rng.standard_normal(rows) for name in SIGNALS
    }
    for copy, original in COPIES.items():
        error = np.sqrt(1 - COPY_CORRELATION**2) * rng.standard_normal(rows)
        columns[copy] = COPY_CORRELATION * columns[original] + error
    columns[NOISE_CATEGORY] = rng.integers(0, CATEGORIES, rows).astype(float)
    columns |= {name: coin(rows) for name in NOISE_YES_NO}
    columns |= {f"noise_{i}": rng.standard_normal(rows) for i in range(1, numeric_noise + 1)}

    log_odds = (
        1.2 * columns["strong"]
        + 0.8 * columns["medium"]
        + 0.6 * (2 * columns["yes_no"] - 1)
        + 0.8 * (columns["u_shape"] ** 2 - 1)
        + 1.3 * np.sign(columns["xor_a"] * columns["xor_b"])
    )
    outcome = rng.random(rows) < 1 / (1 + np.exp(-log_odds))
    return pd.DataFrame(columns), pd.Series(outcome.astype(int), name="outcome")


def signals_found(selected: Collection[str]) -> int:
    """How many of the six signals a selection holds; a copy counts as its original."""
    return len({COPIES.get(name, name) for name in selected} & set(SIGNALS))
