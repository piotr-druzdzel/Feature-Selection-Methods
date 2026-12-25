"""Judge selections: the top features of a ranking, their stability, and the leakage experiment."""

from __future__ import annotations

from collections.abc import Collection, Sequence
from typing import Literal

import numpy as np
import pandas as pd
from scipy.stats import t
from sklearn.feature_selection import SelectKBest, f_classif
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def top_k(scores: pd.Series[float], k: int) -> list[str]:
    """The ``k`` best features. A score of exactly zero means "dropped" and is never picked."""
    ranked = scores[scores != 0].sort_values(ascending=False, kind="stable")
    return [str(name) for name in ranked.index[:k]]


def by_attribute(
    scores: Sequence[float], origin: Sequence[str], how: Literal["sum", "max"] = "sum"
) -> pd.Series[float]:
    """One score per attribute, from the scores of the columns that it was encoded into."""
    groups = pd.Series(scores, dtype=float).groupby(pd.Series(origin), sort=False)
    return groups.max() if how == "max" else groups.sum()


def selection_matrix(
    selections: Sequence[Collection[str]], features: Sequence[str]
) -> pd.DataFrame:
    """One row per selection, one column per feature: whether it was picked."""
    return pd.DataFrame(
        [[name in picked for name in features] for picked in selections], columns=[*features]
    )


def stability(selected: pd.DataFrame) -> float:
    """How alike repeated selections are, corrected for chance (Nogueira et al., 2018).

    1 means the same features every time, 0 what picking at random would give.
    """
    runs = len(selected)
    if runs < 2:
        raise ValueError("need at least two selections")
    frequency = selected.mean(axis=0).to_numpy(dtype=float)
    share = float(frequency.mean())
    if share in (0.0, 1.0):
        raise ValueError("undefined when nothing or everything is selected")
    variance = runs / (runs - 1) * frequency * (1 - frequency)
    return 1 - float(variance.mean()) / (share * (1 - share))


def leaky_and_honest_accuracy(
    seed: int, candidates: int, *, rows: int = 100, keep: int = 20, folds: int = 5
) -> tuple[float, float]:
    """Cross-validated accuracy on pure noise, with the selection outside and inside the folds.

    The features are random numbers and the labels are half 0, half 1, so no model can be right
    more than half of the time on new data. The first number selects the ``keep`` features with
    the highest ANOVA F on all rows and then cross-validates; the second selects them again in
    every fold, on the training rows only.
    """
    rng = np.random.default_rng(seed)
    noise = rng.standard_normal((rows, candidates))
    labels = np.repeat([0, 1], rows // 2)
    splits = StratifiedKFold(folds, shuffle=True, random_state=seed)
    selector = SelectKBest(f_classif, k=min(keep, candidates))
    model = make_pipeline(StandardScaler(), LogisticRegression())
    leaky = cross_val_score(model, selector.fit_transform(noise, labels), labels, cv=splits)
    honest = cross_val_score(make_pipeline(selector, model), noise, labels, cv=splits)
    return float(leaky.mean()), float(honest.mean())


def corrected_interval(
    differences: Sequence[float] | np.ndarray, test_to_train: float, confidence: float = 0.95
) -> tuple[float, float]:
    """Confidence interval of a mean difference between two models over repeated folds.

    The training sets of different folds overlap, so the differences are not independent and the
    usual interval is too narrow. The variance is widened as in Nadeau and Bengio (2003);
    ``test_to_train`` is the size of a test fold over the size of its training set.
    """
    values = np.asarray(differences, dtype=float)
    runs = len(values)
    if runs < 2:
        raise ValueError("need at least two differences")
    error = float(np.sqrt((1 / runs + test_to_train) * values.var(ddof=1)))
    margin = float(t.ppf((1 + confidence) / 2, runs - 1)) * error
    return float(values.mean()) - margin, float(values.mean()) + margin
