"""Methods that scikit-learn does not have: chi-squared on counts, mRMR and ReliefF."""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.spatial.distance import cdist
from scipy.stats import chi2_contingency


def chi_squared(
    features: pd.DataFrame, outcome: pd.Series[int], *, max_categories: int = 100, bins: int = 5
) -> pd.DataFrame:
    """Pearson's chi-squared test of independence between each feature and the outcome.

    The test works on the table of counts, category by outcome, so it does not matter how the
    categories are written or numbered. Numeric features with more than ``max_categories``
    distinct values are first cut into ``bins`` groups of equal size.

    Returns the statistic, the degrees of freedom and the p-value, one row per feature.
    """
    rows = {}
    for name in features.columns:
        column = features[name]
        if pd.api.types.is_numeric_dtype(column) and column.nunique() > max_categories:
            column = pd.qcut(column, bins, labels=False, duplicates="drop")
        test = chi2_contingency(pd.crosstab(column, outcome), correction=False)
        rows[name] = {"statistic": test.statistic, "dof": test.dof, "p_value": test.pvalue}
    return pd.DataFrame.from_dict(rows, orient="index")


def mrmr(relevance: np.ndarray, redundancy: np.ndarray, k: int) -> list[int]:
    """Minimum redundancy, maximum relevance: pick ``k`` features one at a time.

    Each step takes the feature with the highest relevance minus its mean redundancy with the
    features already taken. ``redundancy`` is a symmetric matrix, feature by feature, in the
    same unit as ``relevance``.
    """
    if not 1 <= k <= len(relevance):
        raise ValueError(f"k must be between 1 and {len(relevance)}, got {k}")
    chosen = [int(np.argmax(relevance))]
    while len(chosen) < k:
        score = relevance - redundancy[:, chosen].mean(axis=1)
        score[chosen] = -np.inf
        chosen.append(int(np.argmax(score)))
    return chosen


def gaussian_mutual_information(features: pd.DataFrame) -> np.ndarray:
    """Mutual information in nats between every two columns, from their linear correlation.

    Exact for jointly normal columns: -log(1 - r²) / 2.
    """
    correlation = np.corrcoef(features.to_numpy(dtype=float), rowvar=False)
    squared = np.clip(correlation**2, 0, 1 - 1e-12)
    information: np.ndarray = -0.5 * np.log(1 - squared)
    return information


def relieff(
    features: pd.DataFrame, outcome: Sequence[int] | np.ndarray, *, neighbours: int = 10
) -> np.ndarray:
    """ReliefF for two classes: does a feature differ between near neighbours of unlike outcome?

    For every row, its nearest neighbours with the same outcome (hits) and with the other outcome
    (misses) are found in the space of all features. A feature scores the mean distance to the
    misses minus the mean distance to the hits, with every feature scaled to 0-1. Because the
    neighbours are close in all features at once, interactions count.
    """
    values = features.to_numpy(dtype=float)
    span = np.ptp(values, axis=0)
    scaled = (values - values.min(axis=0)) / np.where(span > 0, span, 1)
    labels = np.asarray(outcome)
    distance = cdist(scaled, scaled, "cityblock")
    np.fill_diagonal(distance, np.inf)
    same = labels[:, None] == labels[None, :]
    if same.sum(axis=1).min() <= neighbours or (~same).sum(axis=1).min() < neighbours:
        raise ValueError("each class needs more rows than there are neighbours")

    def mean_difference(allowed: np.ndarray) -> np.ndarray:
        nearest = np.argpartition(np.where(allowed, distance, np.inf), neighbours - 1, axis=1)
        difference = np.abs(scaled[nearest[:, :neighbours]] - scaled[:, None, :])
        mean: np.ndarray = difference.mean(axis=(0, 1))
        return mean

    score: np.ndarray = mean_difference(~same) - mean_difference(same)
    return score
