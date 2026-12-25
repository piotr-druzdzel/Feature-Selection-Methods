"""Helpers for the feature selection study."""

from featsel.data import FEATURES, LABELS, ORDERED, encode, fetch, read_breast_cancer
from featsel.evaluate import (
    by_attribute,
    corrected_interval,
    leaky_and_honest_accuracy,
    selection_matrix,
    stability,
    top_k,
)
from featsel.methods import chi_squared, gaussian_mutual_information, mrmr, relieff
from featsel.synthetic import COPIES, SIGNALS, make_known_truth, signals_found

__all__ = [
    "COPIES",
    "FEATURES",
    "LABELS",
    "ORDERED",
    "SIGNALS",
    "by_attribute",
    "chi_squared",
    "corrected_interval",
    "encode",
    "fetch",
    "gaussian_mutual_information",
    "leaky_and_honest_accuracy",
    "make_known_truth",
    "mrmr",
    "read_breast_cancer",
    "relieff",
    "selection_matrix",
    "signals_found",
    "stability",
    "top_k",
]
