"""The README quotes results/summary.json, which the notebook writes: keep the two in step."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

ROOT = Path(__file__).resolve().parents[1]
README = (ROOT / "README.md").read_text(encoding="utf-8")
RESULTS: dict[str, Any] = json.loads((ROOT / "results" / "summary.json").read_text("utf-8"))

PERMUTATION, IMPURITY = "Forest, permutation importance", "Forest, impurity importance"
P_VALUE, INFORMATION = "Chi-squared, by p-value", "Mutual information"
KNN, LOGISTIC, BOOSTING = "k-nearest neighbours", "Logistic regression", "Gradient boosting"
METHODS = [name for name in RESULTS["recovery"] if name != "Picked at random"]


def signed(value: float) -> str:
    return f"{value:+.3f}".replace("-", "\N{MINUS SIGN}")


def cells(first: str) -> list[str]:
    """The cells of the table row that starts with ``first``, without bold and italics."""
    lines = [line.replace("*", "") for line in README.splitlines()]
    rows = [line for line in lines if line.startswith(f"| {first} |")]
    assert len(rows) == 1, f"{len(rows)} rows for {first}"
    return [cell.strip() for cell in rows[0].strip("|").split("|")]


def snippets() -> list[str]:
    r = RESULTS
    recovery, stability, coding = r["recovery"], r["stability"], r["coding"]
    leak, patients, real = r["leakage"], r["patients"], r["real"]
    knn, logistic, boosting = (r["prediction"][name] for name in (KNN, LOGISTIC, BOOSTING))
    many, few = leak["10000"], leak["20"]
    first = sum(row["best_rank_by_codes"] == 1 for row in coding.values())
    assert first == 5, "the README says five attributes come first at least once"

    return [
        # In short
        f"behind {recovery[IMPURITY]['noise_above_yes_no']:.2f} of the 10 numeric noise features",
        f"from an AUC of {knn['All features']['300']:.3f} to "
        f"{knn['8 by forest impurity']['300']:.3f}, but costs gradient boosting "
        f"{boosting['All features']['300'] - boosting['8 by forest impurity']['300']:.3f}",
        f"{many['before_mean']:.0%} accuracy from random numbers, where the truth is 50%",
        f"(stability {stability[PERMUTATION]['stability']:.2f} on a scale from 0 to 1)",
        f"nearly repeats itself ({stability[P_VALUE]['stability']:.2f})",
        # 1. Blind spots
        f"eight of the {r['synthetic']['features']} features",
        f"random draws of {r['synthetic']['rows']:,} rows",
        f"keeps it in {recovery[P_VALUE]['noise_category']:.0%} of the draws",
        f"finds {recovery[PERMUTATION]['signals_found_500']:.1f} of the six signals",
        # 2. Predictions
        f"the AUC is {knn['All features']['300']:.3f} on all features and "
        f"{knn['8 by forest impurity']['300']:.3f} on the eight",
        f"from {logistic['All features']['300']:.3f} to {logistic['8 by ANOVA F']['300']:.3f} "
        "with 300 noise features",
        f"describe {patients['rows']} patients",
        f"in {patients['recurrences']} of them the cancer came back",
        # 3. Leakage
        f"looks like {many['before_mean']:.0%} with 10,000 candidate features",
        f"({many['inside_mean']:.0%}) when the selection is repeated inside each fold",
        f"rises from {few['before_mean']:.0%} with 20 candidate features",
        f"(AUC {real[LOGISTIC]['leaky_4']:.3f} against {real[LOGISTIC]['by_size']['4']:.3f})",
        # 4. Stability
        f"scores {stability[PERMUTATION]['stability']:.2f} on {patients['rows'] // 2} patients",
        f"reach {stability[P_VALUE]['stability']:.2f} and "
        f"{stability[INFORMATION]['stability']:.2f}",
        f"tumour size in {stability[INFORMATION]['tumor_size']:.0%} of the halves",
        f"its eleven categories, in {stability[P_VALUE]['tumor_size']:.0%}",
        # 5. Category codes
        f"Only {r['coding_same_four']:.0%} of the numberings",
        # Limits
        f"{patients['same_profile']} of the {patients['rows']} patients share",
    ]


@pytest.mark.parametrize("snippet", snippets())
def test_the_readme_quotes_the_results_of_the_notebook(snippet: str) -> None:
    assert snippet in README


@pytest.mark.parametrize("method", [*METHODS, "Picked at random"])
def test_the_table_of_methods(method: str) -> None:
    result = RESULTS["recovery"][method]
    row = cells("Eight features at random" if method == "Picked at random" else method)

    assert row[2:5] == [
        f"{result['signals_found']:.1f}",
        f"{result['pair_found']:.0%}",
        f"{result['repeats']:.1f}",
    ]
    if method != "Picked at random":
        # Times differ between machines and runs: only the order of magnitude has to hold.
        number, unit = row[5].split()
        seconds = float(number) * {"ms": 1e-3, "s": 1}[unit]
        assert 1 / 4 < seconds / result["seconds"] < 4


@pytest.mark.parametrize("model", [KNN, LOGISTIC, BOOSTING])
def test_the_table_of_the_patients(model: str) -> None:
    result = RESULTS["real"][model]

    assert cells(model) == [
        model,
        f"{result['by_size']['9']:.3f}",
        f"{result['tuned']:.3f}",
        f"{signed(result['gain'])} ({signed(result['low'])} to {signed(result['high'])})",
    ]


def test_the_conclusions_still_hold() -> None:
    recovery, prediction = RESULTS["recovery"], RESULTS["prediction"]

    assert recovery[PERMUTATION]["signals_found"] == 6
    assert all(recovery[m]["signals_found"] < 6 for m in METHODS if m != PERMUTATION)
    assert max(METHODS, key=lambda m: recovery[m]["signals_found_500"]) == PERMUTATION
    assert recovery[IMPURITY]["yes_no"] == 0
    assert recovery[PERMUTATION]["noise_above_yes_no"] == 0
    for method in (INFORMATION, "mRMR", "Chi-squared, by statistic"):
        assert recovery[method]["noise_category"] == 1
    for kind in ("8 by ANOVA F", "8 by forest impurity"):
        for noise, value in prediction[BOOSTING][kind].items():
            assert value < prediction[BOOSTING]["All features"][noise]
    for model in RESULTS["real"].values():
        assert model["low"] < 0 < model["high"]
        assert max(model["by_size"], key=model["by_size"].get) in {"2", "3", "4"}
    assert RESULTS["coding"]["deg_malig"]["worst_rank_by_codes"] == 9
    assert RESULTS["coding"]["deg_malig"]["rank_by_counts"] == 1


def test_every_image_is_shown_and_every_shown_image_exists() -> None:
    shown = set(re.findall(r"\]\(images/([^)]+\.png)\)", README))

    assert shown == {path.name for path in (ROOT / "images").glob("*.png")}
