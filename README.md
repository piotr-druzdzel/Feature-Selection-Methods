# Which feature selection method can you trust?

[![CI](https://github.com/piotr-druzdzel/Feature-Selection-Methods/actions/workflows/ci.yml/badge.svg)](https://github.com/piotr-druzdzel/Feature-Selection-Methods/actions/workflows/ci.yml)
![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue)

**Eleven feature selection methods, from chi-squared to permutation importance, tested where the right answer is known, then on real medical data, and once on pure noise.**

![Heatmap of eleven methods against the features they keep. Permutation importance keeps all six signals; the simple tests, mRMR, L1 and forward selection miss the XOR pair; impurity importance and recursive elimination never keep the yes/no signal.](images/recovery.png)

On ordinary data nobody can say which features a method *should* have picked. So the [notebook](feature_selection.ipynb) builds data with six known signals, two copies and fourteen noise features, and marks each method on what it finds. Then it asks whether the selection helps a model, how much a common shortcut inflates the result, and whether a second sample would give the same answer.

## In short

1. **Every method has a blind spot.** Of the eleven, only the permutation importance of a random forest finds all six signals in every draw. Methods that look at one feature at a time miss features that matter only as a pair.
2. **The importance that a random forest reports by default can rank noise above a real signal.** A yes/no feature with a real effect came out behind 9.95 of the 10 numeric noise features on average, and was never selected.
3. **Whether selection helps depends on the model.** Among 300 noise features it lifts k-nearest neighbours from an AUC of 0.598 to 0.749, but costs gradient boosting 0.016.
4. **Selecting before cross-validation finds signals that do not exist:** 90% accuracy from random numbers, where the truth is 50%.
5. **The best method on large data is the least stable on small data.** On halves of a study with 286 patients, permutation importance keeps changing its mind (stability 0.14 on a scale from 0 to 1), while a chi-squared test nearly repeats itself (0.78).

## 1. Every method has a blind spot

![Four panels: a linear feature, a yes/no feature, a U-shaped feature whose averages are equal for both outcomes, and an XOR pair where only the combination of two signs matters.](images/signals.png)

The six signals work in four different ways: two linear features, a yes/no feature, a U-shaped one, and an XOR pair, in which only the combination matters. Two copies (correlation 0.95) are relevant but redundant. The noise includes a feature with 100 arbitrary categories. Each method keeps eight of the 22 features, which is room for every signal and both copies; the table shows the average over 20 random draws of 2,000 rows.

| Method | What it measures | Signals found, of 6 | Sees the interaction? | Keeps copies too, of 2 | Time |
|:---|:---|---:|---:|---:|---:|
| **Forest, permutation importance** | Loss of AUC on held-out rows when a feature is shuffled | **6.0** | 100% | 1.6 | 1 s |
| ReliefF | Difference between near neighbours with unlike outcomes | 5.2 | 85% | 2.0 | 80 ms |
| Forest, impurity importance | Gain from the splits on a feature, on the training rows | 5.0 | 95% | 2.0 | 0.2 s |
| Recursive elimination, forest | The same, dropping the weakest feature again and again | 4.9 | 95% | 2.0 | 2 s |
| mRMR | Mutual information, minus the overlap with features already chosen | 4.5 | 10% | 0.0 | 50 ms |
| Chi-squared, by p-value | Dependence in a table of counts, corrected for its size | 4.3 | 0% | 2.0 | 40 ms |
| Chi-squared, by statistic | The same, not corrected | 4.2 | 0% | 2.0 | 40 ms |
| Mutual information | Any dependence between one feature and the outcome | 3.9 | 0% | 1.8 | 50 ms |
| Forward selection, tree | Gain in cross-validated AUC from adding one feature | 3.9 | 0% | 0.5 | 1 s |
| ANOVA F | Difference between the averages of the two classes | 3.7 | 5% | 2.0 | 1 ms |
| L1 logistic regression | Size of the coefficient that survives the penalty | 3.7 | 5% | 0.8 | 80 ms |
| *Eight features at random* | | *2.7* | *12%* | *0.2* | |

<sub>"Sees the interaction" is the share of draws in which both features of the XOR pair are kept. A copy counts as its original. Times are medians on a laptop, one core.</sub>

- **One feature at a time is not enough for interactions.** Neither half of the XOR pair says anything alone, so ANOVA, chi-squared and mutual information cannot see it. Forward selection has the same gap, because it adds features one by one.
- **Impurity importance favours features with many values.** They offer a tree many places to split, and some of those splits look good by luck. The effect is [well documented](https://doi.org/10.1186/1471-2105-8-25). Permutation importance on held-out rows, computed on the same kind of forest, has no such problem: no numeric noise feature ever ranked above the yes/no signal.
- **Many categories look informative by accident.** The noise feature with 100 categories is always kept by mutual information, mRMR and the chi-squared statistic. The p-value corrects for the number of categories and keeps it in 15% of the draws.
- **More data, more reliable answers.** With 500 rows instead of 2,000, permutation importance still leads, but finds 4.8 of the six signals.

## 2. Does selection improve the predictions?

![Three line charts of AUC against the number of noise features. Nearest neighbours: selection stays far above all features. Logistic regression: ANOVA selection stays flat while all features decline. Gradient boosting: all features stay above both selections.](images/prediction.png)

The selection sees only the training rows, and the AUC is measured on 5,000 fresh rows.

- **k-nearest neighbours need it.** Every noise feature blurs the distances. With 300 of them, the AUC is 0.598 on all features and 0.749 on the eight that a random forest ranks highest.
- **Logistic regression gains when the noise is heavy,** from 0.685 to 0.744 with 300 noise features. A plain ANOVA filter is the best choice here: it finds what a linear model can use.
- **Gradient boosting is better off with all features** on average, at every level of noise. It ignores most of the noise by itself, and a selection takes away signals it could have used.

### On real patients, the gain drowns in the noise

![Line chart of AUC against the number of attributes kept: three models peak between two and four attributes, within a wide band of plus or minus one standard deviation.](images/breast-cancer.png)

The UCI Breast Cancer data describe 286 patients by nine categorical attributes; in 85 of them the cancer came back. With the selection repeated inside every fold, the curves peak at two to four attributes. But when the number of attributes is chosen from the training patients as well, the gain over all nine is small, and every 95% interval includes zero:

| Model | All nine attributes | Number chosen inside the folds | Gain (95% interval) |
|:---|---:|---:|---:|
| k-nearest neighbours | 0.654 | 0.673 | +0.019 (−0.049 to +0.087) |
| Logistic regression | 0.668 | 0.681 | +0.013 (−0.035 to +0.061) |
| Gradient boosting | 0.656 | 0.677 | +0.020 (−0.046 to +0.087) |

<sub>ROC AUC, 5-fold cross-validation repeated 5 times; intervals corrected for overlapping training sets ([Nadeau and Bengio, 2003](https://doi.org/10.1023/A:1024068626366)).</sub>

A shorter list of attributes is worth having here because it is shorter, not because it predicts better.

## 3. 90% accuracy from random numbers

![Line chart: selecting on all rows and then cross-validating gives an accuracy that rises from 49% with 20 candidate features to 90% with 10,000; selecting inside each fold stays near 50%.](images/leakage.png)

100 rows of random numbers, labels that are half 0 and half 1, the 20 best features by ANOVA F, logistic regression. If the 20 features are chosen on all rows and the model is cross-validated afterwards, the accuracy looks like 90% with 10,000 candidate features. The truth is a coin flip, and that is what comes out (49%) when the selection is repeated inside each fold. The error has a [history in gene expression studies](https://doi.org/10.1073/pnas.102102699), where thousands of candidates meet a few dozen patients.

It grows with the number of candidates. With the nine attributes of the 286 patients it makes no visible difference (AUC 0.701 against 0.702). The remedy costs nothing: make the selection a step of the pipeline, and cross-validate the pipeline.

## 4. Would another sample give the same answer?

![Heatmap: share of 100 random halves of the patients in which each attribute is among the four kept, for five methods. Mutual information and chi-squared are consistent; L1 and permutation importance spread their choices over all nine attributes.](images/stability.png)

Five methods pick four attributes from a random half of the patients, 100 times. The [stability index](https://www.jmlr.org/papers/v18/17-514.html) is 1 if they always pick the same four, and 0 if they agree no more than random picks would.

- **The order of section 1 turns around.** Permutation importance, perfect on 2,000 rows, scores 0.14 on 143 patients: it judges a forest by a few dozen held-out patients. The simple tests use every patient and reach 0.78 and 0.81.
- **Stable is not the same as right.** Mutual information keeps the tumour size in 98% of the halves; the chi-squared p-value, which corrects for its eleven categories, in 10%.
- **Three attributes stand out across the methods:** the degree of malignancy, a broken node capsule and the affected lymph nodes.

## 5. A trap with category codes

![Range chart: under 1,000 random numberings of the categories, the chi2 rank of the degree of malignancy ranges from first to last, and five attributes can come first.](images/coding.png)

Scikit-learn's `chi2` accepts category codes (0, 1, 2, ...) without a warning, but reads them as counts. The ranking then depends on how the categories happen to be numbered: over 1,000 random numberings, five of the nine attributes come first at least once, and the most informative one can come last. Only 27% of the numberings give the same top four as the test on the table of counts. One-hot columns, or a test on the table itself, avoid the problem.

## What to use

- **Start with the p-value of a simple test** when the data are small. It is fast, stable and corrects for the number of categories. Remember that it cannot see interactions.
- **Use permutation importance on held-out rows** when there are thousands of rows, or when features may act together.
- **Do not select features by impurity importance** when yes/no features and numeric ones compete.
- **Check copies separately.** Most methods keep a feature and its near-duplicate side by side; mRMR never did.
- **Put the selection into the pipeline,** and compare it with no selection at all. For gradient boosting, no selection may be the best one.

## Method

```mermaid
flowchart LR
    A["Synthetic data<br/>6 signals, 2 copies, noise"] --> B["11 methods x 20 draws:<br/>signals found"]
    A --> C["0 to 300 noise features:<br/>does selection help?"]
    D["Random numbers,<br/>random labels"] --> E["Selection before or<br/>inside the folds"]
    F["UCI Breast Cancer<br/>286 patients"] --> G["Selection inside<br/>25 folds"]
    F --> H["100 random halves:<br/>stability"]
```

| | |
|:---|:---|
| Synthetic data | Logistic model on six signals; 20 seeds, 2,000 and 500 rows, 22 features |
| Methods | scikit-learn, plus the project's own chi-squared test on counts, mRMR and ReliefF in [`src/featsel/methods.py`](src/featsel/methods.py), each with tests. Numeric features are cut into five equal groups for the chi-squared test |
| Predictions | k-nearest neighbours (k = 25), logistic regression, gradient boosting (`HistGradientBoostingClassifier`), all at fixed settings; ROC AUC |
| Real data | A missing value is a category of its own. Attributes are ranked by the chi-squared p-value on the training patients of each fold; an inner 5-fold cross-validation chooses how many to keep |
| Reproducibility | Fixed seeds, a lockfile for every dependency, a checksum for the data. `results/summary.json` holds the numbers quoted here, and a test checks that this README matches it |

## Limits

- **The synthetic data are built to expose blind spots.** The order of the methods depends on the strength of the effects, the noise and the number of rows; what carries over is *what* each method cannot see, not the exact scores.
- **The methods were told how many features to keep.** In practice that number is unknown, and has to be chosen inside the cross-validation, as in section 2.
- **One setting per method.** Averaging permutation importance over several splits, for example, was not tried.
- **The Breast Cancer data are small and old:** one hospital, 1988. 39 of the 286 patients share their nine attributes with another patient, and nothing tells whether these are repeated records. The attributes are associated with recurrence, not shown to cause it.

## Data

- **Synthetic data** and random numbers are generated by the notebook.
- **[Breast Cancer](https://archive.ics.uci.edu/dataset/14/breast+cancer)**, UCI Machine Learning Repository: 286 patients of the University Medical Centre, Institute of Oncology, Ljubljana. On the source page: "This dataset is licensed under a Creative Commons Attribution 4.0 International (CC BY 4.0) license." It is not part of this repository: the notebook downloads it once, checks its SHA-256, and keeps it in `data/` (ignored by git).

Citation, as the source asks, with thanks to M. Zwitter and M. Soklic for providing the data:

> Zwitter, M. & Soklic, M. (1988). Breast Cancer [Dataset]. UCI Machine Learning Repository. https://doi.org/10.24432/C51P4M.

The starting point for the categorical part was Jason Brownlee's tutorial "How to Perform Feature Selection with Categorical Data" (Machine Learning Mastery).

## Run it

You need [uv](https://docs.astral.sh/uv/).

```bash
make setup        # install the locked dependencies
make notebook     # about two minutes; rewrites the charts and results/summary.json
make ci           # lint (the notebook included), types and tests
```

Every chart in this README is written by the notebook, so it always matches the code and the data.

## Project structure

```
feature_selection.ipynb      the analysis
src/featsel/synthetic.py     the data with a known answer, and how a selection is marked
src/featsel/methods.py       chi-squared on counts, mRMR, ReliefF
src/featsel/evaluate.py      stability index, the leakage experiment, corrected intervals
src/featsel/data.py          download with a checksum, reading and encoding the patients
tests/                       tests of the helpers, and of the numbers in this README
results/summary.json         the numbers quoted above, written by the notebook
images/                      the charts above, written by the notebook
```

## License

The code is available under the MIT licence, see [`LICENSE`](LICENSE). The Breast Cancer dataset is not covered by it: it is downloaded from the UCI Machine Learning Repository and keeps its own licence (CC BY 4.0).
