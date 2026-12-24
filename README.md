# rankFD for Python

This repository contains a pure Python implementation of the independent
one-way calculation in R package `rankFD` 0.1.1. It estimates weighted or
unweighted nonparametric relative effects and provides Wald-type and
ANOVA-type global tests, Tukey-type multiple comparisons and simultaneous
confidence intervals.

🔗 [日本語の解説](https://okumuralab.org/~okumura/python/rankFD.html)

## Installation

Install the latest release from PyPI:

```sh
python3 -m pip install rankFD
```

To install the current development version directly from GitHub:

```sh
python3 -m pip install "git+https://github.com/okumuralab/rankFD.git"
```

To install an editable copy for development:

```sh
git clone https://github.com/okumuralab/rankFD.git
cd rankFD
python3 -m pip install -e .
```

Python 3.10 or newer is required. NumPy and SciPy are installed automatically
as dependencies.

## Usage

```python
from rankfd import rankFD

x = [1, 2, 3, 4, 5]
y = [2, 3, 4, 5, 6]
z = [7, 8, 8, 9, 10]

result = rankFD(x, y, z)
print(result)                  # SciPy-style concise result
print(result.statistic)        # ANOVA-type statistic
print(result.pvalue)           # ANOVA-type p-value
print(result.wald)
print(result.anova)
print(result.relative_effects)
print(result.confidence_interval)

groups = [x, y, z]
same_result = rankFD(*groups)
```

The R defaults are preserved:

- `effect="unweighted"` uses pseudo-ranks.
- `hypothesis="H0F"` tests equality of distribution functions.
- `ci_method="logit"` computes range-preserving pointwise intervals.

For the more general null hypothesis stated in relative effects, use
`hypothesis="H0p"`. For classical global ranks and sample-size-weighted
effects, use `effect="weighted"`.

With `effect="weighted"` and `hypothesis="H0F"`, the nested
`result.kruskal` agrees with SciPy's tie-corrected Kruskal-Wallis test.
With the R default `effect="unweighted"`, rankFD applies its pseudo-rank
version instead, which can differ in unbalanced designs.

`RankFDResult.statistic` and `.pvalue` refer to the ANOVA-type test, which is
the small-sample global procedure recommended by the rankFD methodology.
The full results are in `.anova` and `.wald`. The returned object can also be
unpacked as `statistic, pvalue = rankFD(...)`.

## Tukey-type multiple comparisons

Use `contrast="Tukey"` for two-sided tests of all pairwise contrasts.
The default is `contrast=None`, so ordinary calls do not compute them.

```python
from rankfd import rankFD

x = [1, 2, 3, 4]
y = [2, 4, 5, 6]
z = [5, 7, 8, 9]
result = rankFD(x, y, z, hypothesis="H0p", contrast="Tukey")
m = result.mctp
labels = ["X", "Y", "Z"]
for (i, j), delta, (lo, hi), p in zip(
    m.pairs, m.effects, m.confidence_interval, m.pvalues
):
    print(f"{labels[j]} - {labels[i]}: {delta:.4f} [{lo:.4f}, {hi:.4f}] p={p:.4f}")
```

```text
Y - X: 0.2396 [-0.1868, 0.5900] p=0.2470
Z - X: 0.5729 [0.3657, 0.7260] p=0.0013
Z - Y: 0.3333 [-0.0311, 0.6195] p=0.0667
```

For each zero-based pair `(i, j)`, the estimate is the relative effect of
group `j` minus that of group `i`, using **all** groups as the reference.
It is not the probability that group `j` beats group `i` in isolation.
The p-values are already adjusted for all pairs. The intervals have joint
nominal coverage `1 - alpha` (default 95%). Unlike these intervals,
`result.confidence_interval` gives pointwise intervals for individual groups.
This small example illustrates the calculation, not its accuracy: the
approximation can be liberal with very small samples.

- `m.contrast_matrix`, `m.standard_errors`, and `m.statistics` give the
  contrasts, untransformed standard errors and signed test statistics.
- `m.df` and `m.critical_value` describe the common multivariate t reference.
  `m.global_statistic` and `m.global_pvalue` refer to the maximum absolute
  statistic test, not the ANOVA test. No preliminary global test is required.
- `sci_method="fisher"` (default) uses the Fisher transformation for tests
  and intervals. `sci_method="multi.t"` uses untransformed differences.
  The separate `ci_method` option only affects pointwise intervals.
- As in R rankFD 0.1.1, `hypothesis="H0F"` gives tests but no simultaneous
  intervals (`m.confidence_interval is None`). For just two groups the R
  Fisher procedure uses the original standard error on the transformed
  scale for both the test and the interval; this port reproduces that
  single-contrast behavior.
- If any contrast has zero estimated variance, the joint test is undefined.
  The estimates and standard errors remain available but the test statistics,
  p-values, critical value, df and any simultaneous limits are NaN.
  This can happen even if every group has a positive standard error.
  For `H0p`, the calculation forms differences before estimating their
  variances, so it does not rely on an absolute standard error cutoff.

The reference distribution is singular for three or more groups. Python
integrates in its lower-dimensional support: a univariate t tail in one
dimension, angular quadrature in two, and fixed-seed Sobol integration of
conditional radial tails in higher dimensions. R uses randomized numerical
integration, so adjusted p-values, critical values and limits can differ
slightly. Neither implementation gives an exact small-sample test.

## Scope

The API intentionally follows SciPy's independent-sample style:
`rankFD(*groups)`. Inputs are one-dimensional numeric arrays. NaNs can be
handled with `nan_policy="propagate"`, `"omit"`, or `"raise"`.

When the estimated covariance matrix is zero (for example, when the groups
are completely separated, or when all observations are equal), the Wald-type
statistic is 0 with 0 degrees of freedom. In that case the Wald p-value is
`nan`, whereas R `rankFD` reports 1. The ANOVA-type statistic is then `inf` or
`nan` with a `nan` p-value, as in R. Such data carry no usable variance
information, so neither test should be interpreted.

This port implements the one-factor calculation. It does not parse R formulas,
construct crossed multi-factor designs, support contrasts other than Tukey,
or create plots.

## Tests

Run the Python tests with:

```sh
python3 -m unittest discover -s tests -v
```

The cross-language suite invokes the installed R `rankFD` package as an oracle
and is skipped automatically when R or the R package is unavailable.

## References

Frank Konietschke, Ludwig A. Hothorn, and Edgar Brunner (2012).
“Rank-based multiple test procedures and simultaneous confidence intervals.”
[https://doi.org/10.1214/12-EJS691](https://doi.org/10.1214/12-EJS691)

Edgar Brunner, Frank Konietschke, Markus Pauly, and Madan L. Puri (2016).
“Rank-Based Procedures in Factorial Designs: Hypotheses About Non-Parametric
Treatment Effects.”
[https://doi.org/10.1111/rssb.12222](https://doi.org/10.1111/rssb.12222)

Edgar Brunner, Frank Konietschke, Arne C. Bathke, and Markus Pauly (2018).
“Ranks and Pseudo-Ranks - Paradoxical Results of Rank Tests -.”
[https://arxiv.org/abs/1802.05650](https://arxiv.org/abs/1802.05650)

Georg Zimmermann, Edgar Brunner, Werner Brannath, Martin Happ, and Arne C.
Bathke (2021). “Pseudo-Ranks: The Better Way of Ranking?”
[https://doi.org/10.1080/00031305.2021.1972836](https://doi.org/10.1080/00031305.2021.1972836)

`rankFD`: Rank-Based Tests for General Factorial Designs.
[https://cran.r-project.org/package=rankFD](https://cran.r-project.org/package=rankFD)
