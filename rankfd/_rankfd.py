"""Python implementation of the one-way calculation in R package rankFD.

The implementation follows the estimators and quadratic-form tests described
by Brunner et al. (2017) and implemented in rankFD 0.1.1.  It deliberately
contains no R calls; R is used only by the cross-language tests.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Iterator, Literal, NamedTuple

import numpy as np
from numpy.typing import ArrayLike, NDArray
from scipy.special import expit, logit
from scipy.stats import chi2, f, norm, rankdata

from ._tukey import MCTPResult, SCIMethod, tukey


Effect = Literal["unweighted", "weighted"]
Hypothesis = Literal["H0F", "H0p"]
ConfidenceIntervalMethod = Literal["logit", "normal"]
NanPolicy = Literal["propagate", "omit", "raise"]


class WaldResult(NamedTuple):
    """Wald-type test result."""

    statistic: float
    df: float
    pvalue: float


class AnovaResult(NamedTuple):
    """ANOVA-type test result."""

    statistic: float
    df1: float
    df2: float
    pvalue: float


class KruskalResult(NamedTuple):
    """Kruskal-Wallis result calculated by rankFD."""

    statistic: float
    df: float
    pvalue: float


@dataclass(frozen=True, repr=False)
class RankFDResult:
    """Result of :func:`rankFD`.

    ``statistic`` and ``pvalue`` are aliases for the ANOVA-type test, the
    small-sample global test recommended by the rankFD methodology.  The full
    Wald and ANOVA results are available as ``wald`` and ``anova``.
    """

    wald: WaldResult
    anova: AnovaResult
    relative_effects: NDArray[np.float64]
    standard_errors: NDArray[np.float64]
    confidence_interval: NDArray[np.float64]
    covariance: NDArray[np.float64]
    sample_sizes: NDArray[np.int64]
    effect: Effect
    hypothesis: Hypothesis
    kruskal: KruskalResult | None = None
    mctp: MCTPResult | None = None

    @property
    def statistic(self) -> float:
        """ANOVA-type statistic (SciPy-style convenience alias)."""

        return self.anova.statistic

    @property
    def pvalue(self) -> float:
        """ANOVA-type p-value (SciPy-style convenience alias)."""

        return self.anova.pvalue

    def __iter__(self) -> Iterator[float]:
        """Allow ``statistic, pvalue = rankFD(...)``."""

        yield self.statistic
        yield self.pvalue

    def __repr__(self) -> str:
        return (
            f"RankFDResult(statistic={self.statistic!r}, "
            f"pvalue={self.pvalue!r})"
        )


@dataclass(frozen=True)
class _EffectEstimates:
    relative_effects: NDArray[np.float64]
    covariance_h0f: NDArray[np.float64]
    covariance_h0p: NDArray[np.float64]
    n_total: int
    sample_sizes: NDArray[np.int64]
    df_anova_h0p: float
    rank_variance: float
    placements: dict[tuple[int, int], NDArray[np.float64]]


def _average_ranks(values: NDArray[np.float64]) -> NDArray[np.float64]:
    return np.asarray(rankdata(values, method="average"), dtype=float)


def _sample_variance(values: NDArray[np.float64]) -> float:
    # Shift by the first element so that constant input gives exactly 0.
    return float(np.var(values - values[0], ddof=1))


def _sample_covariance(
    left: NDArray[np.float64], right: NDArray[np.float64]
) -> float:
    left = left - left[0]
    right = right - right[0]
    left_centered = left - np.mean(left)
    right_centered = right - np.mean(right)
    return float(np.dot(left_centered, right_centered) / (left.size - 1))


def _r_pinv(matrix: NDArray[np.float64]) -> NDArray[np.float64]:
    """Moore-Penrose inverse with MASS::ginv's default tolerance."""

    return np.linalg.pinv(
        matrix, rcond=float(np.sqrt(np.finfo(float).eps))
    )


def _projection(contrast: NDArray[np.float64]) -> NDArray[np.float64]:
    return contrast.T @ _r_pinv(contrast @ contrast.T) @ contrast


def _pair_components(
    groups: tuple[NDArray[np.float64], ...],
    internal_ranks: tuple[NDArray[np.float64], ...],
) -> tuple[
    NDArray[np.float64],
    dict[tuple[int, int], NDArray[np.float64]],
    dict[tuple[int, int], NDArray[np.float64]],
]:
    """Return pair effects and placements for each ordered group pair."""

    n_groups = len(groups)
    pair_effects = np.empty(n_groups * n_groups, dtype=float)
    first_placements: dict[tuple[int, int], NDArray[np.float64]] = {}
    second_placements: dict[tuple[int, int], NDArray[np.float64]] = {}

    for i, first in enumerate(groups):
        ni = first.size
        for j, second in enumerate(groups):
            nj = second.size
            combined_ranks = _average_ranks(np.concatenate((first, second)))
            first_ranks = combined_ranks[:ni]
            second_ranks = combined_ranks[ni:]
            pair_effects[i * n_groups + j] = (
                (np.mean(second_ranks) - np.mean(first_ranks)) / (ni + nj)
                + 0.5
            )
            first_placements[i, j] = (
                first_ranks - internal_ranks[i]
            ) / nj
            second_placements[i, j] = (
                second_ranks - internal_ranks[j]
            ) / ni

    return pair_effects, first_placements, second_placements


def _pair_covariance(
    groups: tuple[NDArray[np.float64], ...],
    first_placements: dict[tuple[int, int], NDArray[np.float64]],
    second_placements: dict[tuple[int, int], NDArray[np.float64]],
) -> NDArray[np.float64]:
    """Estimate the covariance of all ordered pair effects.

    The indexing and six nonzero covariance cases mirror ``Effects`` in
    rankFD 0.1.1.
    """

    a = len(groups)
    n = np.asarray([group.size for group in groups], dtype=int)
    n_total = int(np.sum(n))
    pair_covariance = np.zeros((a * a, a * a), dtype=float)

    for i in range(a):
        for j in range(a):
            column = i * a + j
            for r in range(a):
                for s in range(a):
                    row = r * a + s
                    value = 0.0

                    if i == r and j == s and i != j and r != s:
                        value = n_total * (
                            _sample_variance(first_placements[i, j]) / n[i]
                            + _sample_variance(second_placements[i, j]) / n[j]
                        )
                    if i == s and j == r and i != j and r != s:
                        value = -n_total * (
                            _sample_variance(first_placements[i, j]) / n[i]
                            + _sample_variance(second_placements[i, j]) / n[j]
                        )
                    if i == r and j != s and i != j and r != s:
                        value = (
                            n_total
                            * _sample_covariance(
                                first_placements[i, j],
                                first_placements[i, s],
                            )
                            / n[i]
                        )
                    if i != r and j == s and i != j and r != s:
                        value = (
                            n_total
                            * _sample_covariance(
                                second_placements[i, j],
                                second_placements[r, j],
                            )
                            / n[j]
                        )
                    if i == s and j != r and i != j and r != s:
                        value = (
                            -n_total
                            * _sample_covariance(
                                first_placements[i, j],
                                first_placements[i, r],
                            )
                            / n[i]
                        )
                    if i != s and j == r and i != j and r != s:
                        value = (
                            -n_total
                            * _sample_covariance(
                                second_placements[i, j],
                                second_placements[s, j],
                            )
                            / n[j]
                        )

                    pair_covariance[row, column] = value

    return pair_covariance


def _effects(
    groups: tuple[NDArray[np.float64], ...], effect: Effect
) -> _EffectEstimates:
    a = len(groups)
    n = np.asarray([group.size for group in groups], dtype=int)
    n_total = int(np.sum(n))
    internal_ranks = tuple(_average_ranks(group) for group in groups)
    pair_effects, first_placements, second_placements = _pair_components(
        groups, internal_ranks
    )
    full_pair_covariance = _pair_covariance(
        groups, first_placements, second_placements
    )

    if effect == "weighted":
        weights = n / n_total
        global_ranks = _average_ranks(np.concatenate(groups))
        ranked_groups_list: list[NDArray[np.float64]] = []
        start = 0
        for ni in n:
            ranked_groups_list.append(global_ranks[start : start + ni])
            start += ni
        ranked_groups = tuple(ranked_groups_list)
    else:
        weights = np.full(a, 1.0 / a)
        ranked_groups_list = []
        for i in range(a):
            accumulated = np.zeros(n[i], dtype=float)
            for j in range(a):
                # Pseudo-ranks as implemented in rankFD::Effects.
                accumulated += first_placements[i, j]
            ranked_groups_list.append(
                n_total / a * accumulated + 0.5
            )
        ranked_groups = tuple(ranked_groups_list)

    rank_variances = np.asarray(
        [_sample_variance(ranks) for ranks in ranked_groups], dtype=float
    )
    covariance_h0f = np.diag(rank_variances / (n * n_total**2))

    adjusted_variances = np.asarray(
        [
            _sample_variance(ranks - internal)
            for ranks, internal in zip(ranked_groups, internal_ranks)
        ],
        dtype=float,
    )
    df_terms = adjusted_variances / (n_total - n)
    df_anova_h0p = float(
        np.sum(df_terms) ** 2 / np.sum(df_terms**2 / (n - 1))
    )
    pooled_rank_variance = float(
        np.sum(
            [
                np.sum((ranks - (n_total + 1) / 2) ** 2)
                for ranks in ranked_groups
            ]
        )
        / (n_total - 1)
    )

    weighting = np.kron(weights.reshape(1, -1), np.eye(a))
    relative_effects = weighting @ pair_effects
    covariance_h0p = (
        weighting @ full_pair_covariance @ weighting.T
    )

    return _EffectEstimates(
        relative_effects=np.asarray(relative_effects, dtype=float),
        covariance_h0f=np.asarray(covariance_h0f, dtype=float),
        covariance_h0p=np.asarray(covariance_h0p, dtype=float),
        n_total=n_total,
        sample_sizes=n,
        df_anova_h0p=df_anova_h0p,
        rank_variance=pooled_rank_variance,
        placements=first_placements,
    )


def _wald(
    estimates: NDArray[np.float64],
    contrast: NDArray[np.float64],
    covariance: NDArray[np.float64],
) -> WaldResult:
    projected = contrast @ estimates
    projected_covariance = contrast @ covariance @ contrast.T
    statistic = float(
        projected.T @ _r_pinv(projected_covariance) @ projected
    )
    df = float(
        np.trace(_r_pinv(projected_covariance) @ projected_covariance)
    )
    pvalue = float(chi2.sf(statistic, df))
    return WaldResult(statistic, df, pvalue)


def _anova_h0f(
    estimates: NDArray[np.float64],
    contrast: NDArray[np.float64],
    covariance: NDArray[np.float64],
    n: NDArray[np.int64],
) -> AnovaResult:
    projection = _projection(contrast)
    trace_cv = float(np.trace(projection @ covariance))
    statistic = float(
        estimates.T @ projection @ estimates / trace_cv
    )
    df1 = float(
        trace_cv**2
        / np.trace(
            projection
            @ covariance
            @ projection
            @ covariance
        )
    )
    diagonal = np.diag(np.diag(projection))
    lambda_matrix = np.diag(1 / (n - 1))
    df2 = float(
        trace_cv**2
        / np.trace(
            diagonal
            @ diagonal
            @ covariance
            @ covariance
            @ lambda_matrix
        )
    )
    pvalue = float(f.sf(statistic, df1, df2))
    return AnovaResult(statistic, df1, df2, pvalue)


def _anova_h0p(
    estimates: NDArray[np.float64],
    contrast: NDArray[np.float64],
    covariance: NDArray[np.float64],
    n_total: int,
    df2: float,
) -> AnovaResult:
    projection = _projection(contrast)
    trace_cv = float(np.trace(projection @ covariance))
    statistic = float(
        n_total
        * estimates.T
        @ projection
        @ estimates
        / trace_cv
    )
    df1 = float(
        trace_cv**2
        / np.trace(
            projection
            @ covariance
            @ projection
            @ covariance
        )
    )
    pvalue = float(f.sf(statistic, df1, df2))
    return AnovaResult(statistic, df1, float(df2), pvalue)


def _kruskal_rankfd(
    estimates: NDArray[np.float64],
    rank_variance: float,
    n: NDArray[np.int64],
) -> KruskalResult:
    n_total = int(np.sum(n))
    centered_rank_means = (
        n_total * estimates + 0.5 - (n_total + 1) / 2
    )
    statistic = float(
        np.sum(n * centered_rank_means**2) / rank_variance
    )
    df = float(estimates.size - 1)
    return KruskalResult(statistic, df, float(chi2.sf(statistic, df)))


def _confidence_interval(
    estimates: NDArray[np.float64],
    covariance: NDArray[np.float64],
    n_total: int,
    alpha: float,
    method: ConfidenceIntervalMethod,
) -> NDArray[np.float64]:
    z = float(norm.ppf(1 - alpha / 2))
    standard_errors = np.sqrt(np.diag(covariance) / n_total)
    if method == "normal":
        return np.column_stack(
            (estimates - z * standard_errors, estimates + z * standard_errors)
        )

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        logit_standard_errors = standard_errors / (
            estimates * (1 - estimates)
        )
        return np.column_stack(
            (
                expit(logit(estimates) - z * logit_standard_errors),
                expit(logit(estimates) + z * logit_standard_errors),
            )
        )


def _validate_options(
    alpha: float,
    effect: str,
    hypothesis: str,
    ci_method: str,
    nan_policy: str,
) -> tuple[Effect, Hypothesis, ConfidenceIntervalMethod, NanPolicy]:
    if not 0 < alpha < 1:
        raise ValueError("alpha must be strictly between 0 and 1")
    if effect not in {"unweighted", "weighted"}:
        raise ValueError("effect must be 'unweighted' or 'weighted'")
    if hypothesis == "H0P":
        hypothesis = "H0p"
    if hypothesis not in {"H0F", "H0p"}:
        raise ValueError("hypothesis must be 'H0F' or 'H0p'")
    if ci_method not in {"logit", "normal"}:
        raise ValueError("ci_method must be 'logit' or 'normal'")
    if nan_policy not in {"propagate", "omit", "raise"}:
        raise ValueError(
            "nan_policy must be 'propagate', 'omit', or 'raise'"
        )
    return effect, hypothesis, ci_method, nan_policy  # type: ignore[return-value]


def _prepare_groups(
    groups: tuple[ArrayLike, ...], nan_policy: NanPolicy
) -> tuple[tuple[NDArray[np.float64], ...], bool]:
    if len(groups) < 2:
        raise ValueError("rankFD requires at least two groups")

    prepared: list[NDArray[np.float64]] = []
    any_nan = False
    for index, group in enumerate(groups):
        try:
            values = np.asarray(group, dtype=float)
        except (TypeError, ValueError) as error:
            raise TypeError(f"group {index} must contain numeric values") from error
        if values.ndim != 1:
            raise ValueError(f"group {index} must be one-dimensional")
        if values.size == 0:
            raise ValueError(f"group {index} must not be empty")
        group_has_nan = bool(np.isnan(values).any())
        any_nan = any_nan or group_has_nan
        if group_has_nan:
            if nan_policy == "raise":
                raise ValueError("the input contains nan values")
            if nan_policy == "omit":
                values = values[~np.isnan(values)]
        if values.size < 2:
            raise ValueError(
                f"group {index} must contain at least two usable observations"
            )
        prepared.append(values)
    return tuple(prepared), any_nan


def _nan_result(
    groups: tuple[NDArray[np.float64], ...],
    effect: Effect,
    hypothesis: Hypothesis,
    contrast: str | None,
    alpha: float,
    sci_method: SCIMethod,
) -> RankFDResult:
    a = len(groups)
    nan = float("nan")
    effects = np.full(a, nan)
    covariance = np.full((a, a), nan)
    sizes = np.asarray([group.size for group in groups], dtype=int)
    return RankFDResult(
        wald=WaldResult(nan, nan, nan),
        anova=AnovaResult(nan, nan, nan, nan),
        relative_effects=effects,
        standard_errors=np.full(a, nan),
        confidence_interval=np.full((a, 2), nan),
        covariance=covariance,
        sample_sizes=sizes,
        effect=effect,
        hypothesis=hypothesis,
        kruskal=KruskalResult(nan, float(a - 1), nan)
        if hypothesis == "H0F"
        else None,
        mctp=tukey(effects, covariance, sizes, hypothesis, None, alpha, sci_method)
        if contrast is not None else None,
    )


def rankFD(
    *groups: ArrayLike,
    alpha: float = 0.05,
    effect: Effect = "unweighted",
    hypothesis: Hypothesis = "H0F",
    ci_method: ConfidenceIntervalMethod = "logit",
    nan_policy: NanPolicy = "propagate",
    contrast: Literal["Tukey", "tukey"] | None = None,
    sci_method: SCIMethod = "fisher",
) -> RankFDResult:
    """Perform rank-based inference for an independent one-way design.

    Parameters
    ----------
    *groups : array_like
        Two or more one-dimensional independent samples.  The samples may
        have different sizes, so both ``rankFD(x, y, z)`` and
        ``rankFD(*groups)`` are supported.
    alpha : float, default: 0.05
        Significance level used for pointwise and simultaneous intervals.
    effect : {'unweighted', 'weighted'}, default: 'unweighted'
        Estimate sample-size-invariant relative effects with pseudo-ranks
        (``'unweighted'``), or sample-size-weighted effects with ordinary
        global ranks (``'weighted'``).
    hypothesis : {'H0F', 'H0p', 'H0P'}, default: 'H0F'
        Test equality of distribution functions (``'H0F'``) or equality of
        relative effects (``'H0p'``). ``'H0P'`` is accepted as an alias.
    ci_method : {'logit', 'normal'}, default: 'logit'
        Pointwise confidence interval transformation.
    nan_policy : {'propagate', 'omit', 'raise'}, default: 'propagate'
        How to handle NaNs, following the SciPy convention.
    contrast : {'Tukey', 'tukey', None}, default: None
        Request all pairwise contrasts of the relative effects. No
        multiple comparisons are computed by default.
    sci_method : {'fisher', 'multi.t'}, default: 'fisher'
        Use the Fisher transformation or the untransformed multivariate
        t approximation for Tukey tests and simultaneous intervals.

    Returns
    -------
    RankFDResult
        The top-level ``statistic`` and ``pvalue`` are those of the
        ANOVA-type test.  ``wald``, ``anova``, relative effects, standard
        errors, confidence intervals, covariance, sample sizes, and (for
        ``H0F``) the rankFD Kruskal-Wallis result are also available.
        With ``contrast="Tukey"``, ``mctp`` contains the adjusted tests and,
        for ``H0p``, simultaneous confidence intervals for differences.

    Notes
    -----
    This is the one-factor, independent-groups interface to the calculations
    in R package rankFD 0.1.1. It does not parse R formulas or construct
    multi-factor contrast matrices.

    When the estimated covariance matrix is zero (e.g. completely separated
    groups, or all observations equal), the Wald-type statistic is 0 with 0
    degrees of freedom and its p-value is ``nan``; R rankFD reports 1 instead.
    The ANOVA-type statistic is then ``inf`` or ``nan`` with a ``nan`` p-value,
    as in R.

    If even one Tukey difference has zero estimated variance, its standard
    error is zero and the joint procedure cannot be standardized. All
    Tukey test statistics, adjusted p-values and simultaneous limits are
    then ``nan``. This does not change the separate ANOVA-type test.
    """

    effect, hypothesis, ci_method, nan_policy = _validate_options(
        alpha, effect, hypothesis, ci_method, nan_policy
    )
    if contrast not in (None, "Tukey", "tukey"):
        raise ValueError("contrast must be 'Tukey' or None")
    if sci_method not in ("fisher", "multi.t"):
        raise ValueError("sci_method must be 'fisher' or 'multi.t'")
    prepared, any_nan = _prepare_groups(groups, nan_policy)
    if any_nan and nan_policy == "propagate":
        return _nan_result(prepared, effect, hypothesis, contrast, alpha, sci_method)

    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        estimates = _effects(prepared, effect)
        a = len(prepared)
        global_contrast = np.eye(a) - np.full((a, a), 1 / a)

        if hypothesis == "H0F":
            wald = _wald(
                estimates.relative_effects,
                global_contrast,
                estimates.covariance_h0f,
            )
            anova = _anova_h0f(
                estimates.relative_effects,
                global_contrast,
                estimates.covariance_h0f,
                estimates.sample_sizes,
            )
            kruskal = _kruskal_rankfd(
                estimates.relative_effects,
                estimates.rank_variance,
                estimates.sample_sizes,
            )
            reported_covariance = (
                estimates.covariance_h0f * estimates.n_total
            )
        else:
            covariance_of_estimates = (
                estimates.covariance_h0p / estimates.n_total
            )
            wald = _wald(
                estimates.relative_effects,
                global_contrast,
                covariance_of_estimates,
            )
            anova = _anova_h0p(
                estimates.relative_effects,
                global_contrast,
                estimates.covariance_h0p,
                estimates.n_total,
                estimates.df_anova_h0p,
            )
            kruskal = None
            reported_covariance = estimates.covariance_h0p

        standard_errors = np.sqrt(
            np.diag(estimates.covariance_h0p) / estimates.n_total
        )
        confidence_interval = _confidence_interval(
            estimates.relative_effects,
            estimates.covariance_h0p,
            estimates.n_total,
            alpha,
            ci_method,
        )
        mctp = None
        if contrast is not None:
            mctp = tukey(
                estimates.relative_effects,
                reported_covariance / estimates.n_total,
                estimates.sample_sizes,
                hypothesis,
                estimates.placements if hypothesis == "H0p" else None,
                alpha,
                sci_method,
                weighted=effect == "weighted",
            )

    return RankFDResult(
        wald=wald,
        anova=anova,
        relative_effects=estimates.relative_effects,
        standard_errors=standard_errors,
        confidence_interval=confidence_interval,
        covariance=np.asarray(reported_covariance, dtype=float),
        sample_sizes=estimates.sample_sizes,
        effect=effect,
        hypothesis=hypothesis,
        kruskal=kruskal,
        mctp=mctp,
    )
