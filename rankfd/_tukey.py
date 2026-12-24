"""Tukey contrasts for the independent one-way model in R rankFD 0.1.1."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable, Literal

import numpy as np
from numpy.typing import NDArray
from scipy.integrate import quad
from scipy.optimize import brentq
from scipy.special import betainc, ndtri
from scipy.stats import qmc, t


SCIMethod = Literal["fisher", "multi.t"]
_Floats = NDArray[np.float64]


@dataclass(frozen=True)
class MCTPResult:
    """Two-sided Tukey multiple contrast test (R rankFD's MCTP).

    Row (i, j) of ``pairs`` denotes group j minus group i (zero-based).
    ``effects`` are differences of relative effects, not win probabilities.
    ``statistics`` are signed, and ``pvalues`` are multiplicity-adjusted.
    ``confidence_interval`` contains simultaneous lower and upper limits
    for H0p and is None for H0F. The global test uses the maximum absolute
    statistic, not the ANOVA-type statistic.
    """

    pairs: NDArray[np.int64]
    contrast_matrix: _Floats
    effects: _Floats
    standard_errors: _Floats
    statistics: _Floats
    pvalues: _Floats
    confidence_interval: _Floats | None
    df: float
    critical_value: float

    @property
    def global_statistic(self) -> float:
        return float(np.max(np.abs(self.statistics)))

    @property
    def global_pvalue(self) -> float:
        return float(np.min(self.pvalues))


def _contrast_moments(
    contrasts: _Floats,
    n: NDArray[np.int64],
    covariance: _Floats,
    placements: dict[tuple[int, int], _Floats] | None,
    weighted: bool,
) -> tuple[_Floats, _Floats]:
    """Contrast covariance and group contributions for Satterthwaite df."""
    if placements is None:  # MCTP.H0F: independent group contributions
        return contrasts @ covariance @ contrasts.T, contrasts**2 * np.diag(covariance)

    # H0p: form each difference *before* taking variances. Subtracting
    # nearly equal entries of the effect covariance can turn an exactly
    # constant contrast into a tiny positive variance (or a negative one).
    k = len(n)
    weights = n / n.sum()
    cov = np.zeros((len(contrasts), len(contrasts)))
    terms = np.empty_like(contrasts)
    for i in range(k):
        # Column j is the mid-distribution of group j at sample i.
        y = np.column_stack([placements[i, j] for j in range(k)])
        y[:, i] = 0
        differences = y @ contrasts.T
        influence = y.sum(axis=1)[:, None] * contrasts[:, i] - differences
        influence -= influence[:1]
        # R uses the unweighted contributions for df even for weighted effects.
        terms[:, i] = influence.var(axis=0, ddof=1) / (k * n[i])
        if weighted:
            # Remove constant offsets before weighting the placements.
            y -= y[:1]
            differences -= differences[:1]
            influence = (y @ weights)[:, None] * contrasts[:, i] - weights[i] * differences
        else:
            influence /= k
        influence -= influence.mean(axis=0)
        cov += (influence.T @ influence) / (n[i] * (n[i] - 1))
    terms[terms == 0] = 1 / n.sum()  # rankFD:::MCTP convention, for df only
    return cov, terms


def _planar_tail(axes: _Floats, df: int) -> Callable[[float], float]:
    """Integrate exactly up to quadrature error for rank-two contrasts."""
    # Modulo pi, between consecutive axes the closest axis gives max |T|.
    # Integrate over half of each gap and use reflection symmetry.
    angles = np.sort(np.arctan2(axes[:, 1], axes[:, 0]) % np.pi)
    gaps = np.diff(angles, append=angles[0] + np.pi)

    def tail(x: float) -> float:
        if x == 0:
            return 1.0

        def radial(u: float) -> float:
            return np.exp(-df / 2 * np.log1p((x / np.cos(u))**2 / df))

        value = sum(
            quad(radial, 0, gap / 2, epsabs=0, epsrel=1e-11)[0]
            for gap in gaps if gap > 0
        )
        return min(1.0, 2 / np.pi * value)

    return tail


def _spherical_tail(axes: _Floats, df: int) -> Callable[[float], float]:
    """Average conditional radial tails over fixed Sobol directions."""
    d = axes.shape[1]
    # If U is uniform on the unit sphere, the statistic has the law
    # R * max(abs(axes @ U)), independently R^2 / d ~ F(d, df).
    # Reuse the same directions for every p-value and quantile evaluation
    # to obtain a monotone survival function even for singular correlations.
    sampler = qmc.Sobol(d, scramble=True, seed=1701)
    bins = 16384
    counts = np.zeros(bins + 1)
    totals = np.zeros_like(counts)
    for _ in range(128):
        points = sampler.random(8192)
        u = ndtri(np.maximum(points, np.finfo(float).tiny))
        u /= np.linalg.norm(u, axis=1, keepdims=True)
        projection = np.max(np.abs(u @ axes.T), axis=1)
        # Compress nearby directions to their mean projection. The smooth
        # radial integrand then has only second-order binning error.
        index = np.minimum((projection * bins).astype(int), bins)
        counts += np.bincount(index, minlength=bins + 1)
        totals += np.bincount(index, weights=projection, minlength=bins + 1)
    keep = counts > 0
    scale = df * (totals[keep] / counts[keep])**2
    weight = counts[keep] / counts.sum()

    def tail(x: float) -> float:
        if x == 0:
            return 1.0
        return float(weight @ betainc(df / 2, d / 2, scale / (scale + x*x)))

    return tail


def _max_t(
    correlation: _Floats, df: int, statistics: _Floats, alpha: float
) -> tuple[_Floats, float]:
    """Two-sided single-step adjusted p-values and common critical value."""
    # All-pairs correlations are singular for more than two groups.
    # Work in their actual support rather than adding a diagonal jitter.
    values, vectors = np.linalg.eigh(correlation)
    keep = values > 10 * values[-1] * len(values) * np.finfo(float).eps
    axes = vectors[:, keep] * np.sqrt(values[keep])
    rank = axes.shape[1]
    if rank == 1:
        return 2 * t.sf(np.abs(statistics), df), float(t.isf(alpha / 2, df))
    # Fix the arbitrary signs of the eigenvectors before sampling.
    axes *= np.where(axes[0] < 0, -1, 1)
    tail = _planar_tail(axes, df) if rank == 2 else _spherical_tail(axes, df)
    pvalues = np.array([tail(abs(x)) for x in statistics])
    upper = 2 * t.isf(alpha / (2 * len(statistics)), df)
    critical = brentq(lambda x: tail(x) - alpha, 0, upper)
    return pvalues, float(critical)


def tukey(
    estimates: _Floats,
    covariance: _Floats,
    n: NDArray[np.int64],
    hypothesis: str,
    placements: dict[tuple[int, int], _Floats] | None,
    alpha: float,
    method: SCIMethod,
    *,
    weighted: bool = False,
) -> MCTPResult:
    """Use the covariance of the estimates, not of sqrt(N) times them."""
    i, j = np.triu_indices(len(n), 1)
    pairs = np.column_stack((i, j))
    identity = np.eye(len(n))
    contrasts = identity[j] - identity[i]
    effects = estimates[j] - estimates[i]
    cov, terms = _contrast_moments(contrasts, n, covariance, placements, weighted)
    se = np.sqrt(np.diag(cov))
    intervals = None
    if not np.all(np.isfinite(se) & (se > 0)):
        # The joint reference law cannot be standardized. Do not silently
        # drop comparisons, or report zero p-values for separated samples.
        missing = np.full(len(i), np.nan)
        if hypothesis == "H0p":
            intervals = np.full((len(i), 2), np.nan)
        return MCTPResult(
            pairs, contrasts, effects, se, missing, missing.copy(), intervals,
            np.nan, np.nan,
        )

    corr = cov / np.outer(se, se)
    dfs = terms.sum(axis=1)**2 / (terms**2 / (n - 1)).sum(axis=1)
    df = round(max(4.0, float(dfs.min())))
    if method == "fisher":
        center = np.arctanh(effects)
        # With just one contrast, rankFD 0.1.1 calls diag() on a scalar
        # derivative, giving the 1x1 identity for both tests and intervals.
        scale = se if len(i) == 1 else se / (1 - effects**2)
    else:
        center, scale = effects, se
    statistics = center / scale
    pvalues, critical = _max_t(corr, df, statistics, alpha)
    if hypothesis == "H0p":
        width = critical * scale
        intervals = np.column_stack((center - width, center + width))
        if method == "fisher":
            intervals = np.tanh(intervals)
    return MCTPResult(
        pairs, contrasts, effects, se, statistics, pvalues, intervals, df, critical
    )
