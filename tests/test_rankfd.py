from __future__ import annotations

import csv
import math
import shutil
import subprocess
import tempfile
import unittest
from pathlib import Path

import numpy as np
from numpy.testing import assert_allclose
from scipy.stats import kruskal

from rankfd import RankFDResult, rankFD


ROOT = Path(__file__).resolve().parents[1]
R_REFERENCE = ROOT / "tests" / "r_reference.R"


def _r_available() -> bool:
    if shutil.which("Rscript") is None:
        return False
    check = subprocess.run(
        ["Rscript", str(R_REFERENCE), "--check"],
        capture_output=True,
        text=True,
        check=False,
    )
    return check.returncode == 0


def _parse_number(value: str) -> float:
    if value in {"NA", "NaN"}:
        return float("nan")
    if value == "Inf":
        return float("inf")
    if value == "-Inf":
        return float("-inf")
    return float(value)


def _r_result(
    groups: list[list[float]],
    *,
    effect: str,
    hypothesis: str,
    alpha: float,
    ci_method: str,
    sci_method: str | None = None,
) -> dict[str, np.ndarray]:
    with tempfile.TemporaryDirectory() as directory:
        input_path = Path(directory) / "groups.csv"
        with input_path.open("w", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["group", "value"])
            for group_index, group in enumerate(groups, start=1):
                writer.writerows((group_index, value) for value in group)

        process = subprocess.run(
            [
                "Rscript",
                str(R_REFERENCE),
                str(input_path),
                effect,
                hypothesis,
                str(alpha),
                ci_method,
                *([sci_method] if sci_method else []),
            ],
            capture_output=True,
            text=True,
            check=True,
        )

    parsed: dict[str, np.ndarray] = {}
    for line in process.stdout.splitlines():
        name, raw_values = line.split("=", maxsplit=1)
        values = (
            []
            if raw_values == ""
            else [_parse_number(value) for value in raw_values.split(",")]
        )
        parsed[name] = np.asarray(values, dtype=float)
    return parsed


class RankFDInterfaceTests(unittest.TestCase):
    def setUp(self) -> None:
        self.groups = (
            [1, 2, 3, 4, 5],
            [2, 3, 4, 5, 6],
            [7, 8, 8, 9, 10],
        )

    def test_varargs_and_starred_groups_are_identical(self) -> None:
        direct = rankFD(*self.groups)
        starred_groups = list(self.groups)
        starred = rankFD(*starred_groups)

        self.assertIsInstance(direct, RankFDResult)
        self.assertEqual(direct.anova, starred.anova)
        assert_allclose(direct.relative_effects, starred.relative_effects)

    def test_scipy_style_aliases_and_unpacking(self) -> None:
        result = rankFD(*self.groups)
        self.assertEqual(result.statistic, result.anova.statistic)
        self.assertEqual(result.pvalue, result.anova.pvalue)
        statistic, pvalue = result
        self.assertEqual(statistic, result.statistic)
        self.assertEqual(pvalue, result.pvalue)
        self.assertEqual(
            repr(result),
            f"RankFDResult(statistic={result.statistic!r}, "
            f"pvalue={result.pvalue!r})",
        )

    def test_nan_policy(self) -> None:
        groups = ([1, 2, float("nan"), 4], [2, 3, 5, 8])

        propagated = rankFD(*groups)
        self.assertTrue(math.isnan(propagated.statistic))
        omitted = rankFD(*groups, nan_policy="omit")
        expected = rankFD([1, 2, 4], groups[1])
        assert_allclose(omitted.relative_effects, expected.relative_effects)
        with self.assertRaisesRegex(ValueError, "nan"):
            rankFD(*groups, nan_policy="raise")

    def test_degenerate_covariance(self) -> None:
        # Constant, completely separated groups: the covariance is exactly
        # zero.  Rounding noise in the variance must not turn this into a
        # huge statistic with a tiny p-value (regression test).
        for groups in (
            ([0] * 7, [100] * 3, [200] * 3),
            ([0] * 11, [100] * 6, [200] * 9),
            ([1, 1, 1], [2, 2, 2]),
            ([3, 3, 3], [3, 3, 3]),
        ):
            for effect in ("unweighted", "weighted"):
                for hypothesis in ("H0F", "H0p"):
                    with self.subTest(
                        groups=groups, effect=effect, hypothesis=hypothesis
                    ):
                        result = rankFD(
                            *groups, effect=effect, hypothesis=hypothesis
                        )
                        self.assertEqual(result.wald.statistic, 0.0)
                        self.assertEqual(result.wald.df, 0.0)
                        self.assertTrue(math.isnan(result.wald.pvalue))
                        self.assertFalse(math.isfinite(result.anova.statistic))
                        self.assertTrue(math.isnan(result.anova.pvalue))

        # Completely separated groups without ties: H0p has zero covariance.
        separated = rankFD([1, 2, 3, 4, 5], [6, 7, 8, 9, 10], hypothesis="H0p")
        self.assertEqual(separated.wald.df, 0.0)
        self.assertTrue(math.isnan(separated.wald.pvalue))

    def test_validation(self) -> None:
        with self.assertRaisesRegex(ValueError, "at least two"):
            rankFD([1, 2, 3])
        with self.assertRaisesRegex(ValueError, "one-dimensional"):
            rankFD([[1, 2]], [3, 4])
        with self.assertRaisesRegex(ValueError, "at least two usable"):
            rankFD([1], [2, 3])
        with self.assertRaisesRegex(ValueError, "alpha"):
            rankFD([1, 2], [3, 4], alpha=1)
        with self.assertRaisesRegex(ValueError, "effect"):
            rankFD([1, 2], [3, 4], effect="other")  # type: ignore[arg-type]

    def test_h0p_alias(self) -> None:
        lower = rankFD(*self.groups, hypothesis="H0p")
        upper = rankFD(*self.groups, hypothesis="H0P")  # type: ignore[arg-type]
        self.assertEqual(lower.anova, upper.anova)
        self.assertIsNone(lower.kruskal)

    def test_weighted_kruskal_matches_scipy(self) -> None:
        groups = ([1, 1, 2], [2, 3, 3, 4, 4], [0, 2, 5, 5, 6, 7])
        result = rankFD(*groups, effect="weighted", hypothesis="H0F")
        scipy_result = kruskal(*groups)
        self.assertIsNotNone(result.kruskal)
        assert_allclose(
            [result.kruskal.statistic, result.kruskal.pvalue],
            [scipy_result.statistic, scipy_result.pvalue],
            rtol=2e-14,
            atol=2e-14,
        )


@unittest.skipUnless(_r_available(), "R package rankFD is unavailable")
class RankFDRReferenceTests(unittest.TestCase):
    CASES = {
        "balanced_continuous": [
            [0.2, 1.1, 2.4, 3.8, 5.0, 6.2],
            [-0.3, 0.7, 1.9, 4.1, 4.8, 7.5],
            [1.5, 2.0, 2.8, 3.2, 8.0, 9.1],
        ],
        "unbalanced_continuous": [
            [-2.0, -0.5, 1.0],
            [0.0, 0.2, 0.7, 1.4, 2.1],
            [-1.3, 0.8, 1.2, 1.9, 2.7, 4.0, 5.3],
            [1.1, 2.2, 3.3, 4.4],
        ],
        "ordinal_ties": [
            [1, 1, 2, 2, 3, 4, 4],
            [1, 2, 2, 3, 3],
            [2, 2, 2, 3, 4, 4, 5, 5],
        ],
        "two_groups_with_ties": [
            [-3, -1, -1, 0, 2, 2, 5],
            [-2, -2, 1, 1, 1, 4, 8, 9],
        ],
        "five_groups": [
            [0, 1, 4, 9],
            [1, 2, 3, 5, 8],
            [-2, 0, 2, 4, 6, 7],
            [3, 3, 3, 4, 10],
            [-1, 5, 5, 6, 11, 12, 13],
        ],
    }

    def test_tukey_against_public_r_interface(self) -> None:
        for name, groups in self.CASES.items():
            for effect in ("weighted", "unweighted"):
                for hypothesis in ("H0p", "H0F"):
                    method = "fisher" if effect == "unweighted" else "multi.t"
                    alpha = 0.05 if method == "fisher" else 0.1
                    with self.subTest(case=name, effect=effect, hypothesis=hypothesis):
                        opts = dict(effect=effect, hypothesis=hypothesis,
                                    sci_method=method, alpha=alpha)
                        m = rankFD(*groups, contrast="Tukey", **opts).mctp
                        r = _r_result(groups, ci_method="logit", **opts)
                        assert_allclose(m.contrast_matrix.ravel(), r["contrasts"])
                        self.assertEqual(m.df, r["df"][0])
                        for actual, expected in [
                            (m.effects, r["effects"]),
                            (m.standard_errors, r["se"]),
                            (m.statistics, r["T"]),
                            (m.global_statistic, r["global"][0]),
                        ]:
                            assert_allclose(actual, expected, rtol=1e-11, atol=1e-12)
                        # R uses randomized mvtnorm integration. Stricter
                        # deterministic references are in test_tukey.py.
                        assert_allclose(m.pvalues, r["pvalues"], atol=0.002)
                        assert_allclose(m.global_pvalue, r["global"][1], atol=0.002)
                        assert_allclose(m.critical_value, r["critical"], atol=0.015)
                        if hypothesis == "H0p":
                            assert_allclose(m.confidence_interval.ravel(),
                                            r["intervals"], atol=0.004)
                        else:
                            self.assertIsNone(m.confidence_interval)

    def test_matches_r_across_designs_and_options(self) -> None:
        for case_name, groups in self.CASES.items():
            for effect in ("unweighted", "weighted"):
                for hypothesis in ("H0F", "H0p"):
                    for ci_method in ("logit", "normal"):
                        with self.subTest(
                            case=case_name,
                            effect=effect,
                            hypothesis=hypothesis,
                            ci_method=ci_method,
                        ):
                            python = rankFD(
                                *groups,
                                effect=effect,
                                hypothesis=hypothesis,
                                ci_method=ci_method,
                            )
                            reference = _r_result(
                                groups,
                                effect=effect,
                                hypothesis=hypothesis,
                                alpha=0.05,
                                ci_method=ci_method,
                            )
                            a = len(groups)
                            assert_allclose(
                                python.relative_effects,
                                reference["relative_effects"],
                                rtol=2e-12,
                                atol=2e-12,
                            )
                            assert_allclose(
                                python.standard_errors,
                                reference["standard_errors"],
                                rtol=2e-11,
                                atol=2e-12,
                            )
                            assert_allclose(
                                python.confidence_interval,
                                reference["confidence_interval"].reshape(a, 2),
                                rtol=2e-11,
                                atol=2e-12,
                            )
                            assert_allclose(
                                python.covariance,
                                reference["covariance"].reshape(a, a),
                                rtol=2e-11,
                                atol=2e-12,
                            )
                            assert_allclose(
                                python.sample_sizes,
                                reference["sample_sizes"],
                            )
                            assert_allclose(
                                np.asarray(python.wald),
                                reference["wald"],
                                rtol=5e-10,
                                atol=5e-12,
                            )
                            assert_allclose(
                                np.asarray(python.anova),
                                reference["anova"],
                                rtol=5e-10,
                                atol=5e-12,
                            )
                            if hypothesis == "H0F":
                                self.assertIsNotNone(python.kruskal)
                                assert_allclose(
                                    np.asarray(python.kruskal),
                                    reference["kruskal"],
                                    rtol=5e-10,
                                    atol=5e-12,
                                )
                            else:
                                self.assertIsNone(python.kruskal)

    def test_seeded_randomized_regression_against_r(self) -> None:
        rng = np.random.default_rng(20260723)
        for iteration in range(12):
            a = int(rng.integers(2, 6))
            groups = []
            for _ in range(a):
                size = int(rng.integers(3, 11))
                # Rounded values exercise ties as well as imbalance.
                groups.append(
                    np.round(
                        rng.normal(
                            loc=rng.normal(),
                            scale=rng.uniform(0.3, 2.0),
                            size=size,
                        ),
                        decimals=int(rng.integers(0, 3)),
                    ).tolist()
                )

            effect = ("unweighted", "weighted")[iteration % 2]
            hypothesis = ("H0F", "H0p")[(iteration // 2) % 2]
            ci_method = ("logit", "normal")[(iteration // 4) % 2]
            with self.subTest(iteration=iteration):
                python = rankFD(
                    *groups,
                    effect=effect,
                    hypothesis=hypothesis,
                    ci_method=ci_method,
                    alpha=0.1,
                )
                reference = _r_result(
                    groups,
                    effect=effect,
                    hypothesis=hypothesis,
                    alpha=0.1,
                    ci_method=ci_method,
                )
                assert_allclose(
                    python.relative_effects,
                    reference["relative_effects"],
                    rtol=2e-11,
                    atol=2e-12,
                )
                assert_allclose(
                    np.asarray(python.wald),
                    reference["wald"],
                    rtol=1e-9,
                    atol=2e-11,
                )
                assert_allclose(
                    np.asarray(python.anova),
                    reference["anova"],
                    rtol=1e-9,
                    atol=2e-11,
                )


if __name__ == "__main__":
    unittest.main()
