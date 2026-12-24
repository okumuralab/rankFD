"""Tukey regression tests that do not require R at runtime."""

import unittest
from itertools import permutations, product

import numpy as np
from numpy.testing import assert_allclose, assert_array_equal
from scipy.stats import studentized_range, t

from rankfd import MCTPResult, rankFD


ARTICLE = ([1, 2, 3, 4], [2, 4, 5, 6], [5, 7, 8, 9])


class TukeyTests(unittest.TestCase):
    def test_article(self):
        # R rankFD 0.1.1: same test, with deterministic angular integration
        # of the singular 3-variate t law in place of pmvt and qmvt.
        base = rankFD(*ARTICLE, hypothesis="H0p")
        fit = rankFD(*ARTICLE, hypothesis="H0p", contrast="Tukey")
        self.assertIsNone(base.mctp)
        self.assertEqual(base.anova, fit.anova)
        assert_array_equal(base.confidence_interval, fit.confidence_interval)
        m = fit.mctp
        self.assertIsInstance(m, MCTPResult)
        assert_array_equal(m.pairs, [[0, 1], [0, 2], [1, 2]])
        assert_array_equal(m.contrast_matrix, [[-1, 1, 0], [-1, 0, 1], [0, -1, 1]])
        assert_allclose(m.effects, [23 / 96, 55 / 96, 1 / 3])
        assert_allclose(m.standard_errors, [0.12926743, 0.05705443, 0.10622957])
        assert_allclose(m.statistics, [1.78163454, 7.67501445, 2.89999672])
        self.assertEqual(m.df, 5)
        self.assertAlmostEqual(m.critical_value, 3.15991524873971, places=11)
        assert_allclose(
            m.pvalues, [0.247006524901969, 0.001252593035942, 0.066690929287476],
            atol=1e-12, rtol=0,
        )
        assert_allclose(
            m.confidence_interval,
            [[-0.186797085261348, 0.590009366038151],
             [0.365722489058706, 0.726006971876818],
             [-0.031052427389319, 0.619510052829848]], atol=1e-12, rtol=0,
        )
        self.assertEqual(m.global_pvalue, min(m.pvalues))
        self.assertEqual(m.global_statistic, max(abs(m.statistics)))

    def test_untransformed_and_orientation(self):
        groups = ([1, 1, 2, 2, 3, 4, 4], [1, 2, 2, 3, 3], [2, 2, 2, 3, 4, 4, 5, 5])
        opts = dict(contrast="tukey", sci_method="multi.t", hypothesis="H0p", alpha=0.1)
        m = rankFD(*groups, **opts).mctp
        self.assertEqual(m.df, 10)
        self.assertAlmostEqual(m.critical_value, 2.30839681337091, places=11)
        assert_allclose(m.pvalues, [0.960029101857838, 0.390542823642199,
                                    0.192858702047162], atol=1e-12, rtol=0)
        assert_allclose(m.statistics, m.effects / m.standard_errors)
        width = m.critical_value * m.standard_errors
        assert_allclose(m.confidence_interval,
                        np.column_stack((m.effects - width, m.effects + width)))
        rev = rankFD(*groups[::-1], **opts).mctp
        assert_allclose(rev.confidence_interval, -m.confidence_interval[::-1, ::-1])
        assert_allclose(rev.pvalues, m.pvalues[::-1])

    def test_two_groups(self):
        x, y = [3, 4, 5, 6, 8, 9, 9], [1, 2, 4, 6, 8]
        m = rankFD(x, y, hypothesis="H0p", contrast="Tukey").mctp
        # rankFD 0.1.1 uses diag(scalar) with just one contrast.
        assert_allclose(m.statistics, [-1.45778958864462], atol=1e-12)
        assert_allclose(m.pvalues, [0.18300684884099], atol=1e-12)
        assert_allclose(m.confidence_interval, [[-0.53758232514877, 0.1345645959767]])
        self.assertAlmostEqual(m.critical_value, t.isf(.025, 8))

    def test_h0f_equal_variances_against_studentized_range(self):
        # Equal group rank variances give the studentized range / sqrt(2).
        for k in (3, 4, 6):
            groups = [np.arange(i, k * 10, k) for i in range(k)]
            m = rankFD(*groups, contrast="Tukey", sci_method="multi.t").mctp
            self.assertIsNone(m.confidence_interval)
            self.assertEqual(m.df, 18)
            expected = studentized_range.ppf(.95, k, m.df) / np.sqrt(2)
            self.assertAlmostEqual(m.critical_value, expected, delta=0.0003)
            expected_p = studentized_range.sf(abs(m.statistics) * np.sqrt(2), k, m.df)
            assert_allclose(m.pvalues, expected_p, atol=0.0001)

    def test_four_groups_reproducibility_and_simultaneous_decisions(self):
        groups = (*ARTICLE, [1, 4, 6, 8, 9])
        opts = dict(contrast="Tukey", hypothesis="H0p", effect="weighted")
        m = rankFD(*groups, **opts).mctp
        again = rankFD(*groups, **opts).mctp
        assert_array_equal(m.pvalues, again.pvalues)
        assert_array_equal(m.confidence_interval, again.confidence_interval)
        lower, upper = m.confidence_interval.T
        assert_array_equal(m.pvalues < 0.05, (lower > 0) | (upper < 0))
        assert_array_equal(m.pvalues < 0.05, abs(m.statistics) > m.critical_value)
        self.assertTrue(np.all(np.abs(m.confidence_interval) <= 1))

    def test_small_tail(self):
        # Subtracting a CDF from one here would lose the p-value.
        groups = [np.tile(g, 10) for g in ARTICLE]
        m = rankFD(*groups, hypothesis="H0p", contrast="Tukey").mctp
        lower = 2 * t.sf(m.global_statistic, m.df)
        self.assertGreater(lower, 0)
        self.assertLess(m.global_pvalue, 1e-16)
        self.assertGreaterEqual(m.global_pvalue, lower * (1 - 1e-10))
        self.assertLessEqual(m.global_pvalue, 3 * lower * (1 + 1e-10))

    def test_missing_and_zero_variance(self):
        opts = dict(contrast="Tukey", hypothesis="H0p")
        data = ([1, 2, np.nan, 3, 4], *ARTICLE[1:])
        omitted = rankFD(*data, **opts, nan_policy="omit").mctp
        assert_allclose(omitted.pvalues, rankFD(*ARTICLE, **opts).mctp.pvalues)
        for groups in (data, ([0, 0], [1, 1], [2, 2]), ([0, 1], [2, 3], [4, 5])):
            m = rankFD(*groups, **opts).mctp
            self.assertTrue(np.isnan(m.global_pvalue))
            self.assertTrue(np.isnan(m.confidence_interval).all())
            self.assertEqual(m.confidence_interval.shape, (3, 2))

    def test_zero_contrast_variance_with_nonzero_marginal_variances(self):
        # In the first two examples Z is always below both X and Y or
        # above both. In the third it ties one of them. In all three
        # examples the effects vary together and their difference is fixed.
        examples = [
            (range(10, 17), range(3, 10), [1, 2, 17, 18, 19, 20, 21]),
            (range(1, 50), range(50, 57), [0, 57, 58]),
            ([1, 1, 1], [2, 2], [1, 2, 1, 2, 2]),
        ]
        for groups, order, effect, method in product(
            examples, permutations(range(3)), ("unweighted", "weighted"), ("fisher", "multi.t")
        ):
            data = [groups[h] for h in order]
            with self.subTest(sizes=list(map(len, data)), order=order,
                              effect=effect, method=method):
                fit = rankFD(*data, effect=effect, hypothesis="H0p",
                             contrast="Tukey", sci_method=method)
                m = fit.mctp
                self.assertTrue((fit.standard_errors > 0).all())
                self.assertTrue(np.isfinite(m.effects).all())
                xy = (m.pairs != order.index(2)).all(axis=1)
                self.assertEqual(m.standard_errors[xy].item(), 0)
                self.assertTrue((m.standard_errors[~xy] > 0).all())
                for value in (m.statistics, m.pvalues, m.confidence_interval,
                              m.global_statistic, m.global_pvalue, m.df, m.critical_value):
                    self.assertTrue(np.isnan(value).all())

    def test_small_positive_contrast_variance(self):
        # Just one inversion between two otherwise separated samples.
        # Each of X and Y contributes (2/3)**2 / n**4 to Var(Y - X).
        # Z contributes nothing to the difference but dominates both
        # marginal variances. A fixed cutoff or subtraction loses the SE.
        n = 30000
        x, y = np.zeros(n), np.full(n, 3.)
        x[-1], y[-1] = 2., 1.
        m = rankFD(x, y, [-1, 4], hypothesis="H0p", contrast="Tukey").mctp
        assert_allclose(m.standard_errors[0], 2*np.sqrt(2)/(3*n**2), rtol=1e-10)
        self.assertTrue(np.isfinite(m.global_pvalue))
        self.assertTrue(np.isfinite(m.confidence_interval).all())

    def test_validation(self):
        with self.assertRaisesRegex(ValueError, "contrast"):
            rankFD(*ARTICLE, contrast="other")
        with self.assertRaisesRegex(ValueError, "sci_method"):
            rankFD(*ARTICLE, contrast="Tukey", sci_method="normal")
