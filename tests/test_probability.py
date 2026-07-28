"""Tests for exact probability utilities."""

from __future__ import annotations

import unittest

import numpy as np

from probability import binomial_pmf, normal_cdf, poisson_binomial_pmf, probability_x_ge_y


class ProbabilityTests(unittest.TestCase):
    def test_binomial_pmf_for_two_fair_items(self) -> None:
        pmf = binomial_pmf(2, 0.5)
        np.testing.assert_allclose(pmf, np.array([0.25, 0.5, 0.25]))

    def test_poisson_binomial_pmf_for_heterogeneous_items(self) -> None:
        pmf = poisson_binomial_pmf([0.25, 0.75])
        np.testing.assert_allclose(pmf, np.array([0.1875, 0.625, 0.1875]))

    def test_probability_x_ge_y_for_two_fair_coin_values(self) -> None:
        pmf = np.array([0.5, 0.5])
        self.assertAlmostEqual(probability_x_ge_y(pmf, pmf), 0.75)

    def test_normal_cdf_at_mean(self) -> None:
        self.assertAlmostEqual(normal_cdf(2.0, mean=2.0, standard_deviation=3.0), 0.5)

    def test_invalid_probability_is_rejected(self) -> None:
        with self.assertRaises(ValueError):
            poisson_binomial_pmf([0.2, 1.2])


if __name__ == "__main__":
    unittest.main()
