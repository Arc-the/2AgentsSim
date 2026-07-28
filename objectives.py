"""Objective calculations for probabilistic envy-freeness."""

from __future__ import annotations

from collections.abc import Sequence

import math

import numpy as np

from probability import binomial_pmf, normal_cdf, poisson_binomial_pmf, probability_x_ge_y, validate_count


def non_envy_probability(
    own_probabilities: Sequence[float],
    other_probabilities: Sequence[float],
) -> float:
    """Return P(value(own bundle) >= value(other bundle))."""
    own_pmf = poisson_binomial_pmf(own_probabilities)
    other_pmf = poisson_binomial_pmf(other_probabilities)
    return probability_x_ge_y(own_pmf, other_pmf)


def non_envy_probability_binomial(
    own_items: int,
    other_items: int,
    p: float,
) -> float:
    """Return non-envy probability for identical Bernoulli items."""
    own_pmf = binomial_pmf(own_items, p)
    other_pmf = binomial_pmf(other_items, p)
    return probability_x_ge_y(own_pmf, other_pmf)


def non_envy_probability_gaussian(
    own_items: int,
    other_items: int,
    mean: float,
    standard_deviation: float,
) -> float:
    """Return non-envy probability for iid normal item values."""
    validate_count(own_items, "own_items")
    validate_count(other_items, "other_items")
    if own_items + other_items == 0:
        return 1.0

    difference_mean = (own_items - other_items) * float(mean)
    difference_standard_deviation = math.sqrt(own_items + other_items) * float(standard_deviation)
    return 1.0 - normal_cdf(0.0, difference_mean, difference_standard_deviation)


def allocation_metrics(
    p_a: Sequence[float],
    p_b: Sequence[float],
    bundle_a: Sequence[int],
    bundle_b: Sequence[int],
) -> dict[str, float]:
    """Calculate fairness and welfare metrics for one labeled allocation."""
    a_own = [p_a[item] for item in bundle_a]
    a_other = [p_a[item] for item in bundle_b]
    b_own = [p_b[item] for item in bundle_b]
    b_other = [p_b[item] for item in bundle_a]

    q_a = non_envy_probability(a_own, a_other)
    q_b = non_envy_probability(b_own, b_other)

    return summarize_metrics(
        q_a=q_a,
        q_b=q_b,
        expected_welfare=sum(a_own) + sum(b_own),
    )


def grouped_allocation_metrics(
    group_counts: Sequence[int],
    p_a_by_group: Sequence[float],
    p_b_by_group: Sequence[float],
    items_to_a_by_group: Sequence[int],
) -> dict[str, float]:
    """Calculate exact metrics for one grouped allocation pattern."""
    a_own_pmf = np.array([1.0], dtype=float)
    a_other_pmf = np.array([1.0], dtype=float)
    b_own_pmf = np.array([1.0], dtype=float)
    b_other_pmf = np.array([1.0], dtype=float)
    expected_welfare = 0.0

    for count, p_a, p_b, items_to_a in zip(
        group_counts,
        p_a_by_group,
        p_b_by_group,
        items_to_a_by_group,
        strict=True,
    ):
        items_to_b = count - items_to_a

        a_own_pmf = np.convolve(a_own_pmf, binomial_pmf(items_to_a, p_a))
        a_other_pmf = np.convolve(a_other_pmf, binomial_pmf(items_to_b, p_a))
        b_own_pmf = np.convolve(b_own_pmf, binomial_pmf(items_to_b, p_b))
        b_other_pmf = np.convolve(b_other_pmf, binomial_pmf(items_to_a, p_b))

        expected_welfare += items_to_a * p_a + items_to_b * p_b

    q_a = probability_x_ge_y(a_own_pmf, a_other_pmf)
    q_b = probability_x_ge_y(b_own_pmf, b_other_pmf)

    return summarize_metrics(q_a=q_a, q_b=q_b, expected_welfare=expected_welfare)


def grouped_gaussian_allocation_metrics(
    group_counts: Sequence[int],
    mu_a_by_group: Sequence[float],
    mu_b_by_group: Sequence[float],
    sigma_a_by_group: Sequence[float],
    sigma_b_by_group: Sequence[float],
    items_to_a_by_group: Sequence[int],
) -> dict[str, float]:
    """Calculate exact metrics for one grouped Gaussian allocation pattern."""
    a_difference_mean = 0.0
    a_difference_variance = 0.0
    b_difference_mean = 0.0
    b_difference_variance = 0.0
    expected_welfare = 0.0

    for count, mu_a, mu_b, sigma_a, sigma_b, items_to_a in zip(
        group_counts,
        mu_a_by_group,
        mu_b_by_group,
        sigma_a_by_group,
        sigma_b_by_group,
        items_to_a_by_group,
        strict=True,
    ):
        items_to_b = count - items_to_a

        a_difference_mean += (items_to_a - items_to_b) * float(mu_a)
        a_difference_variance += count * float(sigma_a) ** 2
        b_difference_mean += (items_to_b - items_to_a) * float(mu_b)
        b_difference_variance += count * float(sigma_b) ** 2

        expected_welfare += items_to_a * float(mu_a) + items_to_b * float(mu_b)

    q_a = _probability_normal_is_nonnegative(a_difference_mean, a_difference_variance)
    q_b = _probability_normal_is_nonnegative(b_difference_mean, b_difference_variance)
    return summarize_metrics(q_a=q_a, q_b=q_b, expected_welfare=expected_welfare)


def grouped_weighted_bernoulli_allocation_metrics(
    group_counts: Sequence[int],
    p_a_by_group: Sequence[float],
    p_b_by_group: Sequence[float],
    value_a_by_group: Sequence[float],
    value_b_by_group: Sequence[float],
    items_to_a_by_group: Sequence[int],
) -> dict[str, float]:
    """Calculate exact metrics for grouped Bernoulli items with arbitrary payoffs."""
    a_difference_pmf = {0.0: 1.0}
    b_difference_pmf = {0.0: 1.0}
    expected_welfare = 0.0

    for count, p_a, p_b, value_a, value_b, items_to_a in zip(
        group_counts,
        p_a_by_group,
        p_b_by_group,
        value_a_by_group,
        value_b_by_group,
        items_to_a_by_group,
        strict=True,
    ):
        items_to_b = count - items_to_a

        a_difference_pmf = _convolve_discrete_pmfs(
            a_difference_pmf,
            _weighted_bernoulli_difference_pmf(
                own_items=items_to_a,
                other_items=items_to_b,
                probability=float(p_a),
                value=float(value_a),
            ),
        )
        b_difference_pmf = _convolve_discrete_pmfs(
            b_difference_pmf,
            _weighted_bernoulli_difference_pmf(
                own_items=items_to_b,
                other_items=items_to_a,
                probability=float(p_b),
                value=float(value_b),
            ),
        )

        expected_welfare += items_to_a * float(p_a) * float(value_a)
        expected_welfare += items_to_b * float(p_b) * float(value_b)

    q_a = _probability_difference_nonnegative(a_difference_pmf)
    q_b = _probability_difference_nonnegative(b_difference_pmf)
    return summarize_metrics(q_a=q_a, q_b=q_b, expected_welfare=expected_welfare)


def _weighted_bernoulli_difference_pmf(
    own_items: int,
    other_items: int,
    probability: float,
    value: float,
) -> dict[float, float]:
    """Return the PMF for value * (Bin(own, p) - Bin(other, p))."""
    own_pmf = binomial_pmf(own_items, probability)
    other_pmf = binomial_pmf(other_items, probability)
    pmf: dict[float, float] = {}

    for own_successes, own_probability in enumerate(own_pmf):
        for other_successes, other_probability in enumerate(other_pmf):
            outcome = round(float(value) * (own_successes - other_successes), 12)
            pmf[outcome] = pmf.get(outcome, 0.0) + float(own_probability * other_probability)

    return pmf


def _convolve_discrete_pmfs(
    left: dict[float, float],
    right: dict[float, float],
) -> dict[float, float]:
    """Convolve two sparse discrete PMFs keyed by numeric outcomes."""
    result: dict[float, float] = {}
    for left_value, left_probability in left.items():
        for right_value, right_probability in right.items():
            outcome = round(left_value + right_value, 12)
            result[outcome] = result.get(outcome, 0.0) + left_probability * right_probability
    return result


def _probability_difference_nonnegative(pmf: dict[float, float]) -> float:
    """Return P(D >= 0) for a sparse difference PMF."""
    return float(np.clip(sum(probability for value, probability in pmf.items() if value >= 0.0), 0.0, 1.0))


def _probability_normal_is_nonnegative(mean: float, variance: float) -> float:
    """Return P(X >= 0) for a normal variable, including degenerate cases."""
    if variance == 0.0:
        return 1.0 if mean >= 0.0 else 0.0
    return 1.0 - normal_cdf(0.0, mean, math.sqrt(variance))


def summarize_metrics(q_a: float, q_b: float, expected_welfare: float) -> dict[str, float]:
    """Collect the objective values derived from q_a and q_b."""
    q_a = float(np.clip(q_a, 0.0, 1.0))
    q_b = float(np.clip(q_b, 0.0, 1.0))

    return {
        "q_a": q_a,
        "q_b": q_b,
        "ef_probability": float(q_a * q_b),
        "minimum_non_envy": float(min(q_a, q_b)),
        "expected_non_envious_agents": float(q_a + q_b),
        "expected_welfare": float(expected_welfare),
    }
