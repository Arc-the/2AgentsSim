"""Exact probability utilities for binary independent valuations."""

from __future__ import annotations

import math
from collections.abc import Sequence

import numpy as np


def validate_probability(p: float, label: str = "probability") -> None:
    """Raise ValueError unless p is a valid Bernoulli probability."""
    if not isinstance(p, int | float):
        raise TypeError(f"{label} must be numeric.")

    if not 0.0 <= float(p) <= 1.0:
        raise ValueError(f"{label} must be between 0 and 1, got {p}.")


def validate_count(count: int, label: str = "count") -> None:
    """Raise ValueError unless count is a non-negative integer."""
    if not isinstance(count, int):
        raise TypeError(f"{label} must be an integer.")

    if count < 0:
        raise ValueError(f"{label} must be non-negative, got {count}.")


def validate_standard_deviation(value: float, label: str = "standard_deviation") -> None:
    """Raise ValueError unless value is a positive standard deviation."""
    if not isinstance(value, int | float):
        raise TypeError(f"{label} must be numeric.")

    if float(value) <= 0.0:
        raise ValueError(f"{label} must be positive, got {value}.")


def validate_probabilities(probabilities: Sequence[float], label: str) -> None:
    """Validate a sequence of Bernoulli probabilities."""
    for index, probability in enumerate(probabilities):
        validate_probability(float(probability), f"{label}[{index}]")


def binomial_pmf(item_count: int, p: float) -> np.ndarray:
    """Return the exact PMF for Binomial(item_count, p)."""
    validate_count(item_count, "item_count")
    validate_probability(p, "p")

    return np.array(
        [
            math.comb(item_count, successes)
            * float(p) ** successes
            * (1.0 - float(p)) ** (item_count - successes)
            for successes in range(item_count + 1)
        ],
        dtype=float,
    )


def poisson_binomial_pmf(probabilities: Sequence[float]) -> np.ndarray:
    """Return the PMF for a sum of independent Bernoulli variables."""
    validate_probabilities(probabilities, "probabilities")

    pmf = np.array([1.0], dtype=float)

    for probability in probabilities:
        p = float(probability)
        pmf = np.convolve(pmf, np.array([1.0 - p, p], dtype=float))

    return pmf


def normal_cdf(value: float, mean: float = 0.0, standard_deviation: float = 1.0) -> float:
    """Return the CDF of a normal distribution."""
    validate_standard_deviation(standard_deviation, "standard_deviation")
    z_score = (float(value) - float(mean)) / (float(standard_deviation) * math.sqrt(2.0))
    return float(np.clip(0.5 * (1.0 + math.erf(z_score)), 0.0, 1.0))


def probability_x_ge_y(x_pmf: Sequence[float], y_pmf: Sequence[float]) -> float:
    """Return P(X >= Y) from discrete PMFs indexed by integer outcomes."""
    if len(x_pmf) == 0 or len(y_pmf) == 0:
        raise ValueError("PMFs must not be empty.")

    x_array = np.asarray(x_pmf, dtype=float)
    y_array = np.asarray(y_pmf, dtype=float)
    y_cdf = np.cumsum(y_array)

    probability = 0.0
    largest_y_value = len(y_cdf) - 1

    for x_value, probability_x in enumerate(x_array):
        probability += probability_x * y_cdf[min(x_value, largest_y_value)]

    return float(np.clip(probability, 0.0, 1.0))
