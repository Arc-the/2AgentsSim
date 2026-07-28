"""Named experiment configurations.

Add new assumptions as new versioned configuration names. Existing names should
stay stable so old result folders remain reproducible.
"""

from __future__ import annotations

from typing import Any


ACTIVE_CONFIG = "heterogeneous_opposite_preferences_20_v1"


CONFIGS: dict[str, dict[str, Any]] = {
    "base_homogeneous_20_v1": {
        "description": "20 identical items per agent model",
        "model": "homogeneous",
        "total_items": 20,
        "p_min": 0.01,
        "p_max": 0.99,
        "grid_size": 51,
    },
    "base_homogeneous_30_v1": {
        "description": "30 identical items per agent model",
        "model": "homogeneous",
        "total_items": 30,
        "p_min": 0.01,
        "p_max": 0.99,
        "grid_size": 51,
    },
    "gaussian_homogeneous_mean_30_v1": {
        "description": "30 iid Gaussian items per agent, sweeping agent means",
        "model": "gaussian_homogeneous",
        "total_items": 30,
        "grid_size": 51,
        "sweep_x": {
            "parameter": "mu_a",
            "min": 0.0,
            "max": 2.0,
        },
        "sweep_y": {
            "parameter": "mu_b",
            "min": 0.0,
            "max": 2.0,
        },
        "mu_a": 1.0,
        "mu_b": 1.0,
        "sigma_a": 1.0,
        "sigma_b": 1.0,
    },
    "gaussian_homogeneous_signed_mean_30_v1": {
        "description": "30 iid Gaussian items per agent, sweeping means across goods and chores",
        "model": "gaussian_homogeneous",
        "total_items": 30,
        "grid_size": 51,
        "sweep_x": {
            "parameter": "mu_a",
            "min": -2.0,
            "max": 2.0,
        },
        "sweep_y": {
            "parameter": "mu_b",
            "min": -2.0,
            "max": 2.0,
        },
        "mu_a": 0.0,
        "mu_b": 0.0,
        "sigma_a": 1.0,
        "sigma_b": 1.0,
    },
    "gaussian_opposite_preferences_gap_noise_20_v1": {
        "description": "Two Gaussian item groups with opposite preferences, sweeping gap and noise",
        "model": "gaussian_grouped",
        "structure": "opposite_preferences",
        "total_items": 20,
        "group_counts": [10, 10],
        "base_mean": 2.0,
        "gap_min": 0.0,
        "gap_max": 2.0,
        "sigma_min": 0.1,
        "sigma_max": 2.0,
        "grid_size": 51,
    },
    "gaussian_opposite_preferences_asymmetric_gaps_20_v1": {
        "description": "Two Gaussian item groups with opposite preferences, sweeping A and B preference gaps",
        "model": "gaussian_grouped",
        "structure": "opposite_preferences_asymmetric",
        "total_items": 20,
        "group_counts": [10, 10],
        "base_mean": 2.0,
        "gap_a_min": 0.0,
        "gap_a_max": 2.0,
        "gap_b_min": 0.0,
        "gap_b_max": 2.0,
        "sigma": 1.0,
        "grid_size": 51,
    },
    "weighted_bernoulli_lottery_values_20_v1": {
        "description": "Stable goods plus risky lottery goods, sweeping each agent's lottery payoff",
        "model": "weighted_bernoulli_grouped",
        "total_items": 20,
        "group_counts": [10, 10],
        "groups": [
            {
                "p_a": 0.8,
                "p_b": 0.8,
                "value_a": 1.0,
                "value_b": 1.0,
            },
            {
                "p_a": 0.2,
                "p_b": 0.2,
                "value_a": 4.0,
                "value_b": 4.0,
            },
        ],
        "sweep_x": {
            "parameter": "group_2_value_a",
            "min": 1.0,
            "max": 10.0,
        },
        "sweep_y": {
            "parameter": "group_2_value_b",
            "min": 1.0,
            "max": 10.0,
        },
        "grid_size": 51,
    },
    "heterogeneous_opposite_preferences_20_v1": {
        "description": "Two groups of items with opposite agent preferences",
        "model": "item_specific",
        "total_items": 20,
        "p_a": [0.8] * 10 + [0.2] * 10,
        "p_b": [0.2] * 10 + [0.8] * 10,
    },
}


def get_config(name: str) -> dict[str, Any]:
    """Return a shallow copy of a named configuration."""
    if name not in CONFIGS:
        available = ", ".join(sorted(CONFIGS))
        raise ValueError(f"Unknown configuration '{name}'. Available: {available}")

    config = dict(CONFIGS[name])
    config["name"] = name
    return config
