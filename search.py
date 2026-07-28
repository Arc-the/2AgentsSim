"""Search routines for homogeneous and grouped heterogeneous experiments."""

from __future__ import annotations

from collections import OrderedDict
from itertools import product
from typing import Any

import numpy as np

from objectives import (
    grouped_allocation_metrics,
    grouped_gaussian_allocation_metrics,
    grouped_weighted_bernoulli_allocation_metrics,
    non_envy_probability_binomial,
    non_envy_probability_gaussian,
    summarize_metrics,
)
from probability import (
    validate_count,
    validate_probabilities,
    validate_probability,
    validate_standard_deviation,
)


def validate_config(config: dict[str, Any]) -> None:
    """Validate model, item counts, and probabilities in a configuration."""
    if "name" not in config:
        raise ValueError("Configuration must include a name.")

    model = config.get("model")
    if model not in {
        "homogeneous",
        "gaussian_homogeneous",
        "gaussian_grouped",
        "weighted_bernoulli_grouped",
        "item_specific",
    }:
        raise ValueError(f"Unsupported model '{model}'.")

    validate_count(config.get("total_items"), "total_items")

    if model == "homogeneous":
        if "grid_size" in config:
            validate_count(config.get("grid_size"), "grid_size")
            if config["grid_size"] < 2:
                raise ValueError("grid_size must be at least 2.")
            validate_probability(config.get("p_min"), "p_min")
            validate_probability(config.get("p_max"), "p_max")
            if config["p_min"] >= config["p_max"]:
                raise ValueError("p_min must be smaller than p_max.")
        else:
            validate_probability(config.get("p_a"), "p_a")
            validate_probability(config.get("p_b"), "p_b")
        return

    if model == "gaussian_homogeneous":
        validate_gaussian_config(config)
        return

    if model == "gaussian_grouped":
        validate_gaussian_grouped_config(config)
        return

    if model == "weighted_bernoulli_grouped":
        validate_weighted_bernoulli_grouped_config(config)
        return

    p_a = config.get("p_a")
    p_b = config.get("p_b")
    if not isinstance(p_a, list) or not isinstance(p_b, list):
        raise TypeError("Item-specific configurations require p_a and p_b lists.")

    if len(p_a) != config["total_items"] or len(p_b) != config["total_items"]:
        raise ValueError("p_a and p_b lengths must both match total_items.")

    validate_probabilities(p_a, "p_a")
    validate_probabilities(p_b, "p_b")


def validate_gaussian_config(config: dict[str, Any]) -> None:
    """Validate a homogeneous Gaussian configuration."""
    validate_count(config.get("grid_size"), "grid_size")
    if config["grid_size"] < 2:
        raise ValueError("grid_size must be at least 2.")

    for parameter in ["mu_a", "mu_b"]:
        if not isinstance(config.get(parameter), int | float):
            raise TypeError(f"{parameter} must be numeric.")

    for parameter in ["sigma_a", "sigma_b"]:
        validate_standard_deviation(config.get(parameter), parameter)

    for axis in ["sweep_x", "sweep_y"]:
        sweep = config.get(axis)
        if not isinstance(sweep, dict):
            raise TypeError(f"{axis} must be a dictionary.")
        if sweep.get("parameter") not in {"mu_a", "mu_b", "sigma_a", "sigma_b"}:
            raise ValueError(f"{axis}.parameter must be one of mu_a, mu_b, sigma_a, sigma_b.")
        for bound in ["min", "max"]:
            if not isinstance(sweep.get(bound), int | float):
                raise TypeError(f"{axis}.{bound} must be numeric.")
        if float(sweep["min"]) >= float(sweep["max"]):
            raise ValueError(f"{axis}.min must be smaller than {axis}.max.")
        if str(sweep["parameter"]).startswith("sigma"):
            validate_standard_deviation(float(sweep["min"]), f"{axis}.min")
            validate_standard_deviation(float(sweep["max"]), f"{axis}.max")


def validate_gaussian_grouped_config(config: dict[str, Any]) -> None:
    """Validate a grouped Gaussian parameter-sweep configuration."""
    validate_count(config.get("grid_size"), "grid_size")
    if config["grid_size"] < 2:
        raise ValueError("grid_size must be at least 2.")

    group_counts = config.get("group_counts")
    if not isinstance(group_counts, list) or not group_counts:
        raise TypeError("group_counts must be a non-empty list.")
    for index, count in enumerate(group_counts):
        validate_count(count, f"group_counts[{index}]")
    if sum(group_counts) != config["total_items"]:
        raise ValueError("group_counts must sum to total_items.")

    structure = config.get("structure")
    if structure not in {"opposite_preferences", "opposite_preferences_asymmetric"}:
        raise ValueError(
            "gaussian_grouped currently supports structure='opposite_preferences' "
            "or 'opposite_preferences_asymmetric'."
        )

    for parameter in ["base_mean"]:
        if not isinstance(config.get(parameter), int | float):
            raise TypeError(f"{parameter} must be numeric.")

    if structure == "opposite_preferences":
        for parameter in ["gap_min", "gap_max", "sigma_min", "sigma_max"]:
            if not isinstance(config.get(parameter), int | float):
                raise TypeError(f"{parameter} must be numeric.")

        if float(config["gap_min"]) < 0.0:
            raise ValueError("gap_min must be non-negative.")
        if float(config["gap_min"]) >= float(config["gap_max"]):
            raise ValueError("gap_min must be smaller than gap_max.")
        validate_standard_deviation(config["sigma_min"], "sigma_min")
        validate_standard_deviation(config["sigma_max"], "sigma_max")
        if float(config["sigma_min"]) >= float(config["sigma_max"]):
            raise ValueError("sigma_min must be smaller than sigma_max.")
        return

    for parameter in ["gap_a_min", "gap_a_max", "gap_b_min", "gap_b_max"]:
        if not isinstance(config.get(parameter), int | float):
            raise TypeError(f"{parameter} must be numeric.")
        if float(config[parameter]) < 0.0:
            raise ValueError(f"{parameter} must be non-negative.")

    if float(config["gap_a_min"]) >= float(config["gap_a_max"]):
        raise ValueError("gap_a_min must be smaller than gap_a_max.")
    if float(config["gap_b_min"]) >= float(config["gap_b_max"]):
        raise ValueError("gap_b_min must be smaller than gap_b_max.")
    validate_standard_deviation(config.get("sigma"), "sigma")


def validate_weighted_bernoulli_grouped_config(config: dict[str, Any]) -> None:
    """Validate a grouped weighted-Bernoulli parameter-sweep configuration."""
    validate_count(config.get("grid_size"), "grid_size")
    if config["grid_size"] < 2:
        raise ValueError("grid_size must be at least 2.")

    group_counts = config.get("group_counts")
    groups = config.get("groups")
    if not isinstance(group_counts, list) or not group_counts:
        raise TypeError("group_counts must be a non-empty list.")
    if not isinstance(groups, list) or len(groups) != len(group_counts):
        raise TypeError("groups must be a list matching group_counts.")

    for index, count in enumerate(group_counts):
        validate_count(count, f"group_counts[{index}]")
    if sum(group_counts) != config["total_items"]:
        raise ValueError("group_counts must sum to total_items.")

    for group_index, group in enumerate(groups):
        if not isinstance(group, dict):
            raise TypeError(f"groups[{group_index}] must be a dictionary.")
        validate_probability(group.get("p_a"), f"groups[{group_index}].p_a")
        validate_probability(group.get("p_b"), f"groups[{group_index}].p_b")
        for value_key in ["value_a", "value_b"]:
            value = group.get(value_key)
            if not isinstance(value, int | float):
                raise TypeError(f"groups[{group_index}].{value_key} must be numeric.")
            if float(value) <= 0.0:
                raise ValueError(f"groups[{group_index}].{value_key} must be positive.")

    for axis in ["sweep_x", "sweep_y"]:
        sweep = config.get(axis)
        if not isinstance(sweep, dict):
            raise TypeError(f"{axis} must be a dictionary.")
        _parse_group_parameter(str(sweep.get("parameter")), len(groups))
        for bound in ["min", "max"]:
            if not isinstance(sweep.get(bound), int | float):
                raise TypeError(f"{axis}.{bound} must be numeric.")
        if float(sweep["min"]) >= float(sweep["max"]):
            raise ValueError(f"{axis}.min must be smaller than {axis}.max.")


def search_homogeneous(config: dict[str, Any]) -> tuple[list[dict[str, float | int]], dict[str, float | int]]:
    """Search all bundle sizes for a homogeneous configuration."""
    validate_config(config)

    if "grid_size" in config:
        return search_homogeneous_grid(config)

    total_items = config["total_items"]
    p_a = float(config["p_a"])
    p_b = float(config["p_b"])
    rows: list[dict[str, float | int]] = []

    for items_for_a in range(total_items + 1):
        items_for_b = total_items - items_for_a
        q_a = non_envy_probability_binomial(items_for_a, items_for_b, p_a)
        q_b = non_envy_probability_binomial(items_for_b, items_for_a, p_b)
        metrics = summarize_metrics(
            q_a=q_a,
            q_b=q_b,
            expected_welfare=items_for_a * p_a + items_for_b * p_b,
        )
        rows.append(
            {
                "items_for_a": items_for_a,
                "items_for_b": items_for_b,
                **metrics,
            }
        )

    return rows, _best_row(rows, total_items)


def search_homogeneous_grid(
    config: dict[str, Any],
) -> tuple[list[dict[str, float | int]], dict[str, float | int]]:
    """Search a p_a-by-p_b grid and keep the best bundle size per point."""
    validate_config(config)

    total_items = int(config["total_items"])
    p_values = np.linspace(float(config["p_min"]), float(config["p_max"]), int(config["grid_size"]))
    rows: list[dict[str, float | int]] = []

    for p_b in p_values:
        for p_a in p_values:
            allocation_rows = search_homogeneous_for_probabilities(total_items, float(p_a), float(p_b))
            best_for_pair = _best_row(allocation_rows, total_items)
            rows.append(
                {
                    "p_a": float(p_a),
                    "p_b": float(p_b),
                    **best_for_pair,
                }
            )

    return rows, _best_row(rows, total_items)


def search_gaussian_homogeneous_grid(
    config: dict[str, Any],
) -> tuple[list[dict[str, float | int | str]], dict[str, float | int | str]]:
    """Search a two-parameter grid for homogeneous Gaussian item values."""
    validate_config(config)

    total_items = int(config["total_items"])
    sweep_x = config["sweep_x"]
    sweep_y = config["sweep_y"]
    x_key = str(sweep_x["parameter"])
    y_key = str(sweep_y["parameter"])
    x_values = np.linspace(float(sweep_x["min"]), float(sweep_x["max"]), int(config["grid_size"]))
    y_values = np.linspace(float(sweep_y["min"]), float(sweep_y["max"]), int(config["grid_size"]))
    rows: list[dict[str, float | int | str]] = []

    for y_value in y_values:
        for x_value in x_values:
            parameters = {
                "mu_a": float(config["mu_a"]),
                "mu_b": float(config["mu_b"]),
                "sigma_a": float(config["sigma_a"]),
                "sigma_b": float(config["sigma_b"]),
            }
            parameters[x_key] = float(x_value)
            parameters[y_key] = float(y_value)
            allocation_rows = search_gaussian_homogeneous_for_parameters(
                total_items=total_items,
                mu_a=parameters["mu_a"],
                mu_b=parameters["mu_b"],
                sigma_a=parameters["sigma_a"],
                sigma_b=parameters["sigma_b"],
            )
            best_for_pair = _best_row(allocation_rows, total_items)
            rows.append(
                {
                    x_key: float(x_value),
                    y_key: float(y_value),
                    "x_axis": x_key,
                    "y_axis": y_key,
                    **best_for_pair,
                }
            )

    return rows, _best_row(rows, total_items)


def search_homogeneous_for_probabilities(
    total_items: int,
    p_a: float,
    p_b: float,
) -> list[dict[str, float | int]]:
    """Evaluate every bundle size for one homogeneous probability pair."""
    rows: list[dict[str, float | int]] = []

    for items_for_a in range(total_items + 1):
        items_for_b = total_items - items_for_a
        q_a = non_envy_probability_binomial(items_for_a, items_for_b, p_a)
        q_b = non_envy_probability_binomial(items_for_b, items_for_a, p_b)
        metrics = summarize_metrics(
            q_a=q_a,
            q_b=q_b,
            expected_welfare=items_for_a * p_a + items_for_b * p_b,
        )
        rows.append(
            {
                "items_for_a": items_for_a,
                "items_for_b": items_for_b,
                **metrics,
            }
        )

    return rows


def search_gaussian_homogeneous_for_parameters(
    total_items: int,
    mu_a: float,
    mu_b: float,
    sigma_a: float,
    sigma_b: float,
) -> list[dict[str, float | int]]:
    """Evaluate every bundle size for one Gaussian parameter tuple."""
    rows: list[dict[str, float | int]] = []

    for items_for_a in range(total_items + 1):
        items_for_b = total_items - items_for_a
        q_a = non_envy_probability_gaussian(items_for_a, items_for_b, mu_a, sigma_a)
        q_b = non_envy_probability_gaussian(items_for_b, items_for_a, mu_b, sigma_b)
        metrics = summarize_metrics(
            q_a=q_a,
            q_b=q_b,
            expected_welfare=items_for_a * mu_a + items_for_b * mu_b,
        )
        rows.append(
            {
                "items_for_a": items_for_a,
                "items_for_b": items_for_b,
                "mu_a": float(mu_a),
                "mu_b": float(mu_b),
                "sigma_a": float(sigma_a),
                "sigma_b": float(sigma_b),
                **metrics,
            }
        )

    return rows


def search_gaussian_grouped_opposite_grid(
    config: dict[str, Any],
    max_patterns_per_point: int = 250_000,
) -> tuple[list[dict[str, float | int | str]], dict[str, float | int | str]]:
    """Search a preference-gap-by-noise grid for grouped Gaussian items."""
    validate_config(config)
    if config["structure"] == "opposite_preferences_asymmetric":
        return search_gaussian_grouped_asymmetric_gap_grid(config, max_patterns_per_point)

    group_counts = [int(count) for count in config["group_counts"]]
    pattern_count = 1
    for count in group_counts:
        pattern_count *= count + 1
    if pattern_count > max_patterns_per_point:
        raise ValueError(
            f"Grouped search would enumerate {pattern_count:,} patterns per grid point. "
            "Use fewer item types or increase max_patterns_per_point deliberately."
        )

    gap_values = np.linspace(float(config["gap_min"]), float(config["gap_max"]), int(config["grid_size"]))
    sigma_values = np.linspace(float(config["sigma_min"]), float(config["sigma_max"]), int(config["grid_size"]))
    rows: list[dict[str, float | int | str]] = []

    for sigma in sigma_values:
        for preference_gap in gap_values:
            allocation_rows = search_gaussian_grouped_opposite_for_parameters(
                group_counts=group_counts,
                base_mean=float(config["base_mean"]),
                preference_gap=float(preference_gap),
                sigma=float(sigma),
            )
            best_for_pair = _best_row(allocation_rows, int(config["total_items"]))
            rows.append(
                {
                    "preference_gap": float(preference_gap),
                    "sigma": float(sigma),
                    "x_axis": "preference_gap",
                    "y_axis": "sigma",
                    **best_for_pair,
                }
            )

    return rows, _best_row(rows, int(config["total_items"]))


def search_gaussian_grouped_asymmetric_gap_grid(
    config: dict[str, Any],
    max_patterns_per_point: int = 250_000,
) -> tuple[list[dict[str, float | int | str]], dict[str, float | int | str]]:
    """Search an A-gap-by-B-gap grid for grouped Gaussian opposite preferences."""
    group_counts = [int(count) for count in config["group_counts"]]
    pattern_count = 1
    for count in group_counts:
        pattern_count *= count + 1
    if pattern_count > max_patterns_per_point:
        raise ValueError(
            f"Grouped search would enumerate {pattern_count:,} patterns per grid point. "
            "Use fewer item types or increase max_patterns_per_point deliberately."
        )

    gap_a_values = np.linspace(float(config["gap_a_min"]), float(config["gap_a_max"]), int(config["grid_size"]))
    gap_b_values = np.linspace(float(config["gap_b_min"]), float(config["gap_b_max"]), int(config["grid_size"]))
    rows: list[dict[str, float | int | str]] = []

    for gap_b in gap_b_values:
        for gap_a in gap_a_values:
            allocation_rows = search_gaussian_grouped_asymmetric_for_parameters(
                group_counts=group_counts,
                base_mean=float(config["base_mean"]),
                gap_a=float(gap_a),
                gap_b=float(gap_b),
                sigma=float(config["sigma"]),
            )
            best_for_pair = _best_row(allocation_rows, int(config["total_items"]))
            rows.append(
                {
                    "gap_a": float(gap_a),
                    "gap_b": float(gap_b),
                    "x_axis": "gap_a",
                    "y_axis": "gap_b",
                    **best_for_pair,
                }
            )

    return rows, _best_row(rows, int(config["total_items"]))


def search_gaussian_grouped_opposite_for_parameters(
    group_counts: list[int],
    base_mean: float,
    preference_gap: float,
    sigma: float,
) -> list[dict[str, float | int]]:
    """Evaluate grouped allocation patterns for opposite Gaussian preferences."""
    if len(group_counts) != 2:
        raise ValueError("Opposite-preference Gaussian search expects exactly two item groups.")

    high_mean = float(base_mean) + float(preference_gap)
    low_mean = float(base_mean) - float(preference_gap)
    mu_a_by_group = [high_mean, low_mean]
    mu_b_by_group = [low_mean, high_mean]
    sigma_a_by_group = [float(sigma), float(sigma)]
    sigma_b_by_group = [float(sigma), float(sigma)]
    rows: list[dict[str, float | int]] = []

    allocation_ranges = [
        range(group_counts[0], -1, -1),
        range(group_counts[1] + 1),
    ]
    for items_to_a_by_group in product(*allocation_ranges):
        metrics = grouped_gaussian_allocation_metrics(
            group_counts=group_counts,
            mu_a_by_group=mu_a_by_group,
            mu_b_by_group=mu_b_by_group,
            sigma_a_by_group=sigma_a_by_group,
            sigma_b_by_group=sigma_b_by_group,
            items_to_a_by_group=items_to_a_by_group,
        )
        row: dict[str, float | int] = {
            f"group_{index + 1}_items_to_a": items_to_a
            for index, items_to_a in enumerate(items_to_a_by_group)
        }
        row.update(
            {
                "items_for_a": sum(items_to_a_by_group),
                "items_for_b": sum(group_counts) - sum(items_to_a_by_group),
                "preference_gap": float(preference_gap),
                "sigma": float(sigma),
                "high_mean": high_mean,
                "low_mean": low_mean,
                **metrics,
            }
        )
        rows.append(row)

    return rows


def search_gaussian_grouped_asymmetric_for_parameters(
    group_counts: list[int],
    base_mean: float,
    gap_a: float,
    gap_b: float,
    sigma: float,
) -> list[dict[str, float | int]]:
    """Evaluate grouped allocation patterns for asymmetric opposite Gaussian preferences."""
    if len(group_counts) != 2:
        raise ValueError("Asymmetric opposite-preference Gaussian search expects exactly two item groups.")

    mu_a_by_group = [float(base_mean) + float(gap_a), float(base_mean) - float(gap_a)]
    mu_b_by_group = [float(base_mean) - float(gap_b), float(base_mean) + float(gap_b)]
    sigma_a_by_group = [float(sigma), float(sigma)]
    sigma_b_by_group = [float(sigma), float(sigma)]
    rows: list[dict[str, float | int]] = []

    allocation_ranges = [
        range(group_counts[0], -1, -1),
        range(group_counts[1] + 1),
    ]
    for items_to_a_by_group in product(*allocation_ranges):
        metrics = grouped_gaussian_allocation_metrics(
            group_counts=group_counts,
            mu_a_by_group=mu_a_by_group,
            mu_b_by_group=mu_b_by_group,
            sigma_a_by_group=sigma_a_by_group,
            sigma_b_by_group=sigma_b_by_group,
            items_to_a_by_group=items_to_a_by_group,
        )
        row: dict[str, float | int] = {
            f"group_{index + 1}_items_to_a": items_to_a
            for index, items_to_a in enumerate(items_to_a_by_group)
        }
        row.update(
            {
                "items_for_a": sum(items_to_a_by_group),
                "items_for_b": sum(group_counts) - sum(items_to_a_by_group),
                "gap_a": float(gap_a),
                "gap_b": float(gap_b),
                "sigma": float(sigma),
                "a_high_mean": mu_a_by_group[0],
                "a_low_mean": mu_a_by_group[1],
                "b_high_mean": mu_b_by_group[1],
                "b_low_mean": mu_b_by_group[0],
                **metrics,
            }
        )
        rows.append(row)

    return rows


def search_weighted_bernoulli_grouped_grid(
    config: dict[str, Any],
    max_patterns_per_point: int = 250_000,
) -> tuple[list[dict[str, float | int | str]], dict[str, float | int | str]]:
    """Search a two-parameter grid for grouped weighted-Bernoulli items."""
    validate_config(config)

    group_counts = [int(count) for count in config["group_counts"]]
    pattern_count = 1
    for count in group_counts:
        pattern_count *= count + 1
    if pattern_count > max_patterns_per_point:
        raise ValueError(
            f"Grouped search would enumerate {pattern_count:,} patterns per grid point. "
            "Use fewer item types or increase max_patterns_per_point deliberately."
        )

    groups = [dict(group) for group in config["groups"]]
    sweep_x = config["sweep_x"]
    sweep_y = config["sweep_y"]
    x_key = str(sweep_x["parameter"])
    y_key = str(sweep_y["parameter"])
    x_values = np.linspace(float(sweep_x["min"]), float(sweep_x["max"]), int(config["grid_size"]))
    y_values = np.linspace(float(sweep_y["min"]), float(sweep_y["max"]), int(config["grid_size"]))
    rows: list[dict[str, float | int | str]] = []

    for y_value in y_values:
        for x_value in x_values:
            point_groups = [dict(group) for group in groups]
            _set_group_parameter(point_groups, x_key, float(x_value))
            _set_group_parameter(point_groups, y_key, float(y_value))
            allocation_rows = search_weighted_bernoulli_grouped_for_parameters(
                group_counts=group_counts,
                groups=point_groups,
            )
            best_for_pair = _best_row(allocation_rows, int(config["total_items"]))
            rows.append(
                {
                    x_key: float(x_value),
                    y_key: float(y_value),
                    "x_axis": x_key,
                    "y_axis": y_key,
                    **best_for_pair,
                }
            )

    return rows, _best_row(rows, int(config["total_items"]))


def search_weighted_bernoulli_grouped_for_parameters(
    group_counts: list[int],
    groups: list[dict[str, float]],
) -> list[dict[str, float | int]]:
    """Evaluate grouped allocation patterns for weighted Bernoulli values."""
    p_a_by_group = [float(group["p_a"]) for group in groups]
    p_b_by_group = [float(group["p_b"]) for group in groups]
    value_a_by_group = [float(group["value_a"]) for group in groups]
    value_b_by_group = [float(group["value_b"]) for group in groups]
    rows: list[dict[str, float | int]] = []

    for items_to_a_by_group in product(*(range(count + 1) for count in group_counts)):
        metrics = grouped_weighted_bernoulli_allocation_metrics(
            group_counts=group_counts,
            p_a_by_group=p_a_by_group,
            p_b_by_group=p_b_by_group,
            value_a_by_group=value_a_by_group,
            value_b_by_group=value_b_by_group,
            items_to_a_by_group=items_to_a_by_group,
        )
        row: dict[str, float | int] = {
            f"group_{index + 1}_items_to_a": items_to_a
            for index, items_to_a in enumerate(items_to_a_by_group)
        }
        row.update(
            {
                "items_for_a": sum(items_to_a_by_group),
                "items_for_b": sum(group_counts) - sum(items_to_a_by_group),
                **_flatten_weighted_bernoulli_groups(groups),
                **metrics,
            }
        )
        rows.append(row)

    return rows


def search_grouped_heterogeneous(
    config: dict[str, Any],
    max_patterns: int = 250_000,
) -> tuple[list[dict[str, float | int]], dict[str, float | int], list[dict[str, float | int]]]:
    """Search allocation patterns after grouping identical probability pairs."""
    validate_config(config)

    groups = group_items_by_probability_pairs(config["p_a"], config["p_b"])
    pattern_count = 1
    for group in groups:
        pattern_count *= int(group["count"]) + 1

    if pattern_count > max_patterns:
        raise ValueError(
            f"Grouped search would enumerate {pattern_count:,} patterns. "
            "Use fewer item types or increase max_patterns deliberately."
        )

    group_counts = [int(group["count"]) for group in groups]
    p_a_by_group = [float(group["p_a"]) for group in groups]
    p_b_by_group = [float(group["p_b"]) for group in groups]
    rows: list[dict[str, float | int]] = []

    for items_to_a_by_group in product(*(range(count + 1) for count in group_counts)):
        metrics = grouped_allocation_metrics(
            group_counts=group_counts,
            p_a_by_group=p_a_by_group,
            p_b_by_group=p_b_by_group,
            items_to_a_by_group=items_to_a_by_group,
        )

        row: dict[str, float | int] = {
            f"group_{index + 1}_items_to_a": items_to_a
            for index, items_to_a in enumerate(items_to_a_by_group)
        }
        row.update(
            {
                "items_for_a": sum(items_to_a_by_group),
                "items_for_b": sum(group_counts) - sum(items_to_a_by_group),
                **metrics,
            }
        )
        rows.append(row)

    return rows, _best_row(rows, config["total_items"]), groups


def group_items_by_probability_pairs(
    p_a: list[float],
    p_b: list[float],
) -> list[dict[str, float | int]]:
    """Group items that share the same (p_a, p_b) pair, preserving first appearance."""
    groups: OrderedDict[tuple[float, float], dict[str, float | int]] = OrderedDict()

    for probability_a, probability_b in zip(p_a, p_b, strict=True):
        key = (round(float(probability_a), 12), round(float(probability_b), 12))
        if key not in groups:
            groups[key] = {
                "p_a": key[0],
                "p_b": key[1],
                "count": 0,
            }
        groups[key]["count"] = int(groups[key]["count"]) + 1

    return list(groups.values())


def _parse_group_parameter(parameter: str, group_count: int) -> tuple[int, str]:
    """Parse config keys like group_2_value_a into zero-based index and field."""
    parts = parameter.split("_")
    if len(parts) != 4 or parts[0] != "group":
        raise ValueError("Sweep parameters must look like group_2_value_a or group_1_p_b.")

    try:
        group_index = int(parts[1]) - 1
    except ValueError as exc:
        raise ValueError("Sweep parameter group index must be numeric.") from exc

    field = f"{parts[2]}_{parts[3]}"
    if group_index < 0 or group_index >= group_count:
        raise ValueError(f"Sweep parameter group index must be between 1 and {group_count}.")
    if field not in {"p_a", "p_b", "value_a", "value_b"}:
        raise ValueError("Sweep parameter field must be one of p_a, p_b, value_a, value_b.")
    return group_index, field


def _set_group_parameter(groups: list[dict[str, float]], parameter: str, value: float) -> None:
    """Set one flattened group parameter on a copied groups list."""
    group_index, field = _parse_group_parameter(parameter, len(groups))
    groups[group_index][field] = float(value)


def _flatten_weighted_bernoulli_groups(groups: list[dict[str, float]]) -> dict[str, float]:
    """Expose grouped weighted-Bernoulli parameters as CSV-friendly columns."""
    flattened: dict[str, float] = {}
    for index, group in enumerate(groups):
        prefix = f"group_{index + 1}"
        for field in ["p_a", "p_b", "value_a", "value_b"]:
            flattened[f"{prefix}_{field}"] = float(group[field])
    return flattened


def _best_row(
    rows: list[dict[str, float | int]],
    total_items: int,
) -> dict[str, float | int]:
    """Return a deterministic EF-maximizing row."""
    equal_split = total_items / 2
    return max(
        rows,
        key=lambda row: (
            float(row["ef_probability"]),
            float(row["minimum_non_envy"]),
            float(row["expected_welfare"]),
            -abs(int(row["items_for_a"]) - equal_split),
        ),
    )
