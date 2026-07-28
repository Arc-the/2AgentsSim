"""Command-line entry point for running named simulations."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

from configs import ACTIVE_CONFIG, get_config
from plotting import (
    plot_gaussian_grouped_parameter_sweep,
    plot_grouped_heterogeneous_results,
    plot_weighted_bernoulli_parameter_sweep,
    save_homogeneous_plot,
)
from search import (
    search_gaussian_homogeneous_grid,
    search_gaussian_grouped_opposite_grid,
    search_grouped_heterogeneous,
    search_homogeneous,
    search_weighted_bernoulli_grouped_grid,
    validate_config,
)


RESULTS_DIRECTORY = Path("results")


def run_experiment(config_name: str = ACTIVE_CONFIG) -> dict[str, Any]:
    """Run one named configuration and write CSV, JSON, and plot outputs."""
    config = get_config(config_name)
    validate_config(config)

    output_directory = RESULTS_DIRECTORY / config_name
    output_directory.mkdir(parents=True, exist_ok=True)
    (output_directory / "plots").mkdir(parents=True, exist_ok=True)

    save_json(output_directory / "config.json", config)

    if config["model"] == "homogeneous":
        rows, best_row = search_homogeneous(config)
        save_csv(output_directory / "allocation_results.csv", rows)
        save_json(output_directory / "best_allocation.json", homogeneous_best_summary(config_name, best_row))
        save_homogeneous_plot(rows, best_row, output_directory)
    elif config["model"] == "gaussian_homogeneous":
        rows, best_row = search_gaussian_homogeneous_grid(config)
        save_csv(output_directory / "allocation_results.csv", rows)
        save_json(output_directory / "best_allocation.json", gaussian_best_summary(config_name, best_row))
        save_homogeneous_plot(rows, best_row, output_directory)
    elif config["model"] == "gaussian_grouped":
        rows, best_row = search_gaussian_grouped_opposite_grid(config)
        save_csv(output_directory / "allocation_results.csv", rows)
        save_json(output_directory / "best_allocation.json", gaussian_grouped_best_summary(config_name, best_row))
        plot_gaussian_grouped_parameter_sweep(rows, best_row, output_directory)
    elif config["model"] == "weighted_bernoulli_grouped":
        rows, best_row = search_weighted_bernoulli_grouped_grid(config)
        save_csv(output_directory / "allocation_results.csv", rows)
        save_json(output_directory / "best_allocation.json", weighted_bernoulli_best_summary(config_name, best_row))
        plot_weighted_bernoulli_parameter_sweep(rows, best_row, output_directory)
    elif config["model"] == "item_specific":
        rows, best_row, groups = search_grouped_heterogeneous(config)
        if len(groups) != 2:
            raise ValueError("This runner currently expects exactly two item groups for plotting.")
        save_csv(output_directory / "allocation_results.csv", rows)
        save_json(output_directory / "best_allocation.json", grouped_best_summary(config_name, best_row))
        plot_grouped_heterogeneous_results(rows, best_row, groups, output_directory)
    else:
        raise ValueError(f"Unsupported model: {config['model']}")

    print(f"Finished {config_name}")
    print(f"Best EF probability: {best_row['ef_probability']:.12f}")
    print(f"Output: {output_directory}")
    return {"config": config, "rows": rows, "best_row": best_row}


def save_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    """Save allocation rows using a stable column order."""
    if not rows:
        raise ValueError("Cannot save an empty CSV.")

    preferred = [
        "p_a",
        "p_b",
        "mu_a",
        "mu_b",
        "sigma_a",
        "sigma_b",
        "preference_gap",
        "gap_a",
        "gap_b",
        "sigma",
        "high_mean",
        "low_mean",
        "a_high_mean",
        "a_low_mean",
        "b_high_mean",
        "b_low_mean",
        "group_1_items_to_a",
        "group_2_items_to_a",
        "items_for_a",
        "items_for_b",
        "q_a",
        "q_b",
        "ef_probability",
        "minimum_non_envy",
        "expected_non_envious_agents",
        "expected_welfare",
    ]
    fieldnames = [field for field in preferred if field in rows[0]]
    fieldnames += [field for field in rows[0] if field not in fieldnames]

    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def save_json(path: Path, data: dict[str, Any]) -> None:
    """Save JSON with readable indentation."""
    with path.open("w", encoding="utf-8") as file:
        json.dump(data, file, indent=2)


def grouped_best_summary(config_name: str, best_row: dict[str, Any]) -> dict[str, Any]:
    """Format best allocation JSON for a two-group item-specific run."""
    return {
        "configuration": config_name,
        "allocation": {
            "group_1_items_to_a": best_row["group_1_items_to_a"],
            "group_2_items_to_a": best_row["group_2_items_to_a"],
        },
        "q_a": best_row["q_a"],
        "q_b": best_row["q_b"],
        "ef_probability": best_row["ef_probability"],
        "minimum_non_envy": best_row["minimum_non_envy"],
        "expected_non_envious_agents": best_row["expected_non_envious_agents"],
        "expected_welfare": best_row["expected_welfare"],
    }


def homogeneous_best_summary(config_name: str, best_row: dict[str, Any]) -> dict[str, Any]:
    """Format best allocation JSON for a homogeneous run."""
    return {
        "configuration": config_name,
        "allocation": {
            "items_for_a": best_row["items_for_a"],
            "items_for_b": best_row["items_for_b"],
        },
        "p_a": best_row.get("p_a"),
        "p_b": best_row.get("p_b"),
        "q_a": best_row["q_a"],
        "q_b": best_row["q_b"],
        "ef_probability": best_row["ef_probability"],
        "minimum_non_envy": best_row["minimum_non_envy"],
        "expected_non_envious_agents": best_row["expected_non_envious_agents"],
        "expected_welfare": best_row["expected_welfare"],
    }


def gaussian_best_summary(config_name: str, best_row: dict[str, Any]) -> dict[str, Any]:
    """Format best allocation JSON for a Gaussian homogeneous run."""
    return {
        "configuration": config_name,
        "allocation": {
            "items_for_a": best_row["items_for_a"],
            "items_for_b": best_row["items_for_b"],
        },
        "mu_a": best_row["mu_a"],
        "mu_b": best_row["mu_b"],
        "sigma_a": best_row["sigma_a"],
        "sigma_b": best_row["sigma_b"],
        "q_a": best_row["q_a"],
        "q_b": best_row["q_b"],
        "ef_probability": best_row["ef_probability"],
        "minimum_non_envy": best_row["minimum_non_envy"],
        "expected_non_envious_agents": best_row["expected_non_envious_agents"],
        "expected_welfare": best_row["expected_welfare"],
    }


def gaussian_grouped_best_summary(config_name: str, best_row: dict[str, Any]) -> dict[str, Any]:
    """Format best allocation JSON for a grouped Gaussian parameter sweep."""
    summary = {
        "configuration": config_name,
        "allocation": {
            "group_1_items_to_a": best_row["group_1_items_to_a"],
            "group_2_items_to_a": best_row["group_2_items_to_a"],
            "items_for_a": best_row["items_for_a"],
            "items_for_b": best_row["items_for_b"],
        },
        "q_a": best_row["q_a"],
        "q_b": best_row["q_b"],
        "ef_probability": best_row["ef_probability"],
        "minimum_non_envy": best_row["minimum_non_envy"],
        "expected_non_envious_agents": best_row["expected_non_envious_agents"],
        "expected_welfare": best_row["expected_welfare"],
    }
    for key in [
        "preference_gap",
        "gap_a",
        "gap_b",
        "sigma",
        "high_mean",
        "low_mean",
        "a_high_mean",
        "a_low_mean",
        "b_high_mean",
        "b_low_mean",
    ]:
        if key in best_row:
            summary[key] = best_row[key]
    return summary


def weighted_bernoulli_best_summary(config_name: str, best_row: dict[str, Any]) -> dict[str, Any]:
    """Format best allocation JSON for a grouped weighted-Bernoulli parameter sweep."""
    summary = {
        "configuration": config_name,
        "allocation": {
            "group_1_items_to_a": best_row["group_1_items_to_a"],
            "group_2_items_to_a": best_row["group_2_items_to_a"],
            "items_for_a": best_row["items_for_a"],
            "items_for_b": best_row["items_for_b"],
        },
        "q_a": best_row["q_a"],
        "q_b": best_row["q_b"],
        "ef_probability": best_row["ef_probability"],
        "minimum_non_envy": best_row["minimum_non_envy"],
        "expected_non_envious_agents": best_row["expected_non_envious_agents"],
        "expected_welfare": best_row["expected_welfare"],
    }
    for key, value in best_row.items():
        if key.startswith("group_") and not key.endswith("_items_to_a"):
            summary[key] = value
    return summary


def parse_args() -> argparse.Namespace:
    """Parse command-line arguments."""
    parser = argparse.ArgumentParser(description="Run a probabilistic fair-division experiment.")
    parser.add_argument(
        "config",
        nargs="?",
        default=ACTIVE_CONFIG,
        help=f"Configuration name. Defaults to {ACTIVE_CONFIG}.",
    )
    return parser.parse_args()


if __name__ == "__main__":
    arguments = parse_args()
    run_experiment(arguments.config)
