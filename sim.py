import json
import math
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Literal

import matplotlib.pyplot as plt
import numpy as np
import csv
from itertools import product


# ============================================================
# Choose the simulation here
# ============================================================

ACTIVE_SIMULATION = "heterogeneous_opposite_preferences_20_v1"


# ============================================================
# Configuration definition
# ============================================================

ModelType = Literal[
    "homogeneous",
    "item_specific"
]


@dataclass(frozen=True)
class SimulationConfig:
    name: str
    description: str
    model_type: ModelType

    total_items: int

    # Used by the homogeneous model.
    grid_size: int = 51
    p_min: float = 0.01
    p_max: float = 0.99

    # Used by the item-specific model.
    p_a_items: tuple[float, ...] | None = None
    p_b_items: tuple[float, ...] | None = None

    # General reproducibility settings.
    seed: int = 0
    version: int = 1


# ============================================================
# Named simulations
# ============================================================

SIMULATIONS = {
    # Keep this base case unchanged.
    "base_homogeneous_20_v1": SimulationConfig(
        name="base_homogeneous_20_v1",
        description=(
            "Original base case: 20 identical items, "
            "agent-specific Bernoulli probabilities, "
            "and all unequal bundle-size allocations allowed."
        ),
        model_type="homogeneous",
        total_items=20,
        grid_size=51,
        p_min=0.01,
        p_max=0.99,
        seed=0,
        version=1
    ),

    "base_homogeneous_30_v1": SimulationConfig(
        name="base_homogeneous_30_v1",
        description=(
            "Same homogeneous base model, but with 30 total items."
        ),
        model_type="homogeneous",
        total_items=30,
        grid_size=51,
        p_min=0.01,
        p_max=0.99,
        seed=0,
        version=1
    ),

    "heterogeneous_opposite_preferences_20_v1": SimulationConfig(
        name="heterogeneous_opposite_preferences_20_v1",
        description=(
            "Twenty heterogeneous items. Agent A tends to value "
            "the first ten items, while agent B tends to value "
            "the final ten items."
        ),
        model_type="item_specific",
        total_items=20,
        p_a_items=tuple([0.8] * 10 + [0.2] * 10),
        p_b_items=tuple([0.2] * 10 + [0.8] * 10),
        seed=0,
        version=1
    )
}


# ============================================================
# Homogeneous-model probability functions
# ============================================================

def binomial_pmf(n: int, p: float) -> np.ndarray:
    """Return probabilities for Binomial(n, p)."""
    return np.array([
        math.comb(n, k)
        * p**k
        * (1 - p)**(n - k)
        for k in range(n + 1)
    ])


def non_envy_probability(
    own_items: int,
    other_items: int,
    p: float
) -> float:
    """
    X = value of the agent's own bundle
    Y = value of the other agent's bundle

    Return P(X >= Y).
    """
    own_pmf = binomial_pmf(own_items, p)
    other_pmf = binomial_pmf(other_items, p)
    other_cdf = np.cumsum(other_pmf)

    probability = 0.0

    for own_value, own_probability in enumerate(own_pmf):
        largest_allowed_other_value = min(
            own_value,
            other_items
        )

        probability += (
            own_probability
            * other_cdf[largest_allowed_other_value]
        )

    return probability


def homogeneous_ef_probability(
    items_for_a: int,
    total_items: int,
    p_a: float,
    p_b: float
) -> float:
    """Probability that both agents are non-envious."""
    items_for_b = total_items - items_for_a

    q_a = non_envy_probability(
        own_items=items_for_a,
        other_items=items_for_b,
        p=p_a
    )

    q_b = non_envy_probability(
        own_items=items_for_b,
        other_items=items_for_a,
        p=p_b
    )

    return q_a * q_b


def best_homogeneous_allocation(
    total_items: int,
    p_a: float,
    p_b: float,
    tolerance: float = 1e-12
) -> tuple[int, float]:
    """
    Return:
        optimal number of items for A,
        maximum EF probability.

    Ties are resolved by choosing the allocation closest
    to an equal split.
    """
    ef_probabilities = np.array([
        homogeneous_ef_probability(
            items_for_a=items_for_a,
            total_items=total_items,
            p_a=p_a,
            p_b=p_b
        )
        for items_for_a in range(total_items + 1)
    ])

    best_probability = float(ef_probabilities.max())

    tied_allocations = np.where(
        np.isclose(
            ef_probabilities,
            best_probability,
            atol=tolerance,
            rtol=0
        )
    )[0]

    equal_split = total_items / 2

    best_items_for_a = tied_allocations[
        np.argmin(
            np.abs(tied_allocations - equal_split)
        )
    ]

    return int(best_items_for_a), best_probability


# ============================================================
# Homogeneous experiment runner
# ============================================================

def run_homogeneous_simulation(
    config: SimulationConfig,
    output_directory: Path
) -> None:
    p_values = np.linspace(
        config.p_min,
        config.p_max,
        config.grid_size
    )

    p_a_grid, p_b_grid = np.meshgrid(
        p_values,
        p_values
    )

    best_ef_surface = np.zeros_like(
        p_a_grid,
        dtype=float
    )

    optimal_split_surface = np.zeros_like(
        p_a_grid,
        dtype=float
    )

    for row, p_b in enumerate(p_values):
        for column, p_a in enumerate(p_values):
            best_items_for_a, best_probability = (
                best_homogeneous_allocation(
                    total_items=config.total_items,
                    p_a=p_a,
                    p_b=p_b
                )
            )

            best_ef_surface[row, column] = (
                best_probability
            )

            optimal_split_surface[row, column] = (
                best_items_for_a
            )

    save_best_ef_plot(
        config=config,
        output_directory=output_directory,
        p_a_grid=p_a_grid,
        p_b_grid=p_b_grid,
        best_ef_surface=best_ef_surface
    )

    save_optimal_split_plot(
        config=config,
        output_directory=output_directory,
        p_a_grid=p_a_grid,
        p_b_grid=p_b_grid,
        optimal_split_surface=optimal_split_surface
    )

    np.save(
        output_directory / "best_ef_surface.npy",
        best_ef_surface
    )

    np.save(
        output_directory / "optimal_split_surface.npy",
        optimal_split_surface
    )


def save_best_ef_plot(
    config: SimulationConfig,
    output_directory: Path,
    p_a_grid: np.ndarray,
    p_b_grid: np.ndarray,
    best_ef_surface: np.ndarray
) -> None:
    figure = plt.figure(figsize=(10, 8))
    axis = figure.add_subplot(
        111,
        projection="3d"
    )

    axis.plot_surface(
        p_a_grid,
        p_b_grid,
        best_ef_surface,
        linewidth=0,
        antialiased=True
    )

    axis.set_xlabel(
        r"Agent A probability $p_a$"
    )

    axis.set_ylabel(
        r"Agent B probability $p_b$"
    )

    axis.set_zlabel(
        "Maximum EF probability"
    )

    axis.set_title(
        "Maximum envy-free probability\n"
        f"{config.total_items} total items"
    )

    axis.set_zlim(
        best_ef_surface.min(),
        1
    )

    axis.view_init(
        elev=30,
        azim=-135
    )

    figure.tight_layout()

    figure.savefig(
        output_directory
        / "best_ef_probability_3d.jpg",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(figure)


def save_optimal_split_plot(
    config: SimulationConfig,
    output_directory: Path,
    p_a_grid: np.ndarray,
    p_b_grid: np.ndarray,
    optimal_split_surface: np.ndarray
) -> None:
    figure = plt.figure(figsize=(10, 8))
    axis = figure.add_subplot(
        111,
        projection="3d"
    )

    axis.plot_surface(
        p_a_grid,
        p_b_grid,
        optimal_split_surface,
        linewidth=0,
        antialiased=True
    )

    axis.set_xlabel(
        r"Agent A probability $p_a$"
    )

    axis.set_ylabel(
        r"Agent B probability $p_b$"
    )

    axis.set_zlabel(
        "Items allocated to agent A"
    )

    axis.set_title(
        "EF-maximizing allocation\n"
        f"{config.total_items} total items"
    )

    axis.set_zlim(
        0,
        config.total_items
    )

    axis.view_init(
        elev=30,
        azim=-135
    )

    figure.tight_layout()

    figure.savefig(
        output_directory
        / "optimal_allocation_3d.jpg",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(figure)


# ============================================================
# Item-specific experiment placeholder
# ============================================================

def probability_x_at_least_y(
    x_pmf: np.ndarray,
    y_pmf: np.ndarray
) -> float:
    """Return P(X >= Y) from two discrete PMFs."""
    y_cdf = np.cumsum(y_pmf)
    largest_y = len(y_pmf) - 1

    probability = 0.0

    for x_value, x_probability in enumerate(x_pmf):
        probability += (
            x_probability
            * y_cdf[min(x_value, largest_y)]
        )

    return float(probability)


def group_items_by_probability(
    config: SimulationConfig
) -> list[dict]:
    """
    Combine statistically identical items.

    Items belong to the same group when they have the same
    (p_a, p_b) pair.
    """
    if config.p_a_items is None or config.p_b_items is None:
        raise ValueError(
            "Item-specific simulations require "
            "p_a_items and p_b_items."
        )

    grouped: dict[tuple[float, float], dict] = {}

    for item_index, (p_a, p_b) in enumerate(
        zip(config.p_a_items, config.p_b_items)
    ):
        key = (
            round(float(p_a), 12),
            round(float(p_b), 12)
        )

        if key not in grouped:
            grouped[key] = {
                "p_a": key[0],
                "p_b": key[1],
                "count": 0,
                "item_indices": []
            }

        grouped[key]["count"] += 1
        grouped[key]["item_indices"].append(
            item_index
        )

    return list(grouped.values())


def calculate_grouped_allocation(
    groups: list[dict],
    items_to_a_by_group: tuple[int, ...]
) -> dict:
    """
    Calculate exact non-envy and EF probabilities for one
    grouped allocation.

    items_to_a_by_group[j] is the number of items from group j
    allocated to agent A.
    """
    a_own_pmf = np.array([1.0])
    a_other_pmf = np.array([1.0])

    b_own_pmf = np.array([1.0])
    b_other_pmf = np.array([1.0])

    expected_utility_a = 0.0
    expected_utility_b = 0.0
    multiplicity = 1

    for group, items_to_a in zip(
        groups,
        items_to_a_by_group
    ):
        group_size = group["count"]
        items_to_b = group_size - items_to_a

        p_a = group["p_a"]
        p_b = group["p_b"]

        # Agent A regards A's bundle as their own bundle.
        a_own_pmf = np.convolve(
            a_own_pmf,
            binomial_pmf(items_to_a, p_a)
        )

        a_other_pmf = np.convolve(
            a_other_pmf,
            binomial_pmf(items_to_b, p_a)
        )

        # Agent B regards B's bundle as their own bundle.
        b_own_pmf = np.convolve(
            b_own_pmf,
            binomial_pmf(items_to_b, p_b)
        )

        b_other_pmf = np.convolve(
            b_other_pmf,
            binomial_pmf(items_to_a, p_b)
        )

        expected_utility_a += items_to_a * p_a
        expected_utility_b += items_to_b * p_b

        # Number of labeled allocations represented by this
        # grouped allocation pattern.
        multiplicity *= math.comb(
            group_size,
            items_to_a
        )

    q_a = probability_x_at_least_y(
        a_own_pmf,
        a_other_pmf
    )

    q_b = probability_x_at_least_y(
        b_own_pmf,
        b_other_pmf
    )

    return {
        "items_to_a_by_group": items_to_a_by_group,
        "items_for_a": sum(items_to_a_by_group),
        "items_for_b": (
            sum(group["count"] for group in groups)
            - sum(items_to_a_by_group)
        ),
        "q_a": q_a,
        "q_b": q_b,
        "ef_probability": q_a * q_b,
        "minimum_non_envy_probability": min(q_a, q_b),
        "expected_utility_a": expected_utility_a,
        "expected_utility_b": expected_utility_b,
        "expected_welfare": (
            expected_utility_a
            + expected_utility_b
        ),
        "multiplicity": multiplicity
    }


def save_item_probability_plot(
    config: SimulationConfig,
    output_directory: Path
) -> None:
    """Plot each agent's probability for every item."""
    item_numbers = np.arange(
        1,
        config.total_items + 1
    )

    figure = plt.figure(figsize=(10, 6))
    axis = figure.add_subplot(111)

    axis.plot(
        item_numbers,
        config.p_a_items,
        marker="o",
        label="Agent A"
    )

    axis.plot(
        item_numbers,
        config.p_b_items,
        marker="s",
        label="Agent B"
    )

    axis.set_xlabel("Item")
    axis.set_ylabel("Probability of value 1")

    axis.set_title(
        "Agent–item valuation probabilities\n"
        f"{config.name}"
    )

    axis.set_ylim(-0.05, 1.05)
    axis.set_xticks(item_numbers)
    axis.grid(alpha=0.25)
    axis.legend()

    figure.tight_layout()

    figure.savefig(
        output_directory
        / "item_valuation_probabilities.jpg",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(figure)


def save_group_heatmap(
    groups: list[dict],
    rows: list[dict],
    best_row: dict,
    output_directory: Path
) -> None:
    """
    Produce a heatmap when there are exactly two item groups.
    """
    if len(groups) != 2:
        return

    group_1_size = groups[0]["count"]
    group_2_size = groups[1]["count"]

    ef_matrix = np.zeros(
        (
            group_2_size + 1,
            group_1_size + 1
        )
    )

    for row in rows:
        group_1_to_a = (
            row["items_to_a_by_group"][0]
        )

        group_2_to_a = (
            row["items_to_a_by_group"][1]
        )

        ef_matrix[
            group_2_to_a,
            group_1_to_a
        ] = row["ef_probability"]

    figure = plt.figure(figsize=(9, 7))
    axis = figure.add_subplot(111)

    image = axis.imshow(
        ef_matrix,
        origin="lower",
        aspect="auto",
        extent=[
            -0.5,
            group_1_size + 0.5,
            -0.5,
            group_2_size + 0.5
        ],
        vmin=0,
        vmax=1
    )

    best_group_1 = (
        best_row["items_to_a_by_group"][0]
    )

    best_group_2 = (
        best_row["items_to_a_by_group"][1]
    )

    axis.scatter(
        best_group_1,
        best_group_2,
        marker="*",
        s=220,
        label="Best EF allocation"
    )

    group_1 = groups[0]
    group_2 = groups[1]

    axis.set_xlabel(
        "Group 1 items given to A\n"
        f"$p_A={group_1['p_a']}$, "
        f"$p_B={group_1['p_b']}$"
    )

    axis.set_ylabel(
        "Group 2 items given to A\n"
        f"$p_A={group_2['p_a']}$, "
        f"$p_B={group_2['p_b']}$"
    )

    axis.set_title(
        "Exact envy-free probability by allocation pattern"
    )

    axis.set_xticks(
        np.arange(group_1_size + 1)
    )

    axis.set_yticks(
        np.arange(group_2_size + 1)
    )

    figure.colorbar(
        image,
        ax=axis,
        label="Probability of envy-freeness"
    )

    axis.legend()
    figure.tight_layout()

    figure.savefig(
        output_directory
        / "allocation_pattern_ef_heatmap.jpg",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(figure)


def save_group_3d_plot(
    groups: list[dict],
    rows: list[dict],
    best_row: dict,
    output_directory: Path
) -> None:
    """Produce a 3D EF surface for exactly two item groups."""
    if len(groups) != 2:
        return

    group_1_size = groups[0]["count"]
    group_2_size = groups[1]["count"]

    x_values = np.arange(
        group_1_size + 1
    )

    y_values = np.arange(
        group_2_size + 1
    )

    x_grid, y_grid = np.meshgrid(
        x_values,
        y_values
    )

    ef_surface = np.zeros_like(
        x_grid,
        dtype=float
    )

    for row in rows:
        x = row["items_to_a_by_group"][0]
        y = row["items_to_a_by_group"][1]

        ef_surface[y, x] = (
            row["ef_probability"]
        )

    figure = plt.figure(figsize=(10, 8))
    axis = figure.add_subplot(
        111,
        projection="3d"
    )

    axis.plot_surface(
        x_grid,
        y_grid,
        ef_surface,
        linewidth=0,
        antialiased=True
    )

    best_x = best_row[
        "items_to_a_by_group"
    ][0]

    best_y = best_row[
        "items_to_a_by_group"
    ][1]

    best_z = best_row[
        "ef_probability"
    ]

    axis.scatter(
        best_x,
        best_y,
        best_z,
        marker="*",
        s=180,
        label="Best allocation"
    )

    axis.set_xlabel(
        "Group 1 items given to A"
    )

    axis.set_ylabel(
        "Group 2 items given to A"
    )

    axis.set_zlabel(
        "EF probability"
    )

    axis.set_title(
        "Envy-free probability over allocation patterns"
    )

    axis.set_zlim(0, 1)
    axis.view_init(elev=30, azim=-135)
    axis.legend()

    figure.tight_layout()

    figure.savefig(
        output_directory
        / "allocation_pattern_ef_3d.jpg",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(figure)


def save_bundle_size_plot(
    config: SimulationConfig,
    rows: list[dict],
    output_directory: Path
) -> None:
    """
    For each possible bundle size, show the allocation pattern
    with the highest EF probability.
    """
    best_by_size = []

    for items_for_a in range(
        config.total_items + 1
    ):
        matching_rows = [
            row
            for row in rows
            if row["items_for_a"] == items_for_a
        ]

        if not matching_rows:
            continue

        best_by_size.append(
            max(
                matching_rows,
                key=lambda row: row[
                    "ef_probability"
                ]
            )
        )

    x = [
        row["items_for_a"]
        for row in best_by_size
    ]

    ef_values = [
        row["ef_probability"]
        for row in best_by_size
    ]

    q_a_values = [
        row["q_a"]
        for row in best_by_size
    ]

    q_b_values = [
        row["q_b"]
        for row in best_by_size
    ]

    figure = plt.figure(figsize=(10, 6))
    axis = figure.add_subplot(111)

    axis.plot(
        x,
        ef_values,
        marker="o",
        label="Both agents EF"
    )

    axis.plot(
        x,
        q_a_values,
        linestyle="--",
        label="Agent A non-envy"
    )

    axis.plot(
        x,
        q_b_values,
        linestyle="--",
        label="Agent B non-envy"
    )

    axis.set_xlabel(
        "Total number of items given to agent A"
    )

    axis.set_ylabel("Probability")

    axis.set_title(
        "Best allocation pattern for each bundle size"
    )

    axis.set_ylim(-0.02, 1.02)
    axis.set_xticks(
        np.arange(config.total_items + 1)
    )

    axis.grid(alpha=0.25)
    axis.legend()

    figure.tight_layout()

    figure.savefig(
        output_directory
        / "best_ef_by_bundle_size.jpg",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(figure)


def save_weighted_histogram(
    config: SimulationConfig,
    rows: list[dict],
    best_row: dict,
    output_directory: Path
) -> None:
    """
    Distribution of EF probability across all labeled allocations.

    Grouped patterns are weighted by how many labeled allocations
    they represent.
    """
    total_labeled_allocations = 2 ** (
        config.total_items
    )

    ef_values = [
        row["ef_probability"]
        for row in rows
    ]

    weights = [
        row["multiplicity"]
        / total_labeled_allocations
        for row in rows
    ]

    figure = plt.figure(figsize=(9, 6))
    axis = figure.add_subplot(111)

    axis.hist(
        ef_values,
        bins=30,
        weights=weights
    )

    axis.axvline(
        best_row["ef_probability"],
        linestyle="--",
        label=(
            "Best EF probability = "
            f"{best_row['ef_probability']:.4f}"
        )
    )

    axis.set_xlabel(
        "Envy-free probability"
    )

    axis.set_ylabel(
        "Share of all labeled allocations"
    )

    axis.set_title(
        "Distribution of fairness across allocations"
    )

    axis.set_xlim(0, 1)
    axis.legend()

    figure.tight_layout()

    figure.savefig(
        output_directory
        / "ef_probability_histogram.jpg",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(figure)


def save_best_allocation_plot(
    groups: list[dict],
    best_row: dict,
    output_directory: Path
) -> None:
    """Show the best allocation by item group."""
    group_numbers = np.arange(
        len(groups)
    )

    items_for_a = np.array(
        best_row["items_to_a_by_group"]
    )

    items_for_b = np.array([
        group["count"] - items_for_a[index]
        for index, group in enumerate(groups)
    ])

    labels = [
        (
            f"Group {index + 1}\n"
            f"$p_A={group['p_a']}$, "
            f"$p_B={group['p_b']}$"
        )
        for index, group in enumerate(groups)
    ]

    width = 0.38

    figure = plt.figure(figsize=(9, 6))
    axis = figure.add_subplot(111)

    axis.bar(
        group_numbers - width / 2,
        items_for_a,
        width=width,
        label="Allocated to A"
    )

    axis.bar(
        group_numbers + width / 2,
        items_for_b,
        width=width,
        label="Allocated to B"
    )

    axis.set_xticks(
        group_numbers,
        labels
    )

    axis.set_ylabel("Number of items")

    axis.set_title(
        "EF-maximizing allocation\n"
        f"EF probability = "
        f"{best_row['ef_probability']:.4f}"
    )

    axis.legend()
    figure.tight_layout()

    figure.savefig(
        output_directory
        / "best_allocation_by_group.jpg",
        dpi=250,
        bbox_inches="tight"
    )

    plt.close(figure)


def save_allocation_results_csv(
    groups: list[dict],
    rows: list[dict],
    output_directory: Path
) -> None:
    """Save every grouped allocation result."""
    output_path = (
        output_directory
        / "allocation_results.csv"
    )

    group_columns = [
        f"group_{index + 1}_items_to_a"
        for index in range(len(groups))
    ]

    fieldnames = (
        group_columns
        + [
            "items_for_a",
            "items_for_b",
            "q_a",
            "q_b",
            "ef_probability",
            "minimum_non_envy_probability",
            "expected_utility_a",
            "expected_utility_b",
            "expected_welfare",
            "multiplicity"
        ]
    )

    with output_path.open(
        "w",
        encoding="utf-8",
        newline=""
    ) as file:
        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames
        )

        writer.writeheader()

        for row in rows:
            output_row = {
                column: value
                for column, value in zip(
                    group_columns,
                    row["items_to_a_by_group"]
                )
            }

            for field in fieldnames[
                len(group_columns):
            ]:
                output_row[field] = row[field]

            writer.writerow(output_row)


def run_item_specific_simulation(
    config: SimulationConfig,
    output_directory: Path
) -> None:
    """
    Exact item-specific simulation using grouped item types.
    """
    if config.p_a_items is None:
        raise ValueError(
            "p_a_items must be provided."
        )

    if config.p_b_items is None:
        raise ValueError(
            "p_b_items must be provided."
        )

    if len(config.p_a_items) != config.total_items:
        raise ValueError(
            "p_a_items length must equal total_items."
        )

    if len(config.p_b_items) != config.total_items:
        raise ValueError(
            "p_b_items length must equal total_items."
        )

    groups = group_items_by_probability(
        config
    )

    number_of_patterns = math.prod(
        group["count"] + 1
        for group in groups
    )

    print(
        "Number of item types:",
        len(groups)
    )

    print(
        "Grouped allocation patterns:",
        number_of_patterns
    )

    # Prevent accidentally enumerating an enormous number of
    # patterns when every item has a unique probability pair.
    if number_of_patterns > 250_000:
        raise ValueError(
            "Too many grouped allocation patterns: "
            f"{number_of_patterns:,}. "
            "Use fewer item types or a sampled search."
        )

    allocation_ranges = [
        range(group["count"] + 1)
        for group in groups
    ]

    rows = []

    for items_to_a_by_group in product(
        *allocation_ranges
    ):
        rows.append(
            calculate_grouped_allocation(
                groups=groups,
                items_to_a_by_group=(
                    items_to_a_by_group
                )
            )
        )

    best_row = max(
        rows,
        key=lambda row: row[
            "ef_probability"
        ]
    )

    save_item_probability_plot(
        config=config,
        output_directory=output_directory
    )

    save_group_heatmap(
        groups=groups,
        rows=rows,
        best_row=best_row,
        output_directory=output_directory
    )

    save_group_3d_plot(
        groups=groups,
        rows=rows,
        best_row=best_row,
        output_directory=output_directory
    )

    save_bundle_size_plot(
        config=config,
        rows=rows,
        output_directory=output_directory
    )

    save_weighted_histogram(
        config=config,
        rows=rows,
        best_row=best_row,
        output_directory=output_directory
    )

    save_best_allocation_plot(
        groups=groups,
        best_row=best_row,
        output_directory=output_directory
    )

    save_allocation_results_csv(
        groups=groups,
        rows=rows,
        output_directory=output_directory
    )

    best_summary = {
        "simulation": config.name,
        "items_to_a_by_group": list(
            best_row["items_to_a_by_group"]
        ),
        "items_for_a": best_row["items_for_a"],
        "items_for_b": best_row["items_for_b"],
        "agent_a_non_envy_probability": (
            best_row["q_a"]
        ),
        "agent_b_non_envy_probability": (
            best_row["q_b"]
        ),
        "envy_free_probability": (
            best_row["ef_probability"]
        ),
        "expected_welfare": (
            best_row["expected_welfare"]
        )
    }

    with (
        output_directory
        / "best_allocation.json"
    ).open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            best_summary,
            file,
            indent=4
        )

    print("\nBest allocation")
    print("-------------------------------")

    for index, group in enumerate(groups):
        items_to_a = (
            best_row["items_to_a_by_group"][
                index
            ]
        )

        items_to_b = (
            group["count"]
            - items_to_a
        )

        print(
            f"Group {index + 1}: "
            f"A gets {items_to_a}, "
            f"B gets {items_to_b}"
        )

    print(
        "Agent A non-envy probability:",
        f"{best_row['q_a']:.6f}"
    )

    print(
        "Agent B non-envy probability:",
        f"{best_row['q_b']:.6f}"
    )

    print(
        "Both agents EF probability:",
        f"{best_row['ef_probability']:.6f}"
    )


# ============================================================
# Configuration and output management
# ============================================================

def save_configuration(
    config: SimulationConfig,
    output_directory: Path
) -> None:
    config_path = output_directory / "config.json"

    with config_path.open(
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(
            asdict(config),
            file,
            indent=4
        )


def run_simulation(
    simulation_name: str
) -> None:
    if simulation_name not in SIMULATIONS:
        available = "\n".join(
            f"  - {name}"
            for name in SIMULATIONS
        )

        raise ValueError(
            f"Unknown simulation: {simulation_name}\n"
            f"Available simulations:\n{available}"
        )

    config = SIMULATIONS[simulation_name]

    output_directory = (
        Path("results")
        / config.name
    )

    output_directory.mkdir(
        parents=True,
        exist_ok=True
    )

    save_configuration(
        config=config,
        output_directory=output_directory
    )

    print("=" * 60)
    print("Running simulation:", config.name)
    print("Description:", config.description)
    print("Output folder:", output_directory)
    print("=" * 60)

    if config.model_type == "homogeneous":
        run_homogeneous_simulation(
            config=config,
            output_directory=output_directory
        )

    elif config.model_type == "item_specific":
        run_item_specific_simulation(
            config=config,
            output_directory=output_directory
        )

    else:
        raise ValueError(
            f"Unsupported model type: "
            f"{config.model_type}"
        )

    print("Simulation completed.")


# ============================================================
# Program entry point
# ============================================================

if __name__ == "__main__":
    run_simulation(
        ACTIVE_SIMULATION
    )