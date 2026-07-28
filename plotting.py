"""Plotting functions for simulation outputs."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.animation import FuncAnimation, PillowWriter
from matplotlib.patches import Patch


def plot_grouped_heterogeneous_results(
    rows: list[dict[str, float | int]],
    best_row: dict[str, float | int],
    groups: list[dict[str, float | int]],
    output_directory: Path,
) -> None:
    """Write presentation plots for the two-group heterogeneous experiment."""
    plots_directory = output_directory / "plots"
    plots_directory.mkdir(parents=True, exist_ok=True)

    save_grouped_ef_probability_3d(
        rows,
        best_row,
        plots_directory / "maximum_ef_probability_3d.png",
    )
    save_grouped_optimal_allocation_3d(
        groups,
        best_row,
        plots_directory / "optimal_allocation_3d.png",
    )


def plot_gaussian_grouped_parameter_sweep(
    rows: list[dict[str, float | int | str]],
    best_row: dict[str, float | int | str],
    output_directory: Path,
) -> None:
    """Write presentation plots for a grouped Gaussian parameter sweep."""
    plots_directory = output_directory / "plots"
    plots_directory.mkdir(parents=True, exist_ok=True)
    x_key, y_key = _homogeneous_axis_keys(rows)

    save_homogeneous_surface_3d(
        rows=rows,
        best_row=best_row,
        x_key=x_key,
        y_key=y_key,
        value_key="ef_probability",
        z_label="Maximum P(EF)",
        title="Maximum envy-free probability",
        output_path=plots_directory / "maximum_ef_probability_3d.png",
    )
    save_grouped_optimal_allocation_surfaces_3d(
        rows=rows,
        best_row=best_row,
        x_key=x_key,
        y_key=y_key,
        output_path=plots_directory / "optimal_allocation_3d.png",
    )


def plot_weighted_bernoulli_parameter_sweep(
    rows: list[dict[str, float | int | str]],
    best_row: dict[str, float | int | str],
    output_directory: Path,
) -> None:
    """Write presentation plots for weighted-Bernoulli lottery goods."""
    plots_directory = output_directory / "plots"
    plots_directory.mkdir(parents=True, exist_ok=True)
    x_key, y_key = _homogeneous_axis_keys(rows)

    save_homogeneous_surface_3d(
        rows=rows,
        best_row=best_row,
        x_key=x_key,
        y_key=y_key,
        value_key="ef_probability",
        z_label="Maximum P(EF)",
        title="Maximum envy-free probability",
        output_path=plots_directory / "maximum_ef_probability_3d.png",
    )
    save_grouped_optimal_allocation_surfaces_3d(
        rows=rows,
        best_row=best_row,
        x_key=x_key,
        y_key=y_key,
        output_path=plots_directory / "optimal_allocation_3d.png",
    )
    save_homogeneous_surface_3d(
        rows=rows,
        best_row=best_row,
        x_key=x_key,
        y_key=y_key,
        value_key="group_2_items_to_a",
        z_label="Casino goods given to A",
        title="EF-optimal casino-good allocation",
        output_path=plots_directory / "casino_good_allocation_3d.png",
    )


def save_heatmap(
    rows: list[dict[str, float | int]],
    best_row: dict[str, float | int],
    value_key: str,
    title: str,
    colorbar_label: str,
    output_path: Path,
) -> None:
    """Save a heatmap over two grouped allocation coordinates."""
    matrix = _matrix_from_rows(rows, value_key)

    figure, axis = plt.subplots(figsize=(8, 6))
    image = axis.imshow(matrix, origin="lower", aspect="equal")

    best_x = int(best_row["group_1_items_to_a"])
    best_y = int(best_row["group_2_items_to_a"])
    axis.scatter(best_x, best_y, marker="*", s=240, color="white", edgecolor="black")

    axis.set_title(title)
    axis.set_xlabel("Group-1 items given to A")
    axis.set_ylabel("Group-2 items given to A")
    axis.set_xticks(np.arange(matrix.shape[1]))
    axis.set_yticks(np.arange(matrix.shape[0]))
    figure.colorbar(image, ax=axis, label=colorbar_label)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def save_ef_probability_3d(
    rows: list[dict[str, float | int]],
    best_row: dict[str, float | int],
    output_path: Path,
) -> None:
    """Save a legacy-named 3D surface for P(EF)."""
    save_grouped_ef_probability_3d(rows, best_row, output_path)


def save_grouped_ef_probability_3d(
    rows: list[dict[str, float | int]],
    best_row: dict[str, float | int],
    output_path: Path,
) -> None:
    """Save a 3D surface for P(EF)."""
    matrix = _matrix_from_rows(rows, "ef_probability")
    x_values = np.arange(matrix.shape[1])
    y_values = np.arange(matrix.shape[0])
    x_grid, y_grid = np.meshgrid(x_values, y_values)

    figure = plt.figure(figsize=(10, 8))
    axis = figure.add_subplot(111, projection="3d")
    axis.plot_surface(x_grid, y_grid, matrix, cmap="viridis", linewidth=0)
    axis.scatter(
        int(best_row["group_1_items_to_a"]),
        int(best_row["group_2_items_to_a"]),
        float(best_row["ef_probability"]),
        marker="*",
        s=160,
        color="red",
    )

    axis.set_title("Envy-free probability by grouped allocation")
    axis.set_xlabel("Group-1 items given to A")
    axis.set_ylabel("Group-2 items given to A")
    axis.set_zlabel("P(EF)")
    axis.set_zlim(0, 1)
    axis.view_init(elev=30, azim=-135)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    _save_rotating_gif(figure, axis, output_path.with_suffix(".gif"))
    plt.close(figure)


def save_grouped_optimal_allocation_3d(
    groups: list[dict[str, float | int]],
    best_row: dict[str, float | int],
    output_path: Path,
) -> None:
    """Save a 3D bar chart for the EF-optimal grouped allocation."""
    group_indices = np.arange(len(groups), dtype=float)
    group_counts = [int(group["count"]) for group in groups]
    items_for_a = np.array(
        [int(best_row[f"group_{index + 1}_items_to_a"]) for index in range(len(groups))],
        dtype=float,
    )
    items_for_b = np.array(group_counts, dtype=float) - items_for_a

    figure = plt.figure(figsize=(10, 8))
    axis = figure.add_subplot(111, projection="3d")

    colors = {"A": "#4c78a8", "B": "#f58518"}
    bar_width = 0.38
    for y_position, agent, counts in [
        (0.0, "A", items_for_a),
        (1.0, "B", items_for_b),
    ]:
        axis.bar3d(
            group_indices - bar_width / 2,
            np.full(len(groups), y_position - bar_width / 2),
            np.zeros(len(groups)),
            bar_width,
            bar_width,
            counts,
            color=colors[agent],
            shade=True,
        )

        for group_index, count in enumerate(counts):
            axis.text(
                group_index,
                y_position,
                count + 0.15,
                str(int(count)),
                ha="center",
                va="bottom",
            )

    group_labels = [
        f"Group {index + 1}\npA={group['p_a']}, pB={group['p_b']}"
        for index, group in enumerate(groups)
    ]
    axis.set_title("EF-optimal allocation")
    axis.set_xlabel("Item group")
    axis.set_ylabel("Allocated to")
    axis.set_zlabel("Item count")
    axis.set_xticks(group_indices)
    axis.set_xticklabels(group_labels)
    axis.set_yticks([0, 1])
    axis.set_yticklabels(["A", "B"])
    axis.set_zlim(0, max(group_counts) + 1)
    axis.view_init(elev=30, azim=-135)
    axis.legend(
        handles=[
            Patch(facecolor=colors["A"], label="Agent A"),
            Patch(facecolor=colors["B"], label="Agent B"),
        ],
        loc="upper left",
    )
    figure.text(
        0.5,
        0.03,
        f"P(EF) = {float(best_row['ef_probability']):.6f}",
        ha="center",
    )
    figure.subplots_adjust(left=0.0, right=1.0, bottom=0.08, top=0.92)
    figure.savefig(output_path, dpi=200)
    _save_rotating_gif(figure, axis, output_path.with_suffix(".gif"))
    plt.close(figure)


def save_grouped_optimal_allocation_surfaces_3d(
    rows: list[dict[str, float | int | str]],
    best_row: dict[str, float | int | str],
    x_key: str,
    y_key: str,
    output_path: Path,
) -> None:
    """Save 3D surfaces for the group-wise EF-optimal allocation."""
    x_grid, y_grid, group_1_grid = _homogeneous_grid_from_rows(
        rows,
        x_key,
        y_key,
        "group_1_items_to_a",
    )
    _, _, group_2_grid = _homogeneous_grid_from_rows(
        rows,
        x_key,
        y_key,
        "group_2_items_to_a",
    )

    figure = plt.figure(figsize=(10, 8))
    axis = figure.add_subplot(111, projection="3d")
    group_1_color = "#4c78a8"
    group_2_color = "#f58518"
    axis.plot_surface(x_grid, y_grid, group_1_grid, color=group_1_color, alpha=0.78, linewidth=0)
    axis.plot_surface(x_grid, y_grid, group_2_grid, color=group_2_color, alpha=0.78, linewidth=0)
    axis.scatter(
        float(best_row[x_key]),
        float(best_row[y_key]),
        float(best_row["group_1_items_to_a"]),
        marker="*",
        s=160,
        color="red",
    )
    axis.scatter(
        float(best_row[x_key]),
        float(best_row[y_key]),
        float(best_row["group_2_items_to_a"]),
        marker="*",
        s=160,
        color="red",
    )

    axis.set_title("EF-optimal grouped allocation")
    axis.set_xlabel(_axis_label(x_key))
    axis.set_ylabel(_axis_label(y_key))
    axis.set_zlabel("Items given to A")
    axis.set_zlim(0, max(float(group_1_grid.max()), float(group_2_grid.max())) + 1)
    axis.view_init(elev=30, azim=-135)
    axis.legend(
        handles=[
            Patch(facecolor=group_1_color, label="Group 1 items to A"),
            Patch(facecolor=group_2_color, label="Group 2 items to A"),
        ],
        loc="upper left",
    )
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    _save_rotating_gif(figure, axis, output_path.with_suffix(".gif"))
    plt.close(figure)


def save_objective_comparison(
    rows: list[dict[str, float | int]],
    best_row: dict[str, float | int],
    output_path: Path,
) -> None:
    """Compare the main objective with secondary objectives as heatmaps."""
    objective_specs = [
        ("ef_probability", "P(EF)"),
        ("minimum_non_envy", "min(q_a, q_b)"),
        ("expected_non_envious_agents", "q_a + q_b"),
        ("expected_welfare", "expected welfare"),
    ]

    figure, axes = plt.subplots(2, 2, figsize=(11, 9))
    best_x = int(best_row["group_1_items_to_a"])
    best_y = int(best_row["group_2_items_to_a"])

    for axis, (value_key, title) in zip(axes.ravel(), objective_specs, strict=True):
        matrix = _matrix_from_rows(rows, value_key)
        image = axis.imshow(matrix, origin="lower", aspect="equal")
        axis.scatter(best_x, best_y, marker="*", s=180, color="white", edgecolor="black")
        axis.set_title(title)
        axis.set_xlabel("Group-1 to A")
        axis.set_ylabel("Group-2 to A")
        axis.set_xticks(np.arange(matrix.shape[1]))
        axis.set_yticks(np.arange(matrix.shape[0]))
        figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)

    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    plt.close(figure)


def save_homogeneous_plot(
    rows: list[dict[str, float | int]],
    best_row: dict[str, float | int],
    output_directory: Path,
) -> None:
    """Save the two homogeneous p_a-by-p_b 3D surfaces."""
    if not rows:
        raise ValueError("Homogeneous plotting expects non-empty grid rows.")

    save_homogeneous_grid_plots(rows, best_row, output_directory)


def save_homogeneous_grid_plots(
    rows: list[dict[str, float | int]],
    best_row: dict[str, float | int],
    output_directory: Path,
) -> None:
    """Save 3D surfaces over p_a and p_b for homogeneous grid search."""
    plots_directory = output_directory / "plots"
    plots_directory.mkdir(parents=True, exist_ok=True)
    x_key, y_key = _homogeneous_axis_keys(rows)

    save_homogeneous_surface_3d(
        rows=rows,
        best_row=best_row,
        x_key=x_key,
        y_key=y_key,
        value_key="ef_probability",
        z_label="Maximum P(EF)",
        title="Maximum envy-free probability",
        output_path=plots_directory / "maximum_ef_probability_3d.png",
    )
    save_homogeneous_surface_3d(
        rows=rows,
        best_row=best_row,
        x_key=x_key,
        y_key=y_key,
        value_key="items_for_a",
        z_label="Optimal items for A",
        title="EF-optimal allocation size",
        output_path=plots_directory / "optimal_items_for_a_3d.png",
    )


def save_homogeneous_surface_3d(
    rows: list[dict[str, float | int]],
    best_row: dict[str, float | int],
    x_key: str,
    y_key: str,
    value_key: str,
    z_label: str,
    title: str,
    output_path: Path,
) -> None:
    """Save one homogeneous p_a-by-p_b surface."""
    x_grid, y_grid, z_grid = _homogeneous_grid_from_rows(rows, x_key, y_key, value_key)

    figure = plt.figure(figsize=(10, 8))
    axis = figure.add_subplot(111, projection="3d")
    axis.plot_surface(x_grid, y_grid, z_grid, cmap="viridis", linewidth=0)
    axis.scatter(
        float(best_row[x_key]),
        float(best_row[y_key]),
        float(best_row[value_key]),
        marker="*",
        s=160,
        color="red",
    )

    axis.set_title(title)
    axis.set_xlabel(_axis_label(x_key))
    axis.set_ylabel(_axis_label(y_key))
    axis.set_zlabel(z_label)
    axis.view_init(elev=30, azim=-135)
    figure.tight_layout()
    figure.savefig(output_path, dpi=200)
    _save_rotating_gif(figure, axis, output_path.with_suffix(".gif"))
    plt.close(figure)


def _homogeneous_axis_keys(rows: list[dict[str, float | int]]) -> tuple[str, str]:
    """Return the x and y parameter keys for homogeneous-style grid rows."""
    first_row = rows[0]
    if "x_axis" in first_row and "y_axis" in first_row:
        return str(first_row["x_axis"]), str(first_row["y_axis"])
    if "p_a" in first_row and "p_b" in first_row:
        return "p_a", "p_b"
    raise ValueError("Homogeneous plotting expects p_a/p_b or x_axis/y_axis grid rows.")


def _save_rotating_gif(
    figure: plt.Figure,
    axis: plt.Axes,
    output_path: Path,
    *,
    elevation: float = 30.0,
    start_azimuth: float = -135.0,
    frames: int = 48,
    fps: int = 6,
) -> None:
    """Save a lightweight rotating GIF for a 3D matplotlib axis."""

    def update(frame: int) -> tuple[plt.Axes]:
        azimuth = start_azimuth + frame * 360.0 / frames
        axis.view_init(elev=elevation, azim=azimuth)
        return (axis,)

    animation = FuncAnimation(figure, update, frames=frames, interval=1000 / fps, blit=False)
    animation.save(output_path, writer=PillowWriter(fps=fps), dpi=80)


def _axis_label(key: str) -> str:
    """Return a readable axis label for a model parameter key."""
    labels = {
        "p_a": "Agent A probability p_a",
        "p_b": "Agent B probability p_b",
        "mu_a": "Agent A mean mu_a",
        "mu_b": "Agent B mean mu_b",
        "sigma_a": "Agent A standard deviation sigma_a",
        "sigma_b": "Agent B standard deviation sigma_b",
        "preference_gap": "Preference gap",
        "gap_a": "Agent A preference gap",
        "gap_b": "Agent B preference gap",
        "sigma": "Common standard deviation sigma",
        "group_1_p_a": "Group 1 Agent A success probability",
        "group_1_p_b": "Group 1 Agent B success probability",
        "group_1_value_a": "Group 1 Agent A payoff",
        "group_1_value_b": "Group 1 Agent B payoff",
        "group_2_p_a": "Group 2 Agent A success probability",
        "group_2_p_b": "Group 2 Agent B success probability",
        "group_2_value_a": "Group 2 Agent A payoff",
        "group_2_value_b": "Group 2 Agent B payoff",
    }
    return labels.get(key, key)


def _matrix_from_rows(rows: list[dict[str, float | int]], value_key: str) -> np.ndarray:
    """Build a y-by-x matrix from grouped search rows."""
    max_x = max(int(row["group_1_items_to_a"]) for row in rows)
    max_y = max(int(row["group_2_items_to_a"]) for row in rows)
    matrix = np.zeros((max_y + 1, max_x + 1), dtype=float)

    for row in rows:
        x = int(row["group_1_items_to_a"])
        y = int(row["group_2_items_to_a"])
        matrix[y, x] = float(row[value_key])

    return matrix


def _homogeneous_grid_from_rows(
    rows: list[dict[str, float | int]],
    x_key: str,
    y_key: str,
    value_key: str,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build p_a, p_b, and z grids from homogeneous search rows."""
    x_values = sorted({float(row[x_key]) for row in rows})
    y_values = sorted({float(row[y_key]) for row in rows})
    x_index = {value: index for index, value in enumerate(x_values)}
    y_index = {value: index for index, value in enumerate(y_values)}

    z_grid = np.zeros((len(y_values), len(x_values)), dtype=float)
    for row in rows:
        column = x_index[float(row[x_key])]
        row_index = y_index[float(row[y_key])]
        z_grid[row_index, column] = float(row[value_key])

    x_grid, y_grid = np.meshgrid(x_values, y_values)
    return x_grid, y_grid, z_grid
