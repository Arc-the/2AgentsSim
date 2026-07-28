"""Tests for allocation search routines."""

from __future__ import annotations

import unittest

from configs import get_config
from objectives import non_envy_probability_gaussian
from search import (
    group_items_by_probability_pairs,
    search_gaussian_homogeneous_for_parameters,
    search_gaussian_homogeneous_grid,
    search_gaussian_grouped_opposite_grid,
    search_grouped_heterogeneous,
    search_homogeneous_grid,
    search_weighted_bernoulli_grouped_grid,
)


class SearchTests(unittest.TestCase):
    def test_opposite_preferences_grouping(self) -> None:
        config = get_config("heterogeneous_opposite_preferences_20_v1")
        groups = group_items_by_probability_pairs(config["p_a"], config["p_b"])

        self.assertEqual(
            groups,
            [
                {"p_a": 0.8, "p_b": 0.2, "count": 10},
                {"p_a": 0.2, "p_b": 0.8, "count": 10},
            ],
        )

    def test_opposite_preferences_search_has_121_patterns(self) -> None:
        config = get_config("heterogeneous_opposite_preferences_20_v1")
        rows, best_row, _groups = search_grouped_heterogeneous(config)

        self.assertEqual(len(rows), 121)
        self.assertEqual(best_row["group_1_items_to_a"], 10)
        self.assertEqual(best_row["group_2_items_to_a"], 0)
        self.assertGreater(best_row["ef_probability"], 0.99)

    def test_homogeneous_grid_search_has_one_row_per_probability_pair(self) -> None:
        config = {
            "name": "tiny_grid",
            "model": "homogeneous",
            "total_items": 4,
            "p_min": 0.25,
            "p_max": 0.75,
            "grid_size": 3,
        }
        rows, best_row = search_homogeneous_grid(config)

        self.assertEqual(len(rows), 9)
        self.assertIn("p_a", rows[0])
        self.assertIn("p_b", rows[0])
        self.assertIn("items_for_a", best_row)

    def test_gaussian_non_envy_is_fair_for_equal_bundle_sizes(self) -> None:
        self.assertAlmostEqual(
            non_envy_probability_gaussian(
                own_items=2,
                other_items=2,
                mean=1.0,
                standard_deviation=1.0,
            ),
            0.5,
        )

    def test_gaussian_grid_search_has_one_row_per_parameter_pair(self) -> None:
        config = {
            "name": "tiny_gaussian_grid",
            "model": "gaussian_homogeneous",
            "total_items": 4,
            "grid_size": 3,
            "sweep_x": {"parameter": "mu_a", "min": 0.0, "max": 1.0},
            "sweep_y": {"parameter": "mu_b", "min": 0.0, "max": 1.0},
            "mu_a": 0.5,
            "mu_b": 0.5,
            "sigma_a": 1.0,
            "sigma_b": 1.0,
        }
        rows, best_row = search_gaussian_homogeneous_grid(config)

        self.assertEqual(len(rows), 9)
        self.assertIn("mu_a", rows[0])
        self.assertIn("mu_b", rows[0])
        self.assertIn("items_for_a", best_row)

    def test_gaussian_signed_means_can_prefer_extreme_allocation(self) -> None:
        rows = search_gaussian_homogeneous_for_parameters(
            total_items=4,
            mu_a=2.0,
            mu_b=-2.0,
            sigma_a=1.0,
            sigma_b=1.0,
        )
        best_row = max(rows, key=lambda row: row["ef_probability"])

        self.assertEqual(best_row["items_for_a"], 4)
        self.assertEqual(best_row["items_for_b"], 0)
        self.assertGreater(best_row["ef_probability"], 0.99)

    def test_gaussian_grouped_opposite_search_prefers_matched_groups(self) -> None:
        config = {
            "name": "tiny_gaussian_grouped",
            "model": "gaussian_grouped",
            "structure": "opposite_preferences",
            "total_items": 4,
            "group_counts": [2, 2],
            "base_mean": 2.0,
            "gap_min": 1.0,
            "gap_max": 2.0,
            "sigma_min": 0.1,
            "sigma_max": 0.2,
            "grid_size": 2,
        }
        rows, best_row = search_gaussian_grouped_opposite_grid(config)

        self.assertEqual(len(rows), 4)
        self.assertEqual(best_row["group_1_items_to_a"], 2)
        self.assertEqual(best_row["group_2_items_to_a"], 0)
        self.assertGreater(best_row["ef_probability"], 0.99)

    def test_gaussian_grouped_asymmetric_gap_search_has_parameter_grid(self) -> None:
        config = {
            "name": "tiny_gaussian_grouped_asymmetric",
            "model": "gaussian_grouped",
            "structure": "opposite_preferences_asymmetric",
            "total_items": 4,
            "group_counts": [2, 2],
            "base_mean": 2.0,
            "gap_a_min": 0.0,
            "gap_a_max": 2.0,
            "gap_b_min": 0.0,
            "gap_b_max": 2.0,
            "sigma": 1.0,
            "grid_size": 2,
        }
        rows, best_row = search_gaussian_grouped_opposite_grid(config)

        self.assertEqual(len(rows), 4)
        self.assertIn("gap_a", rows[0])
        self.assertIn("gap_b", rows[0])
        self.assertIn("group_1_items_to_a", best_row)
        self.assertIn("group_2_items_to_a", best_row)

    def test_weighted_bernoulli_lottery_search_has_parameter_grid(self) -> None:
        config = {
            "name": "tiny_weighted_bernoulli",
            "model": "weighted_bernoulli_grouped",
            "total_items": 4,
            "group_counts": [2, 2],
            "groups": [
                {"p_a": 0.8, "p_b": 0.8, "value_a": 1.0, "value_b": 1.0},
                {"p_a": 0.2, "p_b": 0.2, "value_a": 2.0, "value_b": 2.0},
            ],
            "sweep_x": {"parameter": "group_2_value_a", "min": 1.0, "max": 3.0},
            "sweep_y": {"parameter": "group_2_value_b", "min": 1.0, "max": 3.0},
            "grid_size": 2,
        }
        rows, best_row = search_weighted_bernoulli_grouped_grid(config)

        self.assertEqual(len(rows), 4)
        self.assertIn("group_2_value_a", rows[0])
        self.assertIn("group_2_value_b", rows[0])
        self.assertIn("group_1_items_to_a", best_row)
        self.assertIn("group_2_items_to_a", best_row)


if __name__ == "__main__":
    unittest.main()
