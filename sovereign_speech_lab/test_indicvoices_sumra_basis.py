import math
import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
from sumra_basis import assign_singular_vectors


class SumRAAssignmentTests(unittest.TestCase):
    def setUp(self):
        self.singular_values = [9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0]
        self.rank = 2

    def assert_full_partition(self, groups):
        flattened = [index for group in groups for index in group]
        self.assertEqual(sorted(flattened), list(range(len(self.singular_values))))
        self.assertEqual(len(flattened), len(set(flattened)))

    def test_block_sum_matches_contiguous_paper_assignment(self):
        groups, loads = assign_singular_vectors(
            self.singular_values, self.rank, "block"
        )
        self.assertEqual(groups, [[0, 1, 2, 3], [4, 5, 6, 7]])
        self.assertEqual(loads, [30.0, 14.0])
        self.assert_full_partition(groups)

    def test_interleave_sum_matches_reshape_then_sum(self):
        groups, loads = assign_singular_vectors(
            self.singular_values, self.rank, "interleave"
        )
        # H = reshape(Sigma^(1/2) V^T, (K/r, r, input_dim)); sum axis 0.
        self.assertEqual(groups, [[0, 2, 4, 6], [1, 3, 5, 7]])
        self.assertEqual(loads, [24.0, 20.0])
        self.assert_full_partition(groups)

    def test_greedy_sum_balances_current_minimum_load(self):
        groups, loads = assign_singular_vectors(
            self.singular_values, self.rank, "greedy"
        )
        self.assertEqual(loads, [22.0, 22.0])
        self.assertLess(max(loads), 30.0)  # better than block on this fixture
        self.assertLessEqual(max(loads), max(
            assign_singular_vectors(self.singular_values, self.rank, "interleave")[1]
        ))
        self.assert_full_partition(groups)

    def test_all_strategies_assign_each_singular_vector_once(self):
        for strategy in ("block", "interleave", "greedy"):
            with self.subTest(strategy=strategy):
                groups, _ = assign_singular_vectors(
                    self.singular_values, self.rank, strategy
                )
                self.assert_full_partition(groups)

    def test_sum_rows_are_orthogonal_for_orthonormal_right_vectors(self):
        # Use Vh = I, so disjoint index sets directly demonstrate row orthogonality.
        groups, loads = assign_singular_vectors(
            self.singular_values, self.rank, "greedy"
        )
        basis_rows = []
        for group in groups:
            row = [0.0] * len(self.singular_values)
            for index in group:
                row[index] = math.sqrt(self.singular_values[index])
            basis_rows.append(row)
        for i in range(len(basis_rows)):
            for j in range(i + 1, len(basis_rows)):
                dot = sum(a * b for a, b in zip(basis_rows[i], basis_rows[j]))
                self.assertAlmostEqual(dot, 0.0, places=12)
        for row, load in zip(basis_rows, loads):
            self.assertAlmostEqual(sum(value * value for value in row), load, places=12)

    def test_rank_must_divide_number_of_svd_components(self):
        with self.assertRaisesRegex(ValueError, "K % rank"):
            assign_singular_vectors([4.0, 3.0, 2.0, 1.0, 0.5], 2, "greedy")

    def test_rejects_unsorted_or_invalid_singular_values(self):
        with self.assertRaisesRegex(ValueError, "non-increasing"):
            assign_singular_vectors([1.0, 3.0, 2.0, 1.0], 2, "block")
        with self.assertRaisesRegex(ValueError, "non-negative"):
            assign_singular_vectors([3.0, 2.0, -1.0, 0.0], 2, "block")
        with self.assertRaisesRegex(ValueError, "positive integer"):
            assign_singular_vectors([3.0, 2.0], 0, "block")

    def test_rejects_unknown_assignment_strategy(self):
        with self.assertRaisesRegex(ValueError, "strategy must be"):
            assign_singular_vectors(self.singular_values, 2, "random")


if __name__ == "__main__":
    unittest.main()
