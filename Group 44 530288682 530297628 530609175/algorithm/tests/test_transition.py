"""Synthetic checks for the probability-only transition estimator."""

from __future__ import annotations

import sys
import unittest
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from transition import (  # noqa: E402
    FASHION_T30,
    FASHION_T60,
    estimate_transition_matrix,
    transition_error,
)


class TransitionEstimatorTests(unittest.TestCase):
    def test_recovers_known_anchor_rows_even_with_extreme_outliers(self) -> None:
        # Pure-class examples predict the corresponding row of the true T.
        for true_t in (FASHION_T30, FASHION_T60):
            with self.subTest(matrix=true_t):
                p = np.repeat(true_t, 100, axis=0)
                p = np.concatenate([p, np.eye(3)], axis=0)
                estimate, diag = estimate_transition_matrix(p, return_diagnostics=True)
                np.testing.assert_allclose(estimate, true_t, atol=1e-12)
                self.assertTrue(all(row["n_retained"] >= 8 for row in diag["rows"]))
                self.assertTrue(np.allclose(estimate.sum(axis=1), 1))

    def test_band_fallback_for_small_samples(self) -> None:
        p = np.repeat(FASHION_T30, 10, axis=0)
        estimate, diag = estimate_transition_matrix(p, min_anchor_count=15, return_diagnostics=True)
        # With too few candidates, fallback may be biased but must be valid.
        np.testing.assert_allclose(estimate.sum(axis=1), 1.0, atol=1e-12)
        self.assertTrue(all(row["fallback_to_nearest_quantile"] for row in diag["rows"]))

    def test_known_error_metrics(self) -> None:
        err = transition_error(FASHION_T30, FASHION_T30)
        self.assertTrue(all(value == 0 for value in err.values()))

        left = np.array([[0.8, 0.2], [0.3, 0.7]])
        right = np.array([[0.7, 0.3], [0.5, 0.5]])
        err = transition_error(left, right)
        self.assertAlmostEqual(err["frobenius"], np.sqrt(0.1))
        self.assertAlmostEqual(err["mean_row_tv"], 0.15)
        self.assertAlmostEqual(err["max_row_tv"], 0.2)
        self.assertAlmostEqual(err["mean_absolute_entry"], 0.15)

    def test_rejects_unusable_posteriors_and_matrices(self) -> None:
        bad_inputs = (
            np.array([[0.2, 0.2], [0.5, 0.5]]),
            np.array([[np.nan, 0.0], [0.5, 0.5]]),
            np.array([[1.1, -0.1], [0.5, 0.5]]),
        )
        for p in bad_inputs:
            with self.subTest(p=p), self.assertRaises(ValueError):
                estimate_transition_matrix(p)
        with self.assertRaises(ValueError):
            transition_error(np.eye(3), np.eye(2))


if __name__ == "__main__":
    unittest.main()
