"""Tests for array inputs, masks and metrics."""

from __future__ import annotations

import unittest

import numpy as np
import torch

from src.experiments.evaluation import compute_imputation_metrics
from src.models.base import AbstractModel, ModelConfig
from src.models.losses import masked_imputation_mae


class _Backend:
    def __init__(self) -> None:
        self.train_set = None
        self.val_set = None

    def fit(self, train_set, val_set=None) -> None:
        self.train_set = train_set
        self.val_set = val_set

    def impute(self, dataset):
        imputation = np.asarray(dataset["X"], dtype=float).copy()
        imputation[np.isnan(imputation)] = 0.0
        return imputation


class _Model(AbstractModel):
    name = "test-model"

    def _build_backend(self):
        return _Backend()


class ModelInputsAndMetricsTests(unittest.TestCase):
    def setUp(self) -> None:
        self.segments = np.arange(12, dtype=np.float32).reshape(2, 3, 2)
        self.mask = np.zeros_like(self.segments, dtype=bool)
        self.mask[:, 1, 0] = True

    def test_model_accepts_array_training_data_and_masked_validation(self) -> None:
        validation = {
            "X": np.where(self.mask, np.nan, self.segments),
            "X_intact": self.segments,
            "indicating_mask": self.mask,
        }
        model = _Model(ModelConfig(seq_len=3, n_features=2)).fit(self.segments, validation)
        np.testing.assert_array_equal(model.backend.train_set["X"], self.segments)
        np.testing.assert_array_equal(model.backend.val_set["X"], validation["X"])
        np.testing.assert_array_equal(
            model.impute(self.segments, self.mask), np.where(self.mask, 0, self.segments)
        )

    def test_metric_bundle_scores_only_masked_positions(self) -> None:
        estimate = self.segments.copy()
        estimate[self.mask] = 0

        metrics = compute_imputation_metrics(self.segments, estimate, self.mask)

        self.assertEqual(metrics["count"], 2)
        self.assertEqual(metrics["mse"], 34.0)
        self.assertEqual(metrics["mape"], 100.0)


class MetricValidationTests(unittest.TestCase):
    def test_metrics_reject_invalid_predictions_shapes_and_masks(self):
        truth, mask = np.array([1., 2.]), np.array([1, 1])
        for invalid in (np.nan, np.inf, -np.inf):
            with self.assertRaisesRegex(ValueError, "Non-finite"):
                compute_imputation_metrics(truth, [1., invalid], mask)
        with self.assertRaisesRegex(ValueError, "identical shapes"):
            compute_imputation_metrics(truth, [1.], mask)
        with self.assertRaisesRegex(ValueError, "binary"):
            compute_imputation_metrics(truth, truth, [1, 2])
        scored = compute_imputation_metrics(truth, [1., np.nan], [1, 0], include_mape=False)
        self.assertEqual(scored["count"], 1)
        self.assertNotIn("mape", scored)


class MaskedLossTests(unittest.TestCase):
    def test_mit_balances_segments_and_handles_empty_masks(self):
        prediction = torch.tensor([[[2.], [9.]], [[4.], [4.]]], requires_grad=True)
        mask = torch.tensor([[[1.], [0.]], [[1.], [1.]]])
        truth = torch.zeros_like(prediction)
        loss = masked_imputation_mae(prediction, truth, mask)
        self.assertAlmostEqual(loss.item(), 3.)
        self.assertAlmostEqual(masked_imputation_mae(prediction, truth, mask, "point").item(), 10/3, places=6)
        loss.backward()
        torch.testing.assert_close(prediction.grad, torch.tensor([[[.5], [0.]], [[.25], [.25]]]))
        zero = masked_imputation_mae(prediction, truth, torch.zeros_like(mask))
        self.assertEqual(zero.item(), 0.)
        self.assertTrue(zero.requires_grad)


if __name__ == "__main__":
    unittest.main()
