"""Conv-SAITS training and inference."""

import logging
import math
from typing import Any
import numpy as np
import torch
from src.models.losses import masked_imputation_mae, masked_reconstruction_mae
from src.models._training import (
    EarlyStopping, training_loader, validation_metrics, impute_batches, synchronized_time,
)
from src.preprocessing.pipeline import create_missing_mask
from .config import ConvSAITSConfig
from .network import ConvSAITSNetwork

LOGGER = logging.getLogger("src.models.conv_saits.model")


class _ConvSAITSBackend:
    def __init__(self, config: ConvSAITSConfig) -> None:
        self.config = config
        wants_gpu = config.device.lower() in {"gpu", "cuda"}
        self.device = torch.device("cuda" if wants_gpu and torch.cuda.is_available() else "cpu")
        torch.manual_seed(config.seed)
        self.network = ConvSAITSNetwork(config).to(self.device)
        self.training_history: list[dict[str, float | int]] = []
        self.best_epoch: int | None = None

    def _training_masks(self, train_set, truth, epoch):
        finite_truth = np.isfinite(truth)
        input_observed = np.isfinite(np.asarray(train_set["X"])) & finite_truth
        predefined = train_set.get("indicating_mask")
        if predefined is not None:
            hidden = np.asarray(predefined, dtype=bool) & finite_truth
        elif self.config.masking_strategy == "mixed":
            # Sample Single, Block-20, Block-100 or Entire-Log per segment.
            hidden = create_missing_mask(truth, random_state=self.config.seed + epoch)
            hidden &= input_observed
        else:
            generator = np.random.default_rng(self.config.seed + epoch)
            hidden = (generator.random(truth.shape) < self.config.masking_rate) & input_observed
            if not np.any(hidden) and np.any(input_observed):
                candidates = np.flatnonzero(input_observed)
                hidden.flat[generator.choice(candidates)] = True
        observed = input_observed & ~hidden
        return observed, hidden

    def fit(self, train_set, val_set=None):
        truth = np.asarray(train_set.get("X_intact", train_set["X"]), dtype=np.float32)
        if not np.any(np.isfinite(truth) & np.isfinite(train_set["X"])):
            raise ValueError("Conv-SAITS training data has no observed values.")

        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.config.learning_rate)
        stopping = EarlyStopping(self.config.patience, self.config.min_delta)
        self.training_history = []
        self.best_epoch = None

        for epoch in range(self.config.epochs):
            epoch_started = synchronized_time(self.device)
            observed, hidden = self._training_masks(train_set, truth, epoch)
            if not np.any(hidden):
                raise ValueError("Conv-SAITS requires at least one known value for MIT training.")
            loader = training_loader(
                truth, observed, hidden, self.config.batch_size,
                seed=self.config.seed + epoch if self.config.independent_shuffle else None,
            )

            self.network.train()
            totals = dict.fromkeys(("loss", "ort_loss", "mit_loss"), 0.0)
            for batch in loader:
                inputs, targets, observed_mask, hidden_mask = (
                    tensor.to(self.device) for tensor in batch
                )
                _, first, second, combined, _ = self.network(inputs, observed_mask)
                ort = sum(
                    masked_reconstruction_mae(estimate, targets, observed_mask)
                    for estimate in (first, second, combined)
                ) / 3
                mit = masked_imputation_mae(
                    combined, targets, hidden_mask, self.config.mit_reduction,
                )
                loss = self.config.ort_weight * ort + self.config.mit_weight * mit
                if not torch.isfinite(loss):
                    raise RuntimeError("Conv-SAITS training loss is non-finite.")
                optimizer.zero_grad()
                loss.backward()
                if self.config.gradient_clip is not None:
                    torch.nn.utils.clip_grad_norm_(
                        self.network.parameters(), self.config.gradient_clip,
                        error_if_nonfinite=True,
                    )
                optimizer.step()
                for key, value in zip(totals, (loss, ort, mit)):
                    totals[key] += float(value.item())

            train_finished = synchronized_time(self.device)
            losses = {key: value / len(loader) for key, value in totals.items()}
            train_loss = losses["loss"]
            validation_rmse = float("nan")
            score = train_loss
            if val_set is not None:
                score = validation_rmse = validation_metrics(
                    val_set, self.impute, self.config.batch_size, "Conv-SAITS"
                )["rmse"]
            if not math.isfinite(score):
                raise RuntimeError(
                    "Conv-SAITS produced a non-finite selection score at "
                    f"epoch {epoch + 1}."
                )
            validation_finished = synchronized_time(self.device)
            self.training_history.append(
                {
                    "train_seconds": train_finished - epoch_started,
                    "validation_seconds": validation_finished - train_finished,
                    "epoch_seconds": validation_finished - epoch_started,
                    "epoch": epoch + 1,
                    **losses,
                    "validation_rmse": validation_rmse,
                    "validation_score": score,
                }
            )
            LOGGER.info(
                "Conv-SAITS epoch %d/%d | loss=%.6f | selection_score=%.6f",
                epoch + 1, self.config.epochs, train_loss, score,
            )
            stopped = stopping.update(score, self.network, epoch + 1)
            self.best_epoch = stopping.best_epoch
            if stopped:
                LOGGER.info("Conv-SAITS early stopping at epoch %d; best epoch=%d", epoch + 1, self.best_epoch)
                break
        stopping.restore(self.network)

    def _impute_batch(self, values: np.ndarray) -> np.ndarray:
        batch = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        observed = torch.isfinite(batch).float()
        clean = torch.nan_to_num(batch, nan=0.0, posinf=0.0, neginf=0.0)
        imputation, _, _, _, _ = self.network(clean, observed)
        return imputation.cpu().numpy()

    def impute(self, dataset: dict[str, Any]) -> np.ndarray:
        return impute_batches(self.network, self._impute_batch, dataset, self.config.batch_size)
