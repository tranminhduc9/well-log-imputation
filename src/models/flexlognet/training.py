"""Train FlexLogNet with the shared masks, validation selection and checkpoints."""

import logging
import math

import numpy as np
import torch

from src.models._training import (
    EarlyStopping, training_loader, validation_metrics, impute_batches, synchronized_time,
)
from src.models.losses import masked_imputation_mse, masked_ssim_loss
from src.preprocessing.pipeline import create_missing_mask
from .network import FlexLogNetNetwork, log_statistics

LOGGER = logging.getLogger("src.models.flexlognet")


def flexlognet_loss(output, truth, observed, hidden, config):
    known = (observed.bool() | hidden.bool()) & torch.isfinite(truth)
    truth = torch.where(known, truth, 0.0)
    target_mean, target_std = log_statistics(truth, known, config.epsilon)
    location = torch.where(output["missing_logs"], target_mean, output["observed_mean"])
    scale = torch.where(output["missing_logs"], target_std, output["observed_std"])
    target = (truth - location) / scale
    waveform = masked_imputation_mse(output["normalized"], target, hidden, reduction="segment")
    if config.ssim_weight:
        waveform = waveform + config.ssim_weight * masked_ssim_loss(output["normalized"], target, hidden)
    supervised = output["missing_logs"].squeeze(1) & hidden.bool().any(1)
    error = (config.mean_weight * (output["mean"] - target_mean.squeeze(1)).abs()
             + (output["std"] - target_std.squeeze(1)).abs())
    statistics = torch.where(supervised, error, 0.0).sum() / supervised.sum().clamp_min(1)
    return waveform + config.statistics_weight * statistics


class _FlexLogNetBackend:
    def __init__(self, config):
        self.config = config
        wants_gpu = config.device.lower() in {"gpu", "cuda"}
        self.device = torch.device("cuda" if wants_gpu and torch.cuda.is_available() else "cpu")
        torch.manual_seed(config.seed)
        self.network = FlexLogNetNetwork(config).to(self.device)
        self.training_history = []
        self.best_epoch = None

    def fit(self, train_set, val_set=None):
        truth = np.asarray(train_set.get("X_intact", train_set["X"]), dtype=np.float32)
        original_observed = np.isfinite(np.asarray(train_set["X"])) & np.isfinite(truth)
        predefined = train_set.get("indicating_mask")
        if not original_observed.any():
            raise ValueError("FlexLogNet training data has no observed values.")
        optimizer = torch.optim.Adam(self.network.parameters(), lr=self.config.learning_rate)
        stopping = EarlyStopping(self.config.patience, self.config.min_delta)
        self.training_history, self.best_epoch = [], None
        for epoch in range(self.config.epochs):
            started = synchronized_time(self.device)
            if predefined is None:
                hidden = create_missing_mask(truth, random_state=self.config.seed + epoch)
                hidden &= original_observed
            else:
                hidden = np.asarray(predefined, dtype=bool) & np.isfinite(truth)
            observed = original_observed & ~hidden
            if not hidden.any():
                raise ValueError("FlexLogNet requires known targets to mask for training.")
            loader = training_loader(truth, observed, hidden, self.config.batch_size,
                                     seed=self.config.seed + epoch)
            self.network.train()
            total = 0.0
            for inputs, targets, observed_batch, hidden_batch in loader:
                inputs, targets, observed_batch, hidden_batch = (
                    tensor.to(self.device) for tensor in (inputs, targets, observed_batch, hidden_batch))
                optimizer.zero_grad(set_to_none=True)
                output = self.network(inputs, observed_batch)
                loss = flexlognet_loss(output, targets, observed_batch, hidden_batch, self.config)
                if not torch.isfinite(loss):
                    raise RuntimeError("FlexLogNet training loss is non-finite.")
                loss.backward()
                if self.config.gradient_clip is not None:
                    torch.nn.utils.clip_grad_norm_(self.network.parameters(), self.config.gradient_clip,
                                                   error_if_nonfinite=True)
                optimizer.step()
                total += loss.item()
            train_finished = synchronized_time(self.device)
            train_loss = total / len(loader)
            score = (validation_metrics(val_set, self.impute, self.config.batch_size, "FlexLogNet")["rmse"]
                     if val_set is not None else train_loss)
            if not math.isfinite(score):
                raise RuntimeError("FlexLogNet selection score is non-finite.")
            finished = synchronized_time(self.device)
            self.training_history.append({
                "epoch": epoch + 1, "loss": train_loss,
                "validation_rmse": score if val_set is not None else float("nan"),
                "train_seconds": train_finished - started,
                "validation_seconds": finished - train_finished, "epoch_seconds": finished - started,
            })
            LOGGER.info("FlexLogNet epoch %d/%d | loss=%.6f | selection_score=%.6f",
                        epoch + 1, self.config.epochs, train_loss, score)
            stopped = stopping.update(score, self.network, epoch + 1)
            self.best_epoch = stopping.best_epoch
            if stopped:
                break
        stopping.restore(self.network)

    def _impute_batch(self, values):
        values = torch.as_tensor(values, dtype=torch.float32, device=self.device)
        return self.network(values, torch.isfinite(values))["imputation"].cpu().numpy()

    def impute(self, dataset):
        return impute_batches(self.network, self._impute_batch, dataset, self.config.batch_size)
