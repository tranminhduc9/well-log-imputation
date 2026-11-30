"""Shared masked objectives for artificial-gap supervision."""

import torch


def masked_reconstruction_mae(prediction, truth, mask):
    """ORT"""
    return ((prediction - truth).abs() * mask).sum() / mask.sum().clamp_min(1)


def masked_imputation_mae(prediction, truth, mask, reduction="segment"):
    """MIT"""
    error = torch.where(mask.bool(), (prediction - truth).abs(), 0.0)
    if reduction == "point":
        return error.sum() / mask.sum().clamp_min(1)
    if reduction != "segment":
        raise ValueError("MIT reduction must be 'segment' or 'point'.")
    counts = mask.flatten(1).sum(1)
    losses = error.flatten(1).sum(1) / counts.clamp_min(1)
    return losses.sum() / (counts > 0).sum().clamp_min(1)


def masked_imputation_mse(prediction, truth, mask, reduction="segment"):
    """Loss for FlexLogNet"""
    residual = torch.where(mask.bool(), prediction - truth, 0.0)
    error = residual.square()
    if reduction == "point":
        return error.sum() / mask.sum().clamp_min(1)
    if reduction != "segment":
        raise ValueError("MIT reduction must be 'segment' or 'point'.")
    counts = mask.flatten(1).sum(1)
    losses = error.flatten(1).sum(1) / counts.clamp_min(1)
    return losses.sum() / (counts > 0).sum().clamp_min(1)
