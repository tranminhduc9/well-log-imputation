"""Load split data, verify well separation and apply the saved missing masks."""

import json
from pathlib import Path

import numpy as np
import pandas as pd

from src.preprocessing.pipeline import MISSING_SCENARIOS, BLOCK_LENGTHS, create_fixed_scenario_masks
from .utils import sha256


def load_and_check_data(data_root, evaluate_test, *, mask_seed=None):
    """Validate splits and use saved masks or generate fixed masks for a run seed."""
    preprocessing, datasets, metadata, fingerprints = load_data_by_seed(
        data_root, evaluate_test, (mask_seed,),
    )
    return preprocessing, datasets[mask_seed], metadata, fingerprints


def load_data_by_seed(data_root, evaluate_test, seeds):
    """Read and check intact splits once, then build evaluation inputs for each seed."""
    root = Path(data_root)
    parameter_path = root / "preprocessing_parameters.json"
    preprocessing = json.loads(parameter_path.read_text(encoding="utf-8"))
    steps = preprocessing["segment_length"]
    logs = preprocessing["log_columns"]
    scenarios = preprocessing["missing_scenarios"]
    if set(scenarios) != set(MISSING_SCENARIOS) or len(scenarios) != len(MISSING_SCENARIOS):
        raise ValueError("GeoLink requires the four supported missingness scenarios.")
    if steps < max(BLOCK_LENGTHS.values()) or len(logs) != len(set(logs)) or not logs:
        raise ValueError("Invalid GeoLink sequence length or log names.")
    for log in logs:
        scaling = preprocessing["normalization"][log]
        if not np.isfinite([scaling["mean"], scaling["std"]]).all() or scaling["std"] <= 0:
            raise ValueError(f"Invalid normalization for {log}.")
    splits = ("train", "val", "test") if evaluate_test else ("train", "val")
    metadata, files = {}, [parameter_path]
    datasets = {seed: {} for seed in seeds}
    for split in splits:
        value_path, meta_path = root / split / "segments.npy", root / split / "metadata.csv"
        values = np.load(value_path, allow_pickle=False)
        meta = pd.read_csv(meta_path, dtype={"WELL": str})
        if values.ndim != 3 or values.shape[1:] != (steps, len(logs)) or len(values) == 0:
            raise ValueError(f"Invalid segment shape for {split}: {values.shape}")
        if not np.isfinite(values).all():
            raise ValueError(f"GeoLink intact {split} targets contain NaN/Inf.")
        if len(meta) != len(values) or "WELL" not in meta or meta["WELL"].isna().any():
            raise ValueError(f"Missing or misaligned WELL metadata in {split}.")
        if meta["WELL"].str.strip().eq("").any():
            raise ValueError(f"Empty well names in {split}.")
        for other, previous in metadata.items():
            overlap = set(meta["WELL"]) & set(previous["WELL"])
            if overlap:
                raise ValueError(f"Well leakage between {other} and {split}: {sorted(overlap)}")
        metadata[split] = meta
        depth = None
        if {"START_DEPTH", "END_DEPTH"} <= set(meta.columns):
            endpoints = meta[["START_DEPTH", "END_DEPTH"]].to_numpy(dtype=np.float64)
            if not np.isfinite(endpoints).all() or np.any(endpoints[:, 1] <= endpoints[:, 0]):
                raise ValueError(f"Invalid depth metadata in {split}.")
            fractions = np.linspace(0.0, 1.0, steps, dtype=np.float64)
            depth = (endpoints[:, :1] + (endpoints[:, 1:] - endpoints[:, :1]) * fractions).astype(np.float32)
        files.extend([value_path, meta_path])
        depth_input = {"depth": depth} if depth is not None else {}
        for seed, seed_data in datasets.items():
            if split == "train":
                seed_data[split] = {"X": values, **depth_input}
                continue
            masks = create_fixed_scenario_masks(values, seed) if seed is not None else {}
            split_data = seed_data[split] = {}
            for scenario in scenarios:
                if seed is None:
                    path = root / split / f"mask_{scenario.lower().replace('-', '_')}.npy"
                    masks[scenario] = np.load(path, allow_pickle=False)
                    files.append(path)
                split_data[scenario] = _masked_dataset(values, masks[scenario], depth_input, split, scenario)
    fingerprints = {str(path.relative_to(root)): sha256(path) for path in files}
    return preprocessing, datasets, metadata, fingerprints


def _masked_dataset(values, mask, depth_input, split, scenario):
    location = f"{split}/{scenario}"
    if mask.shape != values.shape or not np.isin(mask, [0, 1]).all():
        raise ValueError(f"Invalid mask for {location}.")
    mask = mask.astype(bool, copy=False)
    length = BLOCK_LENGTHS.get(scenario, 1 if scenario == "Single" else values.shape[1])
    for segment in mask:
        columns = np.flatnonzero(segment.any(axis=0))
        if len(columns) != 1:
            raise ValueError(f"Mask must hide exactly one log: {location}.")
        indices = np.flatnonzero(segment[:, columns[0]])
        if len(indices) != length or (np.diff(indices) != 1).any():
            raise ValueError(f"Incorrect gap topology: {location}.")
    masked = values.copy()
    masked[mask] = np.nan
    return {"X": masked, "X_intact": values, "indicating_mask": mask, **depth_input}
