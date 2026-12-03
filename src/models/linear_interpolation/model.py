import numpy as np

from src.models.base import AbstractModel


class _LinearInterpolationBackend:
    def fit(self, train_set, val_set=None) -> None:
        """Linear interpolation has no parameters to learn."""

    def predict(self, dataset):
        values = np.asarray(dataset["X"], dtype=float).copy()
        depth = dataset.get("depth")
        if depth is None:
            depth = np.broadcast_to(np.arange(values.shape[1]), values.shape[:2])
        else:
            depth = np.asarray(depth, dtype=float)
            if depth.shape != values.shape[:2] or not np.isfinite(depth).all():
                raise ValueError("depth must be finite with shape (segments, steps).")
            if (np.diff(depth, axis=1) <= 0).any():
                raise ValueError("depth must increase within each segment.")

        missing = np.isnan(values)
        for segment, log in np.argwhere(missing.any(axis=1)):
            gaps = missing[segment, :, log]
            observed = ~gaps
            curve = values[segment, :, log]
            if observed.any():
                positions = depth[segment]
                curve[gaps] = np.interp(positions[gaps], positions[observed], curve[observed])
            else:
                curve[:] = 0.0
        return {"imputation": values}


class LinearInterpolation(AbstractModel):
    """Interpolate each log along depth within each segment.

    Use sample indices when depth is unavailable, the nearest observation
    at the edges, and zero in normalized units for an entirely missing log.
    """

    name = "linear_interpolation"
    requires_training = False

    def _build_backend(self):
        return _LinearInterpolationBackend()
