"""A fitted spline behavior-cloning policy for normalized EEF actions.

The bundled policy is trained on synthetic Cartesian expert demonstrations,
not on successful physical pick-and-place episodes. See models/training_report.json.
Task sequencing and image feature extraction are separate from this policy.
"""
from __future__ import annotations

from pathlib import Path
import numpy as np

MODEL = Path(__file__).resolve().parent / "models" / "cartesian_bc.npz"
SCALE = np.array([.05, .05, .05, .5, .5, .5])


def spline_features(values: np.ndarray, knots: np.ndarray) -> np.ndarray:
    values = np.clip(np.asarray(values, float), knots[0], knots[-1])
    indices = np.clip(np.searchsorted(knots, values, side="right") - 1,
                      0, len(knots) - 2)
    fraction = (values - knots[indices]) / (knots[indices + 1] - knots[indices])
    result = np.zeros((*values.shape, len(knots)))
    np.put_along_axis(result, indices[..., None], (1 - fraction)[..., None], axis=-1)
    np.put_along_axis(result, (indices + 1)[..., None], fraction[..., None], axis=-1)
    return result


class CartesianPolicy:
    def __init__(self, path: Path = MODEL) -> None:
        if not path.is_file():
            raise FileNotFoundError(f"No trained Panda policy at {path}. "
                                    "Run: python -m custom.panda.train_policy")
        with np.load(path, allow_pickle=False) as model:
            self.knots = model["knots"]
            self.weights = model["weights"]
            self.grip_weights = model["grip_weights"]
        if self.weights.shape != (6, len(self.knots)):
            raise ValueError("Invalid Cartesian policy dimensions")

    def act(self, error, closed: bool) -> np.ndarray:
        error = np.asarray(error, float)
        if error.shape != (6,) or not np.all(np.isfinite(error)):
            raise ValueError("Cartesian policy requires six finite pose errors")
        features = spline_features(error / SCALE, self.knots)
        action = np.einsum("ij,ij->i", features, self.weights)
        grip = np.array([1., 1. if closed else -1.]) @ self.grip_weights
        return np.clip(np.r_[action, grip], -1., 1.)
