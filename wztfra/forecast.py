"""Numerical forecasting and notice-dependent adjustment of 5-minute counts."""

from dataclasses import dataclass

import numpy as np


def history(counts, arrivals, admissions, precipitation):
    """Build one directional record with one or two observed bins from run start."""
    a = np.asarray([counts, arrivals, admissions], float)
    if a.shape not in ((3, 1), (3, 2)) or np.any(a < 0) or not np.isfinite(a).all():
        raise ValueError("Expected one or two complete bins of nonnegative counts")
    backlog = np.cumsum(a[1] - a[2])
    if np.any(backlog < 0):
        raise ValueError("Admissions exceed the available demand")
    traffic = np.pad(np.vstack([a, backlog]), ((0, 0), (2 - a.shape[1], 0)))
    known = precipitation is not None and np.isfinite(precipitation)
    weather = np.tile([[float(known and precipitation > 0)], [float(known)]], (1, 2))
    return np.vstack([traffic, weather])


def design(records, scale):
    x = np.array(records, dtype=float, copy=True)
    if x.ndim != 3 or x.shape[1:] != (6, 2) or not np.isfinite(x).all():
        raise ValueError("Expected finite histories of shape (n,6,2)")
    x[:, :4] /= scale
    return np.column_stack((x.reshape(len(x), 12), np.ones(len(x))))


def bins(values):
    y = np.asarray(values, float)
    if not y.ndim or y.shape[-1] != 6 or not np.isfinite(y).all() or (y < 0).any():
        raise ValueError("Expected six finite nonnegative interval counts")
    return y


@dataclass
class Ridge:
    coefficients: np.ndarray
    scale: float

    @classmethod
    def fit(cls, records, targets, penalty=0.1):
        y = bins(targets)
        if y.ndim != 2 or len(y) != len(records) or len(y) == 0 or penalty <= 0:
            raise ValueError("Invalid training set or penalty")
        scale = max(1.0, float(y.mean()))
        z = design(records, scale)
        reg = np.diag([1.0] * 12 + [0.0])
        return cls(np.linalg.solve(z.T @ z + penalty * reg, z.T @ y), scale)

    def predict(self, records):
        return np.maximum(design(records, self.scale) @ self.coefficients, 0.0)


def paired_deltas(pairs):
    """One matched eastbound training pair per (issue time, demand class)."""
    lookup = {}
    for origin, regime, opened, restricted in pairs:
        key = (origin, regime)
        if origin not in (300, 600) or regime not in ("high", "low") or key in lookup:
            raise ValueError("Invalid or duplicate training stratum")
        delta = (bins(opened) - bins(restricted)) / 2
        if delta.shape != (6,):
            raise ValueError("Expected one pair of count vectors")
        lookup[key] = delta
    return lookup


def adjust(base, signs, arrivals, lookup, weight=1.0):
    """Apply schedule signs for one direction and forecast origin."""
    arr = np.asarray(arrivals, float)
    sign = np.asarray(signs)
    pred = bins(base)
    if (
        arr.shape not in ((1,), (2,))
        or not np.isfinite(arr).all()
        or (arr < 0).any()
        or sign.shape != (6,)
        or not np.isin(sign, [-1, 0, 1]).all()
        or pred.shape != (6,)
        or not 0 <= weight <= 1
    ):
        raise ValueError("Invalid history, signs, weight or count vector")
    if not sign.any() or weight == 0:
        return pred.copy()
    key = (len(arr) * 300, "high" if arr.mean() >= 30 else "low")
    return np.maximum(0.0, pred + weight * sign * lookup[key])


def cumulative(intervals):
    return bins(intervals).cumsum(axis=-1)[..., [0, 2, 5]]


def mae(prediction, actual):
    pred, obs = cumulative(prediction), cumulative(actual)
    if pred.shape != obs.shape or not pred.size:
        raise ValueError("Unmatched or empty arrays")
    return float(np.mean(np.abs(pred - obs)))
