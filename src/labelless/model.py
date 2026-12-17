import numpy as np
from numpy import ndarray

from .graph import distances

ALPHA = 0.8
TOL = 1e-6
LIMIT = 1000
FIXED = 0.006


def encode(labels: ndarray) -> ndarray:
    if (
        labels.ndim != 1
        or labels.dtype.kind not in "iu"
        or np.any((labels < -1) | (labels >= 10))
        or not np.any(labels >= 0)
    ):
        raise ValueError("Expected digits or -1 and at least one seed")
    y = np.zeros((len(labels), 10))
    known = np.flatnonzero(labels >= 0)
    y[known, labels[known]] = 1
    return y


def spread(
    s: ndarray,
    labels: ndarray,
    alpha: float = ALPHA,
    tol: float = TOL,
    limit: int = LIMIT,
) -> tuple[ndarray, list[float]]:
    """Diffuse soft labels until the absolute entrywise change falls below tol."""
    if (
        s.shape != (len(labels), len(labels))
        or not np.isfinite(s).all()
        or np.any(s < 0)
        or not 0 < alpha < 1
        or not np.isfinite(tol)
        or tol <= 0
        or limit < 1
    ):
        raise ValueError("Invalid graph or stopping parameters")
    f = encode(labels)
    restart = (1 - alpha) * f
    history = []
    for _ in range(limit):
        new = alpha * (s @ f) + restart
        change = float(np.abs(new - f).sum())
        history.append(change)
        f = new
        if change < tol:
            return f, history
    raise RuntimeError(f"Did not converge after {limit} steps, change={change}")


def probabilities(f: ndarray) -> ndarray:
    total = f.sum(axis=1, keepdims=True)
    if np.any(total <= 0) or not np.isfinite(total).all():
        raise ValueError("No usable class information")
    return f / total


def extend(test: ndarray, x: ndarray, f: ndarray, gamma: float) -> ndarray:
    """Row scaling cancels after normalisation and prevents all-zero kernels."""
    d = distances(test, x)
    d -= d.min(axis=1, keepdims=True)
    d *= -gamma
    return probabilities(np.exp(d, out=d) @ probabilities(f))
