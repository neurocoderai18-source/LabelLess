import numpy as np
from numpy import ndarray


def distances(x: ndarray, z: ndarray | None = None) -> ndarray:
    """Squared distances by expanding the square, without an n by n by d tensor."""
    x = np.asarray(x, dtype=float)
    same = z is None
    z = x if same else np.asarray(z, dtype=float)
    for a in (x, z):
        if a.ndim != 2 or not a.size or not np.isfinite(a).all():
            raise ValueError("Expected finite feature matrices")
    d = x @ z.T
    d *= -2
    d += np.sum(x * x, axis=1)[:, None]
    d += np.sum(z * z, axis=1)
    if same:
        np.fill_diagonal(d, 0)
    return np.maximum(d, 0, out=d)


def similarity(d: ndarray, gamma: float) -> ndarray:
    if (
        not np.isfinite(gamma)
        or gamma <= 0
        or not np.isfinite(d).all()
        or np.any(d < 0)
        or d.ndim != 2
        or d.shape[0] != d.shape[1]
    ):
        raise ValueError("Invalid distances or gamma")
    w = -gamma * d
    np.exp(w, out=w)
    np.fill_diagonal(w, 0)
    return w


def normalise(w: ndarray) -> tuple[ndarray, ndarray]:
    """Consume the floating-point affinity matrix in place."""
    degree = w.sum(axis=1)
    inv = np.zeros_like(degree)
    np.divide(1, np.sqrt(degree), out=inv, where=degree > 0)
    w *= inv[:, None]
    w *= inv
    return w, degree


def graph(d: ndarray, gamma: float) -> ndarray:
    return normalise(similarity(d, gamma))[0]
