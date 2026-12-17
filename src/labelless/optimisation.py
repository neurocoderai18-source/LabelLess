import numpy as np

from .dataset import balanced, data
from .graph import distances, graph
from .model import probabilities, spread

GAMMAS = np.geomspace(0.001, 0.032, 11)


def loss(p: np.ndarray, y: np.ndarray) -> float:
    return float(-np.log(np.maximum(p[np.arange(len(y)), y], 1e-15)).mean())


def validate(s: np.ndarray, labels: np.ndarray, groups: np.ndarray, **params) -> dict:
    """Each column holds one known example per digit."""
    if (
        groups.shape != (10, 5)
        or np.unique(groups).size != 50
        or (labels >= 0).sum() != 50
        or not (labels[groups] == np.arange(10)[:, None]).all()
    ):
        raise ValueError("Expected exactly five seeds per digit")
    hits = 0
    losses = []
    steps = []
    for val in groups.T:
        train = labels.copy()
        train[val] = -1
        f, h = spread(s, train, **params)
        p = probabilities(f[val])
        hits += int((p.argmax(1) == labels[val]).sum())
        losses.append(loss(p, labels[val]))
        steps.append(len(h))
    return {"accuracy": hits / 50, "loss": float(np.mean(losses)), "steps": max(steps)}


def tune(held: bool, seed: int) -> dict:
    x, _, y, _ = data(held)
    labels, groups = balanced(y, 50, seed)
    d = distances(x)
    trials = [
        dict(gamma=float(g), **validate(graph(d, g), labels, groups)) for g in GAMMAS
    ]
    best = min(trials, key=lambda r: (-r["accuracy"], r["loss"]))
    return {"held": held, "seed": seed, "gamma": best["gamma"], "trials": trials}
