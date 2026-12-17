import numpy as np

from .config_run import save
from .dataset import data
from .graph import distances, graph
from .model import FIXED, extend, probabilities, spread

STRATEGIES = ("Random", "Margin", "Entropy", "Diversity")


def query(
    method: str,
    d: np.ndarray,
    p: np.ndarray,
    known: np.ndarray,
    rng: np.random.Generator,
    count: int,
) -> np.ndarray:
    """Rank only unqueried rows. No oracle answers enter this function."""
    pool = np.flatnonzero(~known)
    if not 0 < count <= len(pool):
        raise ValueError("Invalid query count")
    if method == "Random":
        return rng.choice(pool, count, replace=False)
    if method == "Diversity":
        nearest = d[:, known].min(axis=1)
        nearest[known] = -1
        batch = []
        for _ in range(count):
            i = nearest.argmax()
            batch.append(i)
            nearest = np.minimum(nearest, d[:, i])
            nearest[i] = -1
        return np.array(batch)
    if method == "Margin":
        top = np.sort(p[pool], axis=1)
        score = top[:, -2] - top[:, -1]
    elif method == "Entropy":
        q = p[pool]
        score = -(q * np.log(np.maximum(q, 1e-300))).sum(axis=1)
    else:
        raise ValueError(method)
    return pool[np.argsort(-score, kind="stable")[:count]]


def active(seeds: tuple) -> list:
    x, test, oracle, answers = data(True)
    d = distances(x)
    s = graph(d, FIXED)
    rows = []
    for seed in seeds:
        initial = np.random.default_rng(seed).choice(len(x), 10, replace=False)
        for method in STRATEGIES:
            rng = np.random.default_rng(seed)
            labels = np.full(len(x), -1)
            batch = initial
            for budget in range(10, 51, 5):
                labels[batch] = oracle[batch]
                f, h = spread(s, labels)
                pred = extend(test, x, f, FIXED).argmax(1)
                rows.append(
                    {
                        "method": method,
                        "seed": seed,
                        "budget": budget,
                        "accuracy": float(np.mean(pred == answers)),
                        "queries": batch.tolist(),
                        "iterations": len(h),
                    }
                )
                if budget < 50:
                    batch = query(method, d, probabilities(f), labels >= 0, rng, 5)
    save("active", rows)
    return rows
