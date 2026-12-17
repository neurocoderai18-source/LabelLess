import numpy as np
from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split

SEEDS = (42, 7, 123)
BUDGETS = (10, 20, 50, 100, 200, 500)


def data(held: bool = False) -> tuple:
    x, y = load_digits(return_X_y=True)
    if held:
        return train_test_split(x, y, test_size=0.2, stratify=y, random_state=2026)
    return x, None, y, None


def balanced(y: np.ndarray, budget: int, seed: int) -> tuple:
    """Simulate a curator revealing equal numbers from every digit."""
    if budget <= 0 or budget % 10:
        raise ValueError("Use a positive multiple of ten")
    rng = np.random.default_rng(seed)
    groups = np.array(
        [
            rng.choice(np.flatnonzero(y == k), budget // 10, replace=False)
            for k in range(10)
        ]
    )
    labels = np.full(len(y), -1)
    labels[groups] = y[groups]
    return labels, groups
