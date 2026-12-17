import numpy as np


def report(y: np.ndarray, pred: np.ndarray) -> dict:
    """Confusion rows are true digits. Undefined ratios contribute zero."""
    if (
        y.shape != pred.shape
        or y.ndim != 1
        or not len(y)
        or any(
            a.dtype.kind not in "iu" or np.any((a < 0) | (a >= 10)) for a in (y, pred)
        )
    ):
        raise ValueError("Expected equal nonempty digit vectors")
    cm = np.zeros((10, 10), int)
    np.add.at(cm, (y, pred), 1)
    support = cm.sum(1)
    tp = cm.diagonal()

    def divide(a, b):
        return np.divide(a, b, out=np.zeros(10), where=b > 0)

    precision = divide(tp, cm.sum(0))
    recall = divide(tp, support)
    scores = np.stack(
        [precision, recall, divide(2 * precision * recall, precision + recall)], axis=1
    )
    pairs = [
        (int(cm[i, j] + cm[j, i]), i, j)
        for i in range(10)
        for j in range(i + 1, 10)
        if cm[i, j] + cm[j, i]
    ]
    return {
        "accuracy": float(tp.sum() / len(y)),
        "correct": int(tp.sum()),
        "incorrect": int(len(y) - tp.sum()),
        "confusion": cm.tolist(),
        "support": support.tolist(),
        "columns": ["precision", "recall", "f1"],
        "per_class": scores.tolist(),
        "macro": scores.mean(0).tolist(),
        "weighted": np.average(scores, axis=0, weights=support).tolist(),
        "pairs": sorted(pairs, reverse=True),
    }
