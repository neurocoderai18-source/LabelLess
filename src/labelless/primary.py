import numpy as np
from .dataset import data, balanced
from .graph import graph, distances
from .model import spread, FIXED, probabilities
from .metrics import report
from .optimisation import validate
from .config_run import save


def primary(run: dict) -> dict:
    x, _, y, _ = data()
    labels, groups = balanced(y, 50, run["seed"])
    d = distances(x)
    hidden = np.flatnonzero(labels < 0)
    out = dict(seed=run["seed"], labelled=groups.tolist(), trials=run["trials"])
    for version, g in [("V1", 0.001), ("V2", FIXED), ("V3", run["gamma"])]:
        s = graph(d, g)
        f, h = spread(s, labels)
        probabilities(f[hidden])
        pred = f[hidden].argmax(1)
        result = report(y[hidden], pred)
        errors = np.flatnonzero(pred != y[hidden])
        out[version] = dict(
            **result,
            gamma=g,
            history=h,
            errors=[[int(hidden[i]), int(y[hidden[i]]), int(pred[i])] for i in errors],
        )
        print(version, g, result["accuracy"], len(h), flush=True)
    out["sensitivity"] = {}
    for key, grid in dict(
        alpha=[0.2, 0.4, 0.6, 0.8, 0.9, 0.95],
        tol=[1e-2, 1e-4, 1e-6, 1e-8, 1e-10],
        limit=[5, 10, 20, 50, 75, 100, 1000],
    ).items():
        rows = []
        for v in grid:
            try:
                rows.append(dict(value=v, **validate(s, labels, groups, **{key: v})))
            except RuntimeError:
                if key != "limit":
                    raise
                rows.append(dict(value=v, accuracy=None))
        out["sensitivity"][key] = rows
    save("primary", out)
    return out
