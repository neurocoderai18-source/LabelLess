import tracemalloc
from time import perf_counter

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.semi_supervised import LabelSpreading

from .config_run import save
from .dataset import BUDGETS, balanced, data
from .graph import distances, graph
from .model import ALPHA, FIXED, LIMIT, TOL, extend, spread


def measure(
    model: str, x: np.ndarray, labels: np.ndarray, test: np.ndarray | None, gamma: float
) -> tuple:
    known = labels >= 0
    tracemalloc.start()
    try:
        start = perf_counter()
        if model == "NumPy":
            f, h = spread(graph(distances(x), gamma), labels)
            steps = len(h)
        elif model == "sklearn":
            clf = LabelSpreading(gamma=gamma, alpha=ALPHA, max_iter=LIMIT, tol=TOL).fit(
                x, labels
            )
            steps = int(clf.n_iter_)
        else:
            clf = LogisticRegression(max_iter=2000).fit(x[known], labels[known])
            steps = int(clf.n_iter_[0])
        fitted = perf_counter()
        if model == "NumPy":
            pred = (f[~known] if test is None else extend(test, x, f, gamma)).argmax(1)
        elif model == "sklearn" and test is None:
            pred = clf.transduction_[~known]
        else:
            pred = clf.predict(x[~known] if test is None else test)
        end = perf_counter()
        peak = tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()
    return pred, {
        "model": model,
        "fit_ms": 1000 * (fitted - start),
        "predict_ms": 1000 * (end - fitted),
        "peak_mib": peak / 2**20,
        "iterations": steps,
    }


def benchmark(tuned: list) -> list:
    rows = []
    for run in tuned:
        held, seed = run["held"], run["seed"]
        x, test, y, answers = data(held)
        print("Benchmark", held, seed, flush=True)
        for budget in BUDGETS:
            labels, _ = balanced(y, budget, seed)
            truth = answers if held else y[labels < 0]
            settings = [("fixed", FIXED, ["LR", "NumPy", "sklearn"])]
            if budget == 50:
                settings.append(("CV", run["gamma"], ["NumPy", "sklearn"]))
            for protocol, g, models in settings:
                for model in models:
                    pred, row = measure(model, x, labels, test, g)
                    rows.append(
                        dict(
                            **row,
                            seed=seed,
                            held=held,
                            budget=budget,
                            protocol=protocol,
                            gamma=None if model == "LR" else g,
                            accuracy=float(np.mean(pred == truth)),
                        )
                    )
    x, test, y, answers = data(True)
    pred, row = measure("LR", x, y, test, FIXED)
    rows.append(
        dict(
            **row,
            seed=None,
            held=True,
            budget=len(y),
            protocol="full",
            gamma=None,
            accuracy=float(np.mean(pred == answers)),
        )
    )
    save("benchmark", rows)
    return rows
