"""Aggregate repeated runs with population standard deviations."""

import csv
from collections import defaultdict
from pathlib import Path

import numpy as np


def summarise(rows: list, name: str) -> None:
    groups = defaultdict(list)
    for r in rows:
        key = (
            r.get("protocol", "active"),
            r.get("held", True),
            r.get("model", r.get("method")),
            r["budget"],
        )
        groups[key].append(r)
    fields = ["accuracy", "iterations"]
    if name == "benchmark":
        fields += ["fit_ms", "predict_ms", "peak_mib"]
    with Path(f"results/{name}.csv").open("w", newline="", encoding="utf8") as out:
        writer = csv.writer(out, lineterminator="\n")
        writer.writerow(
            ["protocol", "held", "model", "budget", "runs"]
            + [f"{k}_{stat}" for k in fields for stat in ("mean", "sd")]
        )
        for key, runs in groups.items():
            values = np.array([[r[k] for k in fields] for r in runs])
            stats = np.column_stack([values.mean(0), values.std(0)])
            writer.writerow([*key, len(runs), *stats.round(8).ravel()])
