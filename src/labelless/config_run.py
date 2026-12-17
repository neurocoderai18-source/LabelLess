import json
from pathlib import Path

from .dataset import SEEDS
from .optimisation import tune
from .summary import summarise


def save(name: str, obj: object) -> None:
    Path("results").mkdir(exist_ok=True)
    if name in ("active", "benchmark"):
        summarise(obj, name)
    Path(f"results/{name}.json").write_text(
        json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf8"
    )


def tuning(seeds: tuple = SEEDS) -> list:
    rows = []
    for held in (False, True):
        for seed in seeds:
            r = tune(held, seed)
            print(held, seed, r["gamma"], flush=True)
            rows.append(r)
    save("tuning", rows)
    return rows
