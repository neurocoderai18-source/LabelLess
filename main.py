"""Run from the repository root with Python 3.12."""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent / "src"))
from threadpoolctl import threadpool_limits

from labelless import visualisation as plots
from labelless.active_learning import active
from labelless.benchmarking import benchmark
from labelless.config_run import save, tuning
from labelless.dataset import SEEDS, balanced, data
from labelless.graph import distances, graph
from labelless.metrics import report
from labelless.model import FIXED, spread
from labelless.optimisation import tune
from labelless.primary import primary


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_mutually_exclusive_group()
    for mode in ("quick", "benchmark", "active-learning", "all"):
        modes.add_argument("--" + mode, action="store_true")
    parser.add_argument(
        "--extended", action="store_true", help="Run ten seeds in extended/"
    )
    args = parser.parse_args()
    seeds = SEEDS
    if args.extended:
        Path("extended").mkdir(exist_ok=True)
        os.chdir("extended")
        seeds += tuple(range(7))
    with threadpool_limits(limits=2):
        if args.quick:
            x, _, y, _ = data()
            labels, _ = balanced(y, 50, 42)
            f, history = spread(graph(distances(x), FIXED), labels)
            hidden = labels < 0
            result = report(y[hidden], f[hidden].argmax(1))
            save("quick", {**result, "gamma": FIXED, "history": history})
            print(
                f"Fixed gamma {FIXED} | accuracy {result['accuracy']:.2%} | {len(history)} iterations"
            )
            return
        runs = tuning(seeds) if args.all or args.benchmark else []
        if args.all or not (args.benchmark or args.active_learning):
            plots.primary_plots(primary(runs[0] if runs else tune(False, 42)))
        if runs:
            plots.benchmarks(benchmark(runs))
        if args.all or args.active_learning:
            plots.curve(active(seeds), active=True)


if __name__ == "__main__":
    main()
