"""Headless figures from measured results."""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import PercentFormatter

from .active_learning import STRATEGIES
from .dataset import BUDGETS, data
from .graph import distances, similarity

COLORS = ["#146a90", "#d56327", "#008875", "#8055a3"]
plt.rcParams.update(
    {
        "axes.prop_cycle": plt.cycler(color=COLORS),
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.titleweight": "bold",
        "axes.titlepad": 12,
        "axes.labelcolor": "#24394e",
        "text.color": "#193449",
        "font.size": 10,
        "legend.frameon": False,
        "svg.fonttype": "none",
    }
)


def finish(fig: plt.Figure, name: str, vector: bool = True) -> None:
    folder = Path("reports/figures")
    folder.mkdir(exist_ok=True, parents=True)
    for ext in ["png", "svg"] if vector else ["png"]:
        fig.savefig(
            folder / f"{name}.{ext}", dpi=210, bbox_inches="tight", pad_inches=0.18
        )
    plt.close(fig)


def panel(title: str, x: str, y: str = "Accuracy") -> tuple:
    fig, ax = plt.subplots(figsize=(7, 4), layout="constrained")
    ax.set(title=title, xlabel=x, ylabel=y)
    ax.grid(axis="y", alpha=0.18)
    ax.set_axisbelow(True)
    if y == "Accuracy":
        ax.yaxis.set_major_formatter(PercentFormatter(1))
    return fig, ax


def heat(ax: plt.Axes, cm: np.ndarray, scale: bool = False) -> None:
    a = cm / cm.sum(1, keepdims=True) if scale else cm
    ax.imshow(a, cmap="Blues", vmin=0)
    ax.set(
        xticks=range(10),
        yticks=range(10),
        xlabel="Predicted digit",
        ylabel="True digit",
    )
    for (i, j), v in np.ndenumerate(a):
        if v:
            ax.text(
                j,
                i,
                f"{v:.1%}" if scale else str(v),
                ha="center",
                va="center",
                fontsize=7,
                color="white" if v > a.max() * 0.55 else "#173448",
            )


def primary_plots(r: dict) -> None:
    x, _, y, _ = data()
    v = r["V3"]
    cm = np.array(v["confusion"])
    for name, title, ids in [
        (
            "samples",
            "Digits  •  one example per class",
            [np.flatnonzero(y == i)[0] for i in range(10)],
        ),
        ("labels", "Five labelled images per digit", np.array(r["labelled"]).T.ravel()),
        (
            "errors",
            "First 20 errors  •  true → predicted",
            [a[0] for a in v["errors"][:20]],
        ),
    ]:
        ncol = 5 if name == "errors" else 10
        fig, axes = plt.subplots(
            int(np.ceil(len(ids) / ncol)),
            ncol,
            figsize=(9, 1.55 * int(np.ceil(len(ids) / ncol)) + 0.4),
            layout="constrained",
            squeeze=False,
        )
        fig.suptitle(title, weight="bold")
        for i, ax in enumerate(axes.flat):
            ax.axis("off")
            if i < len(ids):
                ax.imshow(
                    x[ids[i]].reshape(8, 8),
                    cmap="gray_r",
                    interpolation="nearest",
                    vmin=0,
                    vmax=16,
                )
                ax.set_title(
                    f"{y[ids[i]]} → {v['errors'][i][2]}"
                    if name == "errors"
                    else str(y[ids[i]]),
                    fontsize=9,
                    pad=3,
                )
        finish(fig, name, False)
    fig, ax = panel("Label availability by digit", "Digit", "Images")
    counts = np.bincount(y)
    ax.bar(range(10), counts - 5, label="Hidden")
    ax.bar(range(10), [5] * 10, bottom=counts - 5, label="Revealed")
    ax.set(xticks=range(10), ylim=(0, 215))
    ax.legend(ncols=2)
    finish(fig, "distribution")
    fig, ax = panel(
        "RBF weights ordered by true digit  •  diagnostic only", "Digit", "Digit"
    )
    order = np.argsort(y)
    w = similarity(distances(x[order]), v["gamma"])
    from matplotlib.colors import LogNorm

    im = ax.imshow(
        w, norm=LogNorm(1e-18, w.max()), cmap="viridis", interpolation="nearest"
    )
    centers = counts.cumsum() - counts / 2
    ax.set_xticks(centers, range(10))
    ax.set_yticks(centers, range(10))
    ax.grid(False)
    fig.colorbar(im, ax=ax, label="Weight (log scale)")
    finish(fig, "similarity", False)
    for scale in [False, True]:
        fig, ax = plt.subplots(figsize=(6, 5.6), layout="constrained")
        heat(ax, cm, scale)
        ax.set_title("Hidden digits  •  " + ("row percentages" if scale else "counts"))
        finish(fig, "normalised" if scale else "confusion")
    fig, ax = panel("Performance by true class", "Digit", "Score")
    for i, col in enumerate(v["columns"]):
        ax.bar(
            np.arange(10) + (i - 1) * 0.26,
            np.array(v["per_class"])[:, i],
            0.25,
            label=col,
        )
    ax.set(xticks=range(10), ylim=(0, 1.15))
    ax.legend(ncols=3)
    finish(fig, "classes")
    for key, rows in {"gamma": r["trials"], **r["sensitivity"]}.items():
        fig, ax = panel(
            "Five-fold validation  •  50 revealed labels",
            {"tol": "Tolerance", "limit": "Maximum iterations"}.get(
                key, key.capitalize()
            ),
        )
        good = [a for a in rows if a["accuracy"] is not None]
        ax.plot(
            [a.get("value", a.get("gamma")) for a in good],
            [a["accuracy"] for a in good],
            "o-",
        )
        if key != "alpha":
            ax.set_xscale("log")
        if key == "limit":
            bad = [a["value"] for a in rows if a["accuracy"] is None]
            ax.scatter(
                bad,
                [0.1] * len(bad),
                transform=ax.get_xaxis_transform(),
                marker="x",
                color=COLORS[1],
                label="Failed to converge (unscored)",
            )
            ax.set_xlim(4, 1200)
            ax.legend(loc="upper left")
        finish(fig, key)
    fig, ax = panel(
        "Label Spreading convergence", "Iteration", "Sum of absolute changes"
    )
    for version in ("V1", "V2", "V3"):
        h = r[version]["history"]
        ax.semilogy(range(1, len(h) + 1), h, label=f"γ = {r[version]['gamma']:.3f}")
    ax.axhline(1e-6, ls=":", color="gray")
    ax.legend()
    finish(fig, "convergence")
    fig, (a, b) = plt.subplots(1, 2, figsize=(10, 4.6), layout="constrained")
    fig.suptitle(
        f"LabelLess   /   50 labels   ·   {cm.sum():,} hidden digits   ·   seed {r['seed']}",
        fontsize=16,
        weight="bold",
    )
    values = [r[k]["accuracy"] for k in ("V1", "V2", "V3")]
    bars = a.bar(["γ = .001", "γ = .006", "CV γ"], values, color=COLORS[:3], width=0.65)
    a.bar_label(bars, labels=[f"{i:.2%}" for i in values], padding=4)
    a.set(ylim=(0, 1.1), title="Transductive accuracy")
    a.yaxis.set_major_formatter(PercentFormatter(1))
    heat(b, cm)
    b.set_title(f"{v['correct']:,} correct  ·  {v['incorrect']} errors")
    finish(fig, "overview")


def curve(rows: list, active: bool = False, held: bool = True) -> None:
    budgets = list(range(10, 51, 5)) if active else BUDGETS
    title = (
        "Active learning on held-out digits"
        if active
        else ("Held-out" if held else "Transductive") + " learning curve"
    )
    fig, ax = panel(title + "  •  mean ± SD", "Labels")
    for i, method in enumerate(STRATEGIES if active else ("LR", "NumPy", "sklearn")):
        values = np.array(
            [
                [
                    r["accuracy"]
                    for r in rows
                    if r["budget"] == b
                    and (
                        r["method"] == method
                        if active
                        else r["held"] == held
                        and r["protocol"] == "fixed"
                        and r["model"] == method
                    )
                ]
                for b in budgets
            ]
        )
        m, s = values.mean(1), values.std(1)
        ax.plot(
            budgets,
            m,
            ["o-", "s-", "x--", "^-"][i],
            label=method,
            ms=7 if i == 1 else 5,
        )
        ax.fill_between(budgets, m - s, m + s, alpha=0.09, color=COLORS[i])
    if not active:
        ax.set_xscale("log")
        ax.set_xticks(budgets, list(map(str, budgets)))
        ax.minorticks_off()
    ax.legend(ncols=2)
    finish(fig, "active" if active else ("held" if held else "transductive"))


def benchmarks(rows: list) -> None:
    for held in [True, False]:
        curve(rows, held=held)
    subset = [
        r
        for r in rows
        if r["budget"] == 50 and (r["model"] == "LR" or r["protocol"] == "CV")
    ]
    models = ["LR", "NumPy", "sklearn"]
    for key, name, label in [
        ("accuracy", "comparison", "Accuracy"),
        ("fit_ms", "runtime", "Fit time (ms)"),
        ("predict_ms", "prediction", "Prediction time (ms)"),
        ("peak_mib", "memory", "Peak traced allocations (MiB)"),
    ]:
        fig, ax = panel(
            "50 labels  •  tuned graphs vs logistic regression  •  mean ± SD", "", label
        )
        for i, mode in enumerate(["Transductive", "Held out"]):
            values = np.array(
                [
                    [r[key] for r in subset if r["held"] == bool(i) and r["model"] == m]
                    for m in models
                ]
            )
            ax.bar(
                np.arange(3) + (i - 0.5) * 0.36,
                values.mean(1),
                0.36,
                yerr=values.std(1),
                capsize=4,
                label=mode,
            )
        ax.set_xticks(range(3), models)
        ax.set_ylim(0, ax.get_ylim()[1] * 1.2)
        ax.legend(ncols=2)
        finish(fig, name)
    fig, ax = panel("Tuned NumPy model  •  50 labels", "Seed")
    for i, mode in enumerate(["Transductive", "Held out"]):
        group = [r for r in subset if r["model"] == "NumPy" and r["held"] == bool(i)]
        ax.scatter(
            [str(r["seed"]) for r in group], [r["accuracy"] for r in group], label=mode
        )
    ax.legend()
    finish(fig, "seeds")
