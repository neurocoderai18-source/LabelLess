# LabelLess — Semi-Supervised Learning From Scratch

**How accurately can we classify handwritten digits with only 2.78% of the available labels?**

With five labelled examples per digit, NumPy Label Spreading classified **95.94%** of the 1,747 hidden digits correctly on average across three seeds. When 360 images were kept outside the graph entirely, mean accuracy was **93.98%**.

![Seed 42 experiment with three kernel settings and the final confusion matrix](reports/figures/overview.png)

Annotation can be expensive even when images are plentiful. LabelLess tests whether the geometry of unlabelled images helps a classifier and whether choosing which images to annotate improves on random sampling. The primary model, validation objective, metrics and acquisition rules are implemented from scratch with NumPy. Scikit-learn supplies data, the controlled split and independent baselines. Matplotlib renders the figures.

## Two ways to measure accuracy

The [UCI Optical Recognition of Handwritten Digits dataset](https://archive.ics.uci.edu/dataset/80/optical+recognition+of+handwritten+digits) by E. Alpaydin and C. Kaynak supplies the 1,797-image subset packaged in [scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.load_digits.html). Each 8 × 8 image gives 64 features with intensities from 0 to 16.

* **Transductive** — All images are nodes. Only the 1,747 hidden rows count toward accuracy.
* **Held out** — A stratified split with random state 2026 reserves 360 images. Only the 1,437 training images enter the graph or cross-validation. New images receive weighted votes from training rows.

| Training labels and model | Transductive | Held out |
|---|---:|---:|
| 50 · Logistic regression | 84.72 ± 0.75% | 85.56 ± 1.18% |
| 50 · NumPy, fixed γ = 0.006 | 94.16 ± 0.63% | 91.48 ± 2.16% |
| 50 · NumPy, tuned γ | **95.94 ± 1.01%** | **93.98 ± 2.62%** |
| 50 · scikit-learn Label Spreading, tuned γ | 95.94 ± 1.01% | 93.98 ± 2.62% |
| 1,437 · Logistic regression | — | 97.50% |

Mean accuracy ± population SD in percentage points over seeds 42, 7 and 123. The full reference is one fit. On [ten seeds](extended/results/benchmark.csv), tuned NumPy scored **95.55 ± 1.01%** transductively and **94.69 ± 2.01%** held out. Both graph implementations matched in accuracy across every paired run.

![Held-out scores from 10 to 500 labels](reports/figures/held.png)

The [transductive curve](reports/figures/transductive.png) and held-out curve keep γ at 0.006 for all six budgets. The two graph curves overlap. [Per-run data](results/benchmark.json) and [summary statistics](results/benchmark.csv) include fit time, prediction time, peak traced memory and iteration counts.

## How labels travel

Similar images exchange votes along strong edges. Degree scaling limits the influence of densely connected images. Each iteration restores part of the original evidence so the known digits continue to guide diffusion.

$$
d_{ij}^2=\sum_k(X_{ik}-X_{jk})^2,\quad W_{ij}=\exp(-\gamma d_{ij}^2)\ (i\ne j),\quad W_{ii}=0
$$

$$
D_{ii}=\sum_j W_{ij},\qquad S=D^{-1/2}WD^{-1/2}
$$

$$
Y_{ik}=\mathbf{1}[y_i=k],\quad F^{(0)}=Y,\quad F^{(t+1)}=\alpha SF^{(t)}+(1-\alpha)Y
$$

$$
\Delta_t=\sum_{i,k}|F^{(t+1)}_{ik}-F^{(t)}_{ik}|,\quad \hat y_i=\arg\max_k F_{ik}
$$

```text
Mask unrevealed labels with -1 and preserve the evaluation answers separately.
For each gamma, build the normalised graph once.
    Hide one seed per digit in each of five folds.
    Diffuse 40 labels and score the 10 withheld labels.
Rank by pooled accuracy, breaking ties by lower mean negative log probability.
Refit with 50 labels. Stop at change below 1e-6 or report failure at 1,000 steps.
Evaluate on the designated rows only.
```

The search uses `np.geomspace(0.001, 0.032, 11)` and α = 0.8. On seed 42 the transductive search chose the upper endpoint. The result is optimal only among the tested candidates. [Validation scores](results/tuning.json) · [Gamma](reports/figures/gamma.png) · [Alpha](reports/figures/alpha.png) · [Tolerance](reports/figures/tol.png) · [Iteration cap](reports/figures/limit.png) · [Convergence](reports/figures/convergence.png)

## Active learning

Can a learner choose useful labels without knowing the class balance? Each strategy starts from the same ten random pool indices per seed, then requests five labels per round. The oracle answers after selection. All strategies use fixed γ = 0.006.

![Active learning on the same held-out images](reports/figures/active.png)

| Selection at 50 labels | Three seeds | Ten seeds |
|---|---:|---:|
| Uniform random | 90.37 ± 2.38% | 88.69 ± 3.13% |
| Smallest top-two margin | 95.28 ± 0.79% | 94.50 ± 2.29% |
| Highest entropy | 88.89 ± 4.72% | 89.58 ± 4.50% |
| Farthest first | 91.48 ± 2.96% | 92.53 ± 2.50% |

Margin sampling led on both seed sets. Entropy trailed random on the original three and narrowly exceeded it on ten. On seed 1 entropy reached 80.00% versus 87.78% for random. Uncertain batches can contain redundant examples. The [query records](extended/results/active.json) allow that hypothesis to be investigated. The balanced experiment assumes access to a class-aware curator, so it answers a different question.

## Where it struggles

Seed 42 produced 57 errors after 69 iterations. The pairs 1/8 and 5/9 accounted for 11 errors each across both directions. Another 10 were between 8 and 9. [Per-class scores](reports/figures/classes.png) · [Row-normalised confusion](reports/figures/normalised.png)

![First twenty mistakes in dataset order, true to predicted](reports/figures/errors.png)

Dense construction costs $O(n^2d)$ time and diffusion costs $O(Tn^2c)$ for $T$ steps and $c$ classes. One square float64 matrix needs 24.64 MiB here. Quadratic storage limits scale. All tests use one small collection and a single held-out split. Next steps include sparse nearest-neighbour graphs, repeated outer splits and diversity-aware uncertainty batches.

## Reproduce on Windows

Run in PowerShell from the repository root with Python 3.12. The dataset ships with scikit-learn.

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
python main.py --quick            # single fixed-gamma fit
python main.py                    # seed 42, V1–V3 and sensitivity
python main.py --benchmark        # both settings, six budgets and tuned 50
python main.py --active-learning  # four acquisition policies
python main.py --all              # complete three-seed suite
python main.py --all --extended   # ten seeds with separate output
python -m pytest -q
```

If activation is disabled, substitute `.\.venv\Scripts\python.exe` for `python`. Runs overwrite the corresponding result files. Hardware-dependent timings will change.

## Explore the implementation

* [Source](src/labelless) contains the graph, solver, validation, metrics and experiment modules. [Tests](tests) check hand calculations, the analytical solution and independent scikit-learn predictions.
* [Figures](reports/figures) and [results](results) contain the original seed suite. [Extended results](extended/results) add seeds 0–6.
* [Mathematics](docs/mathematics.md) · [Methods and reproduction notes](docs/methodology.md) · [Limitations](docs/limitations.md) · [Interview questions](docs/interview.md)

## References

* Zhou, Bousquet, Lal, Weston and Schölkopf (2003). [Learning with Local and Global Consistency](https://proceedings.neurips.cc/paper/2003/hash/87682805257e619d49b8e0dfdc14affa-Abstract.html). The soft-clamped graph iteration used here.
* Zhu, Ghahramani and Lafferty (2003). [Semi-Supervised Learning Using Gaussian Fields and Harmonic Functions](https://pages.cs.wisc.edu/`jerryzhu/pub/zgl.pdf). A related graph formulation.
* Scikit-learn. [LabelSpreading implementation and parameter definitions](https://scikit-learn.org/stable/modules/generated/sklearn.semi_supervised.LabelSpreading.html).
