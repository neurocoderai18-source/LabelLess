# Experiment protocol

## Sampling and separation

The generator is NumPy default_rng. For each budget and seed, draw without replacement within each class in digit order. Retain selection order for validation columns. Recreate the generator at each budget, so the sets need not be nested. Each classifier gets the same indices at a given budget. The logistic baseline sees only revealed rows, using raw features and default L2 logistic regression with a 2,000-step cap.

For transduction, use the entire feature matrix. For held-out runs, split before sampling. Validation receives only masked labels, builds five folds from the 50 known indices and leaves validation features available in the training graph. It never sees held-out features. Only gamma is selected. Alpha, tolerance and iteration cap sweeps are one-at-a-time diagnostics at the selected seed-42 transductive gamma. Unconverged folds invalidate a cap and produce a null score.

The active experiment fixes gamma in advance. Draw ten random indices without balancing. The random policy starts a fresh generator with the same seed and samples from the shrinking unknown pool. Margin and entropy break ties by pool order. Farthest first uses squared Euclidean distance. Test accuracy is logged at every budget and never enters acquisition or stopping. JSON query indices are relative to the training pool.

## Reading results

CSV rows summarise individual JSON records. Accuracy is a fraction and SD uses divisor N. The ten-seed set includes the original three. The full logistic baseline does not depend on label seed and runs once. Times use a monotonic performance counter with two numerical threads requested. Fit includes graph construction and excludes cross-validation. Transductive prediction means extracting labels from an already fitted graph, while held-out prediction includes computing new weights. Scikit-learn computes transductive labels inside fit. Peak MiB from tracemalloc spans fit and prediction, excludes preloaded data and may miss native allocations. System load, concurrent experiments and tracing overhead affect timings.

[Fit time](../reports/figures/runtime.png) · [Prediction time](../reports/figures/prediction.png) · [Memory](../reports/figures/memory.png) · [Seed variation](../reports/figures/seeds.png)

## Historical comparison

The original single-file V3 and the refactor both reached 1,690/1,747 at gamma 0.032 after 69 updates. Replaying 0.001 gave 1,377 correct (78.82%) and 0.006 gave 94.22%. The three-seed tuned means and SDs, held-out logistic regression and full reference reproduced to the reported precision.

The transductive logistic baseline was 84.72% against 84.70% historically. Reordering training rows gave the same default result. Reducing solver tolerance to 1e-6 moved the mean to about 84.66–84.68% depending on order. This demonstrates numerical sensitivity but does not establish the historical cause. The published runs keep the default tolerance.

At 50 labels, historical active accuracies were 88.70%, 92.41%, 80.74% and 91.48% for random, margin, entropy and diversity respectively. Current three-seed values were 90.37%, 95.28%, 88.89% and 91.48%. The original source had no active-learning implementation or query logs. Gamma, batch size and random stream handling can change entire query sequences. There is insufficient evidence to attribute the differences to one cause.
