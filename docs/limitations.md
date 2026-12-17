# Limits of the evidence

* A balanced seed set uses class knowledge. An annotator cannot usually guarantee five examples per class before inspecting the pool.
* Seed variation measures sensitivity to label draws on a shared dataset. The test observations are reused, so these SDs are neither confidence intervals nor estimates of variation across populations.
* The 360-image set comes from the same collection. Generalisation to different writers, scanners or image scales needs a separate evaluation. Freeze preprocessing and tuning before evaluating an external collection.
* Raw intensity distance is sensitive to shifts and rotation. Dense edges can connect different digits. Sparse graphs may help but can also create unreachable components.
* The kernel grid is finite. Small validation sets produce ties, and selecting the best of eleven trials can overfit those labels. Only the outer measurements support performance claims.
* Active sampling assumes error-free, equally costly annotations. Entropy and margin operate on uncalibrated scores. A class absent from the seeds has no direct evidence until it is queried.
* Forty additional labels in batches of five allow only eight decisions. Test smaller batches and diversity constraints under equal budgets, with paired comparisons across multiple outer splits.
