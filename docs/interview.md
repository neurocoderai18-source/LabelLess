# Fifteen interview questions

1. **How can 50 labels suffice?** The other images reveal which pixel patterns cluster together. Diffusion works when adjacent nodes usually share a digit.
2. **Where can that assumption fail?** A poorly written 9 can be closer to an 8 than to other 9s. Edges across classes spread the error.
3. **Why use squared distance?** The Gaussian uses squared distance directly. A Gram matrix computes it efficiently without taking square roots.
4. **Why remove self-edges?** A unit self-weight could dominate weak neighbour links. Restart separately preserves known evidence.
5. **Why scale both endpoints?** It limits the influence of hubs and keeps a symmetric operator with bounded eigenvalues.
6. **What does alpha do?** It discounts longer walks. With alpha zero no neighbour receives evidence, while near one convergence slows.
7. **How do you know the iteration is correct?** On a tiny graph I solve the fixed-point linear system and compare every score, then compare distributions with scikit-learn.
8. **What happens to isolated nodes?** Inverse degree is set to zero. An isolated hidden row receives no votes, so probability conversion rejects it.
9. **How was gamma selected?** Eleven candidates compete on the same five balanced folds. Accuracy ranks them and log loss breaks ties.
10. **Is using all images leakage?** Transduction explicitly assumes their features are available. The held-out experiment removes test rows before graph construction and tuning.
11. **How are new digits predicted?** I average normalised training distributions using Gaussian weights from each new point. No test-to-test edges are used.
12. **Why show macro F1?** It gives each class equal influence even if some digits are rare. Accuracy can conceal a weak class.
13. **Why can entropy lose to random?** A batch may contain near duplicates or ambiguous outliers. Unseen classes have zero initial evidence and uncertainty may miss them.
14. **Is balanced selection active learning?** It requires advance class information. The active experiment starts with random indices and queries labels only after selection.
15. **What would you change for a million samples?** Replace dense affinities with a sparse neighbour graph, measure connectivity and compare accuracy and resource usage on smaller subsets first.
