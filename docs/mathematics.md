# From pixels to predictions

## 1. Build the graph

Think of each image as one point, obtained by laying out its eight rows end to end. `dataset.data` returns $X$ with $n$ rows and $d=64$ columns. Here $n=1797$ for transduction or $1437$ for the training pool. Intensities stay in [0,16]. The class count $c$ is ten.

`graph.distances` computes an $n\times n$ matrix. The two expressions below are equal by expanding each square.

$$
d_{ij}^2=\sum_{k=1}^{d}(X_{ik}-X_{jk})^2
=\|x_i\|^2+\|x_j\|^2-2x_i^\top x_j
$$

For (1,2) and (4,6), the squared distance is $9+16=25$. A matrix multiply gives all dot products. Adding two vectors of squared norms avoids a three-dimensional array. Floating point cancellation can make a tiny negative value, so we clip at zero and reset the diagonal.

`graph.similarity` converts distance to a vote weight.

$$
W_{ij}=\begin{cases}\exp(-\gamma d_{ij}^2)&i\ne j\\0&i=j\end{cases}
$$

With $\gamma=\ln(2)/25$, our two points have weight 0.5. Doubling their **distance** quadruples the exponent magnitude and reduces the weight to 1/16. Small gamma links dissimilar digits. Large gamma concentrates the votes on near neighbours and can cause underflow. Rescaling pixels by a factor $b$ requires dividing gamma by $b^2$ to preserve weights. We remove self-votes because the restart term below already supplies each seed's own evidence.

`graph.normalise` sums each row and scales both endpoints of an edge.

$$
D_{ii}=\sum_j W_{ij},\qquad S=D^{-1/2}WD^{-1/2},\qquad S_{ij}=\frac{W_{ij}}{\sqrt{D_{ii}D_{jj}}}
$$

$W,D,S$ are conceptually $n\times n$. Only the $n$ diagonal entries of $D$ are stored. On a three-node path with both edges of weight 2 the degrees are (2,4,2). Each surviving edge becomes $2/\sqrt{8}=0.7071$. The middle row sums to 1.4142, so $S$ is **not** a probability matrix. Scaling reduces the influence of highly connected nodes and bounds the spectrum. An isolated node gets inverse degree zero. Its row stays zero and an unlabelled isolate cannot be classified from graph evidence.

## 2. Propagate evidence

`model.encode` translates each revealed digit into a row of the $n\times c$ seed matrix. A hidden label of −1 leaves the row empty. Indexing directly with −1 would silently put a vote in the last column.

$$
Y_{ik}=\mathbf{1}[y_i=k],\quad k=0,\ldots,9,\qquad F^{(0)}=Y
$$

`model.spread` keeps the same dimensions. Each column is a separate vote field over the graph.

$$
F^{(t+1)}=\alpha S F^{(t)}+(1-\alpha)Y
$$

The first term mixes neighbours. The second restores a fraction of the original observations every round. On the three-node path, label the left node 0 and the right node 1. With $\alpha=0.8$ the centre receives $(0.566,0.566)$ after one update. Each endpoint keeps 0.2 on its own class. The centre is genuinely ambiguous. NumPy chooses the first maximum on a tie.

$$
\Delta_t=\sum_{i,k}|F^{(t+1)}_{ik}-F^{(t)}_{ik}|,\qquad
\hat y_i=\arg\max_k F_{ik}
$$

Stop below $10^{-6}$ or raise after 1,000 updates. This is an absolute sum, so the same tolerance can imply different per-entry precision on a larger dataset.

### Why it converges

On nodes with positive degree, $S$ is similar to the row-stochastic matrix $D^{-1}W$ via multiplication by $D^{1/2}$ and its inverse. A row-stochastic matrix averages entries, so no eigenvalue has magnitude above one. Symmetry gives $\|S\|_2\le1$. Isolates add zero eigenvalues. The error therefore shrinks in Frobenius norm by at least the factor bound $\|E_{t+1}\|_F\le\alpha\|E_t\|_F$ for $0<\alpha<1$. Individual entrywise changes need not decrease at every step.

At equilibrium, move the diffusion term to the left.

$$
(I-\alpha S)F^*=(1-\alpha)Y,\qquad
F^*=(1-\alpha)\sum_{k=0}^{\infty}\alpha^k S^kY
$$

Each power aggregates walks of length $k$. Higher alpha retains longer walks and typically needs more iterations. In `test_fixed_point`, `np.linalg.solve` checks this equation directly without forming an inverse.

## 3. Validate and generalise

`model.probabilities` divides each row by its sum. The scores are relative evidence, with no guarantee of probability calibration. A zero row raises an error. `optimisation.loss` penalises confident mistakes across the validation rows $V$.

$$
P_{ik}=\frac{F_{ik}}{\sum_j F_{ij}},\qquad
L=-\frac{1}{|V|}\sum_{i\in V}\ln\max(P_{i,y_i},10^{-15})
$$

A true-class probability of 0.9 costs 0.105 while 0.1 costs 2.303. The floor keeps the logarithm finite. Validation first maximises correct classifications, then minimises this loss.

Transduction predicts rows already present during diffusion. For $m$ new points, `model.extend` forms an $m\times n$ matrix and returns an $m\times c$ estimate without updating the graph.

$$
K_{ai}=\exp(-\gamma\|z_a-x_i\|^2),\qquad
P_{\rm new}(a,k)=\frac{\sum_i K_{ai}P_{ik}}{\sum_i K_{ai}}
$$

Subtracting the nearest squared distance in each row multiplies all its weights by the same factor, which cancels. With weights (3,1) and rows (1,0), (0,1), the output is (0.75,0.25).

## 4. Score mistakes and ask for labels

`metrics.report` adds one to $C_{ij}$ for true class $i$ and prediction $j$. Let $s_i$ be row sum, $q_i$ column sum and $t_i=C_{ii}$.

$$
A=\frac{\sum_i t_i}{\sum_i s_i},\quad
p_i=\frac{t_i}{q_i},\quad r_i=\frac{t_i}{s_i},\quad
F1_i=\frac{2p_ir_i}{p_i+r_i}
$$

With 8 correct of 10 actual and 16 predicted positives, precision is 0.5, recall is 0.8 and F1 is 0.615. Undefined ratios count as zero. Macro means give every digit weight 1/10. Weighted means use $s_i/\sum_j s_j$. Pair counts sum the two off-diagonal directions.

`active_learning.query` restricts candidates to the unqueried pool. Random draws uniformly without replacement. Margin minimises the gap between the largest and second-largest scores. Entropy maximises uncertainty over all classes. Diversity maximises distance to the nearest chosen example in set $B$.

$$
M_i=P_{i,(1)}-P_{i,(2)},\quad H_i=-\sum_k P_{ik}\ln P_{ik},\quad R_i=\min_{j\in B}d_{ij}^2
$$

Use $0\ln0=0$. For (0.51,0.49) the margin is 0.02 and entropy is about 0.693 nats. Diversity adds each selection to $B$ immediately, while the two uncertainty methods rank a batch from one fit. Only after selection does the oracle reveal answers.

## 5. Cost

Building distances costs $O(n^2d)$, diffusion $O(Tn^2c)$ for $T$ iterations, and storage $O(n^2+nc+nd)$. One float64 square array here costs $1797^2\cdot8/2^{20}=24.64$ MiB. Holding multiple arrays increases the peak. Extension costs $O(mn(d+c))$ time and $O(mn+mc)$ extra space for the kernel and outputs, plus normalised training scores. Five folds and eleven candidates require 55 fits per seed and setting. Direct dense solving costs cubic time in $n$.

[Practise with 15 interview questions](interview.md)
