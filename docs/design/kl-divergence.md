---
type: design
kind: method
status: tentative
updated: 2026-12-03
sources:
  - "Gilpin 2026"
  - "Hess et al. 2023"
  - "plans/2026-12-03-evaluation.md"
---

# The Gaussian-mixture KL divergence

`gaussian_mixture_kl_divergence` in `src/neighborwatch/metrics/measure_distances.py`
estimates the Kullback-Leibler (KL) divergence between two samples of states, as the
function `estimate_kl_divergence` of dysts does, with an explicit PRNG key and with the
densities in the log domain. The evaluation of a run (unit 5 of
`plans/2026-12-03-evaluation.md`, decision 10.10) compares the states of a long run of
the true system with those of the model through it.

## 1. The problem

The estimator compares two samples of states, `p` and `q`, each a set of points in the
same space. Each sample becomes a probability density by placing an isotropic Gaussian
of a fixed variance at each of its points, and the result is the KL divergence of the
density of `q` from that of `p`, estimated by Monte Carlo.

The conventions are fixed here for the rest of the document.

- The samples are $p = \lbrace x_1, \dots, x_N \rbrace$ and $q = \lbrace y_1, \dots, y_M \rbrace$, points of dimension $d$, one point per row of an array of shape `[points, dim]`.
- The parameter `variance` is the variance $v$ of each Gaussian component, not its standard deviation: the covariance of every component is $v I$ [cited via Gilpin 2026].
- The divergence is in nats, through the natural logarithm.
- The states are in the coordinates in which the model is trained, that is standardized by the training view; with decision 10.10 the evaluation uses $v = 1$ there and 1000 samples. These two values are settings of the metric of unit 5, not defaults of the function, which has none.
- The parameter `floor` is a density, in the units of a density of the training coordinates, below which the density of `q` is not allowed to fall.

The accuracy is that of a Monte Carlo mean: the standard error falls as one over the
square root of the number of samples (§4).

## 2. What exists

The estimator is a port of one function of dysts, read at commit
`ee0a0e04a4a577773eb59f2e561e50950dead9c1` (2026-11-09), in the file `dysts/metrics.py`,
lines 639 to 764 [cited: Gilpin 2026]. The two parts of that file that decide the number
are these.

- **The class `GaussianMixture`** (lines 639 to 701) takes the means and a covariance. A scalar covariance is multiplied by the identity of the dimension, one copy per component, and each component is a `scipy.stats.multivariate_normal` with `cov=` that matrix, so a scalar is the variance. With no weights given, the weights are uniform. Its density is the weighted sum of the component densities, and `sample` draws a component index with `np.random.choice` and then one point of that component with `rvs`, with no seed [cited: Gilpin 2026].
- **The function `estimate_kl_divergence(true_orbit, generated_orbit, n_samples=1000, sigma_scale=1.0, eps=1e-10)`** (lines 704 to 764) builds one mixture per orbit with the scalar `sigma_scale`, draws `n_samples` points from the mixture of the true orbit, evaluates both mixture densities there, raises the density of the generated orbit to at least `eps` with `np.maximum`, and returns the mean of `np.log(p_vals / q_vals)`. With `sigma_scale=None` it estimates a variance per point from ten neighbors instead [cited: Gilpin 2026].

The docstring of `estimate_kl_divergence` names its reference as Hess et al. 2023, the
ICML paper on generalized teacher forcing [cited via Gilpin 2026]. That paper was not
read for this document, so nothing here claims what it says about the estimator.

Two other routes to a divergence between two samples exist, and neither replaces this
one.

- **A closed form between Gaussians fitted to each sample** is exact for the fitted Gaussians, but it sees only the mean and the covariance of an attractor, and two attractors with equal moments get divergence 0 [deduced].
- **A histogram over a grid of cells** needs a number of cells that grows as a power of $d$ and gives an infinite divergence on an empty cell of `q` unless it is regularized [deduced].

The Gaussian mixture is a kernel density estimate with a fixed bandwidth: it is defined
in any dimension, and its cost is linear in each sample size (§3.4). The repository
already has the Sinkhorn divergence and the maximum mean discrepancy in the same module,
and the KL divergence is added beside them because a reviewer of the NeurIPS round asked
for it (decision 10.10).

## 3. The method

The function runs four stages, in this order.

### 3.1 Drawing points from the mixture of `p`

The density of `p` is the mixture of $N$ Gaussians of uniform weight:

$$
\hat p(x) = \frac{1}{N} \sum_{j=1}^{N} \mathcal{N}(x ; x_j, v I).
$$

A point of $\hat p$ is drawn in two steps, which together give that distribution. A
component index $j$ is drawn uniformly from $\lbrace 1, \dots, N \rbrace$ by
`jax.random.randint`, and the point is $z = x_j + \sqrt{v} \xi$ with $\xi$ a standard
normal vector of dimension $d$ from `jax.random.normal`. The key is split into one key
for the indices and one for the normal vectors, and $S$ points are drawn, where $S$ is
`num_samples`. dysts draws from the same distribution through `np.random.choice` and
`rvs`, so the two functions agree in distribution and not draw by draw.

### 3.2 Evaluating the two log densities

The logarithm of the mixture density at a point $z$ is evaluated with `logsumexp` over
the components:

$$
\log \hat p(z) = \underset{j}{\operatorname{logsumexp}} \left( - \frac{\lVert z - x_j \rVert^2}{2 v} \right) - \log N - \frac{d}{2} \log (2 \pi v),
$$

and $\log \hat q(z)$ is the same expression over the points $y_k$ of `q`, with $M$ in
place of $N$. The squared distance is formed from the difference $z - x_j$, not from
the expansion through inner products, which loses digits to cancellation far from the
origin. dysts evaluates the densities themselves, which underflow to 0 in double
precision once $\lVert z - x_j \rVert^2 / (2 v)$ exceeds about 745 for every component;
the log domain keeps them finite at every distance.

### 3.3 Flooring the density of `q`

dysts raises the density of `q` to at least `eps`. In the log domain the same operation
is

$$
\log \tilde q(z) = \max \left( \log \hat q(z), \log f \right),
$$

with $f$ the `floor`. Since the logarithm is increasing, this equals the logarithm of
the floored density, so the floor acts as in dysts [deduced] [unconfirmed]. The density
of `p` is not floored, as in dysts: at a point drawn from $\hat p$ it is at least the
density of the component that the point was drawn from, which is positive.

### 3.4 Averaging the log ratio

The estimate is the mean of the log ratio over the $S$ points:

$$
\widehat{D} = \frac{1}{S} \sum_{s=1}^{S} \left( \log \hat p(z_s) - \log \tilde q(z_s) \right).
$$

The points are processed one at a time with `jax.lax.map`, so that the memory is that
of one point against both samples, $O((N + M) d)$, and never that of all points
against a sample, $O(S N d)$. The time is $O(S (N + M) d)$: for $S = 1000$ and two
samples of $10^5$ points in three dimensions, that is about $6 \times 10^8$
multiply-adds.

The public API is one function with no default argument (rule R12 of
`docs/coding-standards.md` for the key):

```python
gaussian_mixture_kl_divergence(p, q, key, *, num_samples, variance, floor)
```

`num_samples` sets a shape, so a caller that jits the function marks it static; the
function carries no jit of its own, because the metric of unit 5 is where the host
calls in (`.claude/rules/python.md`).

## 4. Exact and approximated

The densities $\hat p$ and $\hat q$ are evaluated exactly up to double-precision
rounding, at every distance, since the log domain does not underflow. Three
approximations remain.

- **The Monte Carlo mean.** $\widehat{D}$ is an unbiased estimate of the expectation of the floored log ratio under $\hat p$. Its standard error is $\sigma / \sqrt{S}$, with $\sigma$ the standard deviation of the log ratio under $\hat p$. For two single points at the distance $\delta$, the log ratio is $(\delta^2 + 2 \sqrt{v} \xi^{\top} (a - b)) / (2 v)$ and $\sigma = \delta / \sqrt{v}$ [deduced].
- **The floor.** The floored log ratio is at most the true one at every point, so the floor can only lower the estimate. It changes the estimate only at points where $\hat q < f$. For $f = 10^{-10}$ and $v = 1$ in three dimensions, a single Gaussian falls below the floor at about 6.4 standard deviations from its center, and a mixture of $M$ points of weight $1 / M$ falls below it closer to its points [deduced].
- **The smoothing.** $\widehat{D}$ estimates the divergence between the two mixtures, not between the distributions that the samples were drawn from. A variance of 1 in the training coordinates is one standard deviation of every coordinate of the training data, so the mixtures resolve the large-scale shape of an attractor and not its fine structure [deduced].

## 5. Oracles

Each oracle below is an independent route to the number, and each is a test of
`tests/test_metrics_distances.py`.

| Oracle | Tolerance | Entry of `tests/helpers.py` | Test |
|---|---|---|---|
| For `p` a single point $a$ and `q` a single point $b$, the divergence of the two Gaussians is $\lVert a - b \rVert^2 / (2 v)$ [deduced]. The estimate from 20,000 samples agrees within four standard errors, the standard error computed in the test from 20,000 log ratios of its own draws, written out as $(\lVert z - b \rVert^2 - \lVert z - a \rVert^2) / (2 v)$. A variance of 0.7 tells the variance apart from the standard deviation. | 4 standard errors | `kl_sampling_sigmas` | `test_kl_divergence_of_two_points_matches_the_closed_form` |
| The divergence of a sample with itself is 0, since both log densities are computed from the same points. | 1e-12 | `kl_self` | `test_kl_divergence_of_a_sample_with_itself_is_zero` |
| Two calls with one key agree exactly, and two keys give different estimates. | exact | none | `test_kl_divergence_is_a_function_of_the_key` |
| For two single points 1000 apart in every coordinate, $\log \hat q$ is about $-1.5 \times 10^6$ and the floor holds at every point, so the estimate is the mean of $\log \hat p$ minus $\log f$. Its expectation is $- d (\log (2 \pi v) + 1) / 2 - \log f$, since $\log \hat p(z)$ is a constant minus half a chi-squared variable of $d$ degrees of freedom, with standard deviation $\sqrt{d / 2}$ [deduced]. The estimate from 1000 samples is finite and agrees within four standard errors. | 4 standard errors | `kl_sampling_sigmas` | `test_floor_bounds_the_divergence_of_samples_far_apart` |

Four standard errors give a two-sided false alarm of about $6 \times 10^{-5}$ for each
draw; the keys are fixed, so a test that passes keeps passing.

## 6. Limits

- **No variance per point.** The route of dysts with `sigma_scale=None`, which estimates a variance for each point from its ten neighbors, is not ported; nothing in decision 10.10 asks for it.
- **No weights.** Every component has the weight one over the sample size, as in `estimate_kl_divergence`.
- **No gradient is promised.** The function is an evaluation metric; it is differentiable in `p` and `q` as JAX code, but no test pins a gradient.
- **The choice of the variance is the metric's.** The variance of 1.0 and the 1000 samples of decision 10.10 are settings of the metric of unit 5 (`plans/2026-12-03-evaluation.md` § 6.5).
