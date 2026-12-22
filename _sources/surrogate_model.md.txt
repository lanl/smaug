# The Surrogate Model: How SMAUG's Bayesian Optimization Works

## Overview

SMAUG optimizes expensive simulations with **Bayesian optimization (BO)**. Because each
simulation may take hours to days, SMAUG does not optimize the simulation directly. Instead it
fits a cheap probabilistic **surrogate model** -- a Gaussian Process (GP) -- to the
observations collected so far, and then chooses the next simulation to run by maximizing an
**acquisition function** defined on that surrogate.

This page documents, concretely and mathematically, *what* surrogate SMAUG currently builds,
*what assumptions are baked into it*, and *how those assumptions mechanistically shape which
parameters get explored next*. It is intended for computational scientists who want to
understand -- and eventually tune -- the optimizer's behavior, not just use it as a black box.

:::{note}
The specific defaults quoted below (kernel type, priors, their parameters) are inherited from
**BoTorch/GPyTorch** and are **version-dependent**. The values here were verified against
**botorch 0.18.1 / gpytorch 1.15.2**. The *mechanisms* described are stable across versions;
the exact numbers may drift as those libraries evolve. Where a number matters, it is derived
from a formula so you can recompute it for your installed version.
:::

The implementation lives entirely in
`src/smaug/agents/async_simoptagent.py`, principally in `_build_train_data`, `_fit_model`, and
`_propose_one`.

---

## The optimization loop, at a glance

Each orchestration tick does the following (see {doc}`architecture`):

1. Collect newly completed trials and their scalar metrics.
2. Build training data $(X, y)$ from all successful trials.
3. Fit a GP surrogate to $(X, y)$.
4. Maximize the acquisition function over the search space to propose the next point(s).
5. Submit the proposed simulation(s), keeping the concurrency pool full.

Steps 2--4 are where the modeling assumptions live, and they are the subject of this page.

---

## Step 1: The search space -- inputs are normalized, outputs are standardized

Before any GP is fit, SMAUG transforms both the parameters and the objective.

### Inputs: normalized to the unit hypercube

Every tunable parameter is linearly mapped into $[0, 1]$ by `_SpaceCodec` so that the GP
always operates in the normalized cube $[0, 1]^d$, where $d$ is the number of parameters:

- **real** $x = (v - \text{low}) / (\text{high} - \text{low})$
- **int** analogous, using the integer bounds
- **categorical** encoded as index $/ (\text{n\_choices} - 1)$

Points are also clamped away from the exact boundary by $\varepsilon = 10^{-6}$, and exact
duplicate inputs are merged (their objective values averaged).

### Outputs: standardized

The scalar metric $y$ is standardized to approximately zero mean and unit standard deviation
before fitting:

$$
y \leftarrow \frac{y - \operatorname{mean}(y)}{\operatorname{std}(y)} .
$$

Minimization problems are handled by negating the metric so the optimizer always maximizes
internally.

:::{important}
**Assumption 1 -- comparable, normalized axes.** Because inputs are normalized, a "distance" of
$0.1$ means the same thing (10% of the parameter's range) in *every* dimension. This is what
makes a *single shared prior* on the model's lengthscales (below) meaningful. It also means all
lengthscales quoted in this document are **fractions of a parameter's full range**, not physical
units.

**What SMAUG does *not* do:** it normalizes the *space* in which lengthscales live, but it does
**not** itself set or constrain those lengthscales -- it delegates entirely to the surrogate's
defaults (see Step 2).
:::

---

## Step 2: The Gaussian Process surrogate

SMAUG places a GP prior on the (standardized) objective,
$f \sim \mathcal{GP}(m, k)$, and assumes noisy observations
$y = f(x) + \varepsilon$, with $\varepsilon \sim \mathcal{N}(0, \sigma^2)$.

Fitting the model means choosing the kernel hyperparameters and noise variance by maximizing
the (log) marginal likelihood -- an empirical-Bayes / MAP step performed by GPyTorch. SMAUG
constructs the model with BoTorch's `SingleTaskGP` and **does not override the kernel, priors,
or mean**, so all of those come from BoTorch defaults.

### The kernel and the lengthscale

The covariance function (kernel) is where the crucial hyperparameters -- the **lengthscales**
-- live. Define the anisotropic scaled distance between two points $x, x' \in [0,1]^d$:

$$
r(x, x') = \sqrt{\sum_{i=1}^{d} \frac{(x_i - x'_i)^2}{\ell_i^2}} ,
$$

where $\ell = (\ell_1, \dots, \ell_d)$ are the **lengthscales**, one per input dimension. The
lengthscale $\ell_i$ is the distance -- as a fraction of parameter $i$'s range -- over which the
objective's values become effectively uncorrelated along that axis.

The current BoTorch default kernel is the **RBF (squared-exponential)** kernel:

$$
k_{\text{RBF}}(x, x') = \sigma_f^2 \, \exp\!\left(-\tfrac{1}{2}\, r(x, x')^2\right) .
$$

For reference, the **Matérn-5/2** kernel (a common alternative, and BoTorch's default in older
versions) is:

$$
k_{5/2}(x, x') = \sigma_f^2 \left(1 + \sqrt{5}\,r + \tfrac{5}{3} r^2\right)
                 \exp\!\left(-\sqrt{5}\,r\right) .
$$

Here $\sigma_f^2$ is the **outputscale**. (In the current default, `SingleTaskGP` uses a bare
`RBFKernel` with no `ScaleKernel` wrapper, since it standardizes $y$ internally; older versions
wrapped the kernel in a `ScaleKernel` carrying $\sigma_f^2$.)

:::{important}
**Assumption 2 -- ARD (per-dimension) lengthscales, learned from data.** The kernel is
**ARD**: $\ell$ is a *vector*, one learned lengthscale per parameter. The model can therefore
decide that some parameters matter more than others -- a small $\ell_i$ means "the objective
changes quickly along axis $i$" (influential), a large $\ell_i$ means "the objective barely
depends on axis $i$" (nearly ignored). The lengthscales are **learned** (MAP), not fixed.
:::

### The priors on the hyperparameters

The lengthscales are learned, but softly regularized by a prior. As of botorch 0.18.1 the
default is a **log-normal** prior applied *identically* to every dimension:

$$
\log \ell_i \sim \mathcal{N}(\mu_\ell, \, s_\ell^2),
\qquad
\mu_\ell = \sqrt{2} + \tfrac{1}{2}\ln d,
\qquad
s_\ell = \sqrt{3} .
$$

The observation noise has its own log-normal prior, $\log \sigma^2 \sim \mathcal{N}(-4, 1)$.

:::{important}
**Assumption 3 -- an isotropic but dimension-scaled lengthscale prior.** The prior is
*isotropic* in the sense that the same distribution is placed on every $\ell_i$ (the fitted
values still differ per dimension -- that is ARD). It is also **dimension-scaled**: $\mu_\ell$
grows with $d$, so the prior's central lengthscale grows like $\sqrt{d}$:

$$
\text{median}(\ell_i) = e^{\mu_\ell} = e^{\sqrt 2}\sqrt{d} \approx 4.11\sqrt{d},
\qquad
\text{mode}(\ell_i) = e^{\mu_\ell - s_\ell^2} \approx 0.205\sqrt{d}.
$$

**Why this default exists.** In high dimensions, random points in $[0,1]^d$ spread out --
typical pairwise distances grow like $\sqrt{d/6}$. A prior centered on small lengthscales would
then make *every* pair of points look uncorrelated, and the GP would fail to generalize. Scaling
the prior lengthscale up with $\sqrt{d}$ keeps the scaled distances $r$ in a useful range. This
default comes from Hvarfner et al., *"Vanilla Bayesian Optimization Performs Great in High
Dimensions"* (2024).

**The catch (a real assumption to be aware of).** On normalized $[0,1]$ inputs, a *median*
lengthscale of $\approx 4.11\sqrt d$ is **several times the full width of the domain**. This
encodes a strong prior belief that the objective is **smooth and slowly varying across the whole
range**. That is often helpful -- and especially so in high $d$ -- but for **low-dimensional**
problems, or objectives with **sharp features / localized optima**, it biases the model toward
oversmoothing. Because the prior dominates the fit when data is scarce (early in a run), this
bias is strongest exactly when you have the fewest points.
:::

### The observation noise: modeling vs. numerical conditioning

`_fit_model` also imposes a **noise floor** and an initial noise level on the GP likelihood
(historically a `GaussianLikelihood` with a `GreaterThan(1e-4)` constraint and an initial noise
of $10^{-3}$), and wraps fitting in a Cholesky-jitter context.

It is essential to distinguish two *different* roles this "noise" plays:

1. **Observation noise** ($\sigma^2$) -- a *modeling* statement: "repeated evaluations of the
   same $x$ would differ by about this much."
2. **Numerical jitter** -- a purely *computational* device added to the diagonal so the kernel
   matrix stays positive-definite and the Cholesky factorization succeeds.

:::{warning}
**Assumption 4 -- a smoothing (non-interpolating) GP.** Any non-zero $\sigma^2$ makes the GP a
*smoother*, not an interpolant: its posterior mean at an observed point is **not** equal to the
observed value; it is shrunk. This has two consequences worth understanding:

- **Precision near the optimum.** Because $y$ is standardized, a noise floor of, say, $10^{-4}$
  is $10^{-4}$ in *units of the metric's standard deviation*. If your simulation is nearly
  deterministic (e.g. reproducible to $\sim 10^{-8}$), a noise floor much larger than that will
  smooth away real differences between good candidates late in a run.
- **It is often compensating for conditioning, not modeling noise.** In BO the acquisition keeps
  proposing points near the current best, so the training inputs cluster. Near-duplicate points
  (and large fitted lengthscales -- Assumption 3) make rows of the kernel matrix nearly
  identical, so its condition number explodes and Cholesky fails. Raising $\sigma^2$ "fixes" this
  by inflating the diagonal -- but that is a **regularizer masquerading as a noise model**. The
  more targeted fixes are numerical (Cholesky jitter, which does *not* smooth the posterior),
  structural (a tighter/upper-bounded lengthscale prior), or geometric (merging near-duplicate
  inputs).
:::

---

## Step 3: The acquisition function -- qLogNoisyExpectedImprovement

Given the fitted GP, SMAUG proposes the next point by maximizing
**`qLogNoisyExpectedImprovement`** (qLogNEI) over $[0,1]^d$ using multi-start optimization
(`optimize_acqf` with random restarts).

### The GP posterior is the only thing the acquisition sees

For a candidate $x$, the GP posterior is Gaussian with

$$
\mu(x) = k_*(x)^\top (K + \sigma^2 I)^{-1} y,
\qquad
s^2(x) = k(x,x) - k_*(x)^\top (K + \sigma^2 I)^{-1} k_*(x),
$$

where $K_{ab} = k(x_a, x_b)$ over the training inputs and $k_*(x)$ is the vector of kernel
values between $x$ and each training point. **Every dependence on the kernel and lengthscales
enters here**, through $k_*(x)$ and $K$. The acquisition function itself contains no
lengthscale -- it is a functional of $\mu(x)$ and $s(x)$.

The mechanism, in one sentence: **the lengthscale sets the distance over which the model stays
confident** ($s(x)$ small), and hence the distance over which it becomes uncertain ($s(x)$
large).

### What qLogNEI computes

Expected Improvement rewards a candidate for the improvement it is expected to make over the
current best. The **noisy** variant does not use a fixed "best value"; it treats the incumbent
as uncertain and marginalizes over the posterior at the observed points:

$$
\text{qNEI}(x) = \mathbb{E}\!\left[\max\!\big(0,\; f(x) - f^\star\big)\right],
$$

where both $f(x)$ and the incumbent $f^\star$ are drawn from the *same* GP posterior sample.
BoTorch estimates this by Monte Carlo. Using the reparameterization, a posterior sample at $x$
is

$$
\tilde f(x) = \mu(x) + s(x)\,\xi, \qquad \xi \sim \mathcal{N}(0,1),
$$

(drawn jointly, and correlated, with samples at the baseline points). The `qLog` variant
replaces the hard $\max(0,\cdot)$ and the batch $\max$ with smooth softplus/logsumexp surrogates
for numerical stability, but estimates the same quantity.

:::{important}
**Assumption 5 -- a posterior-based (noisy) incumbent.** qLogNEI's baseline $f^\star$ is a
posterior quantity, **not** $\max_j y_j$. This is the *right* choice given Assumption 4: since
the GP smooths the data, the posterior mean at your best observed point is not the observed
value, so a fixed incumbent drawn from raw observations would be **inconsistent with the model**.
This is also why the acquisition choice and the noise model are *coupled*: pairing plain
Expected Improvement (which needs a fixed $f^\star = \max_j y_j$) with a smoothing GP would be an
inconsistent combination.
:::

### How lengthscale mechanistically shapes exploration vs. exploitation

Read the sample $\tilde f(x) = \mu(x) + s(x)\xi$ through the improvement $\max(0, \tilde f(x) -
\tilde f^\star)$:

- The **$\mu(x)$ term drives exploitation** -- candidates near high-mean (known-good) regions
  score well.
- The **$s(x)$ term drives exploration** -- even where $\mu(x)$ is mediocre, large $s(x)$ lets
  the upper tail of $\tilde f(x)$ exceed the incumbent, and $\max(0,\cdot)$ keeps only those
  favorable excursions. The exploration bonus scales with $s(x)$.

Now vary the lengthscale (Assumptions 2--3 made concrete):

**Large $\ell$** (the smooth / high-$d$-default regime):

- $s(x)$ stays small over wide regions -> the exploration term is muted -> EI is dominated by
  $\mu(x)$ -> **more exploitation / more local** search, clustering near the incumbent.
- The acquisition surface is broad and gentle, so `optimize_acqf` has an easy landscape.
- Exploration, when it happens, is coarse and global (only far from all data).
- The near-collinear kernel matrix (Assumption 4) makes fitting numerically fragile.

**Small $\ell$** (jagged regime):

- $s(x)$ rises quickly away from any observed point -> the exploration term is large in the gaps
  between samples -> **more exploration**.
- $\mu(x)$ reverts to the prior fast -> less credit extrapolated from good points.
- The acquisition surface becomes **spiky and multimodal** (an uncertainty bump between every
  pair of points) -> `optimize_acqf` genuinely needs its multi-restart budget to avoid poor
  local maxima. This is the concrete link between the *model* and the acquisition *solver*
  settings.

**Anisotropy (ARD).** Because $\ell$ is a vector, this happens per-dimension: a parameter with
large $\ell_i$ contributes little to $r$, so the acquisition becomes nearly flat along that axis
(the optimizer effectively stops exploring that parameter), while parameters with small $\ell_i$
are where the search concentrates. **The fitted lengthscale vector literally decides which
parameters qLogNEI bothers to explore.**

### The dependency chain

```text
lengthscale  ell  (per-dimension)
      |   enters   k(x,x') = sigma_f^2 * exp(-1/2 * sum_i (x_i - x'_i)^2 / ell_i^2)
      v
   k_*(x), K            -- large ell -> K ill-conditioned (Cholesky / noise-floor issue)
      |
      v
   mu(x)  and  s(x)     -- large ell -> s(x) small over wide range
      |         |          small ell -> s(x) grows fast away from data
 exploitation  exploration
      |         |
      v         v
  f~(x) = mu(x) + s(x)*xi ,   f~*  (noisy incumbent; also ell- and sigma^2-dependent)
      |
      v
  qLogNEI  =  smoothed  E[ max(0, f~(x) - f~*) ]
      |
      v
  optimize_acqf over [0,1]^d  -- small ell -> spiky, multimodal surface -> needs restarts
```

---

## Summary of assumptions

| # | Assumption | Where it lives | Why it matters |
|---|------------|----------------|----------------|
| 1 | Inputs normalized to $[0,1]^d$; outputs standardized | `_build_train_data`, `_SpaceCodec` | Makes lengthscales comparable across axes and interpretable as fractions of range. SMAUG does not itself set lengthscales. |
| 2 | ARD kernel: one **learned** lengthscale per parameter | BoTorch `SingleTaskGP` default | Lets the model weight parameters differently; decides which axes get explored. |
| 3 | Isotropic, **dimension-scaled** log-normal lengthscale prior (median $\approx 4.11\sqrt d$) | BoTorch default prior | Encodes a smoothness bias; helpful in high $d$, but can oversmooth low-$d$ / sharply-featured objectives, especially early. |
| 4 | Small non-zero noise floor -> **smoothing (non-interpolating) GP** | `_fit_model` likelihood | Blunts precision near the optimum; often compensating for conditioning rather than modeling true noise. |
| 5 | qLogNEI with a **posterior-based (noisy) incumbent** | `_propose_one` | The correct acquisition *given* a smoothing GP; couples the acquisition choice to the noise model. |

---

## Practical implications

- **The optimizer's explore/exploit balance is now tunable through the lengthscale prior** --
  it still emerges from the kernel, the (learned, prior-regularized) lengthscales, the noise
  model, and the acquisition interacting through the posterior $\mu(x)$ and $s(x)$, but the
  **lengthscale prior** (`optimizer.model.lengthscale_prior`) is the single highest-leverage,
  interpretable lever. See "Tuning the lengthscale prior" below.
- **If runs feel too exploitative / too local**, the culprit is often *large fitted lengthscales*
  (Assumption 3's smoothness bias), not the acquisition function. Shorten the prior lengthscale
  (`median`) or hold it more tightly (`confidence`) to inject more exploration.
- **If GP fitting is numerically unstable** ("not p.d." / Cholesky errors), the root cause is
  usually *conditioning from clustered points and large lengthscales* (Assumption 4), which is
  better addressed with jitter (`optimizer.model.cholesky_jitter`), near-duplicate merging, or a
  tighter lengthscale prior than by raising the observation-noise floor.
- **If your simulation is effectively deterministic** and you care about resolving small
  differences near the optimum, be aware that the default smoothing GP + noisy-incumbent
  acquisition is a deliberate, coherent pairing -- and SMAUG commits to it. To trust exact
  values more, *lower* the observation `noise_floor` on this same qLogNEI path rather than
  switching acquisition functions; SMAUG does **not** expose an interpolating-GP / plain-EI
  alternative (see "A deliberately reduced design space").

---

## Tuning the lengthscale prior

The lengthscale prior is exposed under the run-spec `optimizer.model.lengthscale_prior` block.
Because inputs are normalized to $[0,1]^d$, all lengthscales are **fractions of each
parameter's range**.

```yaml
optimizer:
  model:
    lengthscale_prior:
      median: 0.3        # expected de-correlation distance (~30% of the range)
      confidence: 1.0    # how tightly to hold that belief (higher = tighter)
```

- **Friendly form (recommended).** `median` is the lengthscale you *expect*; `confidence`
  controls how strongly the prior enforces it. Internally, `loc = ln(median)` and
  `scale = sqrt(3) / confidence`. Shorter `median` -> the posterior std $s(x)$ grows faster
  away from data -> **more exploration**; longer `median` -> smoother posterior -> **more
  exploitation**. Higher `confidence` narrows the prior around `median`.
- **Raw form (advanced).** Set `loc`/`scale` to place the underlying `LogNormalPrior` directly.
  This is mutually exclusive with the friendly form.
- **Default.** Omitting the block (or leaving all fields `null`) attaches **no** override, so
  BoTorch's dimension-scaled default prior (median $\approx 4.11\sqrt d$, Assumption 3) is used
  exactly as before.

### Noise floor vs. Cholesky jitter (do not conflate)

Both live under `optimizer.model`, but they are **different kinds of knob**:

- `noise_floor` is a **modeling** statement (my objective is noisy to this degree). Raising it
  *smooths* the posterior and blunts precision near the optimum.
- `cholesky_jitter` is a purely **numerical** device that keeps the kernel matrix factorizable.
  It does **not** smooth the posterior or change the model's beliefs.

The common failure mode is raising the *noise floor* to fix a *conditioning* problem (clustered
points + large lengthscales). Reach for **jitter first** on "not p.d." errors; touch the noise
floor only when the objective is genuinely noisy.

---

## The `optimizer:` block: what every knob does

This section is a plain-language reference for **every** parameter exposed under the run-spec
`optimizer:` block. All are optional; **omitting the block, or any single field, reproduces
SMAUG's default behavior exactly** (the defaults below equal the values SMAUG previously
hardcoded). The block is grouped into three sub-blocks -- `acquisition`, `model`, and `sobol` --
by *role*, not by how often you'll touch them.

A quick orientation on which knobs actually change *results* versus *mechanics*:

- **Change the search's behavior (results):** `model.lengthscale_prior` (primary), then
  `model.noise_floor`.
- **Change numerical robustness (not results):** `model.cholesky_jitter`,
  `model.cholesky_max_tries`, `model.initial_noise`.
- **Change the acquisition solver's thoroughness/cost (weakly affects results):**
  `acquisition.*`.
- **Change reproducibility of the initial design:** `sobol.*`.

### `optimizer.acquisition` -- how hard SMAUG searches the acquisition surface

Every tick, SMAUG picks the next point by *maximizing* the acquisition function over
$[0,1]^d$. That maximization is itself a small optimization problem solved by BoTorch's
`optimize_acqf` (a multi-start L-BFGS-B). These knobs control how thoroughly and how expensively
that inner search runs. **They do not change the model or the objective**; they change how
reliably SMAUG finds the true maximum of the acquisition surface. Spend more here when the
acquisition surface is spiky/multimodal (which happens with short lengthscales -- see the
dependency chain above); the defaults are already generous.

| Field | Default | What it does (intuitively) |
|-------|---------|----------------------------|
| `num_restarts` | `20` | How many independent starting points the acquisition optimizer launches. More restarts = less chance of settling on a poor *local* maximum of a bumpy acquisition surface, at linear cost. Raise it if proposals seem stuck; lower it to speed up each tick. |
| `raw_samples` | `512` | Size of the cheap random pre-scan used to *pick* those starting points. `optimize_acqf` evaluates the acquisition at `raw_samples` random points and seeds the `num_restarts` gradient runs from the best ones. More raw samples = better-informed starts (helps in higher $d$), cheaply. |
| `batch_limit` | `5` | How many of the restarts are optimized together in one vectorized batch. Purely a **memory/throughput** dial -- it does not change the answer, only how the work is chunked. Lower it if you hit memory pressure with many restarts. |
| `maxiter` | `250` | Max L-BFGS-B iterations per restart. The cap on how long each individual start is allowed to refine before giving up. Rarely binding; raise only if the optimizer reports it is stopping on iteration count rather than convergence. |
| `mc_samples` | `null` | Number of Monte-Carlo samples used to *estimate* the (noisy) expected improvement. More samples = a smoother, lower-variance acquisition estimate (steadier proposals) at higher cost. `null` keeps BoTorch's implicit default; **if you set it, use a power of two** (it seeds a quasi-Monte-Carlo sampler). |
| `prune_baseline` | `true` | qLogNEI compares candidates against the set of already-observed ("baseline") points. Pruning drops baseline points that provably can't be the incumbent, which **speeds up** and stabilizes the acquisition without changing its meaning. Leave on. |
| `cache_root` | `true` | A numerical caching optimization inside qLogNEI (it caches a Cholesky root across evaluations). Speeds up the many acquisition evaluations per tick. Turn off only to work around a rare numerical edge case. |

:::{note}
Batch behavior (`q`) is **not** exposed: SMAUG always proposes one point per acquisition solve
(`q = 1`) and emulates a batch by appending the pending proposals to the model between solves.
This keeps the pending-aware bookkeeping simple and coherent.
:::

### `optimizer.model` -- what the GP believes

These shape the surrogate itself, so they *do* change which points get proposed. The
`lengthscale_prior` (documented above) is the primary explore/exploit lever; the remaining knobs
split cleanly into a **modeling** knob (`noise_floor`) and **numerical** knobs
(`initial_noise`, `cholesky_jitter`, `cholesky_max_tries`).

| Field | Default | What it does (intuitively) |
|-------|---------|----------------------------|
| `lengthscale_prior` | *(unset)* | **Primary explore/exploit control.** The prior belief about how far, as a fraction of each parameter's range, the objective stays correlated. Shorter `median` -> the model becomes uncertain faster away from data -> **more exploration**; longer -> smoother, **more exploitation**. See "Tuning the lengthscale prior" above for the friendly (`median`/`confidence`) vs. raw (`loc`/`scale`) forms. |
| `noise_floor` | `1.0e-4` | **Modeling knob.** The minimum observation noise the GP is allowed to assume, *in units of the standardized metric*. Higher = the GP trusts individual measurements less and **smooths** the posterior (blunting resolution between near-tied candidates near the optimum). Raise it only when your objective is *genuinely* noisy; if you're fighting Cholesky errors, use `cholesky_jitter` instead (see the box above). |
| `initial_noise` | `1.0e-3` | The starting value for the noise variance before fitting optimizes it. A **numerical** convenience -- a good warm start for the MAP fit. It does not constrain the final value (that's `noise_floor`); rarely needs changing. |
| `cholesky_jitter` | `1.0e-4` | **Numerical knob only.** A tiny value added to the kernel matrix diagonal so its Cholesky factorization succeeds when points cluster. It does **not** smooth the posterior or change beliefs. **Reach for this first on "not p.d." / Cholesky errors.** |
| `cholesky_max_tries` | `8` | How many times to retry the Cholesky factorization (progressively increasing jitter) before giving up. A robustness dial for pathological, highly-clustered data; raise it if fits intermittently fail even with jitter. |

### `optimizer.sobol` -- the initial space-filling design

Before any GP exists, SMAUG seeds the run with a **Sobol** quasi-random design that spreads the
first `init_batch_size` points evenly across the space. These knobs control that initial design
only; they have no effect once the GP takes over.

| Field | Default | What it does (intuitively) |
|-------|---------|----------------------------|
| `scramble` | `true` | Whether to randomly scramble the Sobol sequence. Scrambling preserves the even space-filling property while removing the fixed, structured pattern of the raw sequence (and gives better coverage for most $d$). Leave on unless you specifically want the deterministic, unscrambled sequence. |
| `seed` | `null` | The RNG seed for the (scrambled) Sobol design. `null` = non-deterministic: each run's initial design differs. **Set an integer for reproducibility** -- e.g. to compare optimizer settings on the *same* starting points, or to reproduce a run exactly. |

---

## A deliberately reduced design space

SMAUG intentionally exposes **one coherent BO pipeline**, not a menu of interchangeable parts.
The kernel is fixed at RBF (`SingleTaskGP` default) and the acquisition is fixed at
`qLogNoisyExpectedImprovement`. There is **no** kernel selector and **no** acquisition selector.
The rationale: the pipeline's parts are coupled (qLogNEI's noisy incumbent is correct *given* a
smoothing GP), the lengthscale prior is the higher-leverage lever, and keeping the acquisition
fixed keeps resume unambiguous (a run's trial history is a clean record of one policy). The
tunables are therefore the lengthscale prior, the noise floor, the Cholesky numerics, the Sobol
design, and the acquisition-optimizer numerics -- not the acquisition or kernel *type*.

:::{note}
These behaviors are now user-configurable via the run-spec `optimizer:` block
(`OptimizerConfig`); omitting the block reproduces the BoTorch/GPyTorch defaults SMAUG
previously inherited. This page documents both the defaults and how the exposed knobs change
behavior mechanistically.
:::

## Evaluating BO health

Being able to *change* the optimizer's behavior (via `optimizer:`) is only half
the story; you also need to know **whether the optimizer is behaving well** and
**which knob to turn** when it is not. SMAUG persists per-tick BO diagnostics to
`bo_diagnostics.json` and exposes an analysis command (`smaug diagnose`) and a
`smaug-bo-health` skill that map each health signal to a specific knob on this
page.

See **[Evaluating BO health](./surrogate_model_diagnostics.md)** for the full
treatment: the persisted diagnostics schema, the closed-form expected-distance
yardstick for lengthscales, and diagnostics A-G (lengthscale scale, ARD
anisotropy, posterior-uncertainty collapse, conditioning, noise floor,
failure-region feedback, acquisition-optimizer effort) — each tied back to the
mechanisms documented above.
