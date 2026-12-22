# Evaluating BO health

> Companion to [The surrogate model and acquisition function](./surrogate_model.md).
> That page explains *how* the BO pipeline works and *what every `optimizer:`
> knob does*. This page explains how to tell *whether the optimizer is behaving
> well* and *which knob to turn* when it is not — grounded in diagnostics SMAUG
> persists at the moment the fitted model exists.

## Overview

SMAUG exposes an interpretable set of BO hyperparameters through the run-spec
`optimizer:` block. Health evaluation closes the loop: the orchestrator writes
per-tick diagnostics to `bo_diagnostics.json`, and the `smaug diagnose` command
(plus the `smaug-bo-health` skill) reads them, computes explicit health signals,
and maps each to a concrete `optimizer:` adjustment.

This is **observe-and-advise only**: no new optimizer behavior, no auto-tuning,
no new pipeline variants. The reduced design space (fixed RBF + qLogNEI) stands.

## What is persisted, and why

The general run-analysis path (`smaug-run-analysis`) works purely from
`status.json` / `job_registry.json` / `run_spec.json` and therefore **cannot**
speak about the trained GP — the fitted lengthscales, noise, outputscale, and
the acquisition value are computed transiently each tick and dropped.
`bo_diagnostics.json` fixes this by persisting those quantities *at the moment
they exist*.

The file is written to the run directory (peer of `status.json`), appended-to
after each BO tick, atomically (temp file + rename), and capped/downsampled to
bound growth. In the normal regime — records gated by simulation completions
(minutes to hours each) — even multi-day campaigns produce at most a few hundred
records, so the cap rarely binds.

### Persisted files (updated list)

| File | Contents |
|------|----------|
| `run_spec.json` | Resolved run config, including `optimizer:` and `diagnostics:` blocks |
| `status.json` | Aggregate snapshot (counts, best metric/params, resolved config) |
| `job_registry.json` | Per-trial raw params, metric, status, timings |
| `bo_diagnostics.json` | **Per-tick GP state + acquisition value + training geometry** |
| `events.log` | Free-form event timeline |
| `toolpack.resolved.json` | Resolved toolpack snapshot |

See `.opencode/skills/smaug-bo-health/reference/bo-health-schema.md` for the
exact `bo_diagnostics.json` schema.

## The `diagnostics:` run-spec block

Persistence is controlled by an optional `diagnostics:` block, validated like
`optimizer:`. Omitting it (or any field) turns diagnostics **on** with defaults:

```yaml
diagnostics:
  enabled: true            # capture + persist per-tick diagnostics
  max_ticks_retained: 500  # backstop cap on retained records
  downsample_factor: 2     # downsample older records when the cap binds (>= 2)
```

The resolved block is persisted into `run_spec.json` and deep-merged on resume,
exactly like `optimizer:`.

## The expected-distance baseline (lengthscale yardstick)

A fitted ARD lengthscale $\ell_i$ is a distance in the same normalized units as
the search space $[0,1]^d$. To judge whether it is "big" or "small," compare it
to how far apart random points actually are in that dimension: the expected
Euclidean distance between two i.i.d. uniform points,

$$ \bar r_d = \mathbb{E}\,\lVert X - Y\rVert_2,\quad X,Y \sim \mathrm{Unif}([0,1]^d). $$

This has a closed form (`smaug.reporting.bo_health.expected_unit_cube_distance`),
with $\bar r_1 = 1/3$, $\bar r_2 \approx 0.5214$, $\bar r_3 \approx 0.6617$. It is
stored once in the diagnostics `reference` block so analysis needs no SMAUG
internals.

- $\ell_i \gg \bar r_d$: the model thinks the objective barely varies across the
  whole domain — **oversmoothing**, exploitation-heavy, and near-collinear kernel
  rows (a conditioning risk).
- $\ell_i \ll \bar r_d$: the model de-correlates faster than points are spaced —
  the GP reverts to prior between points, the posterior std spikes, giving
  **over-exploration** and a multimodal acquisition surface.

(See [How lengthscale mechanistically shapes exploration vs.
exploitation](./surrogate_model.md#how-lengthscale-mechanistically-shapes-exploration-vs-exploitation).)

## The diagnostics (A-G)

Each diagnostic is an explicit formula, names the BO mechanism it probes, and
ends in a specific exposed knob and direction. `smaug diagnose` computes all
seven and prioritizes recommendations by severity.

| ID | What it measures | Primary knob | Direction |
|----|------------------|--------------|-----------|
| A | Lengthscale scale vs. $\bar r_d$ | `optimizer.model.lengthscale_prior.median` | decrease (oversmoothing) / increase (over-exploration) |
| B | ARD anisotropy — inactive parameters | `space` (fix or widen a param, on resume) | structural |
| C | Posterior-uncertainty collapse vs. healthy convergence | `optimizer.model.lengthscale_prior.median` (+ `init_batch_size`/`total_evals`) | decrease / raise |
| D | Numerical conditioning ("not p.d.") | `optimizer.model.cholesky_jitter` (+ `cholesky_max_tries`) | increase |
| E | Noise-floor appropriateness near the optimum | `optimizer.model.noise_floor` | decrease |
| F | Failure-region feedback | `space` (narrow the offending bound, on resume) | structural |
| G | Acquisition-optimizer effort on spiky surfaces | `optimizer.acquisition.num_restarts` / `raw_samples` | increase (secondary) |

### A. Lengthscale scale
Ratio $\rho_i = \ell_i / \bar r_d$ (and $\overline{\ell}/\bar r_d$). $> 3$ ⇒
oversmoothing (shorten the prior median); $< 0.33$ ⇒ over-exploration (lengthen
it). Compare also to the BoTorch default median $e^{\sqrt 2}\sqrt d$.

### B. ARD anisotropy
A parameter with $\ell_i > 3\,\bar r_d$ is one the GP has decided barely matters;
qLogNEI stops varying it. Either a true insight (fix it, `low == high`) or too
little signal (widen its bound). Both are `resume` space changes.

### C. Posterior-uncertainty collapse
qLogNEI's exploration term scales with the posterior std $s(x)$. A healthy run
shows the acquisition value declining as the metric keeps improving. Acquisition
declining **while** coverage is poor ($\text{mean pairwise dist} \ll \bar r_d$)
**and** the metric is flat signals premature collapse — shorten the prior and/or
add coverage.

### D. Conditioning vs. noise floor
Clustered points + large lengthscales make kernel rows nearly identical, so
Cholesky becomes ill-conditioned. This is **numerical**, not modeling: raise
`cholesky_jitter` first. Raising `noise_floor` to "fix" it is the classic
mistake — that smooths the posterior (a modeling change). See [Noise floor vs.
Cholesky jitter](./surrogate_model.md#noise-floor-vs-cholesky-jitter-do-not-conflate).

### E. Noise floor
Because $Y$ is standardized, `noise_floor` is in units of the metric's std. If
the standardized best-vs-runner-up gap is $\lesssim \sqrt{\text{noise\_floor}}$,
the floor may be smoothing away real differences — for near-deterministic sims,
lower it.

### F. Failure-region feedback
The objective GP is fit only on successful trials; there is no feasibility model
yet. If recent proposals repeatedly land nearer a known failure than a known
success, narrow the offending bound on `resume`. The principled fix is unknown
binary constraints (see
`dev_plans/unknown_binary_constraints_implementation_brief.md`).

### G. Acquisition-optimizer effort (soft)
Short lengthscales make the acquisition surface bumpy; too few restarts can
settle on poor local maxima (erratic acquisition values, near-duplicate
proposals). Raise `num_restarts`/`raw_samples` — but this is lower-leverage than
fixing the lengthscale prior (A).

## Using it

```bash
# Text report
smaug diagnose --run-dir <dir>

# Structured JSON (consumed by the smaug-bo-health skill)
smaug diagnose --run-dir <dir> --json
```

When `bo_diagnostics.json` is absent (legacy or aborted-early runs), the report
degrades to data-only signals and says so; resume the run to enable GP-aware
health. For a narrative, physicist-friendly report with prioritized
recommendations that hands off to `smaug-resume-run` to enact changes, use the
`smaug-bo-health` skill.
