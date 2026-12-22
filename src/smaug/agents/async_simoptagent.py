"""AsyncSimOptAgent: Asynchronous batch Bayesian optimization over simulations.

This module defines an AsyncSimOptAgent class that orchestrates expensive
simulations via an AsyncSimAgent subagent and performs asynchronous batch
Bayesian optimization using BoTorch. The optimizer maintains a pool of
concurrent simulations submitted to SLURM, updates the GP surrogate as
results arrive, and immediately launches new candidates to keep resources
utilized, accounting for pending evaluations in the acquisition function.

Key features:

- Uses a single AsyncSimAgent subagent (SLURM submission/monitoring).
  The subagent must be configured with an explicit job-status tool
  (``job_status_tool``) so job state transitions are determined reliably.
- Asynchronous controller with a background orchestration task per run.
- Batch initialization (Sobol/LHS-like) and BoTorch-powered acquisition.
- Pending-aware acquisition (qLogNoisyExpectedImprovement with fantasizing).
- **Feasibility-weighted optimization**: Optional hidden constraint learning
  via a classification GP that models p(feasible | x). When enabled with
  ``enable_feasibility_learning=True``, the optimizer trains a dual-model
  system: an objective GP on successful trials and a feasibility GP on all
  trials. The acquisition function is weighted by predicted feasibility to
  avoid regions that cause simulation crashes (e.g., geometric overlap).

Notes:
    - Requires torch + botorch + gpytorch at runtime for optimization.
    - Parameter space supports real and int ranges. Categorical is supported
      via index encoding (choices -> integer index); decode is rounded.
    - Feasibility learning uses a Variational GP with Bernoulli likelihood for
      binary classification (success/crash). Gradients do not flow through the
      feasibility constraint by default (treated as a fixed penalty during
      acquisition optimization).
"""

import os
import json
import time
import math
import asyncio
import logging
import shutil
from dataclasses import dataclass, field
import threading

# Subagent and helpers
from smaug.agents.async_simagent import AsyncSimAgent, JobStatus

# Torch, BoTorch, GpyTorch dependencies
import torch
from torch import Tensor
from botorch.models import SingleTaskGP
from botorch.fit import fit_gpytorch_mll
from gpytorch.mlls import ExactMarginalLogLikelihood, VariationalELBO
import gpytorch
from gpytorch.likelihoods import GaussianLikelihood, BernoulliLikelihood
from gpytorch.constraints import GreaterThan
from gpytorch.priors import LogNormalPrior
from botorch.acquisition import qLogNoisyExpectedImprovement
from gpytorch.models import ApproximateGP
from gpytorch.variational import CholeskyVariationalDistribution, VariationalStrategy
from gpytorch.means import ConstantMean
from gpytorch.kernels import ScaleKernel, RBFKernel
from botorch.acquisition import AcquisitionFunction
from botorch.optim import optimize_acqf
from botorch.sampling import SobolQMCNormalSampler
from torch.quasirandom import SobolEngine


# ------------------------------ Surrogate helpers -----------------------------
# Default cap on the total number of jobs submitted during a single optimization
# run (including failures). This guards against an indefinite hang when the user
# leaves `max_total_jobs` unset and, e.g., the setup tool fails for every
# proposed candidate. Callers may still pass an explicit value to override it.
DEFAULT_MAX_TOTAL_JOBS = 500


def _gp_min_samples(dim: int) -> int:
    """Minimum number of completed trials required before fitting a GP surrogate.

    The optimizer only switches from Sobol exploration to GP-driven acquisition
    once at least this many trials have completed successfully. Requiring
    ``dim + 1`` points (with a floor of 3) keeps the GP fit numerically stable
    for the given search-space dimensionality.

    This single definition is shared by:
      - :meth:`AsyncSimOptAgent.start_run` (to validate ``init_batch_size``), and
      - :meth:`AsyncSimOptAgent._orchestrate_run` (the GP-switch condition),
    so the two can never drift out of sync.

    Args:
        dim: Dimensionality of the normalized parameter space.

    Returns:
        Minimum count of successful completions needed to fit a GP.
    """
    return max(3, dim + 1)


# ----------------------- Feasibility Classification GP -----------------------


class _FeasibilityGP(ApproximateGP):
    """Variational GP for binary feasibility classification.

    This model predicts p(feasible | x) using a variational approximation with
    Bernoulli likelihood. Used for hidden constraint learning when some parameter
    configurations cause simulations to crash (e.g., geometric overlap).

    We use VariationalGP rather than exact inference because exact GP classification
    is intractable (non-Gaussian likelihood). The variational approach maximizes
    the Evidence Lower BOund (ELBO) and is numerically stable for BO applications.

    Design choice: We use inducing points = training points for small datasets
    (typical in BO). For larger datasets (>200 points), consider using a subset
    or pseudo-inputs to reduce computational cost.

    Args:
        train_x: Training inputs, shape (n, d)
        train_y: Binary labels (0=crash, 1=success), shape (n,)
    """

    def __init__(self, train_x: Tensor, train_y: Tensor) -> None:
        # Inducing points = training points (appropriate for BO-scale datasets)
        # Ensure we use double precision to match the main GP
        inducing_points = train_x.clone().double()

        # Variational distribution: Cholesky for full-rank covariance
        variational_distribution = CholeskyVariationalDistribution(
            inducing_points.size(0)
        )
        variational_strategy = VariationalStrategy(
            self,
            inducing_points,
            variational_distribution,
            learn_inducing_locations=False,  # Fixed at training points
        )

        super().__init__(variational_strategy)

        # GP components: constant mean + RBF kernel with output scale
        self.mean_module = ConstantMean()
        self.covar_module = ScaleKernel(RBFKernel())

        # Ensure all parameters are in double precision
        self.to(dtype=torch.double)

    def forward(self, x: Tensor) -> gpytorch.distributions.MultivariateNormal:
        """Forward pass returning GP distribution.

        Args:
            x: Input points, shape (batch_shape, d)

        Returns:
            MultivariateNormal distribution over latent function values
        """
        mean_x = self.mean_module(x)
        covar_x = self.covar_module(x)
        return gpytorch.distributions.MultivariateNormal(mean_x, covar_x)


def _fit_feasibility_gp(
    X: Tensor,
    y_feasible: Tensor,
    num_epochs: int = 100,
    lr: float = 0.1,
) -> tuple[_FeasibilityGP, BernoulliLikelihood] | None:
    """Fit a classification GP to feasibility labels.

    Args:
        X: All evaluated points, shape (n, d)
        y_feasible: Binary feasibility labels, shape (n,), values in {0.0, 1.0}
        num_epochs: Number of training iterations
        lr: Learning rate for Adam optimizer

    Returns:
        Tuple of (fitted model, likelihood) if successful, None if single-class
        or insufficient data

    Notes:
        - Returns None if only one class is present (can't fit meaningful classifier)
        - Returns None if n < 3 (insufficient data for stable fitting)
    """
    # Validate input
    if not torch.all((y_feasible == 0.0) | (y_feasible == 1.0)):
        raise ValueError("y_feasible must contain only 0.0 or 1.0")

    # Need at least 3 points to fit a reasonable classifier
    if X.shape[0] < 3:
        return None

    # Handle single-class case: can't fit a meaningful classifier
    unique_labels = torch.unique(y_feasible)
    if len(unique_labels) == 1:
        # Only one class present - feasibility weighting not useful
        return None

    # Initialize model and likelihood
    model = _FeasibilityGP(X, y_feasible)
    likelihood = BernoulliLikelihood()
    likelihood.to(dtype=torch.double)

    # Training mode
    model.train()
    likelihood.train()

    # Optimizer
    optimizer = torch.optim.Adam(
        [
            {"params": model.parameters()},
            {"params": likelihood.parameters()},
        ],
        lr=lr,
    )

    # Loss function (ELBO)
    mll = VariationalELBO(likelihood, model, num_data=X.size(0))

    # Training loop with minimal logging
    for epoch in range(num_epochs):
        optimizer.zero_grad()
        output = model(X)
        loss = -mll(output, y_feasible)
        loss.backward()
        optimizer.step()

    # Evaluation mode
    model.eval()
    likelihood.eval()

    return model, likelihood


def _predict_feasibility(
    model: _FeasibilityGP,
    likelihood: BernoulliLikelihood,
    X: Tensor,
) -> Tensor:
    """Predict probability of feasibility for input points.

    Args:
        model: Fitted feasibility GP
        likelihood: Fitted Bernoulli likelihood
        X: Points to predict, shape (batch_shape, d)

    Returns:
        Probability of feasibility, shape (batch_shape,)
    """
    model.eval()
    likelihood.eval()

    with torch.no_grad(), gpytorch.settings.fast_pred_var():
        # Get predictive distribution
        f_dist = model(X)
        # Pass through Bernoulli likelihood to get p(y=1 | x)
        pred_dist = likelihood(f_dist)
        prob_feasible = pred_dist.mean

    return prob_feasible


def _save_feasibility_gp_state(
    model: _FeasibilityGP,
    likelihood: BernoulliLikelihood,
    train_X: Tensor,
    train_y: Tensor,
    param_names: list[str],
    param_bounds: list[tuple[float, float]],
    save_path: str,
) -> None:
    """Save feasibility GP state for visualization.

    Saves the model state dict, training data, and metadata to enable
    post-hoc visualization of the learned feasibility landscape.

    Args:
        model: Fitted feasibility GP
        likelihood: Fitted Bernoulli likelihood
        train_X: Training inputs (normalized to [0,1]), shape (n, d)
        train_y: Training labels (0=infeasible, 1=feasible), shape (n,)
        param_names: Names of parameters in order
        param_bounds: List of (low, high) bounds for each parameter
        save_path: Path to save the state (JSON file)
    """
    # Convert tensors to lists for JSON serialization
    state = {
        "model_state_dict": {
            k: v.cpu().tolist() if isinstance(v, torch.Tensor) else v
            for k, v in model.state_dict().items()
        },
        "likelihood_state_dict": {
            k: v.cpu().tolist() if isinstance(v, torch.Tensor) else v
            for k, v in likelihood.state_dict().items()
        },
        "train_X": train_X.cpu().tolist(),
        "train_y": train_y.cpu().tolist(),
        "param_names": param_names,
        "param_bounds": param_bounds,
        "n_samples": train_X.shape[0],
        "n_dims": train_X.shape[1],
        "n_feasible": int((train_y == 1.0).sum().item()),
        "n_infeasible": int((train_y == 0.0).sum().item()),
    }

    with open(save_path, "w") as f:
        json.dump(state, f, indent=2)


class _FeasibilityWeightedAcquisition(AcquisitionFunction):
    """Acquisition function weighted by predicted feasibility probability.

    This wrapper down-weights a base acquisition function by a sigmoid barrier
    ``w(p) = sigmoid(steepness * (p - threshold))`` on the probability of
    feasibility ``p = p(feasible | x)`` from a classification GP.

    The base acquisition is expected to be in LOG space (e.g.
    ``qLogNoisyExpectedImprovement``), whose values are typically negative. The
    weight therefore multiplies EI in linear space, which is an addition in log
    space:

        log α_constrained(x) = log α_base(x) + log w(p(feasible | x))

    A plain product ``log α_base * w`` would be wrong: shrinking a negative
    log-acquisition toward 0 *raises* it, so infeasible points would be favored.

    This encourages the optimizer to propose candidates in regions that are both
    high-value (according to the base acquisition) and likely to be feasible,
    effectively handling hidden constraints (e.g., geometric overlaps that crash
    simulations).

    Shape Handling:
    --------------
    BoTorch acquisition functions operate on inputs with shape:
        X: (batch_shape) x q x d

    where:
        - batch_shape: dimensions for batch evaluation (can be multi-dimensional)
        - q: number of points in a q-batch (parallel candidates)
        - d: input dimensionality

    The base acquisition returns shape (batch_shape), i.e., one value per batch.
    We need to:
        1. Flatten X from (batch_shape, q, d) to (batch_shape * q, d) for prediction
        2. Get p(feasible) for each point: (batch_shape * q,)
        3. Reshape to (batch_shape, q) and aggregate (product) over q
        4. Add the log barrier to the base acquisition: (batch_shape,) -> (batch_shape,)

    Pending points set via :meth:`set_X_pending` are forwarded to the base
    acquisition so pending-aware (fantasized) behavior is preserved.

    Args:
        base_acqf: Base acquisition function (e.g., qLogNoisyExpectedImprovement)
        feasibility_model: Fitted FeasibilityGP
        feasibility_likelihood: Fitted BernoulliLikelihood
    """

    def __init__(
        self,
        base_acqf: AcquisitionFunction,
        feasibility_model: _FeasibilityGP,
        feasibility_likelihood: BernoulliLikelihood,
    ) -> None:
        super().__init__(model=base_acqf.model)
        self.base_acqf = base_acqf
        self.feasibility_model = feasibility_model
        self.feasibility_likelihood = feasibility_likelihood

    def set_X_pending(self, X_pending: Tensor | None = None) -> None:
        """Set pending points on both the wrapper and the base acquisition.

        The base acquisition (e.g. qLogNEI) is what conditions on pending points;
        setting them only on the wrapper would silently drop them.
        """
        super().set_X_pending(X_pending)
        self.base_acqf.set_X_pending(X_pending)

    def forward(self, X: Tensor) -> Tensor:
        """Evaluate the feasibility-weighted acquisition function.

        Args:
            X: Candidate points, shape (batch_shape) x q x d

        Returns:
            Acquisition values, shape (batch_shape)
        """
        # Step 1: Evaluate base acquisition
        base_value = self.base_acqf(X)  # shape: (batch_shape,)

        # Step 2: Compute feasibility probability for each point in the q-batch
        # Original shape: (..., q, d) -> flatten to (N, d) for GP prediction
        batch_shape = X.shape[:-2]
        q = X.shape[-2]
        d = X.shape[-1]

        # Reshape: (batch_shape, q, d) -> (batch_shape * q, d)
        X_flat = X.reshape(-1, d)

        # Predict feasibility (no_grad since feasibility GP is treated as fixed)
        # Convert to double for feasibility GP (trained with torch.double)
        with torch.no_grad():
            prob_feasible_flat = _predict_feasibility(
                self.feasibility_model,
                self.feasibility_likelihood,
                X_flat.double(),
            )

        # Reshape back: (batch_shape * q,) -> (batch_shape, q)
        prob_feasible = prob_feasible_flat.reshape(*batch_shape, q)

        # Step 3: Aggregate feasibility over q-batch (product: all points must be
        # feasible)
        # For q=1, this is just the single probability
        # For q>1, we take the product (conservative: joint feasibility)
        prob_batch_feasible = torch.prod(prob_feasible, dim=-1)  # shape: (batch_shape,)

        # Step 4: Apply sigmoid barrier constraint
        #
        # Simple weighting (even with high exponents) is insufficient when the base
        # GP extrapolates wildly into unexplored regions and predicts extreme
        # improvements.
        # Instead, use a sigmoid barrier that transitions smoothly from 1.0 (allow) to
        # near-zero (forbid) around a threshold probability.
        #
        # Sigmoid: weight(p) = 1 / (1 + exp(-steepness * (p - threshold)))
        #
        # With threshold=0.5, steepness=20 (log-weight added to log-acquisition):
        #   p=0.9  → weight ≈ 1.0      log w ≈ -0.0003  (fully allowed)
        #   p=0.7  → weight ≈ 0.98     log w ≈ -0.02    (nearly full weight)
        #   p=0.5  → weight = 0.5      log w ≈ -0.69    (50% penalty)
        #   p=0.3  → weight ≈ 0.018    log w ≈ -4.0     (heavily suppressed)
        #   p=0.1  → weight ≈ 3.4e-4   log w ≈ -8.0     (effectively forbidden)
        #
        # This creates a sharp decision boundary: the optimizer strongly prefers
        # regions with p(feasible) > 0.5, and almost never explores p < 0.3.
        #
        # The base acquisition is log-EI, so the weight is ADDED in log space.
        # logsigmoid is used instead of log(sigmoid(.)) for numerical stability.
        prob_batch_feasible = prob_batch_feasible.to(dtype=base_value.dtype)
        threshold = 0.5
        steepness = 20.0
        log_feasibility_weight = torch.nn.functional.logsigmoid(
            steepness * (prob_batch_feasible - threshold)
        )
        weighted_value = base_value + log_feasibility_weight

        return weighted_value


# --------------------------- Space encoding helpers ---------------------------
@dataclass
class _Dim:
    """Dimension specification for parameter space.

    A _Dim describes one tunable parameter and how it should be represented in the
    optimizer's normalized search space. Instances are assembled into a list that
    backs :class:`_SpaceCodec`, which is created in :meth:`AsyncSimOptAgent.start_run`
    from the user-provided ``space_json``.

    For continuous variables ("real") and discrete ranges ("int"), ``low``/``high``
    define the valid range. For categorical variables ("cat"), ``choices`` defines
    the allowed values, which are encoded as an integer index and mapped into
    ``[0, 1]``.

    Args:
        name: Parameter name.
        kind: Parameter type - one of 'real', 'int', or 'cat' (categorical).
        low: Lower bound for real/int parameters (None for categorical).
        high: Upper bound for real/int parameters (None for categorical).
        choices: List of possible values for categorical parameters (None for real/int).
    """

    name: str
    kind: str  # 'real' | 'int' | 'cat'
    low: float | int | None = None
    high: float | int | None = None
    choices: list[object] | None = None


@dataclass
class SpaceChangePolicy:
    """Policy class controlling how to translate params with a space change.

    Attributes:
        allow_additions: If True, missing parameters (new dims) are filled with
            `default_new_param_normalized` in normalized [0,1] space.
        allow_removals: If True, extra keys present in a params dict that are not
            part of the current codec dims are ignored. Otherwise, they cause an
            error.
        default_new_param_normalized: Default normalized value (in [0,1]) to use
            for newly added parameters when allow_additions is True.
    """

    allow_additions: bool = False
    allow_removals: bool = False
    default_new_param_normalized: float = 0.5


# ----------------------------- Optimizer config -------------------------------
# The following dataclasses expose the previously-hardcoded BoTorch / GPyTorch
# tunables to the user via a nested ``optimizer:`` block in the run-spec. Every
# default below equals the value that was previously hardcoded in ``_fit_model``,
# ``_propose_one``, or the Sobol setup, so an absent ``optimizer:`` block (or one
# that leaves fields unset) reproduces the prior behavior byte-for-byte.
#
# The BO pipeline is deliberately reduced to a single coherent path: a fixed RBF
# ``SingleTaskGP`` kernel and the ``qLogNoisyExpectedImprovement`` acquisition.
# There is intentionally NO kernel selector and NO acquisition selector. The
# primary explore/exploit control is the GP lengthscale prior (see
# :class:`LengthscalePriorConfig`).


def _require_positive_int(value: object, name: str) -> int:
    """Validate that ``value`` is a positive integer, returning it as ``int``.

    Booleans are rejected (Python ``bool`` is a subclass of ``int`` but is never
    a valid count here). Raises ``ValueError`` with an actionable message on
    failure, matching the ``init_batch_size`` validation style used elsewhere.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(
            f"optimizer config '{name}' must be a positive integer, got "
            f"{value!r} (type {type(value).__name__})."
        )
    if value <= 0:
        raise ValueError(
            f"optimizer config '{name}' must be a positive integer, got {value}."
        )
    return int(value)


def _require_positive_float(value: object, name: str) -> float:
    """Validate that ``value`` is a positive real number, returning it as float.

    Accepts ints and floats (but not bools). Raises ``ValueError`` on failure.
    """
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(
            f"optimizer config '{name}' must be a positive number, got "
            f"{value!r} (type {type(value).__name__})."
        )
    if not (value > 0):
        raise ValueError(
            f"optimizer config '{name}' must be a positive number, got {value}."
        )
    return float(value)


def _require_bool(value: object, name: str) -> bool:
    """Validate that ``value`` is a bool, returning it. Raises on failure."""
    if not isinstance(value, bool):
        raise ValueError(
            f"optimizer config '{name}' must be a boolean, got "
            f"{value!r} (type {type(value).__name__})."
        )
    return value


def _reject_unknown_keys(d: dict, allowed: set[str], block: str) -> None:
    """Raise ``ValueError`` if ``d`` contains keys outside ``allowed``."""
    unknown = set(d.keys()) - allowed
    if unknown:
        raise ValueError(
            f"Unknown key(s) in optimizer '{block}' block: "
            f"{sorted(unknown)}. Allowed keys: {sorted(allowed)}."
        )


def _deep_merge_dicts(base: object, override: object) -> object:
    """Recursively merge two nested mappings, with ``override`` winning per key.

    Non-dict values (and mismatched types) are replaced wholesale by
    ``override``. Used to merge the nested ``optimizer:`` block on resume so a
    user can override, e.g., only ``model.lengthscale_prior.median`` without
    losing the other resolved sub-keys recorded in the base run_spec.json.
    """
    if isinstance(base, dict) and isinstance(override, dict):
        merged: dict[str, object] = dict(base)
        for k, v in override.items():
            if k in merged:
                merged[k] = _deep_merge_dicts(merged[k], v)
            else:
                merged[k] = v
        return merged
    return override


@dataclass(slots=True)
class AcquisitionConfig:
    """Numerical settings for the qLogNoisyExpectedImprovement acquisition.

    All defaults match the previously-hardcoded values in ``_propose_one``.
    Note that the acquisition function itself is fixed (qLogNEI); only its
    numerical optimization knobs are exposed. ``q`` remains 1 (batch behavior is
    emulated by appending pending points between proposals) and is not exposed.

    Attributes:
        num_restarts: ``optimize_acqf`` multi-start count.
        raw_samples: ``optimize_acqf`` raw sample count for initialization.
        batch_limit: ``optimize_acqf`` options["batch_limit"].
        maxiter: ``optimize_acqf`` options["maxiter"].
        mc_samples: If set, the ``SobolQMCNormalSampler`` sample shape passed to
            qLogNEI. If ``None`` (default), no sampler is passed, preserving the
            BoTorch implicit default exactly.
        prune_baseline: qLogNEI ``prune_baseline``.
        cache_root: qLogNEI ``cache_root``.
    """

    num_restarts: int = 20
    raw_samples: int = 512
    batch_limit: int = 5
    maxiter: int = 250
    mc_samples: int | None = None
    prune_baseline: bool = True
    cache_root: bool = True

    _ALLOWED = frozenset(
        {
            "num_restarts",
            "raw_samples",
            "batch_limit",
            "maxiter",
            "mc_samples",
            "prune_baseline",
            "cache_root",
        }
    )

    @classmethod
    def from_dict(cls, d: dict | None) -> "AcquisitionConfig":
        """Build a validated AcquisitionConfig from its run-spec mapping.

        Args:
            d: The run-spec ``optimizer.acquisition`` mapping. ``None`` or empty yields
                all defaults.

        Returns:
            The parsed AcquisitionConfig.

        Raises:
            ValueError: If ``d`` is not a mapping, has unknown keys, or has
                an invalid value.
        """
        if not d:
            return cls()
        if not isinstance(d, dict):
            raise ValueError("optimizer 'acquisition' block must be a mapping.")
        _reject_unknown_keys(d, set(cls._ALLOWED), "acquisition")
        kwargs: dict[str, object] = {}
        for name in ("num_restarts", "raw_samples", "batch_limit", "maxiter"):
            if name in d:
                kwargs[name] = _require_positive_int(d[name], name)
        if d.get("mc_samples") is not None:
            mc = _require_positive_int(d["mc_samples"], "mc_samples")
            if (mc & (mc - 1)) != 0:
                raise ValueError(
                    f"optimizer config 'mc_samples' should be a power of two for "
                    f"a well-behaved quasi-Monte-Carlo sampler, got {mc}."
                )
            kwargs["mc_samples"] = mc
        for name in ("prune_baseline", "cache_root"):
            if name in d:
                kwargs[name] = _require_bool(d[name], name)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-friendly dict accepted by :meth:`from_dict`.

        Returns:
            Mapping of field names to values.
        """
        return {
            "num_restarts": self.num_restarts,
            "raw_samples": self.raw_samples,
            "batch_limit": self.batch_limit,
            "maxiter": self.maxiter,
            "mc_samples": self.mc_samples,
            "prune_baseline": self.prune_baseline,
            "cache_root": self.cache_root,
        }


@dataclass(slots=True)
class LengthscalePriorConfig:
    """GP RBF lengthscale prior — the primary explore/exploit control.

    The RBF kernel over normalized ``[0,1]^d`` inputs uses a per-dimension
    lengthscale, softly regularized by a shared LogNormal prior. Shorter prior
    lengthscales grow the posterior std faster away from data (more
    exploration); longer lengthscales smooth more (more exploitation).

    Two mutually-exclusive parameterizations are supported:

    - Friendly (recommended): ``median`` is the expected lengthscale as a
      fraction of each parameter's range (e.g. ``0.3`` = de-correlates over
      ~30% of the range); ``confidence`` controls how tightly that belief is
      held (higher confidence -> smaller prior scale).
    - Raw: ``loc``/``scale`` set the underlying ``LogNormalPrior`` directly.

    When all fields are ``None`` (the default), ``_fit_model`` attaches NO prior
    override, so BoTorch's dimension-scaled default LogNormal prior is used
    exactly as before.
    """

    median: float | None = None
    confidence: float | None = None
    loc: float | None = None
    scale: float | None = None

    _ALLOWED = frozenset({"median", "confidence", "loc", "scale"})

    # Default LogNormal scale used by the friendly-form confidence mapping,
    # scale = _DEFAULT_SCALE / confidence. Pinned by a unit test.
    _DEFAULT_SCALE = math.sqrt(3.0)

    @classmethod
    def from_dict(cls, d: dict | None) -> "LengthscalePriorConfig":
        """Build a validated LengthscalePriorConfig from its run-spec mapping.

        Args:
            d: The run-spec ``optimizer.model.lengthscale_prior`` mapping.
                ``None`` or empty yields all defaults.

        Returns:
            The parsed LengthscalePriorConfig.

        Raises:
            ValueError: If ``d`` is not a mapping, has unknown keys, or has
                an invalid value.
        """
        if not d:
            return cls()
        if not isinstance(d, dict):
            raise ValueError(
                "optimizer 'model.lengthscale_prior' block must be a mapping."
            )
        _reject_unknown_keys(d, set(cls._ALLOWED), "model.lengthscale_prior")

        friendly = {k for k in ("median", "confidence") if d.get(k) is not None}
        raw = {k for k in ("loc", "scale") if d.get(k) is not None}
        if friendly and raw:
            raise ValueError(
                "optimizer 'lengthscale_prior' cannot mix the friendly form "
                "(median/confidence) with the raw form (loc/scale). Provide one "
                "or the other."
            )

        kwargs: dict[str, object] = {}
        if "median" in d and d["median"] is not None:
            median = _require_positive_float(d["median"], "lengthscale_prior.median")
            if median > 1.0:
                logging.getLogger(__name__).warning(
                    "optimizer lengthscale_prior.median=%s is > 1.0; on normalized "
                    "[0,1] inputs a lengthscale greater than the full parameter "
                    "range is rarely intended.",
                    median,
                )
            kwargs["median"] = median
        if "confidence" in d and d["confidence"] is not None:
            kwargs["confidence"] = _require_positive_float(
                d["confidence"], "lengthscale_prior.confidence"
            )
        if "loc" in d and d["loc"] is not None:
            # loc is an unconstrained real (log-space); accept any finite float.
            loc = d["loc"]
            if isinstance(loc, bool) or not isinstance(loc, (int, float)):
                raise ValueError(
                    "optimizer config 'lengthscale_prior.loc' must be a number, "
                    f"got {loc!r}."
                )
            kwargs["loc"] = float(loc)
        if "scale" in d and d["scale"] is not None:
            kwargs["scale"] = _require_positive_float(
                d["scale"], "lengthscale_prior.scale"
            )
        return cls(**kwargs)

    def is_configured(self) -> bool:
        """True if any prior override was supplied (friendly or raw)."""
        return any(
            v is not None for v in (self.median, self.confidence, self.loc, self.scale)
        )

    def resolve(self) -> tuple[float, float] | None:
        """Resolve to concrete ``(loc, scale)`` for a ``LogNormalPrior``.

        Returns ``None`` when nothing is configured (inherit BoTorch default).

        Friendly-form mapping (documented + pinned by test)::

            loc = ln(median)
            scale = _DEFAULT_SCALE / confidence   (if confidence given)
                    _DEFAULT_SCALE                (if confidence omitted)

        Raw-form: uses loc/scale directly, filling the missing one from the
        BoTorch default scale / a neutral loc where necessary.
        """
        if not self.is_configured():
            return None
        # Raw form takes precedence when provided (validation forbids mixing).
        if self.loc is not None or self.scale is not None:
            loc = self.loc if self.loc is not None else 0.0
            scale = self.scale if self.scale is not None else self._DEFAULT_SCALE
            return (float(loc), float(scale))
        # Friendly form.
        loc = math.log(self.median) if self.median is not None else 0.0
        if self.confidence is not None:
            scale = self._DEFAULT_SCALE / self.confidence
        else:
            scale = self._DEFAULT_SCALE
        return (float(loc), float(scale))

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-friendly dict accepted by :meth:`from_dict`.

        Returns:
            Mapping of field names to values.
        """
        return {
            "median": self.median,
            "confidence": self.confidence,
            "loc": self.loc,
            "scale": self.scale,
        }


@dataclass(slots=True)
class ModelConfig:
    """GP surrogate model settings.

    The kernel is fixed at the ``SingleTaskGP`` default (RBF); there is no kernel
    selector. Numerical/observation-noise knobs and the lengthscale prior are
    exposed.

    Attributes:
        noise_floor: GaussianLikelihood noise_constraint = GreaterThan(noise_floor).
            A MODELING statement about observation noise; raising it smooths the
            posterior.
        initial_noise: Initial value assigned to likelihood.noise before fitting.
        cholesky_jitter: gpytorch.settings.cholesky_jitter (fit + acqf). A purely
            NUMERICAL device for conditioning; it does NOT smooth the posterior.
            Reach for jitter first on "not p.d." errors.
        cholesky_max_tries: gpytorch.settings.cholesky_max_tries (fit + acqf).
        lengthscale_prior: The RBF lengthscale prior (primary explore/exploit
            control). See :class:`LengthscalePriorConfig`.
    """

    noise_floor: float = 1e-4
    initial_noise: float = 1e-3
    cholesky_jitter: float = 1e-4
    cholesky_max_tries: int = 8
    lengthscale_prior: LengthscalePriorConfig = field(
        default_factory=LengthscalePriorConfig
    )

    _ALLOWED = frozenset(
        {
            "noise_floor",
            "initial_noise",
            "cholesky_jitter",
            "cholesky_max_tries",
            "lengthscale_prior",
        }
    )

    @classmethod
    def from_dict(cls, d: dict | None) -> "ModelConfig":
        """Build a validated ModelConfig from its run-spec mapping.

        Args:
            d: The run-spec ``optimizer.model`` mapping. ``None`` or empty yields
                all defaults.

        Returns:
            The parsed ModelConfig.

        Raises:
            ValueError: If ``d`` is not a mapping, has unknown keys, or has
                an invalid value.
        """
        if not d:
            return cls()
        if not isinstance(d, dict):
            raise ValueError("optimizer 'model' block must be a mapping.")
        if "covar_kernel" in d:
            raise ValueError(
                "optimizer config 'model.covar_kernel' is not supported: the GP "
                "kernel is fixed at RBF. Use 'model.lengthscale_prior' to control "
                "exploration vs. exploitation instead."
            )
        _reject_unknown_keys(d, set(cls._ALLOWED), "model")
        kwargs: dict[str, object] = {}
        for name in ("noise_floor", "initial_noise", "cholesky_jitter"):
            if name in d:
                kwargs[name] = _require_positive_float(d[name], name)
        if "cholesky_max_tries" in d:
            kwargs["cholesky_max_tries"] = _require_positive_int(
                d["cholesky_max_tries"], "cholesky_max_tries"
            )
        if "lengthscale_prior" in d:
            kwargs["lengthscale_prior"] = LengthscalePriorConfig.from_dict(
                d["lengthscale_prior"]
            )
        return cls(**kwargs)

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-friendly dict accepted by :meth:`from_dict`.

        Returns:
            Mapping of field names to values.
        """
        return {
            "noise_floor": self.noise_floor,
            "initial_noise": self.initial_noise,
            "cholesky_jitter": self.cholesky_jitter,
            "cholesky_max_tries": self.cholesky_max_tries,
            "lengthscale_prior": self.lengthscale_prior.to_dict(),
        }


@dataclass(slots=True)
class SobolConfig:
    """Initial-design Sobol engine settings.

    Attributes:
        scramble: SobolEngine ``scramble``.
        seed: SobolEngine ``seed``; ``None`` = non-deterministic (current
            behavior).
    """

    scramble: bool = True
    seed: int | None = None

    _ALLOWED = frozenset({"scramble", "seed"})

    @classmethod
    def from_dict(cls, d: dict | None) -> "SobolConfig":
        """Build a validated SobolConfig from its run-spec mapping.

        Args:
            d: The run-spec ``optimizer.sobol`` mapping. ``None`` or empty yields
                all defaults.

        Returns:
            The parsed SobolConfig.

        Raises:
            ValueError: If ``d`` is not a mapping, has unknown keys, or has
                an invalid value.
        """
        if not d:
            return cls()
        if not isinstance(d, dict):
            raise ValueError("optimizer 'sobol' block must be a mapping.")
        _reject_unknown_keys(d, set(cls._ALLOWED), "sobol")
        kwargs: dict[str, object] = {}
        if "scramble" in d:
            kwargs["scramble"] = _require_bool(d["scramble"], "scramble")
        if d.get("seed") is not None:
            seed = d["seed"]
            if isinstance(seed, bool) or not isinstance(seed, int):
                raise ValueError(
                    f"optimizer config 'seed' must be an integer or null, got {seed!r}."
                )
            if seed < 0:
                raise ValueError(
                    f"optimizer config 'seed' must be non-negative, got {seed}."
                )
            kwargs["seed"] = int(seed)
        return cls(**kwargs)

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-friendly dict accepted by :meth:`from_dict`.

        Returns:
            Mapping of field names to values.
        """
        return {"scramble": self.scramble, "seed": self.seed}


@dataclass(slots=True)
class OptimizerConfig:
    """Top-level container for all BoTorch/GPyTorch/Sobol tunables.

    Built from the run-spec ``optimizer:`` block via :meth:`from_dict`. All
    defaults reproduce the previously-hardcoded behavior exactly.
    """

    acquisition: AcquisitionConfig = field(default_factory=AcquisitionConfig)
    model: ModelConfig = field(default_factory=ModelConfig)
    sobol: SobolConfig = field(default_factory=SobolConfig)

    _ALLOWED = frozenset({"acquisition", "model", "sobol"})

    @classmethod
    def from_dict(cls, d: dict | None) -> "OptimizerConfig":
        """Build a validated OptimizerConfig from a run-spec 'optimizer' mapping.

        A ``None`` or empty mapping yields all defaults, which reproduce the
        previously-hardcoded behavior exactly. Unknown top-level or sub-block
        keys are rejected with actionable messages. Accepts its own
        :meth:`to_dict` output so the config round-trips through JSON.
        """
        if not d:
            return cls()
        if not isinstance(d, dict):
            raise ValueError("run-spec 'optimizer' block must be a mapping.")
        _reject_unknown_keys(d, set(cls._ALLOWED), "optimizer")
        return cls(
            acquisition=AcquisitionConfig.from_dict(d.get("acquisition")),
            model=ModelConfig.from_dict(d.get("model")),
            sobol=SobolConfig.from_dict(d.get("sobol")),
        )

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-friendly dict accepted by :meth:`from_dict`.

        Returns:
            Mapping of field names to values.
        """
        return {
            "acquisition": self.acquisition.to_dict(),
            "model": self.model.to_dict(),
            "sobol": self.sobol.to_dict(),
        }


@dataclass(slots=True)
class DiagnosticsConfig:
    """Configuration for BO health-diagnostics persistence (``diagnostics:`` block).

    Controls whether per-tick Bayesian-optimization diagnostics are captured and
    written to ``bo_diagnostics.json`` in the run directory, and how the file's
    growth is bounded. Omitting the block (or any field) reproduces the defaults:
    diagnostics ON, at most 500 retained tick records, downsampling older records
    by a factor of 2 when the cap is exceeded.

    Attributes:
        enabled: When True (default), the orchestrator captures a diagnostics
            record on each BO tick (and lightweight "no model" records during the
            Sobol/init phase) and the runner persists them to
            ``bo_diagnostics.json``.
        max_ticks_retained: Maximum number of per-tick records retained in the
            file. When exceeded, older records are downsampled (see
            ``downsample_factor``) rather than dropped from the head, so the
            full-history trend is preserved. This is a backstop against
            pathological fast-tick runs; in the normal regime (records gated by
            job completions) the cap rarely binds.
        downsample_factor: When the retained-count cap is exceeded, keep every
            k-th older record (k = ``downsample_factor``), always preserving the
            first and last records.
    """

    enabled: bool = True
    max_ticks_retained: int = 500
    downsample_factor: int = 2

    _ALLOWED = frozenset({"enabled", "max_ticks_retained", "downsample_factor"})

    @classmethod
    def from_dict(cls, d: dict | None) -> "DiagnosticsConfig":
        """Build a validated DiagnosticsConfig from a run-spec 'diagnostics' mapping.

        A ``None`` or empty mapping yields all defaults. Unknown keys are rejected
        with actionable messages. Accepts its own :meth:`to_dict` output so the
        config round-trips through JSON.
        """
        if not d:
            return cls()
        if not isinstance(d, dict):
            raise ValueError("run-spec 'diagnostics' block must be a mapping.")
        _reject_unknown_keys(d, set(cls._ALLOWED), "diagnostics")
        kwargs: dict[str, object] = {}
        if "enabled" in d:
            kwargs["enabled"] = _require_bool(d["enabled"], "enabled")
        if "max_ticks_retained" in d:
            kwargs["max_ticks_retained"] = _require_positive_int(
                d["max_ticks_retained"], "max_ticks_retained"
            )
        if "downsample_factor" in d:
            df = _require_positive_int(d["downsample_factor"], "downsample_factor")
            if df < 2:
                raise ValueError(
                    f"diagnostics config 'downsample_factor' must be >= 2, got {df}."
                )
            kwargs["downsample_factor"] = df
        return cls(**kwargs)

    def to_dict(self) -> dict[str, object]:
        """Serialize to a JSON-friendly dict accepted by :meth:`from_dict`.

        Returns:
            Mapping of field names to values.
        """
        return {
            "enabled": self.enabled,
            "max_ticks_retained": self.max_ticks_retained,
            "downsample_factor": self.downsample_factor,
        }


class _SpaceCodec:
    """Map between simulator parameter dicts and a normalized ``[0, 1]^d`` vector.

    The optimizer operates in a unit hypercube (Sobol points and BoTorch candidates are
    expressed in normalized coordinates). This codec bridges that representation and the
    simulation-facing parameter dictionaries consumed by AsyncSimAgent setup tools.

    In the current workflow, :meth:`decode_one` is used when turning Sobol/model
    proposals into concrete ``params`` for :meth:`AsyncSimOptAgent._submit_one`.
    The stored normalized coordinates (``TrialRecord.x_normalized``) are later consumed
    by :meth:`AsyncSimOptAgent._build_train_data` and used as "pending" points in
    :meth:`AsyncSimOptAgent._submit_model_batch`.
    """

    def __init__(self, dims: list[_Dim]) -> None:
        """Initialize the codec with a list of dimension specifications.

        This constructor precomputes lookup tables for categorical parameters so that
        encoding/decoding is fast during orchestration.

        Args:
            dims: List of dimension specs defining the parameter space order.

        Raises:
            ValueError: If a categorical dimension is missing choices.
        """
        self.dims = dims
        self.dim = len(dims)
        # For categorical, build name->index maps
        self._cat_maps: dict[str, dict[object, int]] = {}
        for d in dims:
            if d.kind == "cat":
                if not d.choices:
                    raise ValueError(f"Categorical dim {d.name} missing choices")

                self._cat_maps[d.name] = {v: i for i, v in enumerate(d.choices)}

    @staticmethod
    def from_space_json(space_json: str) -> "_SpaceCodec":
        """Create a codec from the JSON space specification used by the public API.

        This is called by :meth:`AsyncSimOptAgent.start_run` to parse the
        ``space_json`` argument passed to the tool ``start_async_optimization``.
        The resulting codec defines both the dimensionality of the optimizer's search
        space (used to configure SobolEngine) and the mapping from proposed points to
        simulation parameters.

        Args:
            space_json: JSON string defining a parameter space mapping, e.g.::

                {
                    "lr": {"type": "real", "low": 1e-4, "high": 1e-1},
                    "steps": {"type": "int", "low": 10, "high": 200},
                    "solver": {"type": "cat", "choices": ["a", "b", "c"]},
                }

        Returns:
            A configured :class:`_SpaceCodec` instance.

        Raises:
            ValueError: If an unsupported parameter type is specified.
            json.JSONDecodeError: If the JSON string is invalid.
        """
        spec = json.loads(space_json)
        dims: list[_Dim] = []
        for k, v in spec.items():
            t = str(v.get("type", "real")).lower()
            if t == "real":
                dims.append(_Dim(k, t, float(v["low"]), float(v["high"])))
            elif t == "int":
                dims.append(_Dim(k, t, int(v["low"]), int(v["high"])))
            elif t == "cat":
                ch = list(v["choices"])
                dims.append(_Dim(k, t, choices=ch))
            else:
                raise ValueError(f"Unsupported space type for {k}: {t}")

        return _SpaceCodec(dims)

    def encode_one(self, params: dict[str, object]) -> list[float]:
        """Encode a parameter dictionary into normalized coordinates.

        The output ordering matches ``self.dims`` and is suitable for constructing
        training inputs for the GP. While the current orchestration path primarily
        starts from normalized proposals (Sobol/BoTorch) and uses :meth:`decode_one`,
        this method is useful for seeding runs from explicit parameter dicts.

        Args:
            params: Dictionary mapping parameter names to their values.

        Returns:
            List of normalized parameter values in ``[0, 1]``.

        Raises:
            ValueError: If a categorical value is not in the allowed choices.
            KeyError: If a required parameter is missing from ``params``.
            RuntimeError: If an unknown dimension kind is encountered.
        """
        xs: list[float] = []
        for d in self.dims:
            v = params[d.name]
            if d.kind == "real":
                assert d.low is not None and d.high is not None
                x = (float(v) - float(d.low)) / (float(d.high) - float(d.low))
                xs.append(float(min(max(x, 0.0), 1.0)))
            elif d.kind == "int":
                assert d.low is not None and d.high is not None
                x = (int(v) - int(d.low)) / (float(int(d.high) - int(d.low)) or 1.0)
                xs.append(float(min(max(x, 0.0), 1.0)))
            elif d.kind == "cat":
                assert d.choices is not None
                idx = self._cat_maps[d.name].get(v)
                if idx is None:
                    raise ValueError(f"Value {v!r} not in choices for {d.name}")
                denom = max(len(d.choices) - 1, 1)
                xs.append(float(idx) / float(denom))
            else:  # pragma: no cover
                raise RuntimeError("unknown dim kind")

        return xs

    def encode_one_with_policy(
        self, params: dict[str, object], policy: SpaceChangePolicy
    ) -> list[float]:
        """Encode a parameter dictionary respecting a space-change policy.

        This helper is intended for restart scenarios where an existing trial's
        parameter dictionary may not exactly match the current codec's dimensions
        (e.g., some parameters were added or removed). The policy controls whether
        missing keys are filled with a default normalized value and whether extra
        keys are ignored.

        Behaviour:
        - Missing keys (present in codec.dims but not in params): if
          policy.allow_additions is True, the returned normalized vector contains
          ``policy.default_new_param_normalized`` at that position; otherwise a
          KeyError is raised.
        - Extra keys (present in params but not in codec.dims): if
          policy.allow_removals is True they are ignored; otherwise a KeyError is
          raised. Known submit metadata keys (e.g. 'sim_title', 'job_script') are
          treated as ignorable and will not cause a KeyError.
        - Numeric values outside the dim bounds are clamped into [low, high]
          before normalization.

        Args:
            params: Dictionary mapping parameter names to their values (from a
                previous run or external source).
            policy: SpaceChangePolicy controlling additions/removals/defaults.

        Returns:
            List of normalized parameter values in [0, 1], ordered to match
            ``self.dims``.
        """
        # Recognize a small set of submit-related metadata keys that are commonly
        # merged into params at submission time. These should be ignored for the
        # purpose of encoding into the optimizer's search space.
        META_PARAM_KEYS = {"sim_title", "job_script"}

        # Check for unexpected extra keys but allow silent filtering of known
        # metadata keys so users do not always need to pass --allow-space-removals.
        param_keys = set(params.keys())
        dim_names = [d.name for d in self.dims]
        extra = param_keys.difference(dim_names)
        if extra:
            # Remove any metadata keys from the reported extra set
            extra_non_meta = extra.difference(META_PARAM_KEYS)
            if extra_non_meta and not policy.allow_removals:
                raise KeyError(
                    f"Unexpected parameter keys not present in space: {extra_non_meta}"
                )
            meta_present = extra.intersection(META_PARAM_KEYS)
            if meta_present:
                logging.getLogger("AsyncSimOptAgent").debug(
                    f"Ignoring submit-metadata keys when encoding params: "
                    f"{sorted(list(meta_present))}"
                )

        xs: list[float] = []
        for d in self.dims:
            if d.name not in params:
                if policy.allow_additions:
                    # Use the provided normalized default (clamped to [0,1])
                    x = float(min(max(policy.default_new_param_normalized, 0.0), 1.0))
                    xs.append(x)
                    continue
                else:
                    raise KeyError(f"Missing parameter for dim {d.name}")

            v = params[d.name]
            if d.kind == "real":
                assert d.low is not None and d.high is not None
                # Clamp the raw value into [low, high] before normalization.
                val = float(v)
                lo = float(d.low)
                hi = float(d.high)
                if val < lo:
                    val = lo
                if val > hi:
                    val = hi
                rng = hi - lo
                x = (val - lo) / (rng if rng != 0.0 else 1.0)
                xs.append(float(min(max(x, 0.0), 1.0)))

            elif d.kind == "int":
                assert d.low is not None and d.high is not None
                lo = int(d.low)
                hi = int(d.high)
                ival = int(v)
                if ival < lo:
                    ival = lo
                if ival > hi:
                    ival = hi
                denom = int(hi - lo) or 1
                x = (ival - lo) / float(denom)
                xs.append(float(min(max(x, 0.0), 1.0)))

            elif d.kind == "cat":
                assert d.choices is not None
                idx = self._cat_maps[d.name].get(v)
                if idx is None:
                    raise ValueError(f"Value {v!r} not in choices for {d.name}")
                denom = max(len(d.choices) - 1, 1)
                xs.append(float(idx) / float(denom))

            else:  # pragma: no cover
                raise RuntimeError("unknown dim kind")

        return xs

    def decode_one(self, x_normalized: list[float]) -> dict[str, object]:
        """Decode normalized coordinates into a simulator-facing parameter dict.

        This is the primary direction used by :class:`AsyncSimOptAgent`: Sobol points
        and BoTorch candidates are generated in normalized space, then decoded into
        ``params`` passed into :meth:`AsyncSimOptAgent._submit_one` and ultimately
        :meth:`AsyncSimAgent.submit_job`.

        Notes:
            - Integer parameters are rounded and clamped to ``[low, high]``.
            - Categorical parameters are decoded by rounding to the nearest choice
              index.

        Args:
            x_normalized: List of normalized values in ``[0, 1]``.

        Returns:
            Dictionary mapping parameter names to decoded values.

        Raises:
            AssertionError: If the length of ``x_normalized`` does not match the
                dimension count.
        """
        out: dict[str, object] = {}
        assert len(x_normalized) == len(self.dims)

        for xi, d in zip(x_normalized, self.dims):
            xi = float(min(max(xi, 0.0), 1.0))
            if d.kind == "real":
                assert d.low is not None and d.high is not None
                val = float(d.low) + xi * (float(d.high) - float(d.low))
                out[d.name] = val
            elif d.kind == "int":
                assert d.low is not None and d.high is not None
                lo, hi = int(d.low), int(d.high)
                val = int(round(lo + xi * (hi - lo)))
                val = int(min(max(val, lo), hi))
                out[d.name] = val
            elif d.kind == "cat":
                assert d.choices is not None
                denom = max(len(d.choices) - 1, 1)
                idx = int(round(xi * denom))
                idx = int(min(max(idx, 0), len(d.choices) - 1))
                out[d.name] = d.choices[idx]

        return out

    def bounds01(self) -> tuple[Tensor, Tensor]:
        """Return unit-hypercube bounds as tensors.

        This is a convenience for acquisition optimization (e.g., BoTorch
        ``optimize_acqf``), where bounds are typically expressed as 0/1 vectors.
        The current implementation of :meth:`AsyncSimOptAgent._propose_one` builds the
        same bounds directly, but callers can use this helper for consistency.

        Returns:
            Tuple ``(lb, ub)`` of tensors, each of shape ``(dim,)``, with all zeros
            and all ones respectively.
        """
        lb = torch.zeros(self.dim)
        ub = torch.ones(self.dim)

        return lb, ub


# ---------------------------- Optimization records ---------------------------
# Per trial we track: proposed params + normalized x, the associated job_id, the
# lifecycle status, and (when available) the extracted metric.
# Per run we track: the full trial list + in-flight mapping;
# "completed" means the job finished and a usable metric was recorded for the trial.
@dataclass(slots=True)
class TrialRecord:
    """Mutable state for tracking trials during optimization.

    A TrialRecord is created when the controller (embodied by
    `AsyncSimOptAgent._orchestrate_run()`) proposes a candidate point and is
    updated as its corresponding simulation job moves through PENDING/RUNNING to a
    terminal state. The orchestration loop uses these records to correlate job_id
    back to params and to accumulate (x_normalized, metric) pairs for GP training.

    Args:
        trial_id: Unique identifier for this trial within an optimization run
        params: Dictionary of parameter values for this trial
        x_normalized: Normalized [0,1] representation of the parameters
        job_id: SLURM job ID if submitted, or None if submission failed
        status: Current status of the trial (PENDING/RUNNING/COMPLETED/FAILED/CANCELLED)
        metric: Evaluation metric value if completed, or None otherwise
        feasible: Whether the trial succeeded (True) or crashed/failed (False).
                 Set when status transitions to terminal state. Used for training
                 the feasibility classification GP in hidden constraint learning.
    """

    trial_id: int
    params: dict[str, object]
    x_normalized: list[float]
    job_id: str | None = None
    status: str = "PENDING"  # PENDING/RUNNING/COMPLETED/FAILED/CANCELLED
    metric: float | None = None
    # Mirrors JobInfo.cancel_reason. Used by resume to decide whether a
    # CANCELLED trial should be resubmitted: "orchestrator_walltime" (or any
    # non-"user"/None value) is resubmitted to continue the campaign, while
    # "user" (explicit stop) is left CANCELLED. None means not cancelled or a
    # legacy/externally-observed cancellation.
    cancel_reason: str | None = None
    # Feasibility flag for hidden constraint learning
    feasible: bool | None = None


@dataclass(slots=True)
class OptimizationRun:
    """Mutable state and configuration for an asynchronous optimization run.

    An OptimizationRun is the single source of truth for one in-progress (or
    completed) optimization session. It is created by
    :meth:`AsyncSimOptAgent.start_run`,
    stored as the agent's single run, and then passed to the background
    controller loop :meth:`AsyncSimOptAgent._orchestrate_run`.

    The orchestrator uses this object to (a) decide what to launch next
    (via :meth:`completed_count` and :meth:`in_flight_count`), (b) map SLURM
    ``job_id`` values back to the corresponding trial (via ``in_flight``) in
    :meth:`AsyncSimOptAgent._collect_completions`, and (c) accumulate completed
    ``(x_normalized, metric)`` pairs for GP training in
    :meth:`AsyncSimOptAgent._build_train_data` and candidate proposal in
    :meth:`AsyncSimOptAgent._submit_model_batch`.

    Args:
        run_id: Unique identifier for this optimization run
        setup_tool_name: Name of the setup tool to use for job submission
        codec: SpaceCodec for parameter encoding/decoding
        goal: Optimization direction ('max' or 'min')
        total_evals: Total number of successful evaluations to perform
        init_batch_size: Size of initial batch of points to evaluate
        max_concurrent_jobs: Maximum number of concurrent jobs to maintain
        max_total_jobs: Maximum number of jobs submitted during optimization process.
        run_prefix: Directory prefix for trial runs
        deck_filename: Input deck filename for simulations
        sim_output_file: Output filename for simulation results
        postprocess_tool_name: Name of tool to extract metrics from simulation output
        setup_args: Additional arguments for job setup
        submit_args: Additional arguments for job submission
        check_status_args: Additional arguments for job status check
        post_args: Additional arguments for job post-processing
        optimizer: BoTorch/GPyTorch/Sobol tunables (surrogate + acquisition +
            Sobol init) parsed from the run-spec ``optimizer:`` block. Defaults
            reproduce the previously-hardcoded behavior exactly.
        tick_seconds: Controller update interval in seconds
        enable_feasibility_learning: If True, maintain a classification GP to model
            p(feasible | x) and weight the acquisition function by predicted feasibility.
            Use this when some parameter configurations cause simulations to crash due
            to hidden constraints (e.g., geometric overlap). Default False.
        owning_agent: AsyncSimAgent responsible for job submission/monitoring
        registry_path: Path to the job registry for this optimization run
        trials: List of all trials in this optimization run
        next_trial_idx: Index to use for the next trial
        in_flight: Mapping from job_id to trial_id for active jobs
        trials_by_job_id: Mapping from job_id to its TrialRecord. Used to look
            up a trial by job_id rather than by list position, because the
            position of a record in ``trials`` does not necessarily equal its
            ``trial_id`` (trials are appended in submission-completion order
            under concurrent submission, and re-ordered on resume).
        best_metric: Best metric value found so far
        best_params: Parameters that produced the best metric
        done: Whether the optimization run is complete
        error: Error message if the run failed, or None
    """

    run_id: str
    setup_tool_name: str
    codec: _SpaceCodec
    goal: str
    total_evals: int
    init_batch_size: int
    max_concurrent_jobs: int
    run_prefix: str
    deck_filename: str
    sim_output_file: str
    tick_seconds: float
    owning_agent: AsyncSimAgent
    registry_path: str
    max_total_jobs: int | None = None
    postprocess_tool_name: str | None = None
    setup_args: dict[str, object] | None = None
    submit_args: dict[str, object] | None = None
    check_status_args: dict[str, object] | None = None
    post_args: dict[str, object] | None = None
    # BoTorch/GPyTorch/Sobol tunables from the run-spec ``optimizer:`` block.
    # Defaults reproduce the previously-hardcoded behavior exactly.
    optimizer: OptimizerConfig = field(default_factory=OptimizerConfig)
    # BO health-diagnostics persistence settings from the run-spec
    # ``diagnostics:`` block. Defaults: diagnostics on.
    diagnostics: DiagnosticsConfig = field(default_factory=DiagnosticsConfig)
    enable_feasibility_learning: bool = False

    # live state
    trials: list[TrialRecord] = field(default_factory=list)
    next_trial_idx: int = 0
    in_flight: dict[str, int] = field(default_factory=dict)  # job_id -> trial_id
    # Monotonic per-tick counter for diagnostics records (across the whole run).
    diagnostic_tick_index: int = 0
    # Resume-generation counter: 0 for the first process, incremented on each
    # resume so diagnostics analysis can see resume boundaries.
    diagnostic_resume_generation: int = 0
    # job_id -> TrialRecord. Kept in sync with `trials` at every append site so
    # completions can be matched to the correct record by job_id (not by the
    # record's position in `trials`, which is NOT guaranteed to equal trial_id).
    trials_by_job_id: dict[str, TrialRecord] = field(default_factory=dict)
    best_metric: float | None = None
    best_params: dict[str, object] | None = None
    done: bool = False
    error: str | None = None

    def register_trial(self, tr: TrialRecord) -> None:
        """Append a trial and index it by job_id for O(1) lookup.

        Use this instead of ``trials.append`` so ``trials_by_job_id`` stays in
        sync. Trials whose ``job_id`` is None (e.g. failed submissions) are
        appended but not indexed, since they can never be matched to a job.
        """
        self.trials.append(tr)
        if tr.job_id is not None:
            self.trials_by_job_id[str(tr.job_id)] = tr

    def completed_count(self) -> int:
        """Count the number of successfully completed trials.

        This is the primary "progress" signal for the orchestrator:
        :meth:`AsyncSimOptAgent._orchestrate_run` uses it to determine whether the run
        has reached ``total_evals``, to compute how many additional jobs are needed, and
        to decide when there is enough data to switch from Sobol exploration to GP-driven
        proposals.

        Returns:
            Number of trials with status COMPLETED
        """
        return sum(1 for t in self.trials if t.status == "COMPLETED")

    def in_flight_count(self) -> int:
        """Count the number of active trials that haven't completed yet.

        The orchestrator (:meth:`AsyncSimOptAgent._orchestrate_run`) uses this to enforce
        the concurrency cap ``max_concurrent_jobs`` and to decide when a run can
        terminate (i.e., no in-flight work remains). The completion handler
        (:meth:`AsyncSimOptAgent._collect_completions`) updates the underlying trial
        statuses that this count depends on.

        This uses the authoritative ``in_flight`` dictionary which maps job IDs to
        trial IDs, rather than counting trial statuses, to avoid counting phantom/
        orphaned trials that have status PENDING/RUNNING but no actual active job.

        Returns:
            Number of trials currently in-flight (tracked in the in_flight dict)
        """
        return len(self.in_flight)


# ----------------------------- AsyncSimOptAgent ------------------------------
class AsyncSimOptAgent:
    """Asynchronous Bayesian optimizer built on an AsyncSimAgent subagent.

    Each run is orchestrated by a background asyncio task that submits
    jobs via the owning AsyncSimAgent, watches for completions, updates a GP
    surrogate in BoTorch, and proposes new candidates with pending-aware NEI.

    Args:
        workspace: Directory for optimizer state/work.
        sim_agent: The AsyncSimAgent subagent used to execute simulations.
        override_subagent_workspaces: If True, rewrite subagent workspaces to
            be nested in this agent's workspace for path compatibility.
        system_prompt: Optional extra system instructions.
    """

    def __init__(
        self,
        workspace: str = "./workdir_async_opt",
        sim_agent: AsyncSimAgent | None = None,
        default_run_dirname: str = "async_opt_auto",
        default_deck_filename: str = "input.in",
        override_subagent_workspaces: bool = True,
    ) -> None:
        """Initialize the AsyncSimOptAgent.

        Args:
            workspace: Directory for optimizer state and work files
            sim_agent: The AsyncSimAgent subagent used to execute simulations
            default_run_dirname: Default directory name for optimization runs
            default_deck_filename: Default filename for simulation input decks
            override_subagent_workspaces: If True, rewrite subagent workspaces to be
                nested in this agent's workspace for path compatibility

        Raises:
            ValueError: If sim_agent is None
            ValueError: If the subagent workspace is incompatible with optimizer
                workspace
        """
        self.workspace = os.path.abspath(workspace)
        os.makedirs(self.workspace, exist_ok=True)
        self.default_run_dirname = default_run_dirname
        self.default_deck_filename = default_deck_filename
        self.init_batch_idx = 0  # track samples submitted in the initial design

        if sim_agent is None:
            raise ValueError("sim_agent must be an AsyncSimAgent instance")

        # Optionally nest the subagent workspace for consistency
        if override_subagent_workspaces:
            sub_ws = os.path.abspath(os.path.join(self.workspace, "async_subagent_0"))
            os.makedirs(sub_ws, exist_ok=True)
            sim_agent.workspace = sub_ws
        else:
            opt_ws_abs = self.workspace  # Already absolute from initialization
            aw = os.path.abspath(sim_agent.workspace)
            if not (aw.startswith(opt_ws_abs) or opt_ws_abs.startswith(aw)):
                raise ValueError(
                    f"Subagent workspace '{aw}' not compatible with optimizer "
                    f"workspace '{opt_ws_abs}'. Nest workspaces or enable "
                    "override_subagent_workspaces."
                )

        self._subagent: AsyncSimAgent = sim_agent
        self.logger = logging.getLogger("AsyncSimOptAgent")
        if not self.logger.handlers:
            handler = logging.StreamHandler()
            fmt = logging.Formatter(
                "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
            )
            handler.setFormatter(fmt)
            self.logger.addHandler(handler)
            self.logger.setLevel(logging.INFO)

        # Derive the single setup and (optional) postprocess tool names from the
        # subagent's registry. There is exactly one of each per run.
        reg = sim_agent.get_tool_registry()
        setup_names = list(reg.get("setup", {}).keys())
        if len(setup_names) != 1:
            raise ValueError(
                f"sim_agent must expose exactly one setup tool; found {len(setup_names)}"
            )
        self._setup_name: str = setup_names[0]
        post_names = list(reg.get("postprocess", {}).keys())
        self._postprocess_name: str | None = post_names[0] if post_names else None

        # Optimization run state (single run per agent instance)
        self._run: OptimizationRun | None = None
        self._run_task: asyncio.Task | None = None

        # Limits how many job submissions (setup + submit) run concurrently.
        # Created lazily in _orchestrate_run once the run's poolsize
        # (max_concurrent_jobs) and a running event loop are both available, so
        # that concurrent batch submission via asyncio.gather never exceeds the
        # configured pool size.
        self._submit_semaphore: asyncio.Semaphore | None = None

        # Thread-safe drain queue for per-tick BO diagnostics records. The
        # orchestration coroutine (which may run in a background thread with its
        # own event loop) appends dict records here under `_diag_lock`; the
        # runner (in the main thread) periodically drains them via
        # `drain_diagnostics()` and persists them to `bo_diagnostics.json`. This
        # mirrors the polling model used for status.json: the agent owns
        # in-memory records, the runner owns file I/O.
        self._diagnostic_records: list[dict[str, object]] = []
        self._diagnostic_lock = threading.Lock()
        # The one-time reference block (expected uniform distance, gp_min_samples,
        # BoTorch default lengthscale median) computed at run start; drained once
        # by the runner and written into the file's top-level `reference` field.
        self._diagnostic_reference: dict[str, object] | None = None

    @property
    def run(self) -> OptimizationRun | None:
        """The single optimization run managed by this agent, if any."""
        return self._run

    @property
    def run_task(self) -> asyncio.Task | None:
        """The background orchestration task for the current run, if any."""
        return self._run_task

    # ---------------------------- Run lifecycle -----------------------------
    def status_dict(self, run: OptimizationRun) -> dict[str, object]:
        """Create a lightweight status snapshot for an optimization run.

        This is the central formatting helper for inspection tools and the CLI.
        It is intentionally side-effect free and does not perform any SLURM
        queries or simulation post-processing. It reports the best-effort state already
        recorded on the :class:`OptimizationRun` and its :class:`TrialRecord` entries,
        including progress counters (``completed``/``in_flight``) computed via
        :meth:`OptimizationRun.completed_count` and
        :meth:`OptimizationRun.in_flight_count`.

        Args:
            run: The optimization run to summarize.

        Returns:
            Dictionary with key status fields (IDs, progress counts, best-so-far, and
            terminal/error flags) suitable for display or serialization.
        """
        return {
            "run_id": run.run_id,
            "setup_tool_name": run.setup_tool_name,
            "goal": run.goal,
            "total_evals": run.total_evals,
            "completed": run.completed_count(),
            "in_flight": run.in_flight_count(),
            "best_metric": run.best_metric,
            "best_params": run.best_params,
            "done": run.done,
            "error": run.error,
            "optimizer": run.optimizer.to_dict(),
            "diagnostics": run.diagnostics.to_dict(),
        }

    def start_run(
        self,
        *,
        run_id: str,
        setup_tool_name: str,
        space_json: str,
        goal: str,
        total_evals: int,
        init_batch_size: int,
        max_concurrent_jobs: int,
        max_total_jobs: int | None,
        run_prefix: str,
        deck_filename: str,
        sim_output_file: str,
        postprocess_tool_name: str | None,
        setup_args: dict[str, object] | None,
        submit_args: dict[str, object] | None,
        check_status_args: dict[str, object] | None,
        post_args: dict[str, object] | None,
        tick_seconds: float,
        optimizer_config: OptimizerConfig | None = None,
        diagnostics_config: DiagnosticsConfig | None = None,
        enable_feasibility_learning: bool = False,
    ) -> str:
        """Start a new asynchronous optimization run and schedule its controller.

        This method is the programmatic entry point. It uses the single owning
        :class:`AsyncSimAgent` subagent, builds a
        :class:`_SpaceCodec` from ``space_json``, creates an
        :class:`OptimizationRun` record, stores it as the agent's single run, and
        schedules the background orchestration coroutine
        :meth:`_orchestrate_run` (either on the current asyncio loop or in a
        background thread if no loop is running).

        The returned ``run_id`` is the handle used by other tools and programmatic
        callers to query status (:meth:`status_dict`) or to stop a run.

        Args:
            run_id: String of form "opt-%Y%m%d-%H%M%S-<time>" created by
                    `prepare_run_directory`.
            setup_tool_name: Name of the setup tool to use for job submission.
            space_json: JSON string defining the parameter space.
            goal: Optimization direction ('max' or 'min').
            total_evals: Total number of successful evaluations to perform.
            init_batch_size: Size of initial batch of points to evaluate.
            max_concurrent_jobs: Maximum number of concurrent jobs to maintain.
            max_total_jobs: Maximum total jobs to submit (including failures). If
                            None, defaults to DEFAULT_MAX_TOTAL_JOBS (500) to
                            guard against an indefinite run.
            run_prefix: Directory prefix for trial runs.
            deck_filename: Input deck filename for simulations.
            sim_output_file: Output filename for simulation results.
            postprocess_tool_name: Name of tool to extract metrics from outputs.
            setup_args: Additional arguments for job setup.
            submit_args: Additional arguments for job submission.
            check_status_args: Additional arguments for job status check.
            post_args: Additional arguments for job post-processing.
            tick_seconds: Controller update interval in seconds.
            optimizer_config: Optional :class:`OptimizerConfig` with
                BoTorch/GPyTorch/Sobol tunables. When ``None``, all defaults are
                used, reproducing the previously-hardcoded behavior exactly.
            diagnostics_config: Optional :class:`DiagnosticsConfig` controlling
                BO health-diagnostics persistence. When ``None``, defaults are
                used (diagnostics enabled).
            enable_feasibility_learning: If True, enable feasibility-weighted BO.
                Maintains a classification GP to model p(feasible | x) and weights
                the acquisition function by predicted feasibility. Use when some
                parameter configurations cause simulations to crash due to hidden
                constraints (e.g., geometric overlap). Default False.

        Returns:
            Unique run_id for the new optimization run.

        Raises:
            ValueError: If setup_tool_name is not registered.
            RuntimeError: If no postprocess tool is available for the setup tool.

        """
        # Validate that this setup tool name matches the single configured
        # setup tool for the owning subagent.
        if setup_tool_name != self._setup_name:
            raise ValueError(f"Unknown setup tool: {setup_tool_name}")

        # There is a single owning AsyncSimAgent for all submissions/monitoring.
        owning = self._subagent

        # Choose a default postprocess tool if one wasn't provided.
        # Postprocess tools are used to extract the scalar metric from job outputs;
        # without one, the run cannot produce training targets for the surrogate.
        if not postprocess_tool_name:
            if self._postprocess_name is None:
                raise RuntimeError(
                    f"No postprocess tool available for setup '{setup_tool_name}'"
                )
            postprocess_tool_name = self._postprocess_name

        # Parse/compile the parameter-space definition into an encoder/decoder.
        # The codec determines the dimensionality used by Sobol/BoTorch.
        codec = _SpaceCodec.from_space_json(space_json)

        # Fail fast if the requested initial design is too small to ever fit a GP.
        # The orchestrator only switches from Sobol exploration to GP-driven
        # acquisition once at least `_gp_min_samples(codec.dim)` trials complete.
        # If `init_batch_size` is below that threshold, the Sobol design would be
        # exhausted before enough data exists to build a surrogate, and the run
        # would otherwise stall indefinitely. Reject the run here with an
        # actionable message before any jobs are submitted.
        gp_min = _gp_min_samples(codec.dim)
        if int(init_batch_size) < gp_min:
            raise ValueError(
                f"init_batch_size ({int(init_batch_size)}) is too small for a "
                f"{codec.dim}-dimensional parameter space. At least {gp_min} "
                f"initial samples are required before a GP surrogate can be fit "
                f"(minimum = max(3, dim + 1)). Increase init_batch_size to at "
                f"least {gp_min}."
            )

        # Create the run directory structure
        # NOTE: This directory structure should already be created.
        # Frontend submission: `optimize_runner.main` will call `prepare_run_directory`
        # prior to `AsyncSimOptAgent.start_run()`
        # Backend submission: `cli.submit_backend` will call `prepare_run_directory`.
        # Then `optimize_runner.main()` will be called with a `run_dir` argument and
        # `AsyncSimOptAgent.start_run()` will execute locally within `run_dir` using
        # workspace derived from `run_dir`.
        run_base_dir = os.path.abspath(
            os.path.join(owning.workspace, run_prefix + f"_{setup_tool_name}", run_id)
        )

        # Point the owning agent's registry at this run's directory. All job
        # reads/writes for this run stay within the run's `opt-<TIMESTAMP>`
        # directory; the path is not reverted afterward.
        registry_path = os.path.join(run_base_dir, "job_registry.json")
        owning.job_registry_path = registry_path

        # Materialize the run configuration + mutable state container.
        # This object is passed through the entire orchestration loop.
        # Resolve the max_total_jobs cap up front for readability: use the
        # explicit value when provided, otherwise fall back to the default.
        if max_total_jobs is not None:
            resolved_max_total_jobs = int(max_total_jobs)
        else:
            resolved_max_total_jobs = DEFAULT_MAX_TOTAL_JOBS
        run = OptimizationRun(
            run_id=run_id,
            setup_tool_name=setup_tool_name,
            codec=codec,
            goal=str(goal).lower(),
            total_evals=int(total_evals),
            init_batch_size=int(init_batch_size),
            max_concurrent_jobs=int(max_concurrent_jobs),
            max_total_jobs=resolved_max_total_jobs,
            run_prefix=run_prefix,
            deck_filename=deck_filename or self.default_deck_filename,
            sim_output_file=sim_output_file,
            postprocess_tool_name=postprocess_tool_name,
            setup_args=setup_args,
            submit_args=submit_args,
            check_status_args=check_status_args,
            post_args=post_args,
            tick_seconds=float(tick_seconds),
            enable_feasibility_learning=bool(enable_feasibility_learning),
            owning_agent=owning,
            registry_path=registry_path,
            optimizer=optimizer_config or OptimizerConfig(),
            diagnostics=diagnostics_config or DiagnosticsConfig(),
        )
        # Register the single run managed by this agent.
        self._run = run

        # Compute the one-time diagnostics reference block (yardsticks for the
        # analysis layer) so the runner can write it into bo_diagnostics.json.
        try:
            self._diagnostic_reference = self._diagnostic_build_reference(run)
        except Exception:
            self._diagnostic_reference = None

        # Kick off orchestration.
        # Prefer scheduling on the current asyncio loop when available (common in
        # async applications). If no running loop exists, spin up a dedicated thread
        # and run the coroutine to completion there.
        try:
            loop = asyncio.get_running_loop()
            self._run_task = loop.create_task(self._orchestrate_run(run))
        except RuntimeError:
            # No running loop; run orchestration in a background thread loop.
            # In the thread branch, the task runs in a separate event loop/thread
            # and cannot be directly cancelled from this thread. We rely on
            # run.done flag and stop.flag for cancellation in this case.
            self._run_task = None

            async def _bg_coro() -> None:
                # Start the owning agent's job monitor on this event loop so it
                # remains active for the lifetime of the orchestrator.
                # Set auto_stop_when_idle=False so the monitor keeps running even
                # when there are no active jobs, allowing the optimizer to submit
                # more jobs as the optimization progresses.
                try:
                    await owning.start_job_monitor(
                        check_status_args=check_status_args,
                        post_args=post_args,
                        auto_stop_when_idle=False,
                    )
                except Exception as e:
                    self.logger.warning(f"Failed to start owning job monitor: {e}")

                await self._orchestrate_run(run)

            def _bg() -> None:
                asyncio.run(_bg_coro())

            t = threading.Thread(target=_bg, daemon=True)
            t.start()

        # Logging + return the handle used for subsequent status/stop calls.
        self.logger.info(f"Started async optimization run {run_id}")
        if enable_feasibility_learning:
            self.logger.info(
                "Feasibility learning ENABLED - will model p(feasible|x) "
                "to avoid crash-inducing parameter configurations"
            )
        else:
            self.logger.info("Feasibility learning disabled (standard BO)")

        return run_id

    async def cancel_all_jobs(
        self, run: OptimizationRun, *, reason: str = "user"
    ) -> None:
        """Attempt to cancel all active jobs for an optimization run.

        Makes a best-effort attempt to cancel all pending and running jobs
        associated with the given optimization run.

        Args:
            run: The optimization run whose jobs should be cancelled
            reason: Why the jobs are being cancelled. Threaded down to
                :meth:`AsyncSimAgent.cancel_job` and recorded on both the
                JobInfo and the TrialRecord so resume can gate auto-resubmit.
                ``"user"`` (default) marks an explicit stop that should NOT be
                resubmitted; ``"orchestrator_walltime"`` marks a signal-driven
                shutdown that SHOULD be resubmitted on resume.
        """
        # best-effort cancellation via the subagent. Each successful cancellation
        # persists to the run's `opt-<TIMESTAMP>` registry (the owning agent's
        # current `job_registry_path`), which is where all of this run's job state
        # lives.
        owning = run.owning_agent
        # Iterate over a snapshot: the orchestration thread may still be
        # registering trials while a stop is handled on the main thread.
        for tr in list(run.trials):
            if tr.job_id and tr.status in ("PENDING", "RUNNING"):
                try:
                    await owning.cancel_job(tr.job_id, reason=reason)
                    # Reflect the cancellation on the in-memory trial record so
                    # this session's resume gating sees the correct reason.
                    tr.status = "CANCELLED"
                    tr.cancel_reason = reason
                except Exception as e:
                    self.logger.warning(f"Failed to cancel job {tr.job_id}: {e}")

        # Also cancel jobs that are active in the registry but have no trial
        # record yet. `_submit_one` registers the TrialRecord only after
        # `submit_job` has launched the job, so a stop landing in between would
        # otherwise miss it and leave it running after the orchestrator exits.
        # `cancel_job` records the reason on the JobInfo, and resume rebuilds
        # trial state from the registry, so the job is resubmitted (or not)
        # exactly like a tracked one.
        for job_id in owning.list_active_jobs():
            try:
                await owning.cancel_job(job_id, reason=reason)
            except Exception as e:
                self.logger.warning(f"Failed to cancel job {job_id}: {e}")

    def merge_run_specs(
        self,
        base: dict,
        override: dict | None,
        policy: SpaceChangePolicy,
    ) -> dict:
        """Validate and merge a base run spec with optional overrides.

        The function enforces the merge rules described in the project plan:

        - setup_tool_name cannot change.
        - space may change only when the provided policy allows
          additions/removals.
        - goal, total_evals, init_batch_size, max_concurrent_jobs, and
          tick_seconds may be overridden.
        - deck_filename, sim_output_file, postprocess_tool_name, setup_args,
          submit_args, check_status_args, and post_args are allowed and apply
          to newly submitted jobs only.

        Args:
            base: Original run-spec mapping loaded from run_dir/run_spec.json.
            override: Optional overrides mapping (same shape as run-spec).
            policy: SpaceChangePolicy controlling allowed space edits.

        Returns:
            A new dict representing the merged run spec.

        Raises:
            ValueError: If merge rules are violated.
        """
        if override is None:
            override = {}

        merged = dict(base)  # shallow copy

        # setup_tool_name must match original
        if "setup_tool_name" in override:
            if override["setup_tool_name"] != base.get("setup_tool_name"):
                raise ValueError("Cannot change setup_tool_name when resuming a run")

        # Merge simple scalar overrides. For mappings like `submit_args` perform a
        # shallow merge so users can override specific submit args without losing the
        # base values recorded in the original run_spec.json.
        for key in (
            "goal",
            "total_evals",
            "init_batch_size",
            "max_concurrent_jobs",
            "max_total_jobs",
            "tick_seconds",
            "run_prefix",
            "deck_filename",
            "sim_output_file",
            "postprocess_tool_name",
            "setup_args",
            "submit_args",
            "check_status_args",
            "post_args",
            "optimizer",
            "diagnostics",
        ):
            if key in override and override[key] is not None:
                if key == "submit_args":
                    base_sa = base.get("submit_args")
                    override_sa = override.get("submit_args")
                    # If both are dict-like, merge them (override wins). Otherwise
                    # just use the override value.
                    if isinstance(base_sa, dict) and isinstance(override_sa, dict):
                        merged_sa: dict[str, object] = dict(base_sa)
                        merged_sa.update(override_sa)
                        merged["submit_args"] = merged_sa
                    else:
                        merged["submit_args"] = override_sa
                elif key == "setup_args":
                    base_sa = base.get("setup_args")
                    override_sa = override.get("setup_args")
                    # If both are dict-like, merge them (override wins). Otherwise
                    # just use the override value.
                    if isinstance(base_sa, dict) and isinstance(override_sa, dict):
                        merged_sa: dict[str, object] = dict(base_sa)
                        merged_sa.update(override_sa)
                        merged["setup_args"] = merged_sa
                    else:
                        merged["setup_args"] = override_sa
                elif key == "check_status_args":
                    base_csa = base.get("check_status_args")
                    override_csa = override.get("check_status_args")
                    # If both are dict-like, merge them (override wins). Otherwise
                    # just use the override value.
                    if isinstance(base_csa, dict) and isinstance(override_csa, dict):
                        merged_csa: dict[str, object] = dict(base_csa)
                        merged_csa.update(override_csa)
                        merged["check_status_args"] = merged_csa
                    else:
                        merged["check_status_args"] = override_csa
                elif key == "post_args":
                    base_pa = base.get("post_args")
                    override_pa = override.get("post_args")
                    # If both are dict-like, merge them (override wins). Otherwise
                    # just use the override value.
                    if isinstance(base_pa, dict) and isinstance(override_pa, dict):
                        merged_pa: dict[str, object] = dict(base_pa)
                        merged_pa.update(override_pa)
                        merged["post_args"] = merged_pa
                    else:
                        merged["post_args"] = override_pa
                elif key == "optimizer":
                    # The optimizer block is a nested mapping
                    # (acquisition/model/sobol, with model.lengthscale_prior
                    # deeper). Perform a recursive merge so a resume can override
                    # individual knobs (e.g. model.lengthscale_prior.median)
                    # without discarding the other resolved sub-keys recorded in
                    # the base run_spec.json. Because the kernel and acquisition
                    # function are fixed, such overrides are always safe on
                    # resume (same pipeline, refit on the same data).
                    base_opt = base.get("optimizer")
                    override_opt = override.get("optimizer")
                    if isinstance(base_opt, dict) and isinstance(override_opt, dict):
                        merged["optimizer"] = _deep_merge_dicts(base_opt, override_opt)
                    else:
                        merged["optimizer"] = override_opt
                elif key == "diagnostics":
                    # The diagnostics block is a small flat mapping
                    # (enabled/max_ticks_retained/downsample_factor). Deep-merge
                    # so a resume can override individual knobs without dropping
                    # the others recorded in the base run_spec.json.
                    base_diag = base.get("diagnostics")
                    override_diag = override.get("diagnostics")
                    if isinstance(base_diag, dict) and isinstance(override_diag, dict):
                        merged["diagnostics"] = _deep_merge_dicts(
                            base_diag, override_diag
                        )
                    else:
                        merged["diagnostics"] = override_diag
                else:
                    merged[key] = override[key]

        # Handle space merging and validation
        base_space = base.get("space")
        override_space = override.get("space")
        if override_space is None:
            merged_space = base_space
        else:
            # Both spaces should be mappings
            if not isinstance(base_space, dict) or not isinstance(override_space, dict):
                raise ValueError("Space specifications must be mappings")

            base_keys = set(base_space.keys())
            override_keys = set(override_space.keys())
            added = override_keys.difference(base_keys)
            removed = base_keys.difference(override_keys)

            if added and not policy.allow_additions:
                raise ValueError(
                    f"Space additions not allowed by policy: {sorted(list(added))}"
                )
            if removed and not policy.allow_removals:
                raise ValueError(
                    f"Space removals not allowed by policy: {sorted(list(removed))}"
                )

            merged_space = override_space

        merged["space"] = merged_space

        return merged

    async def resume_run(
        self,
        run_dir: str,
        setup_tool_name: str,
        *,
        space_json: str | None = None,
        goal: str | None = None,
        total_evals: int | None = None,
        init_batch_size: int | None = None,
        max_concurrent_jobs: int | None = None,
        max_total_jobs: int | None = None,
        run_prefix: str | None = None,
        deck_filename: str | None = None,
        sim_output_file: str | None = None,
        postprocess_tool_name: str | None = None,
        setup_args: dict[str, object] | None = None,
        submit_args: dict[str, object] | None = None,
        check_status_args: dict[str, object] | None = None,
        post_args: dict[str, object] | None = None,
        tick_seconds: float | None = None,
        optimizer: dict[str, object] | None = None,
        diagnostics: dict[str, object] | None = None,
        enable_feasibility_learning: bool | None = None,
        policy: SpaceChangePolicy | None = None,
    ) -> str:
        """Resume an optimization run from an existing run directory.

        This reconstructs an OptimizationRun and its TrialRecord entries from the
        existing run directory, attaches the owning subagent to its saved
        job_registry.json, and restarts orchestration.

        Args:
            run_dir: Path to the existing run directory (contains run_spec.json and
                job_registry.json).
            setup_tool_name: Name of setup tool to use; must match the original
                run_spec.json value.
            space_json: Optional JSON string to override the space mapping.
            goal: Optional override for optimization goal ('max'|'min').
            total_evals: Optional override for total_evals target.
            init_batch_size: Optional override for initial batch size.
            max_concurrent_jobs: Optional override for concurrency cap.
            max_total_jobs: Optional override for maximum total jobs limit.
            run_prefix: Optional override for run_prefix.
            deck_filename: Optional override for deck filename (for new submissions).
            sim_output_file: Optional override for sim output filename.
            postprocess_tool_name: Optional override for postprocess tool name.
            setup_args: Optional override for setup args mapping.
            submit_args: Optional override for submit args mapping.
            check_status_args: Optional override for status args mapping.
            post_args: Optional override for post args mapping.
            tick_seconds: Optional override for orchestration tick interval.
            optimizer: Optional override mapping for the nested ``optimizer:``
                block (acquisition/model/sobol tunables). Deep-merged onto the
                base run-spec's optimizer block, so unspecified sub-keys are
                preserved. Safe on resume because the kernel and acquisition
                function are fixed (same pipeline, refit on the same data).
            diagnostics: Optional override mapping for the nested
                ``diagnostics:`` block (BO health-diagnostics persistence
                settings). Merged onto the base run-spec's diagnostics block.
            enable_feasibility_learning: Optional override for feasibility learning flag.
            policy: SpaceChangePolicy controlling allowed space edits and defaults.

        Returns:
            The resumed run_id string.

        Raises:
            FileNotFoundError: If required files are missing in run_dir.
            ValueError: If merge rules are violated or registry is malformed.
        """
        # Normalize inputs and defaults
        run_dir_abs = os.path.abspath(run_dir)
        if not os.path.exists(run_dir_abs):
            raise FileNotFoundError(f"run_dir not found: {run_dir_abs}")

        run_spec_path = os.path.join(run_dir_abs, "run_spec.json")
        if not os.path.exists(run_spec_path):
            raise FileNotFoundError(f"run_spec.json not found in {run_dir_abs}")

        # Load base run spec (saved as JSON by optimize_runner)
        with open(run_spec_path, encoding="utf-8") as f:
            base_spec = json.load(f)
        if not isinstance(base_spec, dict):
            raise ValueError("run_spec.json must contain a mapping")

        # Ensure setup tool matches original
        orig_setup = str(base_spec.get("setup_tool_name", ""))
        if setup_tool_name != orig_setup:
            raise ValueError(
                "Provided setup_tool_name does not match original run_spec.json"
            )

        # Build override mapping from provided optional args
        override: dict = {}
        if space_json is not None:
            override_space = json.loads(space_json)
            override["space"] = override_space
        if goal is not None:
            override["goal"] = str(goal).lower()
        if total_evals is not None:
            override["total_evals"] = int(total_evals)
        if init_batch_size is not None:
            override["init_batch_size"] = int(init_batch_size)
        if max_concurrent_jobs is not None:
            override["max_concurrent_jobs"] = int(max_concurrent_jobs)
        if max_total_jobs is not None:
            override["max_total_jobs"] = int(max_total_jobs)
        if run_prefix is not None:
            override["run_prefix"] = run_prefix
        if deck_filename is not None:
            override["deck_filename"] = deck_filename
        if sim_output_file is not None:
            override["sim_output_file"] = sim_output_file
        if postprocess_tool_name is not None:
            override["postprocess_tool_name"] = postprocess_tool_name
        if setup_args is not None:
            override["setup_args"] = setup_args
        if submit_args is not None:
            override["submit_args"] = submit_args
        if check_status_args is not None:
            override["check_status_args"] = check_status_args
        if post_args is not None:
            override["post_args"] = post_args
        if tick_seconds is not None:
            override["tick_seconds"] = float(tick_seconds)
        if optimizer is not None:
            override["optimizer"] = optimizer
        if diagnostics is not None:
            override["diagnostics"] = diagnostics
        if enable_feasibility_learning is not None:
            override["enable_feasibility_learning"] = bool(enable_feasibility_learning)

        policy = policy or SpaceChangePolicy()

        # Validate job registry file exists and looks sane
        registry_path = os.path.join(run_dir_abs, "job_registry.json")
        if not os.path.exists(registry_path):
            raise FileNotFoundError(f"job_registry.json not found in {run_dir_abs}")
        try:
            with open(registry_path, encoding="utf-8") as f:
                raw = json.load(f)
            if not isinstance(raw, dict) or (
                "active_jobs" not in raw and "completed_jobs" not in raw
            ):
                raise ValueError(
                    "job_registry.json malformed: expected active/completed"
                )
        except json.JSONDecodeError as e:
            raise ValueError(f"job_registry.json malformed JSON: {e}")

        # Validate and merge specs according to policy
        merged_spec = self.merge_run_specs(base_spec, override, policy)

        # Build codec from merged spec's space
        space_node = merged_spec.get("space")
        if not isinstance(space_node, dict):
            raise ValueError("merged run spec 'space' must be a mapping")
        final_space_json = json.dumps(space_node)
        codec = _SpaceCodec.from_space_json(final_space_json)

        # Validate the setup tool against the single owning agent
        if setup_tool_name != self._setup_name:
            raise ValueError(f"Unknown setup tool: {setup_tool_name}")
        owning = self._subagent

        # Point owning agent at existing registry. The job monitor must be
        # started inside the background event loop that will host the
        # orchestrator so it persists across the ephemeral asyncio context used
        # by the CLI. We'll start the monitor from the background thread below.
        # This path is not reverted afterward; all of this run's job state stays
        # within its `opt-<TIMESTAMP>` directory.
        owning.reload_registry(registry_path)

        # Derive run_id: prefer status.json run_id if present, else use dir name
        status_path = os.path.join(run_dir_abs, "status.json")
        run_id = None
        if os.path.exists(status_path):
            try:
                with open(status_path, encoding="utf-8") as f:
                    st = json.load(f) or {}
                run_id = str(st.get("run_id")) if st.get("run_id") else None
            except Exception:
                run_id = None
        if not run_id:
            run_id = os.path.basename(os.path.abspath(run_dir_abs))

        # Build OptimizationRun container from merged spec
        run = OptimizationRun(
            run_id=run_id,
            setup_tool_name=setup_tool_name,
            codec=codec,
            goal=str(merged_spec.get("goal", "max")).lower(),
            total_evals=int(merged_spec.get("total_evals", 10)),
            init_batch_size=int(merged_spec.get("init_batch_size", 4)),
            max_concurrent_jobs=int(merged_spec.get("max_concurrent_jobs", 4)),
            max_total_jobs=(
                int(merged_spec.get("max_total_jobs"))
                if merged_spec.get("max_total_jobs") is not None
                else DEFAULT_MAX_TOTAL_JOBS
            ),
            run_prefix=str(merged_spec.get("run_prefix", "async_opt")),
            deck_filename=(
                merged_spec.get("deck_filename") or self.default_deck_filename
            ),
            sim_output_file=str(merged_spec.get("sim_output_file", "sim.output")),
            postprocess_tool_name=merged_spec.get("postprocess_tool_name"),
            setup_args=merged_spec.get("setup_args"),
            submit_args=merged_spec.get("submit_args"),
            check_status_args=merged_spec.get("check_status_args"),
            post_args=merged_spec.get("post_args"),
            tick_seconds=float(merged_spec.get("tick_seconds", 15.0)),
            enable_feasibility_learning=bool(
                merged_spec.get("enable_feasibility_learning", False)
            ),
            owning_agent=owning,
            registry_path=registry_path,
            optimizer=OptimizerConfig.from_dict(merged_spec.get("optimizer")),
            diagnostics=DiagnosticsConfig.from_dict(merged_spec.get("diagnostics")),
        )

        # Continue diagnostics on resume: read the existing bo_diagnostics.json
        # (if any) so the new ticks carry a continued tick_index and an
        # incremented resume_generation, letting analysis see resume boundaries.
        try:
            existing_diag_path = os.path.join(run_dir_abs, "bo_diagnostics.json")
            if os.path.exists(existing_diag_path):
                with open(existing_diag_path, encoding="utf-8") as f:
                    existing_diag = json.load(f) or {}
                ticks = existing_diag.get("ticks") or []
                max_tick = -1
                max_gen = 0
                for t in ticks:
                    if isinstance(t, dict):
                        max_tick = max(max_tick, int(t.get("tick_index", -1)))
                        max_gen = max(max_gen, int(t.get("resume_generation", 0)))
                run.diagnostic_tick_index = max_tick + 1
                run.diagnostic_resume_generation = max_gen + 1
        except Exception:
            pass

        # Compute the one-time diagnostics reference block for this run so the
        # runner can (re)write it into bo_diagnostics.json.
        try:
            self._diagnostic_reference = self._diagnostic_build_reference(run)
        except Exception:
            self._diagnostic_reference = None

        # Reconstruct trials from owning agent's registry
        run.trials = []
        next_idx = 0

        # Completed jobs first
        for jid, ji in owning._completed_jobs.items():
            try:
                xnorm = codec.encode_one_with_policy(ji.params, policy)
            except Exception as e:
                self.logger.warning(f"Encoding params for job {jid} failed: {e}")
                xnorm = [0.5] * codec.dim

            # Map the persisted JobInfo status onto the trial status so resume
            # gating can distinguish outcomes across a process restart:
            # - a recorded metric  -> COMPLETED (contributes to the GP)
            # - JobStatus.CANCELLED -> CANCELLED (carry cancel_reason so the
            #   resubmit gate below can honor user vs. walltime intent)
            # - anything else without a metric -> FAILED
            # Without preserving CANCELLED here, walltime-cancelled trials would
            # be reloaded as FAILED and never resubmitted on resume.
            tr_cancel_reason: str | None = None
            if ji.metric_value is not None:
                tr_status = "COMPLETED"
                tr_metric: float | None = float(ji.metric_value)
            elif ji.status == JobStatus.CANCELLED:
                tr_status = "CANCELLED"
                tr_metric = None
                tr_cancel_reason = ji.cancel_reason
            else:
                tr_status = "FAILED"
                tr_metric = None
            tr = TrialRecord(
                trial_id=next_idx,
                params=ji.params or {},
                x_normalized=xnorm,
                job_id=str(ji.job_id),
                status=tr_status,
                metric=tr_metric,
                cancel_reason=tr_cancel_reason,
            )
            run.register_trial(tr)
            next_idx += 1

        # Active jobs
        for jid, ji in owning._active_jobs.items():
            try:
                xnorm = codec.encode_one_with_policy(ji.params, policy)
            except Exception as e:
                self.logger.warning(f"Encoding params for job {jid} failed: {e}")
                xnorm = [0.5] * codec.dim

            tr_status = "PENDING" if ji.status == JobStatus.PENDING else "RUNNING"
            tr = TrialRecord(
                trial_id=next_idx,
                params=ji.params or {},
                x_normalized=xnorm,
                job_id=str(ji.job_id),
                status=tr_status,
                metric=None,
            )
            run.register_trial(tr)
            run.in_flight[str(ji.job_id)] = next_idx
            next_idx += 1

        run.next_trial_idx = next_idx

        # Compute best metric/params from completed trials
        for tr in run.trials:
            if tr.status == "COMPLETED" and tr.metric is not None:
                if run.best_metric is None:
                    run.best_metric = tr.metric
                    run.best_params = dict(tr.params)
                else:
                    better = (
                        (tr.metric > run.best_metric)
                        if run.goal == "max"
                        else (tr.metric < run.best_metric)
                    )
                    if better:
                        run.best_metric = tr.metric
                        run.best_params = dict(tr.params)

        # Resubmit cancelled trials, but ONLY those NOT explicitly cancelled by
        # the user. Trials cancelled for "orchestrator_walltime" (or any other
        # non-"user" reason, including legacy None from failure-driven or
        # externally-observed cancellations) are resubmitted to preserve the
        # "clean-slate-then-continue" behavior across a walltime restart. Trials
        # the user explicitly killed (`cancel_reason == "user"`) are left
        # CANCELLED and never relaunched.
        cancelled_trials = [
            tr
            for tr in run.trials
            if tr.status == "CANCELLED" and tr.cancel_reason != "user"
        ]
        # Count user-cancelled trials we are intentionally skipping so the log
        # makes the resume decision auditable for the next developer/operator.
        user_cancelled = [
            tr
            for tr in run.trials
            if tr.status == "CANCELLED" and tr.cancel_reason == "user"
        ]
        if user_cancelled:
            self.logger.info(
                f"Skipping resubmit of {len(user_cancelled)} user-cancelled "
                "trial(s) (cancel_reason='user')"
            )
        if cancelled_trials:
            self.logger.info(
                f"Found {len(cancelled_trials)} cancelled trials to resubmit"
            )
            for tr in cancelled_trials:
                await self._resubmit_cancelled_trial(run, tr, run_dir_abs)

        # Schedule orchestration: always run in a dedicated background thread so
        # resume can be invoked from transient asyncio contexts (e.g., asyncio.run).
        self._run = run
        self._run_task = None  # Thread branch; cancellation via run.done/stop.flag

        async def _bg_coro() -> None:
            # Start the owning agent's job monitor on this event loop so it
            # remains active for the lifetime of the orchestrator.
            # Set auto_stop_when_idle=False so the monitor keeps running even
            # when there are no active jobs, allowing the optimizer to submit
            # more jobs as the optimization progresses.
            try:
                await owning.start_job_monitor(
                    check_status_args=run.check_status_args,
                    post_args=run.post_args,
                    auto_stop_when_idle=False,
                )
            except Exception as e:
                self.logger.warning(f"Failed to start owning job monitor: {e}")

            await self._orchestrate_run(run)

        def _bg() -> None:
            asyncio.run(_bg_coro())

        t = threading.Thread(target=_bg, daemon=True)
        t.start()

        self.logger.info(f"Resumed async optimization run {run.run_id}")
        if run.enable_feasibility_learning:
            self.logger.info(
                "Feasibility learning ENABLED - will model p(feasible|x) "
                "to avoid crash-inducing parameter configurations"
            )
        else:
            self.logger.info("Feasibility learning disabled (standard BO)")

        return run.run_id

    async def _resubmit_cancelled_trial(
        self,
        run: OptimizationRun,
        tr: TrialRecord,
        run_dir: str,
    ) -> None:
        """Resubmit a cancelled trial with directory archiving.

        Archives the existing trial directory (if present) and creates a fresh
        directory for the resubmission attempt.

        Args:
            run: The optimization run containing the trial
            tr: The trial record to resubmit
            run_dir: Absolute path of optimization run directory
        """
        trial_dir = os.path.join(run_dir, f"trial_{tr.trial_id:04d}")

        # Archive existing directory if present
        if os.path.exists(trial_dir):
            timestamp = time.strftime("%Y%m%d_%H%M%S")
            archive_dir = os.path.join(
                run_dir, f"trial_{tr.trial_id:04d}_cancelled_{timestamp}"
            )
            try:
                shutil.move(trial_dir, archive_dir)
                self.logger.info(
                    f"Archived cancelled trial {tr.trial_id} to {archive_dir}"
                )
            except Exception as e:
                self.logger.warning(
                    f"Failed to archive trial {tr.trial_id}: {e}. "
                    "Continuing with resubmission."
                )
                # Continue anyway - setup tool will handle existing directory

        # Create fresh directory
        os.makedirs(trial_dir, exist_ok=True)

        # Resubmit job with original parameters
        try:
            new_job_id = await run.owning_agent.submit_job(
                setup_tool_name=run.setup_tool_name,
                params=tr.params,
                run_dir=trial_dir,
                deck_filename=run.deck_filename,
                sim_output_file=run.sim_output_file,
                postprocess_tool_name=run.postprocess_tool_name,
                setup_args=run.setup_args,
                submit_args=run.submit_args,
                check_status_args=run.check_status_args,
                post_args=run.post_args,
            )

            # Update trial record
            tr.job_id = str(new_job_id)
            tr.status = "PENDING"
            tr.metric = None
            run.in_flight[str(new_job_id)] = tr.trial_id
            # Re-index under the new job_id so _collect_completions can match
            # this record when the resubmitted job completes.
            run.trials_by_job_id[str(new_job_id)] = tr

            self.logger.info(f"Resubmitted trial {tr.trial_id} as job {new_job_id}")

        except Exception as e:
            self.logger.error(f"Failed to resubmit trial {tr.trial_id}: {e}")
            # Leave as CANCELLED if resubmission fails

    # --------------------------- Orchestration loop --------------------------
    async def _orchestrate_run(self, run: OptimizationRun) -> None:
        """Background controller loop for a single optimization run.

        This coroutine is scheduled by :meth:`start_run` and runs until the run is
        marked done (either by completing ``total_evals``, encountering an error, or
        being cancelled). It maintains a steady pool of in-flight simulations by:

        1) Submitting Sobol points to seed data, drawing fresh points on demand
           until ``init_batch_size`` *successful* completions are collected (so
           failed initial trials are replaced rather than leaving the design
           short).
        2) Periodically calling :meth:`_collect_completions` to update trial states and
           record completed metrics.
        3) Filling any available concurrency slots with new trials:
           - early on, additional Sobol points are used to ensure enough data for a GP;
           - later, :meth:`_submit_model_batch` fits/updates the surrogate and uses the
             acquisition function (pending-aware NEI) to propose new candidates.

        Args:
            run: The optimization run to orchestrate.
        """
        # Background task entrypoint for this run.
        self.logger.info(f"Orchestration started for {run.run_id}")

        # Bound concurrent submissions by the run's pool size. This semaphore is
        # acquired in _submit_one so that _submit_sobol_batch / _submit_model_batch
        # can fire submissions concurrently (via asyncio.gather) without ever
        # exceeding max_concurrent_jobs simultaneous setup+submit operations.
        self._submit_semaphore = asyncio.Semaphore(max(1, run.max_concurrent_jobs))

        # Currently we run BoTorch/GP computations on CPU.
        device = torch.device("cpu")

        # SobolEngine generates quasi-random points in [0, 1]^d for initial exploration.
        # ``scramble`` and ``seed`` come from the run's optimizer config; the
        # defaults (scramble=True, seed=None) reproduce the prior behavior.
        sobol = SobolEngine(
            dimension=run.codec.dim,
            scramble=run.optimizer.sobol.scramble,
            seed=run.optimizer.sobol.seed,
        )

        # Number of *successful* initial Sobol completions required before
        # switching to GP-driven acquisition. `start_run` validates that this is
        # at least `_gp_min_samples(codec.dim)`, so honoring it as the exploration
        # target guarantees enough completed data to fit a stable GP. The Sobol
        # phase draws fresh points on demand until this many successes are
        # collected (or `max_total_jobs` is reached), so failed initial trials are
        # transparently replaced rather than capping the design at exactly
        # `init_batch_size` submissions.
        init_n = run.init_batch_size

        # Single orchestration loop: update state, launch new work (Sobol during
        # initial exploration, GP-driven acquisition afterward), sleep until the
        # next tick. This loop runs for the entire lifetime of the run, so the
        # owning subagent's registry path stays pointed at this run's
        # `job_registry.json` until the final `finally` restores it.
        try:
            while not run.done:
                # Poll the owning subagent registry and update TrialRecord
                # statuses/metrics.
                await self._collect_completions(run)

                # Stop condition: enough successful evals and nothing left running.
                if (
                    run.completed_count() >= run.total_evals
                    and run.in_flight_count() == 0
                ):
                    run.done = True
                    break

                # Check if we've hit the maximum total jobs limit
                total_submitted = len(run.trials)
                if (
                    run.max_total_jobs is not None
                    and total_submitted >= run.max_total_jobs
                ):
                    self.logger.warning(
                        f"Run {run.run_id} reached max_total_jobs limit "
                        f"({run.max_total_jobs}). Stopping submission."
                    )
                    # Wait for in-flight jobs to complete, then stop
                    if run.in_flight_count() == 0:
                        run.done = True
                        # Distinguish the initial-design case: if we never reached
                        # `init_batch_size` successful completions, the budget was
                        # exhausted before the Sobol initialization could finish
                        # (e.g., a high failure rate among initial trials).
                        if run.completed_count() < run.init_batch_size:
                            run.error = (
                                f"Reached max_total_jobs limit "
                                f"({run.max_total_jobs}) during initial Sobol "
                                f"design with only {run.completed_count()} of "
                                f"{run.init_batch_size} required initial "
                                f"successful evaluations. Too many initial trials "
                                f"failed to produce a usable metric. Increase "
                                f"max_total_jobs, reduce init_batch_size, or "
                                f"investigate why simulations are failing."
                            )
                        else:
                            run.error = (
                                f"Reached max_total_jobs limit "
                                f"({run.max_total_jobs}) with only "
                                f"{run.completed_count()} of {run.total_evals} "
                                f"successful evaluations"
                            )
                        break
                    # Otherwise continue monitoring but don't submit new jobs
                    await asyncio.sleep(run.tick_seconds)
                    continue

                # Compute how many new trials to launch
                # (respect concurrency + remaining).
                available = max(0, run.max_concurrent_jobs - run.in_flight_count())

                # Are we still in the initial Sobol design phase? The phase target
                # is `init_batch_size` *successful* completions, not `total_evals`.
                in_sobol_phase = run.completed_count() < init_n

                if in_sobol_phase:
                    # During initialization the goal is to reach `init_batch_size`
                    # successful completions. Only count successes and in-flight
                    # (potential) successes toward that target so we keep drawing
                    # fresh Sobol points to replace any that failed, without
                    # over-submitting beyond what's needed for the initial design.
                    remaining_needed = max(
                        0, init_n - run.completed_count() - run.in_flight_count()
                    )
                    self.logger.debug(
                        f"Sobol phase: init_batch_size={init_n}, "
                        f"completed={run.completed_count()}, "
                        f"in_flight={run.in_flight_count()}, "
                        f"remaining_needed={remaining_needed}"
                    )
                else:
                    remaining_needed = max(
                        0,
                        run.total_evals - run.completed_count() - run.in_flight_count(),
                    )
                    self.logger.debug(
                        f"GP phase: total_evals={run.total_evals}, "
                        f"completed={run.completed_count()}, "
                        f"in_flight={run.in_flight_count()}, "
                        f"remaining_needed={remaining_needed}"
                    )

                # Also limit by remaining budget if max_total_jobs is set
                if run.max_total_jobs is not None:
                    remaining_budget = run.max_total_jobs - total_submitted
                    to_launch = min(available, remaining_needed, remaining_budget)
                else:
                    to_launch = min(available, remaining_needed)

                if to_launch > 0:
                    # Snapshot the trial count so we can tell, after the
                    # submission attempt, whether any new trial was recorded.
                    trials_before = len(run.trials)

                    # Stay in pure Sobol exploration until the initial design
                    # budget (`init_batch_size` successful completions) has been
                    # reached, then switch to GP-driven acquisition. Because the
                    # Sobol phase keeps drawing fresh points until `init_batch_size`
                    # *successes* are collected, by the time we switch there is
                    # always enough data to fit a stable GP (`start_run` guarantees
                    # `init_batch_size >= _gp_min_samples(dim)`).
                    if in_sobol_phase:
                        await self._submit_sobol_batch(run, sobol, to_launch)

                    else:
                        # Fit/update a GP from completed trials, then propose new
                        # candidates with pending-aware acquisition and submit them.
                        await self._submit_model_batch(run, to_launch, device)

                    # Anti-hang guard (defense in depth): we intended to launch
                    # work this tick (to_launch > 0). If NO new trial was recorded
                    # at all (len(run.trials) unchanged) and nothing is in flight
                    # while we still need more evals, the run cannot make any
                    # further progress. This should be unreachable in normal
                    # operation now that the Sobol phase draws fresh points on
                    # demand and the GP path always has enough data, so treat it
                    # as an unexpected internal condition rather than blaming
                    # init_batch_size.
                    #
                    # NOTE: A failed submission (e.g., the setup tool rejects the
                    # proposed parameters) still appends a FAILED TrialRecord, so
                    # `len(run.trials)` grows. That is real progress and must NOT
                    # trip this guard -- the loop should keep proposing new
                    # candidates, and repeated failures are bounded by the
                    # `max_total_jobs` check above.
                    if (
                        len(run.trials) == trials_before
                        and run.in_flight_count() == 0
                        and run.completed_count() < run.total_evals
                    ):
                        run.error = (
                            f"Optimization stalled unexpectedly: no new trials "
                            f"were launched or recorded this tick while "
                            f"{run.completed_count()} of {run.total_evals} "
                            f"required evaluations are complete and no jobs are "
                            f"in flight (phase="
                            f"{'sobol' if in_sobol_phase else 'gp'}). This is an "
                            f"internal error; please report it."
                        )
                        self.logger.error(f"Run {run.run_id} stalled: {run.error}")
                        run.done = True
                        break

                # Wait before the next orchestration tick.
                await asyncio.sleep(run.tick_seconds)

        except asyncio.CancelledError:
            self.logger.info(f"Orchestration cancelled for {run.run_id}")

        except Exception as e:
            run.error = str(e)
            self.logger.error(f"Error in orchestration for {run.run_id}: {e}")

        finally:
            # Stop the job monitor since the optimization is done
            try:
                await run.owning_agent.stop_job_monitor()
            except Exception as e:
                self.logger.warning(f"Failed to stop job monitor: {e}")

            # The owning agent's registry path intentionally remains pointed at
            # this run's `opt-<TIMESTAMP>` directory; it is not reverted.
            run.done = True
            self.logger.info(f"Orchestration finished for {run.run_id}")

    async def _submit_sobol_batch(
        self,
        run: OptimizationRun,
        sobol: SobolEngine,
        n: int,
        n_total: int | None = None,
    ) -> None:
        """Submit a batch of freshly-drawn points from a Sobol sequence.

        Used for initial exploration of the parameter space before enough data
        is available to build a surrogate model.

        Each call draws ``n`` *fresh* quasi-random points by advancing the shared
        :class:`~torch.quasirandom.SobolEngine`. This is deliberately a stream, not
        a fixed-size pool: the orchestrator keeps calling this method until
        ``init_batch_size`` *successful* completions are obtained (or the
        ``max_total_jobs`` budget is exhausted). If some initial trials fail
        (e.g., a NaN/failed metric), fresh Sobol points are drawn to replace them
        rather than the design being capped at exactly ``init_batch_size`` points.

        Args:
            run: The optimization run to submit jobs for.
            sobol: Initialized SobolEngine for generating quasi-random points. Its
                internal counter is advanced by ``n`` on each call, so successive
                calls continue the low-discrepancy sequence.
            n: Number of fresh points to draw and submit this call.
            n_total: Deprecated/unused. Retained for backward-compatible call
                sites; the batch size is governed solely by ``n``.
        """
        if n <= 0:
            return
        # Draw exactly `n` fresh points, advancing the Sobol sequence. We no
        # longer slice a fixed pre-drawn pool of size `init_batch_size`; drawing
        # on demand lets the initial design keep expanding when trials fail so we
        # can still reach `init_batch_size` successful completions.
        xs01 = sobol.draw(n).tolist()
        # `init_batch_idx` is retained purely as a running counter of how many
        # Sobol points have been drawn for this run (telemetry/logging).
        pending: list[tuple[dict[str, object], list[float]]] = []
        for x01 in xs01:
            self.init_batch_idx += 1
            params = run.codec.decode_one([float(v) for v in x01])
            pending.append((params, x01))

        # Emit a lightweight "no model" diagnostics tick so the timeline is
        # unbroken through the Sobol/init phase. Observational only; never fails.
        self._emit_bo_tick_diagnostics(
            run=run,
            phase="sobol",
            model=None,
            train_X=None,
            train_y=None,
            n_pending=run.in_flight_count(),
            proposed_x01=(xs01[0] if xs01 else None),
            acq_value=None,
        )

        # Submit concurrently. Concurrency is bounded by the `_submit_semaphore`
        # acquired inside `_submit_one`, which is sized to the run's poolsize
        # (max_concurrent_jobs).
        if pending:
            await asyncio.gather(
                *(self._submit_one(run, params, x01) for params, x01 in pending)
            )

    async def _submit_model_batch(
        self, run: OptimizationRun, n: int, device: torch.device
    ) -> None:
        """Submit model-proposed points and launch them as simulation trials.

        This method is called by :meth:`_orchestrate_run` once a run has enough
        completed trials to fit a reasonably stable GP surrogate. On each
        orchestration tick, the controller computes how many new jobs it can launch
        (based on the concurrency cap) and passes that count here as ``n``.

        High-level flow:

        1) Build training tensors from completed trials via :meth:`_build_train_data`.
           - X contains normalized coordinates in ``[0, 1]^d``.
           - y is the (possibly sign-flipped) objective, standardized for GP stability.
        2) Fit a :class:`~botorch.models.SingleTaskGP` surrogate via :meth:`_fit_model`.
        3) [Optional] If feasibility learning is enabled, fit a classification GP to
           model p(feasible | x) using ALL trials (successful and failed).
        4) Collect currently in-flight trials into ``X_pending`` so the acquisition
           function is "pending-aware" and avoids proposing points that are too close
           to candidates already running.
        5) Propose ``n`` new trials sequentially, then submit them concurrently:
           - propose one point in normalized space via :meth:`_propose_one`;
           - decode it into simulator-facing parameters via :class:`_SpaceCodec`;
           - after collecting all ``n`` proposals, submit them concurrently via
             :meth:`_submit_one` under :func:`asyncio.gather`.

        Note:
            We propose one point at a time (``q=1``) and update ``X_pending`` after each
            proposal. This approximates batch acquisition while keeping the code
            simple and making it explicit that each newly proposed job becomes
            "pending" for subsequent proposals. Proposal is sequential (the GP is
            CPU-bound and each candidate depends on the running ``X_pending`` set),
            but the actual job submissions are dispatched concurrently and bounded
            by the ``_submit_semaphore`` (sized to ``max_concurrent_jobs``).

        Args:
            run: The optimization run to submit jobs for.
            n: Number of new trials to launch this tick.
            device: PyTorch device to use for model computations.
        """
        # No-op if the orchestrator asks us to launch zero trials.
        if n <= 0:
            return

        # Fit a GP surrogate on completed trials (inputs in [0,1], targets standardized).
        train_X, train_y = self._build_train_data(run, device)
        model = self._fit_model(run.optimizer.model, train_X, train_y)

        # Optionally fit a feasibility GP for hidden constraint learning
        feasibility_model_tuple: tuple[_FeasibilityGP, BernoulliLikelihood] | None = None
        if run.enable_feasibility_learning:
            # Collect ALL trials with known feasibility status (both successful and
            # failed)
            X_all_list: list[list[float]] = []
            y_feasible_list: list[float] = []
            for tr in run.trials:
                if tr.feasible is not None:  # Skip cancelled/unknown trials
                    X_all_list.append(tr.x_normalized)
                    y_feasible_list.append(1.0 if tr.feasible else 0.0)

            # Only fit if we have enough data with BOTH classes
            if len(X_all_list) >= 3:
                X_all_feas = torch.tensor(X_all_list, dtype=torch.double, device=device)
                y_feas = torch.tensor(y_feasible_list, dtype=torch.double, device=device)

                # Try to fit the feasibility GP
                result = _fit_feasibility_gp(X_all_feas, y_feas)
                if result is not None:
                    feasibility_model_tuple = result
                    # Count infeasible trials for logging
                    n_infeasible = int((y_feas == 0.0).sum().item())
                    n_feasible = int((y_feas == 1.0).sum().item())
                    self.logger.info(
                        f"Fitted feasibility GP on {len(X_all_list)} trials "
                        f"({n_feasible} feasible, {n_infeasible} infeasible)"
                    )

                    # Save feasibility GP state for post-hoc visualization
                    try:
                        run_dir = os.path.dirname(run.registry_path)
                        feas_gp_path = os.path.join(run_dir, "feasibility_gp.json")
                        param_names = [dim.name for dim in run.codec.dims]
                        param_bounds = [(dim.low, dim.high) for dim in run.codec.dims]
                        feas_gp, feas_likelihood = result
                        _save_feasibility_gp_state(
                            feas_gp,
                            feas_likelihood,
                            X_all_feas,
                            y_feas,
                            param_names,
                            param_bounds,
                            feas_gp_path,
                        )
                        self.logger.info(f"Saved feasibility GP state to {feas_gp_path}")
                    except Exception as e:
                        self.logger.warning(f"Failed to save feasibility GP state: {e}")

        # Collect the normalized coordinates for all currently in-flight trials so the
        # acquisition can account for pending evaluations.
        pending_x: list[list[float]] = []
        for tr in run.trials:
            if tr.status in ("PENDING", "RUNNING"):
                pending_x.append(tr.x_normalized)
        X_pending = (
            torch.tensor(pending_x, dtype=torch.double, device=device)
            if pending_x
            else None
        )
        # Snapshot the pending count before this batch's proposals are folded in,
        # so the diagnostics record reflects the state the model was fit against.
        n_pending_at_fit = 0 if X_pending is None else int(X_pending.shape[0])

        # Propose new trials one-by-one (sequentially), updating X_pending after
        # each proposal so later proposals in this batch avoid earlier ones.
        # The GP proposal step (`_propose_one`) is CPU-bound and inherently
        # sequential because each candidate depends on the running X_pending set,
        # so we only collect the proposals here.
        proposals: list[tuple[dict[str, object], list[float]]] = []
        first_x01: list[float] | None = None
        first_acq: float | None = None
        for i in range(n):
            x01, acq_value = self._propose_one(
                run.optimizer.acquisition,
                run.optimizer.model,
                model,
                train_X,
                X_pending,
                feasibility_model=feasibility_model_tuple,
            )
            params = run.codec.decode_one([float(v) for v in x01.tolist()])
            proposals.append((params, x01.tolist()))
            # Capture the first proposal of the batch for the diagnostics record
            # (representative of this tick's acquisition geometry).
            if first_x01 is None:
                first_x01 = x01.tolist()
                first_acq = acq_value

            # Log predicted feasibility for this candidate if learning is enabled
            if feasibility_model_tuple is not None:
                feas_gp, feas_like = feasibility_model_tuple
                with torch.no_grad():
                    prob_feas = _predict_feasibility(
                        feas_gp, feas_like, x01.unsqueeze(0)
                    ).item()
                self.logger.info(
                    f"Proposed candidate {i + 1}/{n}: "
                    f"p(feasible)={prob_feas:.3f}, params={params}"
                )

            # Treat the newly proposed candidate as pending for subsequent proposals.
            if X_pending is None:
                X_pending = x01.unsqueeze(0)
            else:
                X_pending = torch.cat([X_pending, x01.unsqueeze(0)], dim=0)

        # Capture per-tick BO diagnostics (observational only). This must never
        # fail the BO loop: any error is swallowed inside the collector.
        self._emit_bo_tick_diagnostics(
            run=run,
            phase="bo",
            model=model,
            train_X=train_X,
            train_y=train_y,
            n_pending=n_pending_at_fit,
            proposed_x01=first_x01,
            acq_value=first_acq,
        )

        # Submit all proposed candidates concurrently. Actual submission
        # concurrency is bounded by `_submit_semaphore` (sized to the run's
        # poolsize) acquired inside `_submit_one`.
        if proposals:
            await asyncio.gather(
                *(self._submit_one(run, params, x01) for params, x01 in proposals)
            )

    async def _submit_one(
        self,
        run: OptimizationRun,
        params: dict[str, object],
        x_normalized: list[float],
    ) -> None:
        """Submit a single trial to the simulation agent.

        Creates a trial record and submits the corresponding job to the
        owning AsyncSimAgent. Records the job ID for tracking.

        NOTE: The job is submitted with the subagent which owns the setup tool's submit
        tool. Both the owning agent and the setup tool being used are stored on the
        `OptimizationRun` object.

        Args:
            run: The optimization run to submit for
            params: Dictionary of parameter values for this trial
            x_normalized: Normalized [0,1] representation of the parameters
        """
        # Reserve a unique trial id up front. This runs synchronously (no await
        # between read and increment), so it is race-free even when many
        # _submit_one coroutines are launched together via asyncio.gather.
        tr_id = run.next_trial_idx
        run.next_trial_idx += 1
        # Create run directory under the subagent's workspace instead of optimizer
        # workspace. This ensures path compatibility with the subagent's validation.
        run_dir = os.path.abspath(
            os.path.join(
                run.owning_agent.workspace,  # Use subagent's workspace as base
                run.run_prefix + f"_{run.setup_tool_name}",
                f"{run.run_id}",
                f"trial_{tr_id:04d}",
            )
        )

        # Submit job via subagent.
        #
        # We pass only the optimizer-proposed `params` here. `submit_job`
        # (and the `setup_job` it calls) is responsible for routing each of the
        # per-tool argument dictionaries to the correct tool:
        #   - setup_args        -> merged with `params` for the SETUP tool only
        #   - submit_args       -> the SUBMIT tool
        #   - check_status_args -> the JOB-STATUS tool
        #   - post_args         -> the POSTPROCESS tool
        # The setup tool is the only tool that needs both the optimization
        # params and its static `setup_args`; the other tools must NOT receive
        # the optimizer params or each other's args. Merging everything into a
        # single dict (the previous behavior) leaked submit/status/post args
        # into the setup tool's inputs.
        #
        # The submission is guarded by `_submit_semaphore` so that concurrent
        # batch submissions (asyncio.gather over many _submit_one calls) never
        # run more than `max_concurrent_jobs` setup+submit operations at once.
        # The blocking setup/submit tool calls are offloaded to threads inside
        # `submit_job`, so held permits map to real in-flight submissions.
        semaphore = getattr(self, "_submit_semaphore", None)
        try:
            if semaphore is not None:
                await semaphore.acquire()
            try:
                job_id = await run.owning_agent.submit_job(
                    setup_tool_name=run.setup_tool_name,
                    params=params,
                    run_dir=run_dir,
                    deck_filename=run.deck_filename,
                    sim_output_file=run.sim_output_file,
                    postprocess_tool_name=run.postprocess_tool_name,
                    setup_args=run.setup_args,
                    submit_args=run.submit_args,
                    check_status_args=run.check_status_args,
                    post_args=run.post_args,
                )
            finally:
                if semaphore is not None:
                    semaphore.release()

            # Successful submission - create trial record with real job_id
            tr = TrialRecord(
                trial_id=tr_id,
                params=params,
                x_normalized=x_normalized,
                job_id=str(job_id),
                status="PENDING",
            )
            run.register_trial(tr)
            run.in_flight[str(job_id)] = tr_id

            # Log with feasibility context if enabled
            if run.enable_feasibility_learning:
                self.logger.info(
                    f"Launched trial {tr_id} as job {job_id} | "
                    f"Setup succeeded (geometry feasible), job submitted"
                )
            else:
                self.logger.info(f"Launched trial {tr_id} as job {job_id}")

        except Exception as e:
            # Create a failed trial record. `submit_job` attaches the specific
            # failure status (SETUP_FAIL or SUBMIT_FAIL) to the raised exception
            # via the `smaug_job_status` attribute. Reading it off the exception
            # is race-free under concurrent submission (unlike consulting the
            # shared setup-failure list). Fall back to a generic FAILED if the
            # attribute is absent.
            failure_status = "FAILED"
            status_obj = getattr(e, "smaug_job_status", None)
            if status_obj is not None:
                failure_status = getattr(status_obj, "value", str(status_obj))

            tr = TrialRecord(
                trial_id=tr_id,
                params=params,
                x_normalized=x_normalized,
                job_id=None,  # No real SLURM job_id since submission failed
                status=failure_status,
                feasible=False,  # Setup/submission failures are infeasible
            )
            run.register_trial(tr)
            # Don't add to in_flight since it never started

            # Log with feasibility context if enabled
            if run.enable_feasibility_learning:
                n_feasible = sum(1 for t in run.trials if t.feasible is True)
                n_infeasible = sum(1 for t in run.trials if t.feasible is False)
                n_pending = sum(1 for t in run.trials if t.feasible is None)
                success_rate = (
                    100.0 * n_feasible / (n_feasible + n_infeasible)
                    if (n_feasible + n_infeasible) > 0
                    else 0.0
                )
                pending_msg = f", {n_pending} pending" if n_pending > 0 else ""
                self.logger.error(
                    f"Trial {tr_id} INFEASIBLE at setup ({failure_status}): {e} | "
                    f"Success rate: {n_feasible}/"
                    f"{n_feasible + n_infeasible} "
                    f"({success_rate:.1f}%){pending_msg}"
                )
            else:
                self.logger.error(
                    f"Submit error (trial {tr_id}): {e}. "
                    f"Failure recorded in subagent registry."
                )

    async def _collect_completions(self, run: OptimizationRun) -> None:
        """Poll the subagent registry, update trial states, and record metrics.

        This method is called on every orchestration tick from
        :meth:`AsyncSimOptAgent._orchestrate_run`. Its job is to translate the
        owning :class:`AsyncSimAgent`'s job registry into updates on our
        :class:`TrialRecord` objects:

        - Update PENDING/RUNNING status transitions.
        - Detect terminal states (COMPLETED/FAILED/CANCELLED) and remove the job from
          ``run.in_flight``.
        - For COMPLETED jobs, extract a scalar objective value (metric). We first
          prefer a metric already stored in the subagent's registry (``ji.metric``),
          and fall back to running the configured postprocess tool.
        - Update ``run.best_metric`` / ``run.best_params`` according to the run goal.

        Importantly, this method does *not* submit new trials; it only updates state.
        Launching new work happens later in the same tick in
        :meth:`AsyncSimOptAgent._orchestrate_run` via
        :meth:`_submit_sobol_batch` or :meth:`_submit_model_batch`.

        Args:
            run: The optimization run to check for job completions.
        """
        # Iterate over a copy because we'll remove items from run.in_flight as jobs end.
        for job_id in list(run.in_flight.keys()):
            # Look up the TrialRecord by job_id. We must NOT index run.trials by
            # trial_id: a record's position in run.trials does not equal its
            # trial_id (trials are appended in submission-completion order under
            # concurrent submission, and re-ordered on resume). Using the
            # position would attach this job's metric to the wrong trial's params
            # (e.g. best_metric correct but best_params from a different trial).
            tr = run.trials_by_job_id.get(job_id)
            if tr is None:
                # No record for this job_id (shouldn't happen); drop the stale
                # in_flight entry so we don't spin on it forever.
                run.in_flight.pop(job_id, None)
                continue
            tr_id = tr.trial_id

            # Read the latest job status snapshot from the owning subagent's registry.
            ji = run.owning_agent.get_job_info(job_id)
            if ji is None:
                # Job not yet visible (or evicted); keep it in-flight until it appears.
                continue

            # Reflect RUNNING state transitions in our TrialRecord.
            if ji.status == JobStatus.RUNNING:
                tr.status = "RUNNING"

            # Handle terminal states: remove from in-flight, then decide how to
            # interpret/record the outcome.
            if ji.status.is_terminal():
                run.in_flight.pop(job_id, None)

                if ji.status == JobStatus.COMPLETED:
                    # Extract a scalar metric value for this trial.
                    metric_val: float | None = None

                    # Fast path: metric already recorded by the subagent monitor.
                    if ji.metric_value is not None:
                        try:
                            metric_val = float(ji.metric_value)
                        except Exception:
                            metric_val = None

                    # Fallback path: run the postprocess tool to compute/extract metric.
                    if metric_val is None:
                        try:
                            res = await run.owning_agent.postprocess_job(job_id)
                            if (
                                isinstance(res, dict)
                                and "metric" in res
                                and isinstance(res["metric"], (int, float))
                            ):
                                metric_val = float(res["metric"])
                        except Exception as e:
                            self.logger.warning(
                                f"Postprocess error for job {job_id}: {e}"
                            )
                            metric_val = None

                    # If we still can't produce a usable metric, treat the trial as
                    # FAILED so it won't be used for GP training.
                    if metric_val is None:
                        tr.status = "FAILED"
                        tr.metric = None
                        tr.feasible = False  # Metric extraction failed

                        # Log with feasibility context if enabled
                        if run.enable_feasibility_learning:
                            n_feasible = sum(1 for t in run.trials if t.feasible is True)
                            n_infeasible = sum(
                                1 for t in run.trials if t.feasible is False
                            )
                            n_pending = sum(1 for t in run.trials if t.feasible is None)
                            success_rate = (
                                100.0 * n_feasible / (n_feasible + n_infeasible)
                                if (n_feasible + n_infeasible) > 0
                                else 0.0
                            )
                            pending_msg = (
                                f", {n_pending} pending" if n_pending > 0 else ""
                            )
                            self.logger.warning(
                                f"Trial {tr_id} INFEASIBLE (metric extraction failed) | "
                                f"Success rate: {n_feasible}/"
                                f"{n_feasible + n_infeasible} "
                                f"({success_rate:.1f}%){pending_msg}"
                            )
                        else:
                            self.logger.warning(
                                f"Completed job {job_id} missing metric; "
                                f"trial {tr_id} marked FAILED"
                            )
                    else:
                        # Record a successful completion and update best-so-far.
                        tr.status = "COMPLETED"
                        tr.metric = float(metric_val)
                        tr.feasible = True  # Successfully extracted metric

                        # Compare in the run's optimization direction (max vs min).
                        val_for_goal = tr.metric if run.goal == "max" else -tr.metric
                        best_for_goal = (
                            run.best_metric
                            if run.best_metric is None
                            else (
                                run.best_metric
                                if run.goal == "max"
                                else -run.best_metric
                            )
                        )
                        if run.best_metric is None or val_for_goal > (
                            best_for_goal or -math.inf
                        ):
                            run.best_metric = tr.metric
                            run.best_params = dict(tr.params)

                        # Log completion with feasibility info if enabled
                        if run.enable_feasibility_learning:
                            # Count current feasible/infeasible trials
                            n_feasible = sum(1 for t in run.trials if t.feasible is True)
                            n_infeasible = sum(
                                1 for t in run.trials if t.feasible is False
                            )
                            n_pending = sum(1 for t in run.trials if t.feasible is None)
                            success_rate = (
                                100.0 * n_feasible / (n_feasible + n_infeasible)
                                if (n_feasible + n_infeasible) > 0
                                else 0.0
                            )
                            pending_msg = (
                                f", {n_pending} pending" if n_pending > 0 else ""
                            )
                            self.logger.info(
                                f"Trial {tr_id} FEASIBLE, metric={tr.metric:.6f} | "
                                f"Success rate: {n_feasible}/"
                                f"{n_feasible + n_infeasible} "
                                f"({success_rate:.1f}%){pending_msg}"
                            )
                        else:
                            self.logger.info(
                                f"Trial {tr_id} completed with metric {tr.metric}"
                            )

                elif ji.status == JobStatus.CANCELLED:
                    # Cancellations do not contribute training data. Copy the
                    # reason recorded on the JobInfo so resume can gate
                    # resubmission on user vs. walltime intent.
                    tr.status = "CANCELLED"
                    tr.metric = None
                    tr.feasible = None  # Cancelled trials are not informative
                    tr.cancel_reason = ji.cancel_reason
                    self.logger.info(
                        f"Trial {tr_id} ended with status {ji.status.value}"
                    )
                else:
                    # Any failure status (FAILED/SETUP_FAIL/SUBMIT_FAIL/
                    # SIMULATION_FAIL/METRIC_FAIL) does not contribute training
                    # data. Propagate the specific cause into the trial record.
                    tr.status = ji.status.value
                    tr.metric = None
                    tr.feasible = False  # Failed trials are infeasible

                    # Log with feasibility context if enabled
                    if run.enable_feasibility_learning:
                        n_feasible = sum(1 for t in run.trials if t.feasible is True)
                        n_infeasible = sum(1 for t in run.trials if t.feasible is False)
                        n_pending = sum(1 for t in run.trials if t.feasible is None)
                        success_rate = (
                            100.0 * n_feasible / (n_feasible + n_infeasible)
                            if (n_feasible + n_infeasible) > 0
                            else 0.0
                        )
                        pending_msg = f", {n_pending} pending" if n_pending > 0 else ""
                        self.logger.info(
                            f"Trial {tr_id} INFEASIBLE ({ji.status.value}) | "
                            f"Success rate: {n_feasible}/"
                            f"{n_feasible + n_infeasible} "
                            f"({success_rate:.1f}%){pending_msg}"
                        )
                    else:
                        self.logger.info(
                            f"Trial {tr_id} ended with status {ji.status.value}"
                        )

    def _build_train_data(
        self,
        run: OptimizationRun,
        device: torch.device,
    ) -> tuple[Tensor, Tensor]:
        """Build training tensors from completed trials.

        Extracts normalized parameters and metrics from completed trials on the
        `OptimizationRun` instance and converts them to PyTorch tensors for model
        training. Output is standardized and the normalized inputs are used.

        Args:
            run: The optimization run to build training data for
            device: PyTorch device to place tensors on

        Returns:
            Tuple of (X, Y) tensors where X contains normalized parameters
            and Y contains standardized metric values
        """
        xs, ys = [], []
        for tr in run.trials:
            if tr.status == "COMPLETED" and tr.metric is not None:
                xs.append(tr.x_normalized)
                y = float(tr.metric) if run.goal == "max" else -float(tr.metric)
                ys.append([y])
        if not xs:
            # should not happen when called, but guard
            print(
                "[WARNING!!! - AsyncSimOptAgent._build_train_data] "
                "Input samples empty, automatically replaced with 0.5!!"
            )
            xs = [[0.5] * run.codec.dim]
            ys = [[0.0]]

        X = torch.tensor(xs, dtype=torch.double, device=device)
        Y = torch.tensor(ys, dtype=torch.double, device=device)

        # Clamp away from exact boundaries; this can improve numerical conditioning.
        eps = 1e-6
        X = torch.clamp(X, eps, 1.0 - eps)

        # Deduplicate identical X rows (can happen with int/cat decoding or rounding).
        # For duplicates we average their Y values.
        if X.shape[0] > 1:
            X_unique, inverse = torch.unique(X, dim=0, return_inverse=True)
            if X_unique.shape[0] < X.shape[0]:
                Y_sum = torch.zeros(
                    (X_unique.shape[0], Y.shape[1]), dtype=Y.dtype, device=Y.device
                )
                counts = torch.zeros(
                    (X_unique.shape[0], 1), dtype=Y.dtype, device=Y.device
                )
                Y_sum.index_add_(0, inverse, Y)
                counts.index_add_(0, inverse, torch.ones_like(Y[:, :1]))
                Y = Y_sum / counts.clamp_min(1.0)
                X = X_unique

        # Standardize Y for GP stability, but avoid NaNs when Y is (near) constant.
        if Y.shape[0] > 1:
            y_std = Y.std().clamp_min(1e-8)
            if torch.isfinite(y_std) and float(y_std) > 1e-8:
                Y = (Y - Y.mean()) / y_std
            else:
                Y = Y - Y.mean()

        return X, Y

    # ---------------------- BO health diagnostics ---------------------------
    def _diagnostic_build_reference(self, run: OptimizationRun) -> dict[str, object]:
        """Build the one-time diagnostics reference block for this run.

        Computed once at run start (drained by the runner into the file's
        top-level ``reference`` field). It gives the analysis path the yardsticks
        it needs without importing SMAUG internals:

        - ``expected_uniform_distance``: E||X-Y|| for X,Y ~ Unif([0,1]^d), the
          natural scale against which fitted lengthscales are judged.
        - ``gp_min_samples``: the completed-count threshold to switch from Sobol
          to GP-driven proposals.
        - ``botorch_default_lengthscale_median``: e^{sqrt(2)} * sqrt(d), the
          median of BoTorch's dimension-scaled default lengthscale prior.
        """
        d = int(run.codec.dim)
        try:
            from smaug.reporting.bo_health import expected_unit_cube_distance

            exp_dist: float | None = float(expected_unit_cube_distance(d))
        except Exception:
            exp_dist = None
        return {
            "expected_uniform_distance": exp_dist,
            "gp_min_samples": _gp_min_samples(d),
            "botorch_default_lengthscale_median": math.exp(math.sqrt(2.0))
            * math.sqrt(d),
        }

    def _collect_tick_diagnostics(
        self,
        *,
        run: OptimizationRun,
        phase: str,
        model: "SingleTaskGP | None",
        train_X: "Tensor | None",
        train_y: "Tensor | None",
        n_pending: int,
        proposed_x01: list[float] | None,
        acq_value: float | None,
    ) -> dict[str, object]:
        """Assemble a per-tick diagnostics record (pure; never raises fatally).

        Reads live fitted-GP attributes (lengthscales, noise, outputscale) and
        the retained acquisition value, plus training-set geometry. All reads are
        defensive: BoTorch/GPyTorch attribute names are version-sensitive, so any
        failure marks ``gp.fit_ok=false`` with a ``warning`` string rather than
        propagating. Coordinates are in normalized ``[0,1]^d`` space; the decoded
        sim-facing params are included for human readability.
        """
        import numpy as _np

        record: dict[str, object] = {
            "tick_index": int(run.diagnostic_tick_index),
            "resume_generation": int(run.diagnostic_resume_generation),
            "wall_time": time.strftime("%Y-%m-%d %H:%M:%S"),
            "phase": phase,
            "n_train": 0,
            "n_pending": int(n_pending),
            "gp": None,
            "acquisition": None,
            "data_geometry": None,
        }

        # ------- training-set geometry (available when we have X) -------
        geom: dict[str, object] = {}
        try:
            if train_X is not None and int(train_X.shape[0]) > 0:
                Xnp = train_X.detach().double().cpu().numpy()
                record["n_train"] = int(Xnp.shape[0])
                if Xnp.shape[0] >= 2:
                    diffs = Xnp[:, None, :] - Xnp[None, :, :]
                    dmat = (diffs**2).sum(axis=-1) ** 0.5
                    iu = _np.triu_indices(Xnp.shape[0], k=1)
                    pdists = dmat[iu]
                    if pdists.size > 0:
                        geom["min_pairwise_dist01"] = float(pdists.min())
                        geom["mean_pairwise_dist01"] = float(pdists.mean())
                if proposed_x01 is not None:
                    p = _np.asarray(proposed_x01, dtype=float).reshape(1, -1)
                    if p.shape[1] == Xnp.shape[1]:
                        nn = float((((Xnp - p) ** 2).sum(axis=-1) ** 0.5).min())
                        geom["nn_dist_of_proposal"] = nn
        except Exception:
            pass

        # y-scale info (for the noise-floor diagnostic). train_y is standardized
        # by _build_train_data, so we recompute raw scale from completed trials.
        try:
            raw_ys = [
                float(tr.metric)
                for tr in run.trials
                if tr.status == "COMPLETED" and tr.metric is not None
            ]
            if raw_ys:
                arr = _np.asarray(raw_ys, dtype=float)
                geom["y_mean_raw"] = float(arr.mean())
                geom["y_std_raw"] = float(arr.std()) if arr.size > 1 else 0.0
        except Exception:
            pass

        if geom:
            record["data_geometry"] = geom

        # ------- GP hyperparameters (BO phase only) -------
        if model is not None:
            gp: dict[str, object] = {"fit_ok": True}
            try:
                ls_tensor = None
                try:
                    ls_tensor = model.covar_module.base_kernel.lengthscale
                except Exception:
                    ls_tensor = getattr(model.covar_module, "lengthscale", None)
                if ls_tensor is not None:
                    ls = ls_tensor.detach().double().cpu().reshape(-1).tolist()
                    gp["lengthscales"] = [float(v) for v in ls]
            except Exception as e:
                gp["fit_ok"] = False
                gp["warning"] = f"lengthscale read failed: {e}"

            try:
                noise = model.likelihood.noise
                gp["noise"] = float(noise.detach().double().cpu().reshape(-1)[0].item())
            except Exception as e:
                gp["fit_ok"] = False
                gp.setdefault("warning", f"noise read failed: {e}")

            try:
                osc = getattr(model.covar_module, "outputscale", None)
                if osc is not None:
                    gp["outputscale"] = float(
                        osc.detach().double().cpu().reshape(-1)[0].item()
                    )
            except Exception:
                pass

            record["gp"] = gp

        # ------- acquisition (BO phase only) -------
        if phase == "bo":
            acq: dict[str, object] = {}
            if acq_value is not None and math.isfinite(acq_value):
                # qLogNEI returns a log-scale acquisition value; store it as
                # log_value and expose exp() as `value` best-effort.
                acq["log_value"] = float(acq_value)
                try:
                    acq["value"] = float(math.exp(acq_value))
                except Exception:
                    acq["value"] = None
            if proposed_x01 is not None:
                acq["proposed_x01"] = [float(v) for v in proposed_x01]
                try:
                    acq["proposed_params"] = run.codec.decode_one(
                        [float(v) for v in proposed_x01]
                    )
                except Exception:
                    pass
            if acq:
                record["acquisition"] = acq

        return record

    def _emit_bo_tick_diagnostics(
        self,
        *,
        run: OptimizationRun,
        phase: str,
        model: "SingleTaskGP | None",
        train_X: "Tensor | None",
        train_y: "Tensor | None",
        n_pending: int,
        proposed_x01: list[float] | None,
        acq_value: float | None,
    ) -> None:
        """Collect and enqueue a per-tick diagnostics record.

        Single call site invoked from the orchestration batch methods. A strict
        no-op when diagnostics are disabled. Guarantees the BO loop never fails
        because diagnostics failed: any exception is caught and logged at debug.
        """
        try:
            if not run.diagnostics.enabled:
                return
            record = self._collect_tick_diagnostics(
                run=run,
                phase=phase,
                model=model,
                train_X=train_X,
                train_y=train_y,
                n_pending=n_pending,
                proposed_x01=proposed_x01,
                acq_value=acq_value,
            )
            with self._diagnostic_lock:
                self._diagnostic_records.append(record)
            run.diagnostic_tick_index += 1
        except Exception as e:  # pragma: no cover - defensive
            try:
                self.logger.debug(f"diagnostics capture failed (ignored): {e}")
            except Exception:
                pass

    def drain_diagnostics(self) -> list[dict[str, object]]:
        """Atomically drain and return pending per-tick diagnostics records.

        Called by the orchestration runner (main thread) to persist records to
        ``bo_diagnostics.json``. Returns an empty list when nothing is pending.
        """
        with self._diagnostic_lock:
            if not self._diagnostic_records:
                return []
            drained = self._diagnostic_records
            self._diagnostic_records = []
        return drained

    def diagnostics_reference(self) -> dict[str, object] | None:
        """Return the one-time diagnostics reference block, if computed."""
        return self._diagnostic_reference

    def _fit_model(
        self,
        model_cfg: ModelConfig,
        train_X: Tensor,
        train_y: Tensor,
    ) -> SingleTaskGP:
        r"""Fit a Gaussian Process surrogate model to the training data.

        We place a Gaussian process prior on the latent objective function,
        ``f \sim GP(m, k_\u03b8)``, and assume noisy observations
        ``y = f(X) + \u03b5`` with i.i.d. Gaussian noise ``\u03b5 \sim N(0, \u03c3^2)``.
        Model fitting here means selecting kernel hyperparameters (and the noise
        variance) by maximizing the exact log marginal likelihood
        ``log p(y | X, \u03b8, \u03c3^2)``, i.e., an empirical-Bayes / type-II MLE step.
        GPyTorch performs this optimization by differentiating the MLL objective and
        running a gradient-based optimizer.

        The kernel is fixed at the ``SingleTaskGP`` default (RBF, ARD). The only
        structural knob is the optional lengthscale prior in ``model_cfg`` (the
        primary explore/exploit control); when it is unconfigured, no prior
        override is attached and BoTorch's dimension-scaled default is used.

        Args:
            model_cfg: GP model settings (noise floor, initial noise, Cholesky
                numerics, optional lengthscale prior). Defaults reproduce the
                previously-hardcoded behavior exactly.
            train_X: Tensor of normalized parameter values, shape (n, dim)
            train_y: Tensor of standardized metric values, shape (n, 1)

        Returns:
            Fitted SingleTaskGP model in eval mode
        """
        # A small noise floor stabilizes the kernel matrix / Cholesky ops, which in
        # turn reduces "not p.d." warnings during acquisition optimization. This is
        # a MODELING statement about observation noise (it smooths the posterior),
        # distinct from the purely-numerical Cholesky jitter below.
        likelihood = GaussianLikelihood(
            noise_constraint=GreaterThan(model_cfg.noise_floor)
        )
        model = SingleTaskGP(train_X, train_y, likelihood=likelihood)

        # Optionally override the RBF lengthscale prior. This is the primary
        # explore/exploit lever: shorter prior lengthscales grow the posterior
        # std faster away from data (more exploration); longer ones smooth more
        # (more exploitation). When unconfigured we attach NO override so the
        # BoTorch dimension-scaled default LogNormal prior is used exactly as
        # before.
        resolved_prior = model_cfg.lengthscale_prior.resolve()
        if resolved_prior is not None:
            loc, scale = resolved_prior
            model.covar_module.lengthscale_prior = LogNormalPrior(loc, scale)

        # Reasonable initial noise in (approximately) standardized space.
        try:
            model.likelihood.noise = torch.tensor(
                model_cfg.initial_noise, dtype=train_y.dtype, device=train_y.device
            )
        except Exception:
            pass

        mll = ExactMarginalLogLikelihood(model.likelihood, model)

        with (
            gpytorch.settings.cholesky_jitter(model_cfg.cholesky_jitter),
            gpytorch.settings.cholesky_max_tries(model_cfg.cholesky_max_tries),
        ):
            fit_gpytorch_mll(mll)

        model.eval()

        return model

    def _propose_one(
        self,
        acq_cfg: AcquisitionConfig,
        model_cfg: ModelConfig,
        model: SingleTaskGP,
        train_X: Tensor,
        X_pending: Tensor | None,
        feasibility_model: tuple[_FeasibilityGP, BernoulliLikelihood] | None = None,
    ) -> tuple[Tensor, float | None]:
        r"""Propose a new point by maximizing a GP-based acquisition function.

        Given the current posterior GP (from :meth:`_fit_model`) and a baseline set of
        observed points ``train_X``, we select ``x`` by maximizing the
        qLogNoisyExpectedImprovement (qNEI) acquisition. Conceptually, qNEI computes
        ``\mathbb{E}[\max(0, f(x) - f(x_\star))]`` under the joint posterior, with
        the "noisy" variant integrating over observation noise and the induced
        uncertainty in the incumbent; when ``X_pending`` is provided, BoTorch uses
        fantasized outcomes to approximate the effect of not-yet-observed evaluations.
        The resulting continuous optimization problem over the unit hypercube is
        solved numerically via multi-start local optimization.

        When ``feasibility_model`` is provided (feasibility learning enabled), the
        base acquisition is weighted by the predicted probability of feasibility,
        effectively handling hidden constraints (e.g., geometric overlaps).

        Args:
            acq_cfg: Acquisition numerical settings (num_restarts, raw_samples,
                batch_limit, maxiter, mc_samples, prune_baseline, cache_root).
                Defaults reproduce the previously-hardcoded behavior exactly.
            model_cfg: GP model settings; only the shared Cholesky numerics
                (jitter / max tries) are consumed here.
            model: Fitted GP surrogate model.
            train_X: Training inputs (baseline points) in normalized space.
            X_pending: Normalized points currently being evaluated, or None.
            feasibility_model: Optional tuple of (FeasibilityGP, BernoulliLikelihood)
                for hidden constraint handling. If provided, acquisition is weighted
                by p(feasible | x).

        Returns:
            A 1D tensor representing a single proposed point in normalized ``[0,1]``
            space, paired with the acquisition value at that point (the second
            return of :func:`optimize_acqf`, retained for diagnostics). The
            acquisition value is ``None`` if it could not be read as a float.
        """
        # Define box constraints for the acquisition optimizer (unit hypercube).
        d = train_X.shape[-1]
        bounds = torch.stack(
            [
                torch.zeros(d, dtype=train_X.dtype, device=train_X.device),
                torch.ones(d, dtype=train_X.dtype, device=train_X.device),
            ]
        )

        # Build the qNEI acquisition on the current GP posterior and observed baseline.
        # prune_baseline/cache_root can improve both speed and numerical stability.
        # A SobolQMCNormalSampler is only passed when mc_samples is explicitly
        # configured; otherwise we pass no sampler to preserve BoTorch's implicit
        # default exactly.
        acqf_kwargs: dict[str, object] = dict(
            model=model,
            X_baseline=train_X,
            prune_baseline=acq_cfg.prune_baseline,
            cache_root=acq_cfg.cache_root,
        )
        if acq_cfg.mc_samples is not None:
            acqf_kwargs["sampler"] = SobolQMCNormalSampler(
                sample_shape=torch.Size([acq_cfg.mc_samples])
            )
        base_acqf = qLogNoisyExpectedImprovement(**acqf_kwargs)

        # Optionally wrap with feasibility weighting for hidden constraint handling
        if feasibility_model is not None:
            feas_gp, feas_likelihood = feasibility_model
            acqf = _FeasibilityWeightedAcquisition(
                base_acqf=base_acqf,
                feasibility_model=feas_gp,
                feasibility_likelihood=feas_likelihood,
            )
        else:
            acqf = base_acqf

        # If we have in-flight evaluations, mark them as pending so qNEI can
        # condition on (fantasize) their unknown outcomes.
        if X_pending is not None and X_pending.numel() > 0:
            try:
                acqf.set_X_pending(X_pending)
            except Exception:
                # Be permissive: inability to set pending should not crash the run.
                pass

        # Numerically maximize the acquisition over [0,1]^d (here q=1) using
        # random restarts to mitigate non-convexity. The Cholesky jitter/max-tries
        # here are shared with the model config (a purely numerical device).
        with (
            gpytorch.settings.cholesky_jitter(model_cfg.cholesky_jitter),
            gpytorch.settings.cholesky_max_tries(model_cfg.cholesky_max_tries),
        ):
            cand, acq_value = optimize_acqf(
                acq_function=acqf,
                bounds=bounds,
                q=1,
                num_restarts=acq_cfg.num_restarts,
                raw_samples=acq_cfg.raw_samples,
                options={
                    "batch_limit": acq_cfg.batch_limit,
                    "maxiter": acq_cfg.maxiter,
                },
            )

        # Convert the candidate into a flat 1D tensor and clamp for numerical safety.
        x01 = cand.detach().double().view(-1)
        x01 = torch.clamp(x01, 0.0, 1.0)

        # Retain the acquisition value (previously discarded) for diagnostics.
        # This is purely observational and never alters the proposal.
        acq_scalar: float | None
        try:
            acq_scalar = float(acq_value.detach().reshape(-1)[0].item())
        except Exception:
            acq_scalar = None

        return x01, acq_scalar


if __name__ == "__main__":  # simple smoke test (requires proper environment/tools)
    # This block is illustrative; real usage wires in real AsyncSimAgent subagents.
    print("AsyncSimOptAgent module loaded.")
    # No runnable main provided here because it depends on HPC/SLURM tools.
    pass
