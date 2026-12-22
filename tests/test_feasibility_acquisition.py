"""Regression tests for the feasibility-weighted acquisition wrapper.

The base acquisition (qLogNoisyExpectedImprovement) is in log space and is
negative. These tests guard against two bugs found in the original wrapper:

1. Weighting by multiplication (``log_acq * w``) pushes infeasible points
   (small ``w``) toward 0, i.e. *raises* their score, so the optimizer prefers
   the infeasible region. The weight must be added in log space instead.
2. ``set_X_pending`` on the wrapper did not reach the base acquisition, so
   pending-aware behavior was silently lost when feasibility learning was on.
"""

import warnings

import pytest
import torch

from botorch.acquisition import qLogNoisyExpectedImprovement
from botorch.fit import fit_gpytorch_mll
from botorch.models import SingleTaskGP
from gpytorch.mlls import ExactMarginalLogLikelihood

import smaug.agents.async_simoptagent as simopt

# The tiny 5-point GP used here is nearly singular, so linear_operator adds
# Cholesky jitter and warns. That is irrelevant to what these tests check, and
# the repo promotes warnings to errors.
pytestmark = pytest.mark.filterwarnings(
    "ignore::linear_operator.utils.warnings.NumericalWarning"
)


def _step_feasibility(
    model: object, likelihood: object, X: torch.Tensor
) -> torch.Tensor:
    """Stand-in feasibility model: infeasible for x < 0.45, feasible above."""
    return torch.where(X[:, 0] < 0.45, 0.02, 0.95).double()


@pytest.fixture
def base_acqf() -> qLogNoisyExpectedImprovement:
    """QLogNEI on a GP fit only to points in the feasible region."""
    torch.manual_seed(0)
    X = torch.tensor([[0.55], [0.65], [0.75], [0.85], [0.95]], dtype=torch.double)
    y = torch.tensor([[0.2], [0.8], [0.5], [0.9], [0.4]], dtype=torch.double)
    y = (y - y.mean()) / y.std()
    gp = SingleTaskGP(X, y)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit_gpytorch_mll(ExactMarginalLogLikelihood(gp.likelihood, gp))
    gp.eval()
    return qLogNoisyExpectedImprovement(model=gp, X_baseline=X)


@pytest.fixture
def wrapped(
    base_acqf: qLogNoisyExpectedImprovement, monkeypatch: pytest.MonkeyPatch
) -> simopt._FeasibilityWeightedAcquisition:
    """Feasibility-weighted wrapper around the base acquisition."""
    monkeypatch.setattr(simopt, "_predict_feasibility", _step_feasibility)
    return simopt._FeasibilityWeightedAcquisition(
        base_acqf, feasibility_model=None, feasibility_likelihood=None
    )


def test_base_acquisition_is_negative_log_space(
    base_acqf: qLogNoisyExpectedImprovement,
) -> None:
    """Precondition for the sign bug: log-EI values are negative."""
    grid = torch.linspace(0, 1, 101, dtype=torch.double).reshape(-1, 1, 1)
    with torch.no_grad():
        assert (base_acqf(grid) < 0).all()


def test_weighting_prefers_feasible_region(
    wrapped: simopt._FeasibilityWeightedAcquisition,
) -> None:
    """The argmax of the weighted acquisition must lie in the feasible region."""
    grid = torch.linspace(0, 1, 101, dtype=torch.double).reshape(-1, 1, 1)
    with torch.no_grad():
        values = wrapped(grid)
    best_x = grid.reshape(-1)[int(values.argmax())].item()
    assert best_x >= 0.45, f"weighted acquisition favored infeasible x={best_x:.2f}"


def test_infeasible_point_scores_below_feasible_point(
    wrapped: simopt._FeasibilityWeightedAcquisition,
) -> None:
    """A clearly infeasible point must score lower than a feasible one."""
    infeasible = torch.tensor([[[0.10]]], dtype=torch.double)
    feasible = torch.tensor([[[0.70]]], dtype=torch.double)
    with torch.no_grad():
        assert wrapped(infeasible).item() < wrapped(feasible).item()


def test_feasible_region_is_not_penalized(
    wrapped: simopt._FeasibilityWeightedAcquisition,
    base_acqf: qLogNoisyExpectedImprovement,
) -> None:
    """Where p(feasible)=0.95 the log-weight is ~0, so values match the base."""
    X = torch.tensor([[[0.70]], [[0.90]]], dtype=torch.double)
    with torch.no_grad():
        torch.testing.assert_close(wrapped(X), base_acqf(X), atol=1e-3, rtol=0)


def test_set_X_pending_reaches_base_acquisition(
    wrapped: simopt._FeasibilityWeightedAcquisition,
    base_acqf: qLogNoisyExpectedImprovement,
) -> None:
    """Pending points set on the wrapper must be forwarded to the base acqf.

    qLogNEI (incremental, the default) does not store ``X_pending``; it folds
    pending points into its baseline. So the observable effect is that the base
    acquisition's ``X_baseline`` grows by the number of pending points.
    """
    n_before = base_acqf.X_baseline.shape[-2]

    X_pending = torch.tensor([[0.82], [0.60]], dtype=torch.double)
    wrapped.set_X_pending(X_pending)
    assert base_acqf.X_baseline.shape[-2] == n_before + 2

    wrapped.set_X_pending(None)
    assert base_acqf.X_baseline.shape[-2] == n_before
