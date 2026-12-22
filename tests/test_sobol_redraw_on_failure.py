"""Regression tests for Sobol initial-design re-draw on failed trials.

These tests exercise the fix for the stall bug where the initial Sobol design
was treated as a fixed pool of exactly ``init_batch_size`` points. When some
initial trials failed to produce a usable metric (e.g., NaN), the orchestrator
could no longer draw fresh Sobol points and stalled out, emitting a misleading
"init_batch_size too small for dimensionality" error.

The intended behavior (verified here) is:

- The Sobol phase keeps drawing *fresh* points until ``init_batch_size``
  *successful* completions are obtained, transparently replacing failed trials.
- If ``max_total_jobs`` is reached before enough initial successes, the run
  terminates with an accurate error that names the initial-design shortfall
  (not the dimensionality/GP-minimum).

The tests drive the real :meth:`AsyncSimOptAgent._orchestrate_run` against a
fake subagent that deterministically fails a chosen subset of submitted jobs.
"""

import asyncio
import logging
import os
import tempfile
from collections.abc import Iterable

from smaug.agents.async_simagent import JobInfo, JobStatus
from smaug.agents.async_simoptagent import (
    AsyncSimOptAgent,
    OptimizationRun,
    OptimizerConfig,
    _SpaceCodec,
)


class _FakeSubagent:
    """Deterministic subagent double for orchestration-level tests.

    Every ``submit_job`` call returns a fresh sequential job id and records a
    ``JobInfo``. Jobs are marked terminal immediately: a job is COMPLETED with a
    finite metric unless its (0-based) submission index is in ``fail_indices``,
    in which case it is METRIC_FAIL with no metric.
    """

    def __init__(
        self, workspace: str, *, fail_indices: Iterable[int] = frozenset()
    ) -> None:
        """Create the fake with a workspace and submission indices to fail."""
        self.workspace = workspace
        self._fail_indices = set(fail_indices)
        self._ji: dict[str, JobInfo] = {}
        self._counter = 0
        self.job_registry_path = os.path.join(workspace, "job_registry.json")

    async def submit_job(self, **kwargs: object) -> str:
        """Record a new job and return its sequential id."""
        idx = self._counter
        self._counter += 1
        job_id = f"job_{idx}"
        if idx in self._fail_indices:
            ji = JobInfo(
                job_id=job_id,
                status=JobStatus.METRIC_FAIL,
                params=kwargs.get("params", {}),
                metric_value=None,
            )
        else:
            ji = JobInfo(
                job_id=job_id,
                status=JobStatus.COMPLETED,
                params=kwargs.get("params", {}),
                metric_value=float(idx),
            )
        self._ji[job_id] = ji
        return job_id

    def get_job_info(self, job_id: str) -> JobInfo | None:
        """Return the recorded JobInfo for ``job_id`` if any."""
        return self._ji.get(job_id)

    async def postprocess_job(
        self, job_id: str
    ) -> dict[str, float]:  # pragma: no cover - not needed
        """Return the stored metric for ``job_id``."""
        ji = self._ji.get(job_id)
        if ji is not None and ji.metric_value is not None:
            return {"metric": ji.metric_value}
        raise AssertionError("postprocess should not be needed for these tests")

    async def cancel_job(
        self, job_id: str, *, reason: str = "user"
    ) -> None:  # pragma: no cover
        """Ignore cancellation requests (jobs are already terminal)."""
        return None


def _make_run(subagent: _FakeSubagent, **overrides: int) -> OptimizationRun:
    """Build a 2-D OptimizationRun wired to a fake subagent."""
    space = (
        '{"a": {"type": "real", "low": 0.0, "high": 1.0}, '
        '"b": {"type": "real", "low": 0.0, "high": 1.0}}'
    )
    run = OptimizationRun.__new__(OptimizationRun)
    run.enable_feasibility_learning = False
    run.run_id = "runR"
    run.setup_tool_name = "setup"
    run.codec = _SpaceCodec.from_space_json(space)
    run.goal = "max"
    run.total_evals = overrides.get("total_evals", 6)
    run.init_batch_size = overrides.get("init_batch_size", 6)
    run.max_concurrent_jobs = overrides.get("max_concurrent_jobs", 100)
    run.max_total_jobs = overrides.get("max_total_jobs", 500)
    run.run_prefix = "opt"
    run.deck_filename = "input.in"
    run.sim_output_file = "sim.output"
    run.postprocess_tool_name = None
    run.setup_args = None
    run.submit_args = None
    run.check_status_args = None
    run.post_args = None
    run.tick_seconds = 0.0
    run.owning_agent = subagent
    run.registry_path = subagent.job_registry_path
    run.trials = []
    run.next_trial_idx = 0
    run.in_flight = {}
    run.trials_by_job_id = {}
    run.best_metric = None
    run.best_params = None
    run.done = False
    run.error = None
    run.optimizer = OptimizerConfig()
    return run


def _make_opt(tmp: str) -> AsyncSimOptAgent:
    """Build a bare AsyncSimOptAgent rooted at the ``tmp`` workspace."""
    opt = AsyncSimOptAgent.__new__(AsyncSimOptAgent)
    opt.logger = logging.getLogger("test_sobol_redraw")
    opt.init_batch_idx = 0
    opt._submit_semaphore = None
    opt.workspace = tmp
    opt.default_deck_filename = "input.in"
    return opt


def test_sobol_redraws_until_init_batch_size_successes() -> None:
    """Failed initial trials are replaced by fresh Sobol draws.

    With a failing subset of initial trials, the run keeps drawing fresh
    Sobol points until init_batch_size successful completions are obtained.
    """
    with tempfile.TemporaryDirectory() as tmp:
        # Fail the 2nd, 4th, and 6th submitted jobs (indices 1, 3, 5).
        subagent = _FakeSubagent(tmp, fail_indices={1, 3, 5})
        opt = _make_opt(tmp)
        # init_batch_size == total_evals == 6 so the whole run is the Sobol phase.
        run = _make_run(
            subagent,
            init_batch_size=6,
            total_evals=6,
            max_total_jobs=500,
        )

        asyncio.run(opt._orchestrate_run(run))

        # The run must complete successfully (no error) with exactly 6 successes.
        assert run.error is None, run.error
        assert run.done is True
        completed = [t for t in run.trials if t.status == "COMPLETED"]
        assert len(completed) == 6
        # It must have submitted MORE than 6 trials because 3 failed and had to
        # be replaced by fresh Sobol draws.
        assert len(run.trials) >= 9
        # Every completed trial has a finite recorded metric.
        assert all(t.metric is not None for t in completed)


def test_max_total_jobs_caps_sobol_with_accurate_error() -> None:
    """max_total_jobs caps the Sobol phase with an accurate error message.

    When too many initial trials fail, max_total_jobs bounds the run and the
    error names the initial-design shortfall (not the GP/dimensionality).
    """
    with tempfile.TemporaryDirectory() as tmp:
        # Every submitted job fails to produce a metric.
        subagent = _FakeSubagent(tmp, fail_indices=set(range(1000)))
        opt = _make_opt(tmp)
        run = _make_run(
            subagent,
            init_batch_size=6,
            total_evals=6,
            max_total_jobs=10,
        )

        asyncio.run(opt._orchestrate_run(run))

        assert run.done is True
        assert run.completed_count() == 0
        # Never exceed the total-jobs budget.
        assert len(run.trials) <= 10
        assert run.error is not None
        # Accurate, non-misleading message.
        assert "max_total_jobs" in run.error
        assert "initial" in run.error.lower()
        assert "dimensional" not in run.error.lower()


def test_no_failures_completes_without_extra_draws() -> None:
    """Zero failures means no extra Sobol draws are needed.

    Sanity check: with zero failures the run completes at exactly
    init_batch_size successful trials.
    """
    with tempfile.TemporaryDirectory() as tmp:
        subagent = _FakeSubagent(tmp, fail_indices=set())
        opt = _make_opt(tmp)
        run = _make_run(
            subagent,
            init_batch_size=5,
            total_evals=5,
            max_total_jobs=500,
        )

        asyncio.run(opt._orchestrate_run(run))

        assert run.error is None, run.error
        assert run.done is True
        assert run.completed_count() == 5
        assert len([t for t in run.trials if t.status == "COMPLETED"]) == 5
