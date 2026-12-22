"""Tests for concurrent job submission in AsyncSimOptAgent.

These verify the concurrency work added to the submission path:

- ``AsyncSimAgent.setup_job`` / ``submit_job`` offload their blocking tool
  ``.invoke()`` calls to worker threads (via ``asyncio.to_thread``), so a batch
  of slow setups/submissions can overlap instead of running serially.
- ``AsyncSimOptAgent._submit_sobol_batch`` and ``_submit_model_batch`` dispatch
  their per-trial ``_submit_one`` calls concurrently with ``asyncio.gather``.
- Submission concurrency is bounded by ``_submit_semaphore``, which is sized to
  the run's ``max_concurrent_jobs`` (poolsize).

The tests use real LangChain ``@tool`` stubs whose setup tool sleeps while an
in-tool peak-concurrency counter records how many setups are in flight, which
distinguishes concurrent from serial execution without a real scheduler. Wall
time is deliberately not asserted: it is unreliable on shared CI runners.
"""

import asyncio
import logging
import os
import tempfile
import threading
import time

from langchain_core.tools import tool

from smaug.agents.async_simagent import AsyncSimAgent
from smaug.agents.async_simoptagent import AsyncSimOptAgent, OptimizationRun
from smaug.agents.async_simoptagent import _SpaceCodec, TrialRecord, OptimizerConfig
from smaug.agents.async_simagent import JobInfo, JobStatus


# ---------------------------------------------------------------------------
# Instrumented tool stubs
# ---------------------------------------------------------------------------
# Module-level counters shared with the tool closures. Reset in each test.
_SETUP_SLEEP_S = 0.2
_concurrency_lock = threading.Lock()
_active_setups = 0
_peak_setups = 0
_job_counter = 0


def _reset_counters() -> None:
    global _active_setups, _peak_setups, _job_counter
    with _concurrency_lock:
        _active_setups = 0
        _peak_setups = 0
        _job_counter = 0


@tool
def _setup_slow(PATH_TO_DECK: str, DECK_FILE: str) -> str:
    """Fake setup tool that blocks (simulating a slow 1-2 min deck build).

    Tracks the peak number of concurrently-executing setups so tests can assert
    that submissions actually overlap (and are bounded by the semaphore).
    """
    global _active_setups, _peak_setups
    with _concurrency_lock:
        _active_setups += 1
        if _active_setups > _peak_setups:
            _peak_setups = _active_setups
    try:
        time.sleep(_SETUP_SLEEP_S)
    finally:
        with _concurrency_lock:
            _active_setups -= 1
    os.makedirs(PATH_TO_DECK, exist_ok=True)
    path = os.path.join(PATH_TO_DECK, DECK_FILE)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("deck\n")
    return path


@tool
def _submit_ok(PATH_TO_DECK: str, DECK_FILE: str) -> str:
    """Fake submit tool returning a unique job id per call."""
    global _job_counter
    with _concurrency_lock:
        _job_counter += 1
        jid = _job_counter
    return str(1000 + jid)


@tool
def _status_running(PATH_TO_OUTPUT: str, SIM_OUTPUT_FILE: str, job_id: int) -> dict:
    """Fake status tool -> RUNNING (keeps jobs in-flight, no monitor churn)."""
    return {"status": "RUNNING"}


def _make_subagent(workspace: str, *, max_concurrent_jobs: int = 10) -> AsyncSimAgent:
    """Build an AsyncSimAgent wired to the instrumented tool stubs."""
    return AsyncSimAgent(
        setup_tool=_setup_slow,
        submit_tool=_submit_ok,
        job_status_tool=_status_running,
        workspace=workspace,
        # A small non-zero poll keeps the job monitor from spinning: with 0 it
        # hogs the GIL and, on Linux, starves the tool worker threads (a
        # 0.6 s test took 50-280 s on 2-CPU CI runners).
        poll_interval=0.01,
        max_concurrent_jobs=max_concurrent_jobs,
    )


def _make_run(opt: AsyncSimOptAgent, *, max_concurrent_jobs: int) -> OptimizationRun:
    """Build a minimal OptimizationRun wired to the opt agent's subagent."""
    run = OptimizationRun.__new__(OptimizationRun)
    run.enable_feasibility_learning = False
    run.trials = []
    run.next_trial_idx = 0
    run.in_flight = {}
    run.trials_by_job_id = {}
    run.owning_agent = opt._subagent
    run.codec = _SpaceCodec.from_space_json(
        '{"a": {"type": "real", "low": 0.0, "high": 1.0}}'
    )
    run.goal = "max"
    run.run_prefix = "opt"
    run.setup_tool_name = _setup_slow.name
    run.run_id = "runC"
    run.deck_filename = "input.in"
    run.sim_output_file = "sim.output"
    run.postprocess_tool_name = None
    run.setup_args = None
    run.submit_args = None
    run.check_status_args = None
    run.post_args = None
    run.max_concurrent_jobs = max_concurrent_jobs
    run.optimizer = OptimizerConfig()
    return run


# ---------------------------------------------------------------------------
# setup_job offloads blocking work to a thread
# ---------------------------------------------------------------------------
def test_setup_job_offloads_blocking_invoke_to_thread() -> None:
    """setup_job offloads its blocking tool call so setups overlap.

    A single setup_job call must not run on the event loop thread's blocking
    path in a way that prevents other loop work; more concretely, two setup_job
    calls gathered together should overlap (both in flight at once).
    """
    _reset_counters()
    with tempfile.TemporaryDirectory() as tmp:
        agent = _make_subagent(tmp)

        async def _two_setups() -> None:
            d1 = os.path.join(tmp, "d1")
            d2 = os.path.join(tmp, "d2")
            await asyncio.gather(
                agent.setup_job(_setup_slow.name, {}, run_dir=d1),
                agent.setup_job(_setup_slow.name, {}, run_dir=d2),
            )

        asyncio.run(_two_setups())

        # Overlap is proven by the in-tool concurrency counter, not wall time:
        # it only rises while a setup is inside its sleep, so a peak of 2 means
        # both ran at once. Elapsed-time bounds are flaky on shared CI runners,
        # where scheduling and thread-pool startup can exceed even the serial
        # time.
        assert _peak_setups >= 2


# ---------------------------------------------------------------------------
# _submit_sobol_batch submits concurrently
# ---------------------------------------------------------------------------
def test_submit_sobol_batch_is_concurrent() -> None:
    """_submit_sobol_batch overlaps its per-trial setups."""
    _reset_counters()
    from torch.quasirandom import SobolEngine

    with tempfile.TemporaryDirectory() as tmp:
        sub = _make_subagent(os.path.join(tmp, "sub"))
        opt = AsyncSimOptAgent(workspace=os.path.join(tmp, "opt"), sim_agent=sub)
        opt.logger = logging.getLogger("test")
        opt.init_batch_idx = 0

        n = 4
        run = _make_run(opt, max_concurrent_jobs=n)

        async def _go() -> None:
            # Semaphore is normally created in _orchestrate_run; set it here for
            # the isolated batch call.
            opt._submit_semaphore = asyncio.Semaphore(run.max_concurrent_jobs)
            sobol = SobolEngine(dimension=run.codec.dim, scramble=True)
            await opt._submit_sobol_batch(run, sobol, n, n)

        asyncio.run(_go())

        # All n trials submitted successfully.
        assert len(run.trials) == n
        assert all(t.status == "PENDING" for t in run.trials)
        # Concurrent: all n setups were in flight at once. Wall time is not
        # asserted (see test_setup_job_offloads_blocking_invoke_to_thread).
        assert _peak_setups == n


# ---------------------------------------------------------------------------
# Semaphore bounds concurrency to poolsize
# ---------------------------------------------------------------------------
def test_semaphore_bounds_concurrency_to_poolsize() -> None:
    """The submit semaphore bounds concurrent setups to the pool size."""
    _reset_counters()
    from torch.quasirandom import SobolEngine

    with tempfile.TemporaryDirectory() as tmp:
        sub = _make_subagent(os.path.join(tmp, "sub"))
        opt = AsyncSimOptAgent(workspace=os.path.join(tmp, "opt"), sim_agent=sub)
        opt.logger = logging.getLogger("test")
        opt.init_batch_idx = 0

        pool = 2
        n = 6
        run = _make_run(opt, max_concurrent_jobs=pool)

        async def _go() -> None:
            opt._submit_semaphore = asyncio.Semaphore(run.max_concurrent_jobs)
            sobol = SobolEngine(dimension=run.codec.dim, scramble=True)
            await opt._submit_sobol_batch(run, sobol, n, n)

        asyncio.run(_go())

        assert len(run.trials) == n
        # Peak concurrent setups must never exceed the pool size.
        assert _peak_setups <= pool
        # But it should reach the pool size (i.e. concurrency is actually used).
        assert _peak_setups == pool


# ---------------------------------------------------------------------------
# _orchestrate_run creates the semaphore sized to poolsize
# ---------------------------------------------------------------------------
def test_orchestrate_run_creates_semaphore_sized_to_poolsize() -> None:
    """_orchestrate_run creates a semaphore sized to the pool."""
    _reset_counters()
    with tempfile.TemporaryDirectory() as tmp:
        sub = _make_subagent(os.path.join(tmp, "sub"))
        opt = AsyncSimOptAgent(workspace=os.path.join(tmp, "opt"), sim_agent=sub)
        opt.logger = logging.getLogger("test")

        pool = 3
        run = _make_run(opt, max_concurrent_jobs=pool)
        # Make the loop exit immediately: already satisfied stop condition.
        run.total_evals = 0
        run.max_total_jobs = 0
        run.tick_seconds = 0.0
        run.init_batch_size = 3
        run.best_metric = None
        run.best_params = None
        run.done = False
        run.error = None
        run.registry_path = os.path.join(tmp, "reg.json")

        asyncio.run(opt._orchestrate_run(run))

        assert isinstance(opt._submit_semaphore, asyncio.Semaphore)
        assert opt._submit_semaphore._value == pool


# ---------------------------------------------------------------------------
# Regression: best_params must come from the same trial as best_metric even
# when run.trials is ordered differently from trial_id (concurrent submission
# appends records in completion order, so run.trials[trial_id] is the WRONG
# record). See _collect_completions job_id-keyed lookup.
# ---------------------------------------------------------------------------
def test_completion_matches_trial_by_job_id_not_position() -> None:
    """Completions are matched to trials by job id, not list position."""
    _reset_counters()
    with tempfile.TemporaryDirectory() as tmp:
        sub = _make_subagent(os.path.join(tmp, "sub"))
        opt = AsyncSimOptAgent(workspace=os.path.join(tmp, "opt"), sim_agent=sub)
        opt.logger = logging.getLogger("test")

        run = _make_run(opt, max_concurrent_jobs=4)

        # Simulate concurrent submission finishing out of order: trial_id=2 is
        # appended BEFORE trial_id=0 and trial_id=1. Thus run.trials[2] is NOT
        # the record whose trial_id == 2. The buggy positional lookup would
        # attach the completing job's metric to the wrong record's params.
        specs = [
            # (trial_id, job_id, params, is_the_one_completing)
            (2, "j2", {"a": 0.9}, True),  # this job completes with best metric
            (0, "j0", {"a": 0.1}, False),
            (1, "j1", {"a": 0.5}, False),
        ]
        for trial_id, jid, params, _ in specs:
            tr = TrialRecord(
                trial_id=trial_id,
                params=params,
                x_normalized=[params["a"]],
                job_id=jid,
                status="RUNNING",
            )
            run.register_trial(tr)
            run.in_flight[jid] = trial_id

        run.best_metric = None
        run.best_params = None

        # Seed the subagent registry so get_job_info("j2") returns COMPLETED
        # with a known metric. The other jobs stay RUNNING (no metric).
        sub._active_jobs["j2"] = JobInfo(
            job_id="j2",
            status=JobStatus.COMPLETED,
            params={"a": 0.9},
            metric_value=42.0,
        )
        sub._active_jobs["j0"] = JobInfo(
            job_id="j0", status=JobStatus.RUNNING, params={"a": 0.1}
        )
        sub._active_jobs["j1"] = JobInfo(
            job_id="j1", status=JobStatus.RUNNING, params={"a": 0.5}
        )

        asyncio.run(opt._collect_completions(run))

        # The completing job j2 has trial_id=2 and params {"a": 0.9}.
        # best_metric was already correct before the fix; the bug was that
        # best_params came from run.trials[2] (which is the trial_id=1 record,
        # params {"a": 0.5}). Assert both metric AND params match job j2.
        assert run.best_metric == 42.0
        assert run.best_params == {"a": 0.9}

        # The record whose trial_id == 2 must be the one marked COMPLETED with
        # the metric, not whatever sits at run.trials[2].
        tr2 = run.trials_by_job_id["j2"]
        assert tr2.trial_id == 2
        assert tr2.status == "COMPLETED"
        assert tr2.metric == 42.0
        # Positional record at index 2 (trial_id=1) must be untouched.
        assert run.trials[2].trial_id == 1
        assert run.trials[2].status == "RUNNING"
        assert run.trials[2].metric is None
