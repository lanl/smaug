"""Tests for granular failure-cause tracking.

Covers the feature described in
``dev_plans/granular_failure_tracking_design.md``: distinct SETUP_FAIL,
SUBMIT_FAIL, SIMULATION_FAIL, and METRIC_FAIL statuses, NaN/Inf metric
rejection, grouping helpers, registry round-trip, and optimizer propagation.

Fake LangChain ``@tool``s are defined locally so tests do not require a real
scheduler.
"""

import asyncio
import tempfile

import pytest
from langchain_core.tools import BaseTool, tool

from smaug.agents.async_simagent import (
    AsyncSimAgent,
    JobInfo,
    JobStatus,
    FAILURE_STATUSES,
    TERMINAL_STATUSES,
)
from smaug.agents.async_simoptagent import (
    AsyncSimOptAgent,
    OptimizationRun,
    TrialRecord,
)


def test_new_failure_statuses_exist() -> None:
    """The four granular failure statuses exist with matching values."""
    assert JobStatus.SETUP_FAIL.value == "SETUP_FAIL"
    assert JobStatus.SUBMIT_FAIL.value == "SUBMIT_FAIL"
    assert JobStatus.SIMULATION_FAIL.value == "SIMULATION_FAIL"
    assert JobStatus.METRIC_FAIL.value == "METRIC_FAIL"


def test_grouping_sets_membership() -> None:
    """Failure and terminal grouping sets contain the expected statuses."""
    for s in (
        JobStatus.FAILED,
        JobStatus.SETUP_FAIL,
        JobStatus.SUBMIT_FAIL,
        JobStatus.SIMULATION_FAIL,
        JobStatus.METRIC_FAIL,
    ):
        assert s in FAILURE_STATUSES
        assert s in TERMINAL_STATUSES
    assert JobStatus.COMPLETED in TERMINAL_STATUSES
    assert JobStatus.CANCELLED in TERMINAL_STATUSES
    assert JobStatus.COMPLETED not in FAILURE_STATUSES
    assert JobStatus.PENDING not in TERMINAL_STATUSES
    assert JobStatus.RUNNING not in TERMINAL_STATUSES


def test_is_failure_and_is_terminal_helpers() -> None:
    """JobStatus.is_failure and is_terminal report correctly."""
    assert JobStatus.SETUP_FAIL.is_failure() is True
    assert JobStatus.METRIC_FAIL.is_terminal() is True
    assert JobStatus.COMPLETED.is_failure() is False
    assert JobStatus.COMPLETED.is_terminal() is True
    assert JobStatus.PENDING.is_terminal() is False


@tool
def _setup_ok(PATH_TO_DECK: str, DECK_FILE: str) -> str:
    """Fake setup tool that writes a deck path."""
    import os

    path = os.path.join(PATH_TO_DECK, DECK_FILE)
    return path


@tool
def _submit_ok(PATH_TO_DECK: str, DECK_FILE: str) -> str:
    """Fake submit tool."""
    return "1001"


def _agent(workspace: str, **kw: BaseTool) -> AsyncSimAgent:
    """Build an AsyncSimAgent with fake tools.

    Args:
        workspace: Workspace directory for the agent.
        **kw: Optional tool overrides (setup_tool, submit_tool,
            postprocess_tool) and the required job_status_tool.

    Returns:
        The configured agent.
    """
    return AsyncSimAgent(
        setup_tool=kw.get("setup_tool", _setup_ok),
        submit_tool=kw.get("submit_tool", _submit_ok),
        job_status_tool=kw["job_status_tool"],
        postprocess_tool=kw.get("postprocess_tool"),
        workspace=workspace,
        # A small non-zero poll keeps the job monitor from spinning: with 0 it
        # hogs the GIL and, on Linux, starves the tool worker threads (a
        # 0.6 s test took 50-280 s on 2-CPU CI runners).
        poll_interval=0.01,
    )


@tool
def _status_running(PATH_TO_OUTPUT: str, SIM_OUTPUT_FILE: str, job_id: int) -> dict:
    """Fake status tool -> RUNNING."""
    return {"status": "RUNNING"}


def test_terminal_failure_status_stops_monitoring() -> None:
    """A job already in a failure status is terminal.

    check_job_status returns it unchanged without re-querying the tool.
    """
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(tmp, job_status_tool=_status_running)
        agent._active_jobs["7"] = JobInfo(job_id="7", status=JobStatus.SIMULATION_FAIL)
        status = asyncio.run(agent.check_job_status("7"))
        assert status == JobStatus.SIMULATION_FAIL


@tool
def _setup_raises(PATH_TO_DECK: str, DECK_FILE: str) -> str:
    """Fake setup tool that always fails."""
    raise RuntimeError("mesh boom")


@tool
def _submit_raises(PATH_TO_DECK: str, DECK_FILE: str) -> str:
    """Fake submit tool that always fails."""
    raise RuntimeError("sbatch boom")


def test_setup_failure_records_setup_fail() -> None:
    """A failing setup tool records a SETUP_FAIL job."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(tmp, setup_tool=_setup_raises, job_status_tool=_status_running)
        with pytest.raises(RuntimeError) as excinfo:
            asyncio.run(agent.submit_job(setup_tool_name="_setup_raises", params={}))
        # The specific failure status is attached to the raised exception so
        # callers can classify without racing on a shared failure list.
        assert getattr(excinfo.value, "smaug_job_status", None) == JobStatus.SETUP_FAIL
        # Exactly one failed job recorded.
        failed = list(agent._completed_jobs.values())
        assert len(failed) == 1
        ji = failed[0]
        assert ji.status == JobStatus.SETUP_FAIL
        assert ji.error_message.startswith("Setup failed")
        # list_setup_failures must still surface this record.
        assert agent.list_setup_failures() == [ji]


def test_submit_failure_records_submit_fail() -> None:
    """A failing submit tool records a SUBMIT_FAIL job."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(
            tmp,
            setup_tool=_setup_ok,
            submit_tool=_submit_raises,
            job_status_tool=_status_running,
        )
        with pytest.raises(RuntimeError) as excinfo:
            asyncio.run(agent.submit_job(setup_tool_name="_setup_ok", params={}))
        # Distinct from SETUP_FAIL: the exception carries SUBMIT_FAIL.
        assert getattr(excinfo.value, "smaug_job_status", None) == JobStatus.SUBMIT_FAIL
        failed = list(agent._completed_jobs.values())
        assert len(failed) == 1
        ji = failed[0]
        assert ji.status == JobStatus.SUBMIT_FAIL
        assert ji.error_message.startswith("Submit failed")


@tool
def _status_failed(PATH_TO_OUTPUT: str, SIM_OUTPUT_FILE: str, job_id: int) -> dict:
    """Fake status tool -> FAILED."""
    return {"status": "FAILED", "exit_code": 1}


@tool
def _status_cancelled(PATH_TO_OUTPUT: str, SIM_OUTPUT_FILE: str, job_id: int) -> dict:
    """Fake status tool -> CANCELLED."""
    return {"status": "CANCELLED"}


def test_status_failed_maps_to_simulation_fail() -> None:
    """A FAILED scheduler status maps to SIMULATION_FAIL."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(tmp, job_status_tool=_status_failed)
        agent._active_jobs["9"] = JobInfo(job_id="9", status=JobStatus.RUNNING)
        status = asyncio.run(agent.check_job_status("9"))
        assert status == JobStatus.SIMULATION_FAIL
        assert agent.get_job_info("9").status == JobStatus.SIMULATION_FAIL


def test_status_cancelled_still_maps_to_cancelled() -> None:
    """A CANCELLED scheduler status stays CANCELLED."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(tmp, job_status_tool=_status_cancelled)
        agent._active_jobs["10"] = JobInfo(job_id="10", status=JobStatus.RUNNING)
        status = asyncio.run(agent.check_job_status("10"))
        assert status == JobStatus.CANCELLED


@tool
def _pp_nan(PATH_TO_OUTPUT: str, SIM_OUTPUT_FILE: str) -> dict:
    """Postprocess tool returning NaN."""
    return {"metric": float("nan")}


@tool
def _pp_inf(PATH_TO_OUTPUT: str, SIM_OUTPUT_FILE: str) -> dict:
    """Postprocess tool returning +Inf."""
    return {"metric": float("inf")}


@tool
def _pp_missing(PATH_TO_OUTPUT: str, SIM_OUTPUT_FILE: str) -> dict:
    """Postprocess tool returning a dict without a numeric metric."""
    return {"notmetric": 1.0}


@tool
def _pp_good(PATH_TO_OUTPUT: str, SIM_OUTPUT_FILE: str) -> dict:
    """Postprocess tool returning a valid metric."""
    return {"metric": 3.5}


def _completed_agent(tmp: str, pp_tool: BaseTool) -> AsyncSimAgent:
    """Build an agent holding one COMPLETED job in its completed registry.

    Args:
        tmp: Temporary workspace and run directory.
        pp_tool: Postprocess tool to attach.

    Returns:
        The configured agent.
    """
    agent = _agent(tmp, job_status_tool=_status_running, postprocess_tool=pp_tool)
    ji = JobInfo(
        job_id="20",
        status=JobStatus.COMPLETED,
        run_dir=tmp,
        sim_output_file="sim.output",
        postprocess_tool_name=pp_tool.name,
    )
    agent._completed_jobs["20"] = ji
    return agent


def test_postprocess_nan_raises_metric_error() -> None:
    """A NaN metric makes postprocess_job raise ValueError."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _completed_agent(tmp, _pp_nan)
        with pytest.raises(ValueError, match="Metric non-finite"):
            asyncio.run(agent.postprocess_job("20"))


def test_postprocess_inf_raises_metric_error() -> None:
    """An Inf metric makes postprocess_job raise ValueError."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _completed_agent(tmp, _pp_inf)
        with pytest.raises(ValueError, match="Metric non-finite"):
            asyncio.run(agent.postprocess_job("20"))


def test_postprocess_missing_metric_raises() -> None:
    """A missing numeric metric makes postprocess_job raise."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _completed_agent(tmp, _pp_missing)
        with pytest.raises(ValueError, match="no numeric 'metric'"):
            asyncio.run(agent.postprocess_job("20"))


def test_postprocess_good_metric_ok() -> None:
    """A finite metric is returned and stored on the job."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _completed_agent(tmp, _pp_good)
        result = asyncio.run(agent.postprocess_job("20"))
        assert result["metric"] == 3.5
        assert agent.get_job_info("20").metric_value == 3.5


def _monitor_once_agent(tmp: str, pp_tool: BaseTool) -> AsyncSimAgent:
    """Build an agent with one COMPLETED active job for the monitor.

    Args:
        tmp: Temporary workspace and run directory.
        pp_tool: Postprocess tool to attach.

    Returns:
        The configured agent.
    """
    agent = _agent(tmp, job_status_tool=_status_running, postprocess_tool=pp_tool)
    ji = JobInfo(
        job_id="30",
        status=JobStatus.COMPLETED,
        run_dir=tmp,
        sim_output_file="sim.output",
        postprocess_tool_name=pp_tool.name,
    )
    agent._active_jobs["30"] = ji
    return agent


async def _run_monitor(agent: AsyncSimAgent) -> None:
    """Run the agent's job monitor once."""
    # check_job_status short-circuits on the already-terminal COMPLETED status,
    # so the monitor will proceed straight to postprocessing and then exit
    # (no remaining active jobs).
    await agent._monitor_jobs()


def test_monitor_sets_metric_fail_on_nan() -> None:
    """The monitor marks a NaN-metric job as METRIC_FAIL."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _monitor_once_agent(tmp, _pp_nan)
        asyncio.run(_run_monitor(agent))
        ji = agent.get_job_info("30")
        assert ji.status == JobStatus.METRIC_FAIL
        assert ji.metric_value is None
        assert "non-finite" in ji.error_message


def test_monitor_keeps_completed_on_good_metric() -> None:
    """The monitor keeps COMPLETED for a finite metric."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _monitor_once_agent(tmp, _pp_good)
        asyncio.run(_run_monitor(agent))
        ji = agent.get_job_info("30")
        assert ji.status == JobStatus.COMPLETED
        assert ji.metric_value == 3.5


class _FakeSubagent:
    """Minimal stand-in exposing get_job_info for _collect_completions."""

    def __init__(self, job_info: JobInfo) -> None:
        """Index the given job info by its job id."""
        self._ji = {job_info.job_id: job_info}

    def get_job_info(self, job_id: str) -> JobInfo | None:
        """Return the stored job info, or None if unknown."""
        return self._ji.get(job_id)

    async def postprocess_job(self, job_id: str) -> None:
        """Fail the test if called."""
        raise AssertionError("should not be called for failure statuses")


def _opt_run_with_trial(
    subagent: _FakeSubagent, ji_status: JobStatus
) -> tuple[OptimizationRun, TrialRecord]:
    """Build a minimal OptimizationRun-like object for _collect_completions.

    Args:
        subagent: Fake owning agent.
        ji_status: Job status under test (unused).

    Returns:
        The run and its single in-flight trial.
    """
    from smaug.agents.async_simoptagent import OptimizationRun

    tr = TrialRecord(
        trial_id=0,
        params={"a": 1.0},
        x_normalized=[0.5],
        job_id="500",
        status="RUNNING",
    )
    run = OptimizationRun.__new__(OptimizationRun)
    run.enable_feasibility_learning = False
    run.trials = [tr]
    run.in_flight = {"500": 0}
    run.trials_by_job_id = {"500": tr}
    run.owning_agent = subagent
    run.goal = "max"
    run.best_metric = None
    run.best_params = None
    return run, tr


@pytest.mark.parametrize(
    "ji_status,expected",
    [
        (JobStatus.SETUP_FAIL, "SETUP_FAIL"),
        (JobStatus.SUBMIT_FAIL, "SUBMIT_FAIL"),
        (JobStatus.SIMULATION_FAIL, "SIMULATION_FAIL"),
        (JobStatus.METRIC_FAIL, "METRIC_FAIL"),
    ],
)
def test_collect_completions_propagates_failure_string(
    ji_status: JobStatus, expected: str
) -> None:
    """Failure statuses propagate to the trial status string."""
    ji = JobInfo(job_id="500", status=ji_status)
    subagent = _FakeSubagent(ji)
    opt = AsyncSimOptAgent.__new__(AsyncSimOptAgent)
    import logging

    opt.logger = logging.getLogger("test")
    run, tr = _opt_run_with_trial(subagent, ji_status)
    asyncio.run(opt._collect_completions(run))
    assert tr.status == expected
    assert tr.metric is None
    assert "500" not in run.in_flight


class _SubagentRaisesSetup:
    """Subagent whose submit_job raises with SETUP_FAIL attached.

    Mirrors the contract of the real ``AsyncSimAgent.submit_job`` (verified by
    ``test_setup_failure_records_setup_fail``): it attaches the specific failure
    status to the raised exception via ``smaug_job_status``. This is a unit-test
    double used to exercise ``_submit_one``'s classification in isolation.
    """

    def __init__(self, workspace: str) -> None:
        """Store the workspace and an empty job registry."""
        self.workspace = workspace
        self._ji: dict[str, JobInfo] = {}

    async def submit_job(self, **kwargs: object) -> None:
        """Record a SETUP_FAIL job and raise with the status attached."""
        self._ji["setup_failed_1"] = JobInfo(
            job_id="setup_failed_1",
            status=JobStatus.SETUP_FAIL,
            params=kwargs.get("params", {}),
            error_message="Setup failed: boom",
        )
        err = RuntimeError("boom")
        err.smaug_job_status = JobStatus.SETUP_FAIL
        raise err

    def list_setup_failures(self) -> list[JobInfo]:
        """Return recorded failed jobs."""
        return [ji for ji in self._ji.values() if ji.status.is_failure()]


class _SubagentRaisesNoStatus:
    """Subagent whose submit_job raises WITHOUT a smaug_job_status attribute.

    Exercises ``_submit_one``'s fallback to the generic ``FAILED`` status.
    """

    def __init__(self, workspace: str) -> None:
        """Store the workspace."""
        self.workspace = workspace

    async def submit_job(self, **kwargs: object) -> None:
        """Raise without attaching any job status."""
        raise RuntimeError("boom")

    def list_setup_failures(self) -> list[JobInfo]:
        """Return no failures."""
        return []


def test_submit_one_records_specific_failure_status() -> None:
    """Record the attached failure status when submit_job raises.

    _submit_one records that specific status (SETUP_FAIL here), not a
    generic FAILED.
    """
    import logging
    from smaug.agents.async_simoptagent import OptimizationRun

    with tempfile.TemporaryDirectory() as tmp:
        opt = AsyncSimOptAgent.__new__(AsyncSimOptAgent)
        opt.logger = logging.getLogger("test")

        subagent = _SubagentRaisesSetup(tmp)

        run = OptimizationRun.__new__(OptimizationRun)
        run.enable_feasibility_learning = False
        run.trials = []
        run.in_flight = {}
        run.trials_by_job_id = {}
        run.owning_agent = subagent
        run.next_trial_idx = 0
        run.run_prefix = "opt"
        run.setup_tool_name = "setup"
        run.run_id = "run0"
        run.deck_filename = "input.in"
        run.sim_output_file = "sim.output"
        run.postprocess_tool_name = None
        run.setup_args = None
        run.submit_args = None
        run.check_status_args = None
        run.post_args = None

        asyncio.run(
            opt._submit_one(
                run=run,
                params={"a": 1.0},
                x_normalized=[0.5],
            )
        )

        assert len(run.trials) == 1
        assert run.trials[0].status == "SETUP_FAIL"
        assert run.trials[0].job_id is None


def test_submit_one_falls_back_to_generic_failed() -> None:
    """Fall back to FAILED when submit_job raises without an attached status.

    _submit_one records the generic FAILED status in that case.
    """
    import logging
    from smaug.agents.async_simoptagent import OptimizationRun

    with tempfile.TemporaryDirectory() as tmp:
        opt = AsyncSimOptAgent.__new__(AsyncSimOptAgent)
        opt.logger = logging.getLogger("test")

        subagent = _SubagentRaisesNoStatus(tmp)

        run = OptimizationRun.__new__(OptimizationRun)
        run.enable_feasibility_learning = False
        run.trials = []
        run.in_flight = {}
        run.trials_by_job_id = {}
        run.owning_agent = subagent
        run.next_trial_idx = 0
        run.run_prefix = "opt"
        run.setup_tool_name = "setup"
        run.run_id = "run0"
        run.deck_filename = "input.in"
        run.sim_output_file = "sim.output"
        run.postprocess_tool_name = None
        run.setup_args = None
        run.submit_args = None
        run.check_status_args = None
        run.post_args = None

        asyncio.run(
            opt._submit_one(
                run=run,
                params={"a": 1.0},
                x_normalized=[0.5],
            )
        )

        assert len(run.trials) == 1
        assert run.trials[0].status == "FAILED"
        assert run.trials[0].job_id is None


def test_registry_roundtrip_preserves_failure_statuses() -> None:
    """Failure statuses survive a registry save and reload."""
    with tempfile.TemporaryDirectory() as tmp:
        agent = _agent(tmp, job_status_tool=_status_running)
        for jid, st, msg in [
            ("s1", JobStatus.SETUP_FAIL, "Setup failed: x"),
            ("s2", JobStatus.SUBMIT_FAIL, "Submit failed: y"),
            ("s3", JobStatus.SIMULATION_FAIL, None),
            ("s4", JobStatus.METRIC_FAIL, "Metric non-finite: metric=nan"),
        ]:
            agent._completed_jobs[jid] = JobInfo(
                job_id=jid, status=st, error_message=msg
            )
        agent._save_job_registry()

        # New agent instance loads the same registry.
        agent2 = _agent(tmp, job_status_tool=_status_running)
        for jid, st in [
            ("s1", JobStatus.SETUP_FAIL),
            ("s2", JobStatus.SUBMIT_FAIL),
            ("s3", JobStatus.SIMULATION_FAIL),
            ("s4", JobStatus.METRIC_FAIL),
        ]:
            ji = agent2.get_job_info(jid)
            assert ji is not None
            assert ji.status == st
