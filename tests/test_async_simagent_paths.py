"""Edge-path tests for ``smaug.agents.async_simagent.AsyncSimAgent``.

These cover the registry loader with corrupt / legacy / missing files, the
error branches of ``check_job_status`` and ``postprocess_job``, the job-monitor
lifecycle, batch submission, ``wait_for_jobs`` and the best-effort
``_issue_cancel`` paths. Fake LangChain ``@tool`` functions stand in for a
scheduler; everything lives under ``tmp_path``.
"""

import asyncio
import json
import logging
import os
import subprocess
import threading
import time
from collections.abc import Callable, Iterator
from pathlib import Path
from types import SimpleNamespace

import pytest
from langchain_core.tools import tool

import smaug.agents.async_simagent as sim_mod
from smaug.agents.async_simagent import AsyncSimAgent, JobInfo, JobStatus

# Per-test knobs read by the fake tools below (reset by ``_reset_state``).
_STATE: dict[str, object] = {}


@pytest.fixture(autouse=True)
def _reset_state() -> None:
    """Reset the shared fake-tool state before every test."""
    _STATE.clear()
    _STATE["status_result"] = {"status": "RUNNING"}
    _STATE["post_result"] = {"metric": 1.5}
    _STATE["status_calls"] = []
    _STATE["post_calls"] = []
    _STATE["cancel_calls"] = []


@tool
def _setup_t(PATH_TO_DECK: str, DECK_FILE: str, bad: bool = False) -> str:
    """Fake setup tool that writes a deck, or raises when ``bad`` is set."""
    if bad:
        raise RuntimeError("setup exploded")
    os.makedirs(PATH_TO_DECK, exist_ok=True)
    path = os.path.join(PATH_TO_DECK, DECK_FILE)
    with open(path, "w", encoding="utf-8") as fh:
        fh.write("deck\n")
    return path


@tool
def _submit_t(PATH_TO_DECK: str, DECK_FILE: str) -> str:
    """Fake submit tool deriving a job id from the run directory name."""
    return "job-" + os.path.basename(PATH_TO_DECK)


@tool
def _status_t(
    PATH_TO_OUTPUT: str, SIM_OUTPUT_FILE: str, job_id: str, verbose: str = ""
) -> object:
    """Fake status tool returning whatever ``_STATE['status_result']`` holds."""
    calls: list[dict[str, str]] = _STATE["status_calls"]  # type: ignore[assignment]
    calls.append({"job_id": job_id, "verbose": verbose})
    result = _STATE["status_result"]
    if isinstance(result, Exception):
        raise result
    return result


@tool
def _post_t(PATH_TO_OUTPUT: str, SIM_OUTPUT_FILE: str) -> object:
    """Fake postprocess tool returning ``_STATE['post_result']``."""
    calls: list[dict[str, str]] = _STATE["post_calls"]  # type: ignore[assignment]
    calls.append({"out": PATH_TO_OUTPUT})
    result = _STATE["post_result"]
    if isinstance(result, Exception):
        raise result
    return result


@tool
def _post_numeric_t(
    PATH_TO_OUTPUT: str,
    SIM_OUTPUT_FILE: str,
    analysis_type: str = "basic",
    return_numeric: bool = False,
) -> dict:
    """Fake postprocess tool that declares the optional knobs."""
    calls: list[dict[str, object]] = _STATE["post_calls"]  # type: ignore[assignment]
    calls.append({"analysis_type": analysis_type, "return_numeric": return_numeric})
    return {"metric": 3}


@tool
def _cancel_t(
    job_id: str,
    PATH_TO_OUTPUT: str = "",
    SIM_OUTPUT_FILE: str = "",
    extra: str = "",
) -> str:
    """Fake cancel tool declaring the optional context args."""
    calls: list[dict[str, str]] = _STATE["cancel_calls"]  # type: ignore[assignment]
    calls.append(
        {
            "job_id": job_id,
            "PATH_TO_OUTPUT": PATH_TO_OUTPUT,
            "SIM_OUTPUT_FILE": SIM_OUTPUT_FILE,
            "extra": extra,
        }
    )
    return "ok"


@tool
def _cancel_boom_t(job_id: str) -> str:
    """Fake cancel tool that always fails."""
    raise RuntimeError(f"cannot cancel {job_id}")


def _make_agent(tmp_path: Path, **kwargs: object) -> AsyncSimAgent:
    """Build an agent over the fake tools in ``tmp_path``.

    Args:
        tmp_path: Workspace directory.
        **kwargs: Overrides for the ``AsyncSimAgent`` constructor.

    Returns:
        The configured agent (poll interval 0 so loops spin quickly).
    """
    args: dict[str, object] = {
        "setup_tool": _setup_t,
        "submit_tool": _submit_t,
        "job_status_tool": _status_t,
        "workspace": str(tmp_path / "ws"),
        "poll_interval": 0,
    }
    args.update(kwargs)
    return AsyncSimAgent(**args)  # type: ignore[arg-type]


def _add_job(
    agent: AsyncSimAgent,
    job_id: str = "j1",
    status: JobStatus = JobStatus.RUNNING,
    *,
    active: bool = True,
    **fields: object,
) -> JobInfo:
    """Insert a ``JobInfo`` directly into the agent's registries.

    Args:
        agent: Agent to mutate.
        job_id: Job id.
        status: Initial status.
        active: Put it in the active map (else the completed map).
        **fields: Extra ``JobInfo`` fields.

    Returns:
        The inserted job.
    """
    ji = JobInfo(
        job_id=job_id, status=status, run_dir="/r", sim_output_file="o", **fields
    )  # type: ignore[arg-type]
    (agent._active_jobs if active else agent._completed_jobs)[job_id] = ji
    return ji


def _write_registry(path: Path, payload: object) -> Path:
    """Write ``payload`` as JSON to ``path`` and return it."""
    with open(path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh)
    return path


def _run(coro_factory: Callable[[], object], timeout: float = 15.0) -> object:
    """Run a coroutine factory under ``asyncio.run`` with a safety timeout.

    Args:
        coro_factory: Zero-argument callable returning the coroutine.
        timeout: Seconds before the run is aborted.

    Returns:
        The coroutine's result.
    """

    async def _wrapped() -> object:
        """Await the coroutine with a timeout."""
        return await asyncio.wait_for(coro_factory(), timeout)  # type: ignore[arg-type]

    return asyncio.run(_wrapped())


# ---------------------------------------------------------------------------
# Registry loading
# ---------------------------------------------------------------------------
def test_missing_registry_file_yields_empty_state(tmp_path: Path) -> None:
    """A registry path that does not exist leaves both maps empty."""
    agent = _make_agent(tmp_path, job_registry_path=str(tmp_path / "nope.json"))
    assert agent.list_active_jobs() == []
    assert agent.list_completed_jobs() == []


def test_corrupt_registry_logs_warning_and_stays_empty(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Invalid JSON is swallowed with a warning rather than raised."""
    bad = tmp_path / "reg.json"
    bad.write_text("{not json", encoding="utf-8")
    with caplog.at_level(logging.WARNING, logger="AsyncSimAgent"):
        agent = _make_agent(tmp_path, job_registry_path=str(bad))
    assert agent.list_active_jobs() == []
    assert any("Failed to load job registry" in r.message for r in caplog.records)


def test_registry_top_level_list_clears_jobs(tmp_path: Path) -> None:
    """A non-mapping top level yields empty active and completed maps."""
    reg = _write_registry(tmp_path / "reg.json", [{"job_id": "x"}])
    agent = _make_agent(tmp_path, job_registry_path=str(reg))
    assert agent.list_active_jobs() == []
    assert agent.list_completed_jobs() == []


def test_registry_legacy_list_and_odd_entries(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Legacy list nodes are tolerated; bad entries are skipped or defaulted."""
    payload = {
        "active_jobs": [
            {"job_id": "a1", "status": "running", "params": {"x": 1}},
            "not-a-dict",
            {"status": "weird", "params": "oops"},
        ],
        "completed_jobs": {
            "c1": {"status": "COMPLETED", "metric_value": 2.5, "cancel_reason": "user"},
            "c2": "not-a-dict",
            "c3": {"job_id": "c3", "submit_time": "abc"},
        },
    }
    reg = _write_registry(tmp_path / "reg.json", payload)
    with caplog.at_level(logging.WARNING, logger="AsyncSimAgent"):
        agent = _make_agent(tmp_path, job_registry_path=str(reg))

    # List entry 0 keeps its job_id; entry 2 (index 2, no job_id) is keyed by index.
    assert sorted(agent.list_active_jobs()) == ["2", "a1"]
    a1 = agent.get_job_info("a1")
    assert a1 is not None
    assert a1.status is JobStatus.RUNNING  # case-insensitive lookup
    assert a1.params == {"x": 1}
    odd = agent.get_job_info("2")
    assert odd is not None
    assert odd.status is JobStatus.UNKNOWN  # unrecognized status name
    assert odd.params == {}  # non-dict params replaced by {}
    assert odd.cancel_reason is None  # legacy entry without the key

    # c2 skipped (not a dict); c3 skipped (float("abc") fails) with a warning.
    assert agent.list_completed_jobs() == ["c1"]
    c1 = agent.get_job_info("c1")
    assert c1 is not None and c1.metric_value == 2.5 and c1.cancel_reason == "user"
    assert any("Failed to parse job entry c3" in r.message for r in caplog.records)


def test_registry_non_container_nodes_are_ignored(tmp_path: Path) -> None:
    """Active/completed nodes of an unsupported type produce no jobs."""
    reg = _write_registry(
        tmp_path / "reg.json", {"active_jobs": "oops", "completed_jobs": 7}
    )
    agent = _make_agent(tmp_path, job_registry_path=str(reg))
    assert agent.list_active_jobs() == []
    assert agent.list_completed_jobs() == []


def test_reload_registry_skips_unchanged_file_and_reloads_changed(
    tmp_path: Path,
) -> None:
    """An unchanged mtime short-circuits reloads; a touched file is re-read."""
    reg = _write_registry(tmp_path / "reg.json", {"active_jobs": {"a": {"job_id": "a"}}})
    agent = _make_agent(tmp_path, job_registry_path=str(reg))
    assert agent.list_active_jobs() == ["a"]

    agent._active_jobs.clear()
    agent.reload_registry(str(reg))
    assert agent.list_active_jobs() == []  # skipped: mtime identical

    # Rewrite with a different mtime so the loader re-reads the file.
    _write_registry(reg, {"active_jobs": {"b": {"job_id": "b"}}})
    future = time.time() + 100
    os.utime(reg, (future, future))
    agent.reload_registry(str(reg))
    assert agent.list_active_jobs() == ["b"]


# ---------------------------------------------------------------------------
# check_job_status
# ---------------------------------------------------------------------------
def test_check_status_unknown_job_is_unknown(tmp_path: Path) -> None:
    """A job id absent from both maps reports UNKNOWN without calling the tool."""
    agent = _make_agent(tmp_path)
    assert _run(lambda: agent.check_job_status("ghost")) is JobStatus.UNKNOWN
    assert _STATE["status_calls"] == []


def test_check_status_terminal_job_short_circuits(tmp_path: Path) -> None:
    """Terminal jobs return their status and never query the scheduler."""
    agent = _make_agent(tmp_path)
    _add_job(agent, "done", JobStatus.COMPLETED, active=False)
    assert _run(lambda: agent.check_job_status("done")) is JobStatus.COMPLETED
    assert _STATE["status_calls"] == []


def test_check_status_running_sets_start_time_and_merges_args(tmp_path: Path) -> None:
    """RUNNING stamps start_time once; extra args never override job_id."""
    agent = _make_agent(tmp_path)
    ji = _add_job(agent)
    args = {"verbose": "yes", "job_id": "hijack"}
    assert _run(lambda: agent.check_job_status("j1", args)) is JobStatus.RUNNING
    assert ji.start_time is not None
    assert _STATE["status_calls"] == [{"job_id": "j1", "verbose": "yes"}]


def test_check_status_failed_maps_to_simulation_fail(tmp_path: Path) -> None:
    """A generic FAILED report is recorded as SIMULATION_FAIL with exit code."""
    _STATE["status_result"] = {"status": "failed", "exit_code": 3}
    agent = _make_agent(tmp_path)
    ji = _add_job(agent)
    assert _run(lambda: agent.check_job_status("j1")) is JobStatus.SIMULATION_FAIL
    assert ji.status is JobStatus.SIMULATION_FAIL
    assert ji.exit_code == 3
    assert ji.end_time is not None


@pytest.mark.parametrize(
    "result",
    [
        {"status": "BOGUS"},
        {"nostatus": 1},
        "just a string",
        RuntimeError("scheduler down"),
    ],
    ids=["unknown-name", "missing-key", "non-dict", "tool-raises"],
)
def test_check_status_bad_results_keep_previous_status(
    tmp_path: Path, result: object
) -> None:
    """Unparseable results or tool errors leave the job status unchanged."""
    _STATE["status_result"] = result
    agent = _make_agent(tmp_path)
    ji = _add_job(agent, status=JobStatus.PENDING)
    assert _run(lambda: agent.check_job_status("j1")) is JobStatus.PENDING
    assert ji.status is JobStatus.PENDING
    assert ji.end_time is None


# ---------------------------------------------------------------------------
# postprocess_job
# ---------------------------------------------------------------------------
def test_postprocess_unknown_job_raises(tmp_path: Path) -> None:
    """Postprocessing an unregistered job raises ValueError."""
    agent = _make_agent(tmp_path, postprocess_tool=_post_t)
    with pytest.raises(ValueError, match="Job ghost not found"):
        _run(lambda: agent.postprocess_job("ghost"))


def test_postprocess_without_tool_returns_error_dict(tmp_path: Path) -> None:
    """With no postprocess tool configured an error payload is returned."""
    agent = _make_agent(tmp_path)
    _add_job(agent, "c", JobStatus.COMPLETED, active=False)
    result = _run(lambda: agent.postprocess_job("c"))
    assert result == {"error": "No post-processing tool available"}


def test_postprocess_tool_name_mismatch_raises(tmp_path: Path) -> None:
    """A job recorded with a different postprocess tool is rejected."""
    agent = _make_agent(tmp_path, postprocess_tool=_post_t)
    _add_job(
        agent, "c", JobStatus.COMPLETED, active=False, postprocess_tool_name="other"
    )
    with pytest.raises(ValueError, match="Unknown postprocess tool: other"):
        _run(lambda: agent.postprocess_job("c"))


@pytest.mark.parametrize(
    ("post_result", "message"),
    [
        ({"metric": "abc"}, "no numeric 'metric'"),
        ({"other": 1}, "no numeric 'metric'"),
        ("scalar", "no numeric 'metric'"),
        ({"metric": float("nan")}, "Metric non-finite"),
        ({"metric": float("inf")}, "Metric non-finite"),
    ],
    ids=["non-numeric", "missing", "non-dict", "nan", "inf"],
)
def test_postprocess_rejects_unusable_metrics(
    tmp_path: Path, post_result: object, message: str
) -> None:
    """Missing, non-numeric, NaN and infinite metrics raise ValueError."""
    _STATE["post_result"] = post_result
    agent = _make_agent(tmp_path, postprocess_tool=_post_t)
    ji = _add_job(agent, "c", JobStatus.COMPLETED, active=False)
    with pytest.raises(ValueError, match=message):
        _run(lambda: agent.postprocess_job("c"))
    assert ji.metric_value is None


def test_postprocess_success_persists_metric(tmp_path: Path) -> None:
    """A good metric is float-coerced, attached to the job and saved."""
    _STATE["post_result"] = {"metric": 7}
    agent = _make_agent(tmp_path, postprocess_tool=_post_t)
    ji = _add_job(agent, "c", JobStatus.COMPLETED, active=False)
    result = _run(lambda: agent.postprocess_job("c"))
    assert result == {
        "metric": 7.0,
        "job_id": "c",
        "status": "COMPLETED",
        "run_dir": "/r",
    }
    assert isinstance(result["metric"], float)  # type: ignore[index]
    assert ji.metric_value == 7.0
    with open(agent.job_registry_path, encoding="utf-8") as fh:
        saved = json.load(fh)
    assert saved["completed_jobs"]["c"]["metric_value"] == 7.0


def test_postprocess_passes_declared_optional_knobs(tmp_path: Path) -> None:
    """analysis_type / return_numeric are supplied only when declared."""
    agent = _make_agent(tmp_path, postprocess_tool=_post_numeric_t)
    _add_job(agent, "c", JobStatus.COMPLETED, active=False)
    result = _run(lambda: agent.postprocess_job("c"))
    assert result["metric"] == 3.0  # type: ignore[index]
    assert _STATE["post_calls"] == [
        {"analysis_type": "detailed", "return_numeric": True}
    ]


def test_postprocess_failed_job_raises_after_wait(tmp_path: Path) -> None:
    """A non-completed job is waited on, then rejected if it failed."""
    agent = _make_agent(tmp_path, postprocess_tool=_post_t)
    _add_job(agent, "f", JobStatus.FAILED, active=False)

    async def go() -> None:
        """Run postprocess_job and always stop the monitor."""
        try:
            await agent.postprocess_job("f")
        finally:
            await agent.stop_job_monitor()

    with pytest.raises(ValueError, match="did not complete successfully"):
        _run(go)


def test_postprocess_waits_for_running_job_to_complete(tmp_path: Path) -> None:
    """A running job is waited on via the monitor, then postprocessed."""
    _STATE["status_result"] = {"status": "COMPLETED", "exit_code": 0}
    agent = _make_agent(tmp_path, postprocess_tool=_post_t)
    ji = _add_job(agent, "r", JobStatus.RUNNING, postprocess_tool_name="_post_t")

    async def go() -> object:
        """Run postprocess_job and always stop the monitor."""
        try:
            return await agent.postprocess_job("r")
        finally:
            await agent.stop_job_monitor()

    result = _run(go)
    assert result["metric"] == 1.5  # type: ignore[index]
    assert ji.status is JobStatus.COMPLETED
    assert agent.list_completed_jobs() == ["r"]


# ---------------------------------------------------------------------------
# Monitor lifecycle, wait_for_jobs, submit_batch_jobs
# ---------------------------------------------------------------------------
def test_stop_job_monitor_cancels_running_task(tmp_path: Path) -> None:
    """stop_job_monitor cancels a live monitor and clears the handle."""
    agent = _make_agent(tmp_path)
    _add_job(agent)

    async def go() -> tuple[bool, bool, bool]:
        """Start, restart (idempotent), stop, then stop again."""
        await agent.start_job_monitor()
        first = agent._job_monitor_task
        await agent.start_job_monitor()
        same = agent._job_monitor_task is first
        await asyncio.sleep(0.02)
        running = first is not None and not first.done()
        await agent.stop_job_monitor()
        cleared = agent._job_monitor_task is None
        await agent.stop_job_monitor()  # no-op when nothing is running
        return same, running, cleared

    assert _run(go) == (True, True, True)


def test_start_job_monitor_replaces_task_from_another_loop(tmp_path: Path) -> None:
    """A monitor still pending on another event loop does not block a new one.

    Regression test for the resume hang: resubmitted jobs started a monitor on
    ``resume_main``'s event loop, and the orchestration loop (in a background
    thread) saw that still-pending task as running, so it started no monitor of
    its own; the old task was then cancelled with its loop.
    """
    agent = _make_agent(tmp_path)
    _add_job(agent)  # an active RUNNING job keeps the monitor alive

    old_loop = asyncio.new_event_loop()
    old_task: asyncio.Task[None] | None = None
    try:
        # Create the monitor on the old loop and leave it pending, exactly the
        # state the orchestration thread observed during the race.
        old_loop.run_until_complete(agent.start_job_monitor())
        old_task = agent._job_monitor_task
        assert old_task is not None and not old_task.done()

        async def go() -> tuple[bool, bool]:
            """Start the monitor on this loop, then stop it."""
            await agent.start_job_monitor()
            new_task = agent._job_monitor_task
            replaced = new_task is not old_task
            on_this_loop = (
                new_task is not None
                and new_task.get_loop() is asyncio.get_running_loop()
            )
            await agent.stop_job_monitor()
            return replaced, on_this_loop

        assert _run(go) == (True, True)
    finally:
        if old_task is not None and not old_task.done():
            old_task.cancel()
            old_loop.run_until_complete(asyncio.gather(old_task, return_exceptions=True))
        old_loop.close()


def test_wait_for_jobs_unknown_ids_return_immediately(tmp_path: Path) -> None:
    """Unknown job ids map to UNKNOWN and do not block."""
    agent = _make_agent(tmp_path)

    async def go() -> dict[str, JobStatus]:
        """Wait on unknown ids, then stop the monitor."""
        try:
            return await agent.wait_for_jobs(["a", "b"])
        finally:
            await agent.stop_job_monitor()

    assert _run(go) == {"a": JobStatus.UNKNOWN, "b": JobStatus.UNKNOWN}


def test_wait_for_jobs_times_out_on_running_job(tmp_path: Path) -> None:
    """A never-finishing job makes wait_for_jobs return RUNNING after timeout."""
    agent = _make_agent(tmp_path)
    _add_job(agent)

    async def go() -> tuple[dict[str, JobStatus], float]:
        """Wait with a short timeout and measure elapsed time."""
        t0 = time.time()
        try:
            res = await agent.wait_for_jobs(["j1"], timeout=0.2)
        finally:
            await agent.stop_job_monitor()
        return res, time.time() - t0

    result, elapsed = _run(go)  # type: ignore[misc]
    assert result == {"j1": JobStatus.RUNNING}
    assert 0.2 <= elapsed < 5


def test_wait_for_jobs_returns_when_jobs_complete(tmp_path: Path) -> None:
    """Completed jobs are moved by the monitor and reported COMPLETED."""
    _STATE["status_result"] = {"status": "COMPLETED"}
    agent = _make_agent(tmp_path)
    _add_job(agent, "j1")
    _add_job(agent, "j2")

    async def go() -> dict[str, JobStatus]:
        """Wait for both jobs, then stop the monitor."""
        try:
            return await agent.wait_for_jobs(["j1", "j2"], timeout=10)
        finally:
            await agent.stop_job_monitor()

    assert _run(go) == {"j1": JobStatus.COMPLETED, "j2": JobStatus.COMPLETED}
    assert sorted(agent.list_completed_jobs()) == ["j1", "j2"]
    assert agent.list_active_jobs() == []


def test_wait_for_jobs_returns_for_simulation_failure(tmp_path: Path) -> None:
    """A simulation-failed job ends the wait instead of blocking forever.

    The status tool's ``FAILED`` is recorded as ``SIMULATION_FAIL``. Regression
    test: ``wait_for_jobs`` used a hard-coded COMPLETED/FAILED/CANCELLED list, so
    it never returned for this job. No timeout is passed to ``wait_for_jobs``;
    ``_run``'s outer ``asyncio.wait_for`` turns a hang into a test failure
    without asserting on wall time.
    """
    _STATE["status_result"] = {"status": "FAILED"}
    agent = _make_agent(tmp_path)
    _add_job(agent, "j1")

    async def go() -> dict[str, JobStatus]:
        """Wait with no timeout, then stop the monitor."""
        try:
            return await agent.wait_for_jobs(["j1"])
        finally:
            await agent.stop_job_monitor()

    assert _run(go, timeout=10) == {"j1": JobStatus.SIMULATION_FAIL}


@pytest.mark.parametrize(
    "status", sorted(sim_mod.TERMINAL_STATUSES, key=lambda s: s.value)
)
def test_wait_for_jobs_returns_for_every_terminal_status(
    tmp_path: Path, status: JobStatus
) -> None:
    """Every terminal status (success, cancel, each failure kind) ends the wait."""
    agent = _make_agent(tmp_path)
    _add_job(agent, "j1", status)

    async def go() -> dict[str, JobStatus]:
        """Wait with no timeout, then stop the monitor."""
        try:
            return await agent.wait_for_jobs(["j1"])
        finally:
            await agent.stop_job_monitor()

    assert _run(go, timeout=10) == {"j1": status}


def test_postprocess_simulation_failed_job_raises(tmp_path: Path) -> None:
    """postprocess_job on a SIMULATION_FAIL job raises rather than hanging."""
    _STATE["status_result"] = {"status": "FAILED"}
    agent = _make_agent(tmp_path, postprocess_tool=_post_t)
    _add_job(agent, "f", JobStatus.RUNNING)

    async def go() -> None:
        """Run postprocess_job and always stop the monitor."""
        try:
            await agent.postprocess_job("f")
        finally:
            await agent.stop_job_monitor()

    with pytest.raises(ValueError, match="did not complete successfully.*SIMULATION"):
        _run(go, timeout=10)
    # The failed job is never handed to the postprocess tool.
    assert _STATE["post_calls"] == []


def test_submit_batch_jobs_records_failures_and_continues(tmp_path: Path) -> None:
    """A failing setup is logged and skipped; the others get ids."""
    agent = _make_agent(tmp_path)

    async def go() -> list[str]:
        """Submit three jobs, the middle one failing in setup."""
        try:
            return await agent.submit_batch_jobs(
                "_setup_t",
                [{}, {"bad": True}, {}],
                run_dir_prefix="b",
            )
        finally:
            await agent.cleanup()

    ids = _run(go)
    assert ids == ["job-b_0000", "job-b_0002"]
    assert sorted(agent.list_active_jobs()) == ids
    failures = agent.list_setup_failures()
    assert len(failures) == 1
    assert failures[0].status is JobStatus.SETUP_FAIL
    assert failures[0].error_message == "Setup failed: setup exploded"
    with open(agent.job_registry_path, encoding="utf-8") as fh:
        saved = json.load(fh)
    assert set(saved["active_jobs"]) == set(ids)
    assert len(saved["completed_jobs"]) == 1


def test_submit_batch_jobs_waits_at_concurrency_limit(tmp_path: Path) -> None:
    """With max_concurrent_jobs=1 each job drains before the next submits."""
    _STATE["status_result"] = {"status": "COMPLETED"}
    agent = _make_agent(tmp_path, max_concurrent_jobs=1)

    async def go() -> list[str]:
        """Submit three jobs, passing the optional postprocess name."""
        try:
            return await agent.submit_batch_jobs(
                "_setup_t", [{}, {}, {}], run_dir_prefix="c"
            )
        finally:
            await agent.cleanup()

    ids = _run(go)
    assert ids == ["job-c_0000", "job-c_0001", "job-c_0002"]
    assert agent.list_active_jobs() == []
    assert sorted(agent.list_completed_jobs()) == ids


def test_submit_job_submit_failure_is_recorded(tmp_path: Path) -> None:
    """A submit-tool failure creates a SUBMIT_FAIL record and re-raises."""

    @tool
    def _submit_boom(PATH_TO_DECK: str, DECK_FILE: str) -> str:
        """Fake submit tool that fails."""
        raise RuntimeError("sbatch down")

    agent = _make_agent(tmp_path, submit_tool=_submit_boom)

    async def go() -> None:
        """Submit one job expecting failure."""
        await agent.submit_job("_setup_t", {}, run_dir="s")

    with pytest.raises(RuntimeError, match="sbatch down") as info:
        _run(go)
    assert getattr(info.value, "smaug_job_status") is JobStatus.SUBMIT_FAIL
    failures = agent.list_setup_failures()
    assert [f.status for f in failures] == [JobStatus.SUBMIT_FAIL]
    assert failures[0].error_message == "Submit failed: sbatch down"


# ---------------------------------------------------------------------------
# _issue_cancel / cancel_job
# ---------------------------------------------------------------------------
def test_issue_cancel_passes_declared_context_args(tmp_path: Path) -> None:
    """Declared optional args are forwarded; undeclared extras are dropped."""
    agent = _make_agent(tmp_path, cancel_tool=_cancel_t)
    ji = _add_job(agent)
    agent._issue_cancel("j1", ji, {"extra": "yes", "unknown": "no", "job_id": "x"})
    assert _STATE["cancel_calls"] == [
        {
            "job_id": "j1",
            "PATH_TO_OUTPUT": "/r",
            "SIM_OUTPUT_FILE": "o",
            "extra": "yes",
        }
    ]


def test_issue_cancel_swallows_tool_errors(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """A raising cancel tool is logged; cancel_job still marks CANCELLED."""
    agent = _make_agent(tmp_path, cancel_tool=_cancel_boom_t)
    ji = _add_job(agent)
    with caplog.at_level(logging.WARNING, logger="AsyncSimAgent"):
        assert _run(lambda: agent.cancel_job("j1", reason="orchestrator_walltime"))
    assert any("Scheduler cancel for job j1 failed" in r.message for r in caplog.records)
    assert ji.status is JobStatus.CANCELLED
    assert ji.cancel_reason == "orchestrator_walltime"
    assert agent.list_completed_jobs() == ["j1"]
    assert agent.list_active_jobs() == []


def test_cancel_job_unknown_and_terminal(tmp_path: Path) -> None:
    """Unknown ids return False; terminal jobs return True without cancelling."""
    agent = _make_agent(tmp_path, cancel_tool=_cancel_t)
    _add_job(agent, "done", JobStatus.COMPLETED, active=False)
    assert _run(lambda: agent.cancel_job("ghost")) is False
    assert _run(lambda: agent.cancel_job("done")) is True
    assert _STATE["cancel_calls"] == []


def test_scancel_fallback_not_on_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Without scancel on PATH the fallback warns and returns False."""
    monkeypatch.setattr(sim_mod.shutil, "which", lambda name: None)
    agent = _make_agent(tmp_path)
    with caplog.at_level(logging.WARNING, logger="AsyncSimAgent"):
        assert agent._scancel_fallback("42") is False
    assert any("scancel not found on PATH" in r.message for r in caplog.records)


@pytest.mark.parametrize("outcome", ["ok", "nonzero", "raises"])
def test_scancel_fallback_runs_scancel(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, outcome: str
) -> None:
    """Launch scancel; non-zero exit and exceptions are best-effort."""
    calls: list[list[str]] = []

    def fake_run(cmd: list[str], **kwargs: object) -> SimpleNamespace:
        """Record the command and emulate the chosen outcome."""
        calls.append(cmd)
        if outcome == "raises":
            raise subprocess.TimeoutExpired(cmd, 30)
        code = 0 if outcome == "ok" else 1
        return SimpleNamespace(returncode=code, stderr=" gone \n")

    monkeypatch.setattr(sim_mod.shutil, "which", lambda name: "/bin/scancel")
    monkeypatch.setattr(sim_mod.subprocess, "run", fake_run)
    agent = _make_agent(tmp_path)
    assert agent._scancel_fallback("42") is True
    assert calls == [["/bin/scancel", "42"]]


def test_issue_cancel_without_tool_uses_fallback(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """With no cancel tool, _issue_cancel dispatches to the scancel fallback."""
    seen: list[str] = []
    monkeypatch.setattr(
        AsyncSimAgent, "_scancel_fallback", lambda self, jid: seen.append(jid) or True
    )
    agent = _make_agent(tmp_path)
    ji = _add_job(agent)
    agent._issue_cancel("j1", ji, None)
    assert seen == ["j1"]


# ---------------------------------------------------------------------------
# Monitor loop error handling
# ---------------------------------------------------------------------------
@pytest.mark.parametrize(
    ("post_result", "expected"),
    [
        ({"metric": "abc"}, "Postprocess returned no numeric 'metric'"),
        (RuntimeError("boom"), "Postprocess exception: boom"),
    ],
    ids=["value-error", "other-exception"],
)
def test_monitor_marks_metric_fail_when_postprocess_fails(
    tmp_path: Path, post_result: object, expected: str
) -> None:
    """A postprocess failure in the monitor yields METRIC_FAIL with a reason."""
    _STATE["status_result"] = {"status": "COMPLETED"}
    _STATE["post_result"] = post_result
    agent = _make_agent(tmp_path, postprocess_tool=_post_t)
    ji = _add_job(agent, "m", postprocess_tool_name="_post_t")

    async def go() -> None:
        """Run the monitor until it drains the active set."""
        await agent.start_job_monitor()
        task = agent._job_monitor_task
        assert task is not None
        await task

    _run(go)
    assert ji.status is JobStatus.METRIC_FAIL
    assert ji.metric_value is None
    assert ji.error_message == expected
    assert agent.list_completed_jobs() == ["m"]
    with open(agent.job_registry_path, encoding="utf-8") as fh:
        saved = json.load(fh)
    assert saved["completed_jobs"]["m"]["status"] == "METRIC_FAIL"


def test_monitor_reraises_unexpected_errors(tmp_path: Path) -> None:
    """An unexpected exception inside the monitor loop propagates."""
    agent = _make_agent(tmp_path)
    _add_job(agent)

    async def explode(job_id: str, args: object = None) -> JobStatus:
        """Fail like a bug in status checking would."""
        raise KeyError("kaboom")

    agent.check_job_status = explode  # type: ignore[method-assign]

    async def go() -> None:
        """Start the monitor and await its failure."""
        await agent.start_job_monitor()
        task = agent._job_monitor_task
        assert task is not None
        await task

    with pytest.raises(KeyError, match="kaboom"):
        _run(go)


# ---------------------------------------------------------------------------
# Logger handler guard
# ---------------------------------------------------------------------------
def _smaug_handlers() -> list[logging.Handler]:
    """Return the SMAUG-owned handlers on the shared ``AsyncSimAgent`` logger.

    Returns:
        Handlers carrying SMAUG's marker attribute.
    """
    logger = logging.getLogger("AsyncSimAgent")
    return [h for h in logger.handlers if getattr(h, sim_mod._SMAUG_HANDLER_ATTR, False)]


def test_repeated_agents_attach_one_handler(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Constructing several agents leaves one SMAUG handler; records print once.

    Regression test: each ``AsyncSimAgent()`` used to add another StreamHandler
    to the process-global logger, so every record was printed once per agent.
    """
    agents = [_make_agent(tmp_path / f"a{i}") for i in range(3)]
    assert len(_smaug_handlers()) == 1

    agents[-1].logger.info("guard-check-record")
    assert capsys.readouterr().err.count("guard-check-record") == 1


def test_handler_guard_leaves_application_handlers_alone(tmp_path: Path) -> None:
    """A handler the application added is kept, and SMAUG still adds its own."""
    logger = logging.getLogger("AsyncSimAgent")
    app_handler = logging.NullHandler()
    logger.addHandler(app_handler)
    try:
        _make_agent(tmp_path)
        assert app_handler in logger.handlers
        assert len(_smaug_handlers()) == 1
    finally:
        logger.removeHandler(app_handler)


# ---------------------------------------------------------------------------
# Cross-thread races between the stop path and the job monitor
# ---------------------------------------------------------------------------
# The runner handles a stop on its main thread while the job monitor polls on
# the orchestration thread. These tools let a test pause a status poll inside
# the tool call, act from the other thread, then release it.
_GATE: dict[str, threading.Event] = {}


@tool
def _gated_status_t(PATH_TO_OUTPUT: str, SIM_OUTPUT_FILE: str, job_id: str) -> dict:
    """Status tool that blocks until released, then reports ``_STATE`` status."""
    _GATE["entered"].set()
    assert _GATE["release"].wait(timeout=10), "test never released the status tool"
    return dict(_STATE["status_result"])  # type: ignore[arg-type]


@tool
def _recording_cancel_t(job_id: str) -> str:
    """Cancel tool recording the job's local status at the moment it is called."""
    agent: AsyncSimAgent = _STATE["agent"]  # type: ignore[assignment]
    ji = agent.get_job_info(job_id)
    _STATE["status_at_cancel"] = ji.status if ji else None
    return "ok"


@pytest.fixture
def gate() -> Iterator[dict[str, threading.Event]]:
    """Fresh ``entered``/``release`` events for the gated status tool.

    Yields:
        The shared gate mapping, reset for this test.
    """
    _GATE.clear()
    _GATE["entered"] = threading.Event()
    _GATE["release"] = threading.Event()
    yield _GATE
    _GATE["release"].set()  # never leave a worker thread blocked


def _in_thread(coro_factory: Callable[[], object]) -> tuple[threading.Thread, dict]:
    """Run a coroutine on its own event loop in a background thread.

    Mirrors the runner, where orchestration and the monitor live on a separate
    thread's loop.

    Args:
        coro_factory: Zero-argument callable returning the coroutine.

    Returns:
        The started thread and a dict that receives ``result`` or ``error``.
    """
    out: dict[str, object] = {}

    def target() -> None:
        """Run the coroutine and capture its outcome."""
        try:
            out["result"] = asyncio.run(coro_factory())  # type: ignore[arg-type]
        except BaseException as e:  # surfaced to the test thread below
            out["error"] = e

    thread = threading.Thread(target=target, daemon=True)
    thread.start()
    return thread, out


def test_cancel_during_status_poll_is_not_overwritten(
    tmp_path: Path, gate: dict[str, threading.Event]
) -> None:
    """A cancel landing mid-poll keeps CANCELLED; the poll's FAILED is dropped.

    Regression test: check_job_status checked for a terminal status only before
    the tool call, so a FAILED reported for the just-killed process overwrote
    the cancel as SIMULATION_FAIL, and the walltime trial was not resubmitted.
    """
    _STATE["status_result"] = {"status": "FAILED"}
    agent = _make_agent(tmp_path, job_status_tool=_gated_status_t)
    _add_job(agent, "j1")

    thread, out = _in_thread(lambda: agent.check_job_status("j1"))
    assert gate["entered"].wait(timeout=10)
    # The monitor thread is now inside the status tool. Cancel from here.
    assert _run(lambda: agent.cancel_job("j1", reason="orchestrator_walltime"))
    gate["release"].set()
    thread.join(timeout=10)

    assert "error" not in out
    assert out["result"] == JobStatus.CANCELLED
    ji = agent.get_job_info("j1")
    assert ji is not None
    assert ji.status == JobStatus.CANCELLED
    assert ji.cancel_reason == "orchestrator_walltime"


def test_cancel_marks_job_before_scheduler_cancel(tmp_path: Path) -> None:
    """The job is already CANCELLED locally when the cancel tool runs.

    Marking first is what keeps a concurrent poll from seeing a dying job that
    still looks active and recording the kill as a failure.
    """
    agent = _make_agent(tmp_path, cancel_tool=_recording_cancel_t)
    _STATE["agent"] = agent
    _add_job(agent, "j1")

    assert _run(lambda: agent.cancel_job("j1", reason="user"))
    assert _STATE["status_at_cancel"] == JobStatus.CANCELLED
    assert agent.list_active_jobs() == []
    assert agent.list_completed_jobs() == ["j1"]


def test_monitor_survives_job_moved_by_concurrent_cancel(
    tmp_path: Path, gate: dict[str, threading.Event]
) -> None:
    """The monitor tolerates cancel_job moving a job while it is polling it.

    Regression test: the monitor moved finished jobs with ``del``; if
    cancel_job (another thread) had already moved the job, that raised
    KeyError and killed the monitor.
    """
    _STATE["status_result"] = {"status": "COMPLETED", "exit_code": 0}
    agent = _make_agent(tmp_path, job_status_tool=_gated_status_t)
    _add_job(agent, "j1")

    thread, out = _in_thread(lambda: agent._monitor_jobs())
    assert gate["entered"].wait(timeout=10)
    assert _run(lambda: agent.cancel_job("j1", reason="user"))
    gate["release"].set()
    thread.join(timeout=10)

    # The monitor exited normally (no active jobs left), without an error.
    assert not thread.is_alive()
    assert "error" not in out
    ji = agent.get_job_info("j1")
    assert ji is not None and ji.status == JobStatus.CANCELLED
    assert agent.list_active_jobs() == []
    assert agent.list_completed_jobs() == ["j1"]
